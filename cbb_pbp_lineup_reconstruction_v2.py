"""Reconstruct historical five-player units from raw substitutions.
Strictly reject ambiguous periods. This is descriptive training data, NOT
a source of known future starting lineups or possession-level causal effects.
"""
import argparse,json,re
from collections import Counter,defaultdict
from pathlib import Path
import pandas as pd
import numpy as np
from cbb_pbp_lineup_audit import ident,yes

def clock(v):
    m=re.fullmatch(r"(\d+):(\d{2}(?:\.\d+)?)",str(v).strip())
    if m:return 60*int(m[1])+float(m[2])
    try:return float(v)
    except (ValueError,TypeError):return None
def sub(r):
    if "substitution" not in str(r.type_text).lower():return None
    text=str(r.text).lower()
    direction="out" if "subbing out" in text or "leaves the game" in text else "in" if "subbing in" in text or "enters the game" in text else None
    return ident(r.team_id),ident(r.athlete_id_1),direction
def action_actor(r,rosters):
    # Restrict to actions that require a player to be on the floor.
    # Fouls, technical FTs and generic administrative events are excluded.
    label=str(r.type_text).strip().lower()
    text=str(r.text).lower()
    if "technical" in text or "bench" in text or "deadball" in text:return None
    if not re.search(r"shot|layup|dunk|jumper|rebound|steal|block|turnover",label):return None
    p=ident(r.athlete_id_1)
    teams=[t for t,v in rosters.items() if p in v]
    if len(teams)!=1:return None
    return teams[0],p

def initial_for_period(events,rosters,starters,period):
    if period==1:return {t:set(p) for t,p in starters.items()}
    first={}
    for r in events:
        s=sub(r)
        if s:
            t,p,d=s
            if t not in rosters or p not in rosters[t] or d is None:return None
            first.setdefault((t,p),d)
    inferred={t:{p for (tt,p),d in first.items() if tt==t and d=="out"} for t in rosters}
    if all(len(v)==5 for v in inferred.values()):return inferred
    # Recover only uniquely identified initial fives. A named on-court
    # action before that player's first substitution is evidence of presence.
    seen_sub=set()
    for r in events:
        s=sub(r)
        if s:
            t,p,d=s;seen_sub.add((t,p));continue
        actor=action_actor(r,rosters)
        if actor and actor not in seen_sub:
            t,p=actor
            if first.get(actor)=="in":return None
            inferred[t].add(p)
    return inferred if all(len(v)==5 for v in inferred.values()) else None

def reconstruct_period(events,rosters,starters,h,a,period,start_score):
    on=initial_for_period(events,rosters,starters,period)
    if on is None:return None,"unknown_period_starters"
    duration=1200. if period<=2 else 300.
    prev=duration;score=list(start_score);segments=defaultdict(lambda:[0.,0,0])
    def key():return (tuple(sorted(on[h])),tuple(sorted(on[a])))
    def valid():return len(on[h])==len(on[a])==5
    for r in events:
        sec=clock(r.clock_display_value)
        if sec is None or not 0<=sec<=duration or sec>prev+.001:return None,"clock_invalid"
        if sec<prev:
            if not valid():return None,"invalid_lineup_elapsed"
            segments[key()][0]+=prev-sec;prev=sec
        hs=pd.to_numeric(r.home_score,errors="coerce");as_=pd.to_numeric(r.away_score,errors="coerce")
        if not np.isfinite(hs) or not np.isfinite(as_):return None,"missing_score"
        if hs!=int(hs) or as_!=int(as_):return None,"noninteger_score"
        diff=(int(hs)-score[0],int(as_)-score[1])
        if min(diff)<0 or sum(diff)>4:return None,"score_discontinuity"
        if sum(diff):
            if not valid():return None,"invalid_lineup_scoring"
            if sub(r):return None,"ambiguous_score_on_substitution"
            k=key();segments[k][1]+=diff[0];segments[k][2]+=diff[1]
            score=[int(hs),int(as_)]
        s=sub(r)
        if s:
            t,p,d=s
            if t not in rosters or p not in rosters[t] or d is None:return None,"unmatched_substitution"
            if d=="out":
                if p not in on[t]:return None,"out_not_on_court"
                on[t].remove(p)
            else:
                if p in on[t]:return None,"in_already_on_court"
                on[t].add(p)
    if not valid():return None,"invalid_final_lineup"
    if prev>0:return None,"period_end_not_observed"
    if abs(sum(x[0] for x in segments.values())-duration)>1e-5:return None,"time_not_conserved"
    return (segments,tuple(score)),None

def run(pbp,box):
    needed={"game_id","game_play_number","type_text","text","athlete_id_1","team_id","home_team_id","away_team_id","period_number","clock_display_value","home_score","away_score"}
    assert needed<=set(pbp.columns),str(needed-set(pbp.columns))
    assert {"game_id","team_id","athlete_id","starter","minutes"}<=set(box.columns)
    pbp=pbp.sort_values(["game_id","game_play_number"],kind="stable")
    groups={ident(g):v for g,v in box.groupby("game_id")};counts=Counter();reasons=Counter();out=[];minute_errors=[]
    for gid0,plays in pbp.groupby("game_id",sort=False):
        gid=ident(gid0);counts["games"]+=1;b=groups.get(gid)
        if b is None:continue
        h=ident(plays.iloc[0].home_team_id);a=ident(plays.iloc[0].away_team_id)
        if not h or not a or h==a:continue
        if any(ident(v)!=h for v in plays.home_team_id) or any(ident(v)!=a for v in plays.away_team_id):continue
        rosters={t:{ident(r.athlete_id) for r in b.itertuples() if ident(r.team_id)==t and ident(r.athlete_id)} for t in (h,a)}
        starters={t:{ident(r.athlete_id) for r in b.itertuples() if ident(r.team_id)==t and yes(r.starter) and ident(r.athlete_id)} for t in (h,a)}
        if any(len(v)!=5 for v in starters.values()):continue
        counts["eligible_games"]+=1
        all_segments=[];prior=(0,0);full=True;periods=0
        for p,plays_p in plays.groupby("period_number",sort=True):
            try:period=int(p)
            except (ValueError,TypeError):full=False;continue
            if period!=periods+1 or period<1:full=False
            periods=period
            events=list(plays_p.itertuples(index=False))
            counts["periods"]+=1
            parsed,why=reconstruct_period(events,rosters,starters,h,a,period,prior)
            last=events[-1]
            try:prior=(int(last.home_score),int(last.away_score))
            except (ValueError,TypeError):full=False;break
            if parsed is None:
                reasons[why]+=1;full=False;continue
            seg,final=parsed
            if final!=prior:reasons["final_score_mismatch"]+=1;full=False;continue
            counts["valid_periods"]+=1
            for (hl,al),(seconds,hp,ap) in seg.items():
                if seconds==0 and hp==ap==0:continue
                all_segments.append({"game_id":gid,"period":period,"home_team_id":h,"away_team_id":a,
                     "home_lineup":"|".join(hl),"away_lineup":"|".join(al),"seconds":seconds,
                     "home_points":hp,"away_points":ap})
        # Full-game quality comparison against recorded individual minutes.
        if full and periods>=2 and all_segments:
            counts["fully_reconstructed_before_minute_qa"]+=1
            actual=defaultdict(float);pred=defaultdict(float)
            for r in b.itertuples():
                m=pd.to_numeric(r.minutes,errors="coerce")
                if np.isfinite(m):actual[ident(r.athlete_id)]+=float(m)
            for seg in all_segments:
                for pid in (seg["home_lineup"]+"|"+seg["away_lineup"]).split("|"):
                    pred[pid]+=seg["seconds"]/60
            errors=[abs(actual[k]-pred[k]) for k in set(actual)|set(pred)]
            l1=sum(errors);minute_errors.append(l1)
            if l1>15 or max(errors,default=0)>3:
                reasons["full_game_minutes_mismatch"]+=1;continue
            counts["full_game_passed_minutes_qa"]+=1
            for seg in all_segments:seg["full_game_minutes_qa"]=True
        else:
            for seg in all_segments:seg["full_game_minutes_qa"]=False
        if all_segments:counts["games_with_valid_segments"]+=1;out.extend(all_segments)
    counts["segments"]=len(out)
    counts["full_game_qa_segments"]=sum(s["full_game_minutes_qa"] for s in out)
    return pd.DataFrame(out),{"counts":dict(counts),"rejection_reasons":dict(reasons),
       "full_game_l1_minutes_median":float(np.median(minute_errors)) if minute_errors else None,
       "note":"Valid segments are time/score-conserving; partial games lack independent full-game minutes check. No future lineup claims."}
def self_test():
    from types import SimpleNamespace as R
    h,a="1","2";hs={str(i) for i in range(10,15)};aw={str(i) for i in range(20,25)}
    roster={h:hs|{"15"},a:aw};start={h:hs,a:aw}
    def row(sec,typ="",txt="",tid=h,pid="10",hp=0,ap=0):
        return R(clock_display_value=sec,type_text=typ,text=txt,team_id=tid,athlete_id_1=pid,home_score=hp,away_score=ap)
    e=[row("20:00"),row("10:00",hp=2),row("10:00","Substitution","P subbing out",pid="10",hp=2),
       row("10:00","Substitution","P subbing in",pid="15",hp=2),row("0:00",hp=2,ap=3)]
    parsed,why=reconstruct_period(e,roster,start,h,a,1,(0,0));assert why is None
    seg,score=parsed;assert score==(2,3) and len(seg)==2 and sum(z[0] for z in seg.values())==1200
    assert sum(z[1] for z in seg.values())==2 and sum(z[2] for z in seg.values())==3
    assert reconstruct_period(e[:3]+e[4:],roster,start,h,a,1,(0,0))[0] is None
    assert reconstruct_period(e,roster,start,h,a,2,(0,0))[0] is None
    # A historical action plus outgoing substitutions uniquely identifies
    # all five players on each side; no prior-half carryover assumption.
    ee=[row("19:00","Layup Shot","P made layup",tid=h,pid=p) for p in sorted(hs)]
    ee+=[row("18:00","Defensive Rebound","P rebound",tid=a,pid=p) for p in sorted(aw)]
    assert initial_for_period(ee,roster,start,2)==start
    assert initial_for_period(ee[:-1],roster,start,2) is None
    conflict=ee+[row("17:00","Substitution","P subbing in",tid=h,pid="10")]
    assert initial_for_period(conflict,roster,start,2) is None
    print("PASS lineup transitions, uniquely inferred second-half fives, score conservation, conflict rejection",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--pbp");p.add_argument("--players");p.add_argument("--out");p.add_argument("--report");p.add_argument("--self-test",action="store_true");a=p.parse_args()
    self_test()
    if a.self_test:return
    cols=["game_id","game_play_number","type_text","text","athlete_id_1","team_id","home_team_id","away_team_id","period_number","clock_display_value","home_score","away_score"]
    seg,r=run(pd.read_parquet(a.pbp,columns=cols),pd.read_parquet(a.players,columns=["game_id","team_id","athlete_id","starter","minutes"]))
    seg.to_parquet(a.out,index=False)
    Path(a.report).write_text(json.dumps(r,indent=2,sort_keys=True)+"\n")
    print("LINEUP_RECONSTRUCTION",json.dumps(r,sort_keys=True),flush=True)
if __name__=="__main__":main()
