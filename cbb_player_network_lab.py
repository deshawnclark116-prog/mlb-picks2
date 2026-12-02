#!/usr/bin/env python3
"""Round 4: player-network strength, transfers, and roster-aware team priors.
No current-game lineups are inferred from final box scores. All player and team
features use only prior UTC dates; first game of season has unknown roster.
Compare to both round 1 and round 2; diagnostic historical cohorts only.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict,deque
import numpy as np
from cbb_schedule_strength_lab import (read_data,box_data,build_rows,strength_features,
    tree,metrics,compare,SIGNED)
from cbb_schedule_strength_lab_v2 import (advanced,EXTRA_SIGN,fit_predict)

# Each player's minutes-weighted ability is portable across schools.
# Use observed past rotations only, never the current game's participants.
P_NAMES=("availability","prior_minutes","prior_points40","prior_impact",
         "current_points40","current_impact","transfer_share","newcomer_share",
         "returning_share","rotation_overlap","effective_rotation",
         "top3_impact","impact_dispersion","prior_roster_impact_change",
         "prior_roster_scoring_change","prior_roster_known_share",
         "recent_team_residual","player_coverage","roster_games")
N=len(P_NAMES)
P_SIGN=np.r_[-np.ones(N),np.ones(N)]
def blank():
    return np.zeros(5) # mins, points, weighted residual, residual exposure, games
def player_features(rows,boxes,players):
    career=defaultdict(blank)
    season_player=defaultdict(blank)
    last_team={}
    previous_team={}
    previous_rosters={}
    rotations=defaultdict(lambda:deque(maxlen=5))
    team_minutes=defaultdict(lambda:defaultdict(float))
    team_residual=defaultdict(lambda:deque(maxlen=5))
    ratings=defaultdict(float)
    previous_abilities={}
    buckets=defaultdict(list)
    for r in rows:buckets[(r["season"],r["tip_utc"][:10])].append(r)
    prev=None;out={}
    for (yr,d),group in sorted(buckets.items()):
        if yr!=prev:
            previous_team=last_team.copy()
            previous_rosters={t:dict(v) for t,v in team_minutes.items()}
            previous_abilities={p:v.copy() for p,v in career.items()}
            # Preserve past player exposure but discount older games every year.
            for p in career:career[p]*=.65
            season_player=defaultdict(blank)
            rotations.clear();team_minutes.clear();team_residual.clear()
            for t in ratings:ratings[t]*=.65
            prev=yr
        def player_val(s):
            # 400 prior pseudo-minutes; points/40 league prior 12.
            return (40*s[1]+400*12)/(s[0]+400),s[2]/(s[3]+400)
        def vector(t):
            history=list(rotations[t]);w=defaultdict(float)
            for i,h in enumerate(history):
                rec=.72**(len(history)-1-i)
                for p,v in h.items():w[p]+=v[0]*rec
            total=sum(w.values())
            prev_r=previous_rosters.get(t,{})
            prev_total=sum(prev_r.values())
            if total<=0:
                # The old roster is an explicit uncertain prior, not a claim
                # that returning players are on the current roster.
                w=defaultdict(float,prev_r);total=sum(w.values())
            if total<=0:return np.zeros(N)
            share={p:v/total for p,v in w.items()}
            vals=[]
            for p,s in share.items():
                prior=previous_abilities.get(p,blank())
                current=season_player[p]
                pp,pi=player_val(prior);cp,ci=player_val(current)
                vals.append((p,s,prior[0],pp,pi,cp,ci))
            old_pp=old_pi=0.
            if prev_total:
                for p,v in prev_r.items():
                    pp,pi=player_val(previous_abilities.get(p,blank()))
                    old_pp+=v/prev_total*pp;old_pi+=v/prev_total*pi
            avg=lambda i:sum(v[1]*v[i] for v in vals)
            transfer=sum(s for p,s,*_ in vals if p in previous_team and previous_team[p]!=t)
            new=sum(s for p,s,*_ in vals if previous_abilities.get(p,blank())[0]<100)
            ret=sum(s for p,s,*_ in vals if previous_team.get(p)==t)
            recent=set(p for g in history[-2:] for p in g);older=set(p for g in history[:-2] for p in g)
            overlap=sum(s for p,s in share.items() if p in recent and p in older)
            top=sorted(vals,key=lambda v:v[1],reverse=True)[:3]
            # Weighted residual association is a noisy team-context signal,
            # NOT a causally identified individual plus/minus measurement.
            topimpact=sum(v[1]*v[4] for v in top)/max(1e-9,sum(v[1] for v in top))
            spread=np.sqrt(sum(v[1]*(v[4]-avg(4))**2 for v in vals))
            return np.array([float(bool(history)),avg(2),avg(3),avg(4),avg(5),avg(6),
                transfer,new,ret,overlap,1/sum(s*s for s in share.values()),topimpact,spread,
                avg(4)-old_pi,avg(3)-old_pp,sum(v[1] for v in vals if v[2]>=100),
                np.mean(team_residual[t]) if team_residual[t] else 0.,
                float(bool(history) and any(history)),len(history)])
        pending=[]
        for r in group:
            g,h,a=r["game_id"],r["home_team_id"],r["away_team_id"]
            H,A=vector(h),vector(a);out[g]=np.r_[H-A,H+A]
            if "y" not in r:continue
            hb,ab=boxes[(g,h)],boxes[(g,a)]
            poss=(hb["poss"]+ab["poss"])/2
            margin=100*(hb["score"]-ab["score"])/poss
            venue=0 if r["neutral_site"] else 5
            residual=np.clip(margin-(ratings[h]-ratings[a]+venue),-45,45)
            pending.extend([(h,players.get((g,h),{}),residual),(a,players.get((g,a),{}),-residual)])
        for t,roster,res in pending:
            ratings[t]+=.09*res
            team_residual[t].append(res)
            if roster:rotations[t].append(roster)
            for p,v in roster.items():
                m,pts=v[:2]
                update=np.array([m,pts,m*res,m,1.])
                career[p]+=update;season_player[p]+=update
                team_minutes[t][p]+=m;last_team[p]=t
    return out

def matrices(rows,basic,adv,pfeat):
    b=np.stack([basic[r["game_id"]] for r in rows])
    a=np.stack([adv[r["game_id"]] for r in rows])
    p=np.stack([pfeat[r["game_id"]] for r in rows])
    br,ar,pr=b*SIGNED,a*EXTRA_SIGN,p*P_SIGN
    return {"v1":(b,br),"v2":(np.c_[b,a],np.c_[br,ar]),
        "player_v1":(np.c_[b,p],np.c_[br,pr]),
        "player_v2":(np.c_[b,a,p],np.c_[br,ar,pr])}
def self_test():
    def row(g,d,h,a,year,y=None):
        r={"game_id":g,"season":year,"tip_utc":d+"T12:00:00+00:00",
            "home_team_id":h,"away_team_id":a,"neutral_site":True}
        if y is not None:r["y"]=np.array(y)
        return r
    old=row("1","2024-12-01","a","b",2025,[20,140])
    first=row("2","2025-11-01","c","b",2026,[20,140])
    same=row("3","2025-11-01","c","d",2026)
    later=row("4","2025-11-02","c","d",2026)
    reverse=row("5","2025-11-02","d","c",2026)
    rows=[old,first,same,later,reverse]
    boxes={(g,t):{"poss":70,"score":score} for g,h,a in [("1","a","b"),("2","c","b")]
           for t,score in [(h,80),(a,60)]}
    players={("1","a"):{"transfer":(30,20,"P")},("2","c"):{"transfer":(35,25,"P")}}
    f=player_features(rows,boxes,players)
    # Prior school/player known, new-school roster unknowable until a game.
    assert f["2"][0]==0 and f["3"][0]==0
    assert f["4"][P_NAMES.index("transfer_share")]==1.
    assert np.allclose(f["4"]*P_SIGN,f["5"])
    assert f["4"][P_NAMES.index("prior_minutes")]>0
    assert np.allclose(f["3"],player_features([old,same],boxes,players)["3"])
    print("PASS: transfer tracking, prior-day isolation, roster unknown before appearance, symmetry")

def main():
    ap=argparse.ArgumentParser()
    for k in ("team-box","player-box","schedule"):ap.add_argument("--"+k,action="append",default=[])
    ap.add_argument("--out",default="cbb_player_network_lab_report.json")
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args();self_test()
    if a.self_test:return
    team,schedule,player=read_data(a.team_box),read_data(a.schedule),read_data(a.player_box)
    rows,_=build_rows(schedule,team,player);boxes,players=box_data(team,player)
    b=strength_features(rows,boxes);ad=advanced(rows,boxes,players);p=player_features(rows,boxes,players)
    out={"status":"DIAGNOSTIC_ONLY_ALREADY_INSPECTED_SEASONS","promotion_allowed":False,
         "benchmarks":["v1","v2"],"cohorts":{}}
    for year in (2025,2026,2027):
        tr=[r for r in rows if 2023<=r["season"]<year];te=[r for r in rows if r["season"]==year]
        y=np.array([int(r["y"][0]>0) for r in tr]);ty=np.array([int(r["y"][0]>0) for r in te])
        tm=matrices(tr,b,ad,p);em=matrices(te,b,ad,p)
        ps={k:fit_predict(tm[k],em[k],y) for k in tm}
        ps["fixed_dual_player_ensemble"]=(ps["player_v1"]+ps["player_v2"])/2
        # Control: same number of features, but randomly reassigned within
        # season-date groups, preserving context and dimensionality.
        rng=np.random.default_rng(413)
        def shuffled(mat,rs):
            x,z=mat; x=x.copy();z=z.copy();by=defaultdict(list)
            for i,r in enumerate(rs):by[r["tip_utc"][:10]].append(i)
            for ix in by.values():
                j=rng.permutation(ix);x[ix,-2*N:]=x[j,-2*N:];z[ix,-2*N:]=z[j,-2*N:]
            return x,z
        ps["player_v2_shuffled_control"]=fit_predict(shuffled(tm["player_v2"],tr),shuffled(em["player_v2"],te),y)
        out["cohorts"][str(year)]={}
        for k,v in ps.items():
            if k in ("v1","v2"):
                print("PLAYER BASE",year,k,json.dumps(metrics(v,ty)),flush=True);continue
            r1=compare(te,ty,v,ps["v1"]);r2=compare(te,ty,v,ps["v2"])
            out["cohorts"][str(year)][k]={"vs_v1":r1,"vs_v2":r2}
            print("PLAYER RESULT",year,k,json.dumps({"metrics":metrics(v,ty),
                "ci_v2":r2["brier_delta_day_block_ci95"],"ci_v1":r1["brier_delta_day_block_ci95"],
                "neutral":r2["slices"].get("neutral"),"road":r2["slices"].get("champion_road_pick")}),flush=True)
    choice=min(("player_v1","player_v2","fixed_dual_player_ensemble"),
        key=lambda k:out["cohorts"]["2025"][k]["vs_v2"]["slices"]["all"]["candidate"]["brier"])
    out["selected_2025"]=choice
    out["diagnostic_gates"]={str(y):all(out["cohorts"][str(y)][choice][b]["brier_delta_day_block_ci95"][1]<0
                                       for b in ("vs_v1","vs_v2")) for y in (2026,2027)}
    Path(a.out).write_text(json.dumps(out,indent=2))
    print("PLAYER FINAL",json.dumps({"selected":choice,"gates":out["diagnostic_gates"],"promotion_allowed":False}),flush=True)
if __name__=="__main__":main()
