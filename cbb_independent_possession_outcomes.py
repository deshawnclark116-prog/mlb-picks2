"""Independent possession outcome reconstruction from ESPN scoring actions.
Conservative event grammar; reject incomplete or contradictory games.
Not a vendor-certified possession feed. Does not import legacy models.
"""
import argparse,json,re
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from cbb_independent_player_simulator import ident,read,parse_team

MAX_POINTS=6
def action(text,typ):
    s=str(text).lower();t=str(typ).lower()
    if "technical" in s or "flagrant" in s:return "special",None
    made=bool(re.search(r"\b(made|makes)\b",s))
    miss=bool(re.search(r"\b(missed|misses)\b",s))
    if "free throw" in s or "freethrow" in t:
        if made==miss:return None,None
        m=re.search(r"(\d+)\s+of\s+(\d+)",s)
        return "ft",(int(made),int(m[1]),int(m[2])) if m else (int(made),None,None)
    if made!=miss and re.search(r"shot|jumper|layup|dunk|tip.?in|hook|three.point|3.point|putback",s+" "+t):
        return "fg",(int(made),3 if re.search(r"three.point|3.point|three point|3 point",s+" "+t) else 2)
    if "turnover" in t or re.search(r"\bturnover\b",s):return "to",None
    if "rebound" in t or "rebound" in s:
        if "offensive" in s or "offensive" in t:return "orb",None
        if "defensive" in s or "defensive" in t:return "drb",None
        return "reb",None
    return None,None

def reconstruct(records,h,a,team_boxes):
    """End a possession on made FG, completed made FT trip, turnover,
    defensive rebound or period end. Defer a made FG at its clock for an
    and-one. Reject ambiguous free-throw sequence and unexplained switches.
    """
    teams=(h,a);other={h:a,a:h}
    hist={t:np.zeros(MAX_POINTS+1,int) for t in teams}
    obs={t:np.zeros(7,int) for t in teams}
    owner=None;points=0;pending=None;prev_period=0;prev_clock=None;score=np.zeros(2,int)
    # pending: made, miss, ft_open, ft_miss; made may gain same-clock FT.
    last_ft=None;last_terminal=None
    def finish():
        nonlocal owner,points,pending,last_ft,last_terminal
        if owner is not None:
            if not 0<=points<=MAX_POINTS:raise ValueError("possession_points")
            hist[owner][points]+=1;last_terminal=owner
        owner=None;points=0;pending=None;last_ft=None
    def start(t):
        nonlocal owner
        if t not in teams:raise ValueError("action_team")
        if owner is None:owner=t
        elif owner!=t:raise ValueError("unexplained_offense_switch")
    try:
        for row in records:
            per,clock,t,kind,arg,hs,aw=row
            if per!=prev_period:
                if per!=prev_period+1:raise ValueError("period_sequence")
                if pending=="ft_open":raise ValueError("unfinished_ft_trip")
                finish();prev_period=per;prev_clock=None;last_terminal=None
            delta=np.array([hs,aw])-score
            if (delta<0).any() or delta.sum()>3:raise ValueError("score_discontinuity")
            score=np.array([hs,aw])
            if kind=="special":raise ValueError("special_foul")
            if pending=="made" and not (kind=="ft" and t==owner and clock==prev_clock):
                # Ignore administrative events at same clock until an actual
                # action or clock change decides whether an and-one exists.
                if kind is not None or clock!=prev_clock:finish()
            if kind is None:
                if delta.sum():raise ValueError("unclassified_scoring")
                prev_clock=clock;continue
            if t not in teams:raise ValueError("missing_action_team")
            idx=int(t==a)
            if kind=="fg":
                start(t)
                if pending in ("miss","ft_miss","ft_open"):raise ValueError("shot_without_resolution")
                made,val=arg
                if delta[idx]!=made*val or delta[1-idx]:raise ValueError("fg_score")
                obs[t][0]+=1;obs[t][1]+=made;obs[t][2]+=int(val==3);obs[t][3]+=made*int(val==3)
                points+=made*val;pending="made" if made else "miss"
            elif kind=="ft":
                start(t);made,i,n=arg
                if i is None or n is None or not 1<=i<=n<=3:raise ValueError("unknown_ft_sequence")
                if delta[idx]!=made or delta[1-idx]:raise ValueError("ft_score")
                if i==1:
                    if pending in ("ft_open","ft_miss"):raise ValueError("overlapping_ft_trip")
                    if pending=="made" and n!=1:raise ValueError("and_one_ambiguity")
                elif last_ft!=(i-1,n):raise ValueError("ft_sequence_gap")
                obs[t][4]+=1;obs[t][5]+=made;points+=made;last_ft=(i,n)
                if i<n:pending="ft_open"
                elif made:pending="made" # defer until next action/clock
                else:pending="ft_miss"
            elif kind=="to":
                if delta.sum():raise ValueError("turnover_score")
                start(t)
                if pending in ("miss","ft_miss","ft_open"):raise ValueError("turnover_without_resolution")
                obs[t][6]+=1;finish()
            elif kind in ("orb","drb","reb"):
                if delta.sum():raise ValueError("rebound_score")
                if pending not in ("miss","ft_miss"):
                    # Dead-ball/team rebounds without a live miss are not
                    # possession changes. Explicit defensive rebound is suspect.
                    if kind=="drb":raise ValueError("unmatched_defensive_rebound")
                    prev_clock=clock;continue
                if kind=="orb" and t!=owner or kind=="drb" and t==owner:raise ValueError("rebound_orientation")
                if t!=owner:finish()
                else:pending=None;last_ft=None
            prev_clock=clock
        if pending=="ft_open":raise ValueError("unfinished_ft_trip")
        finish()
        if prev_period<2:raise ValueError("incomplete_periods")
        if tuple(score)!=(team_boxes[h][1],team_boxes[a][1]):raise ValueError("final_score")
        for t in teams:
            v=team_boxes[t][0];expected=[v[0]+v[2],v[1]+v[3],v[2],v[3],v[4],v[5],v[6]]
            if not np.array_equal(obs[t],expected):raise ValueError("box_event_counts")
            if hist[t]@np.arange(MAX_POINTS+1)!=team_boxes[t][1]:raise ValueError("points_conservation")
            if abs(hist[t].sum()-team_boxes[t][2])>max(6,.10*team_boxes[t][2]):raise ValueError("possession_proxy_gap")
        if abs(hist[h].sum()-hist[a].sum())>max(3,prev_period):raise ValueError("possession_balance")
        return hist,None
    except ValueError as e:return None,str(e)

def extract(frame,boxes):
    cols=["game_id","game_play_number","home_team_id","away_team_id","team_id","period_number","clock_display_value","home_score","away_score","type_text","text"]
    f=frame[cols].sort_values(["game_id","game_play_number"],kind="stable")
    lookup=boxes;out={};audit=Counter()
    for g,x in f.groupby("game_id",sort=False):
        audit["source_games"]+=1;gid=ident(g);h=ident(x.home_team_id.iloc[0]);a=ident(x.away_team_id.iloc[0])
        if not gid or not h or not a or h==a or (gid,h) not in lookup or (gid,a) not in lookup:
            audit["missing_identity_or_box"]+=1;continue
        if x.home_team_id.nunique()!=1 or x.away_team_id.nunique()!=1 or x.game_play_number.duplicated().any():
            audit["identity_or_order"]+=1;continue
        events=[];bad=False
        for r in x.itertuples(index=False):
            try:
                p=int(r.period_number);hs=int(r.home_score);aw=int(r.away_score)
                if p!=float(r.period_number) or hs!=float(r.home_score) or aw!=float(r.away_score):raise ValueError()
            except (ValueError,TypeError,OverflowError):bad=True;break
            k,arg=action(r.text,r.type_text)
            events.append((p,str(r.clock_display_value),ident(r.team_id),k,arg,hs,aw))
        if bad:audit["invalid_numeric_event"]+=1;continue
        hist,reason=reconstruct(events,h,a,{h:lookup[gid,h],a:lookup[gid,a]})
        if reason:audit[reason]+=1;continue
        out[gid]={"home":h,"away":a,"home_hist":hist[h].tolist(),"away_hist":hist[a].tolist()}
        audit["validated_games"]+=1;audit["validated_possessions"]+=int(hist[h].sum()+hist[a].sum())
    return out,dict(audit)

def self_test():
    assert action("P made Three Point Jumper","JumpShot")==("fg",(1,3))
    assert action("P made Free Throw 1 of 1","FreeThrow")==("ft",(1,1,1))
    assert action("P defensive rebound","Rebound")==("drb",None)
    print("PASS action classification; historical admission requires exact scoring and box event reconciliation",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--team-box",action="append");p.add_argument("--pbp",action="append");p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args()
    self_test()
    if a.self_test:return
    boxes=parse_team(read(a.team_box));result={};audit={}
    for file in a.pbp:
        r,q=extract(pd.read_parquet(file),boxes)
        if set(result)&set(r):raise ValueError("duplicate game")
        result.update(r);audit[Path(file).name]=q
        print("POSSESSION_SOURCE",Path(file).name,json.dumps(q,sort_keys=True),flush=True)
    Path(a.out).write_text(json.dumps({"source":audit,"games":result},sort_keys=True,allow_nan=False)+"\n")
    print("POSSESSION_SOURCE_TOTAL",len(result),flush=True)
if __name__=="__main__":main()
