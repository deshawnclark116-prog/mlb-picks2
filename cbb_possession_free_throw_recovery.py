"""Recover missing free-throw ordinal labels from observed contiguous
same-shooter, same-clock events. Never add a free throw or scoring event.
Already accepted baseline games remain byte-equivalent. Recovered games
must pass the original exact box/event/score and possession-balance QA.
"""
import argparse,json
from collections import Counter
from pathlib import Path
import pandas as pd
from cbb_independent_player_simulator import ident,read,parse_team
from cbb_independent_possession_outcomes import action,reconstruct

def recover(records):
    # The eighth element is the raw shooter identifier.
    rows=list(records);changes=0;i=0
    while i<len(rows):
        p,c,t,k,arg,hs,aw,shooter=rows[i]
        if k!="ft":i+=1;continue
        ix=[i];j=i+1
        while j<len(rows):
            pp,cc,tt,kk,aa,hh,ww,ss=rows[j]
            if (pp,cc)!=(p,c):break
            if kk is None:j+=1;continue
            if kk!="ft":break
            if (tt,ss)!=(t,shooter):break
            ix.append(j);j+=1
        if any(rows[z][4][1] is None or rows[z][4][2] is None for z in ix):
            if shooter is None or not 1<=len(ix)<=3:return None,0
            # Explicit ordinal annotations must agree with inferred length.
            for pos,z in enumerate(ix,1):
                made,a,b=rows[z][4]
                if a is not None and a!=pos or b is not None and b!=len(ix):return None,0
            for pos,z in enumerate(ix,1):
                r=rows[z];old=r[4];new=(old[0],pos,len(ix))
                if old!=new:changes+=1
                rows[z]=(*r[:4],new,*r[5:])
        i=max(i+1,j)
    return [r[:7] for r in rows],changes
def extract(frame,boxes):
    cols=["game_id","game_play_number","home_team_id","away_team_id","team_id","period_number","clock_display_value","home_score","away_score","type_text","text","athlete_id_1"]
    f=frame[cols].sort_values(["game_id","game_play_number"],kind="stable")
    baseline={};candidate={};audit=Counter();reasons=Counter()
    for g,x in f.groupby("game_id",sort=False):
        audit["source_games"]+=1;gid=ident(g);h=ident(x.home_team_id.iloc[0]);a=ident(x.away_team_id.iloc[0])
        if not gid or not h or not a or h==a or (gid,h) not in boxes or (gid,a) not in boxes:continue
        if x.home_team_id.nunique()!=1 or x.away_team_id.nunique()!=1 or x.game_play_number.duplicated().any():continue
        records=[];bad=False
        for r in x.itertuples(index=False):
            try:
                p=int(r.period_number);hs=int(r.home_score);aw=int(r.away_score)
                if p!=float(r.period_number) or hs!=float(r.home_score) or aw!=float(r.away_score):raise ValueError()
            except (ValueError,TypeError,OverflowError):bad=True;break
            k,arg=action(r.text,r.type_text)
            records.append((p,str(r.clock_display_value),ident(r.team_id),k,arg,hs,aw,ident(r.athlete_id_1)))
        if bad:continue
        tb={h:boxes[gid,h],a:boxes[gid,a]}
        hist,reason=reconstruct([r[:7] for r in records],h,a,tb)
        def row(z):return {"home":h,"away":a,"home_hist":z[h].tolist(),"away_hist":z[a].tolist()}
        if hist is not None:
            baseline[gid]=row(hist);candidate[gid]=row(hist);continue
        if reason!="unknown_ft_sequence":continue
        audit["eligible_recovery"]+=1
        seq,n=recover(records)
        if seq is None or n==0:reasons["ambiguous_group"]+=1;continue
        hist,why=reconstruct(seq,h,a,tb)
        if hist is None:reasons[why]+=1;continue
        candidate[gid]=row(hist);audit["recovered_games"]+=1;audit["inferred_ordinal_labels"]+=n
    assert all(candidate[k]==v for k,v in baseline.items())
    audit.update(baseline_games=len(baseline),validated_games=len(candidate),new_games=len(candidate)-len(baseline),
        validated_possessions=sum(sum(v["home_hist"])+sum(v["away_hist"]) for v in candidate.values()))
    return candidate,{"counts":dict(audit),"recovery_rejections":dict(reasons),"unchanged_baseline":True}
def self_test():
    q=[(1,"10:00","1","ft",(1,None,None),1,0,"11"),(1,"10:00",None,None,None,1,0,None),(1,"10:00","1","ft",(0,None,None),1,0,"11")]
    r,n=recover(q);assert n==2 and r[0][4]==(1,1,2) and r[2][4]==(0,2,2)
    q[2]=(1,"10:00","1","ft",(0,2,3),1,0,"11")
    assert recover(q)[0] is None
    print("PASS observed free-throw ordinal reconstruction and inconsistent explicit label rejection",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--team-box",action="append");p.add_argument("--pbp",action="append");p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    b=parse_team(read(a.team_box));games={};audit={}
    for f in a.pbp:
        q,r=extract(pd.read_parquet(f),b)
        if set(q)&set(games):raise ValueError("duplicate games")
        games.update(q);audit[Path(f).name]=r
        print("POSSESSION_RECOVERY",Path(f).name,json.dumps(r,sort_keys=True),flush=True)
    Path(a.out).write_text(json.dumps({"source":audit,"games":games},sort_keys=True,allow_nan=False)+"\n")
    print("POSSESSION_RECOVERY_TOTAL",len(games),flush=True)
if __name__=="__main__":main()
