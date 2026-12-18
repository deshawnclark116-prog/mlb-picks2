"""Grade frozen tactical shadow against original immutable T24 receipts."""
import argparse,json,math
from pathlib import Path
from cbb_competitive_research import load,dt,metrics
def grade(shadow,receipts):
    byid={r["id"]:r for r in receipts};seen=set();graded=[];pending=[]
    for x in shadow["games"]:
        gid=x["game_id"]
        if gid in seen:raise ValueError("Duplicate shadow")
        seen.add(gid);r=byid.get(gid)
        if not r or r["sha"]!=x["receipt_sha"] or dt(r["tip"])!=dt(x["tip"]) or dt(r["seen"])!=dt(x["baseline_observed"]) or abs(r["p"]-x["champion"])>1e-12:
            raise ValueError("Receipt mismatch")
        if not dt(r["seen"])<=dt(x["observed_at"])<dt(r["tip"]) or not 0<=x["challenger"]<=1:raise ValueError("Invalid shadow capture")
        competitive=.2<r["p"]<.8
        if x["is_competitive"]!=competitive or (not competitive and r["p"]!=x["challenger"]):raise ValueError("Champion gate violation")
        if not r["g"]:pending.append(gid);continue
        if dt(r["g"][0])<=dt(x["observed_at"]) or r["g"][3]!="GRADED":raise ValueError("Invalid grade")
        graded.append(dict(**x,y=int(r["g"][1]>r["g"][2])))
    out=dict(scope="prospective comparison only",frozen=len(seen),graded=len(graded),pending=len(pending),pending_ids=pending)
    for name,rr in [("all",graded),("competitive",[r for r in graded if r["is_competitive"]])]:
        if not rr:continue
        y=[r["y"] for r in rr];p=[r["champion"] for r in rr];q=[r["challenger"] for r in rr]
        a=[(x>=.5)==v for x,v in zip(p,y)];b=[(x>=.5)==v for x,v in zip(q,y)]
        out[name]=dict(champion=metrics(p,y),challenger=metrics(q,y),rescued=sum(not x and z for x,z in zip(a,b)),lost=sum(x and not z for x,z in zip(a,b)))
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--shadow",type=Path,required=True);a=p.parse_args()
    print(json.dumps(grade(json.loads(a.shadow.read_text()),load(a.archive)),indent=2))
