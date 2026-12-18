"""Match research observations to immutable original T24 receipts and grades.
Never infer grades, never retroactively fabricate pregame source observations.
"""
import argparse,json
from pathlib import Path
from cbb_human_intelligence import validate,dt,walk_forward
def join(snapshots,receipts):
    byid={}
    for r in receipts:
        if r["id"] in byid: raise ValueError("Duplicate receipt")
        byid[r["id"]]=r
    latest={}
    for g in snapshots:
        validate(g)
        r=byid.get(g["game_id"])
        if r is None: raise ValueError("Missing receipt")
        if (g["receipt_sha"]!=r["sha"] or g["home_id"]!=r["h"] or g["away_id"]!=r["a"] or
            dt(g["tip"])!=dt(r["tip"]) or dt(g["baseline_observed"])!=dt(r["seen"]) or
            abs(g["prob_home"]-r["p"])>1e-10): raise ValueError("Snapshot/receipt mismatch")
        # The newest genuinely pretip observation is selected exactly once.
        old=latest.get(g["game_id"])
        if old is None or dt(g["snapshot_observed"])>dt(old["snapshot_observed"]): latest[g["game_id"]]=g
    graded=[];pending=[]
    for gid,g in sorted(latest.items()):
        r=byid[gid];v=r.get("g")
        if not v: pending.append(gid);continue
        time,h,a,status=v
        if status!="GRADED" or dt(time)<=dt(g["tip"]) or h==a: raise ValueError("Invalid grade")
        graded.append(dict(snapshot=g,home_win=int(h>a),grade_observed=time))
    return graded,pending

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--snapshots",type=Path,nargs="+",required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();rows=[json.loads(l) for l in a.archive.read_text().splitlines()]; snapshots=[g for f in a.snapshots for g in json.loads(f.read_text())["games"]]
    graded,pending=join(snapshots,rows)
    a.output.write_text("".join(json.dumps(r)+"\n" for r in graded))
    print(json.dumps(dict(snapshots=len(snapshots),unique_games=len(graded)+len(pending),graded=len(graded),pending=len(pending),pending_game_ids=pending,evaluation=walk_forward(graded)),indent=2))
