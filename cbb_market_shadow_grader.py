"""Grade frozen pretip displayed odds against exact immutable receipts; paper only."""
import argparse,json
from pathlib import Path
from cbb_competitive_research import load,dt
from cbb_market_price_probe import grade

def run(snapshot,receipts):
    byid={r["id"]:r for r in receipts};quotes=[];pending=[];seen=set()
    for v in snapshot["games"]:
        gid=v["game_id"];r=byid.get(gid)
        if gid in seen:raise ValueError("duplicate game")
        seen.add(gid)
        if r is None:pending.append(gid);continue
        if (r["sha"],r["tip"],r["seen"],r["home"],r["away"],r["p"])!=(v["receipt_sha"],v["tip"],v["baseline_observed"],v["home"],v["away"],v["model_home"]):raise ValueError("receipt mismatch")
        if not dt(r["seen"])<=dt(snapshot["observed_at"])<dt(r["tip"]) or not dt(snapshot["source_snapshot_at"])<=dt(snapshot["observed_at"]):raise ValueError("late observation")
        side="home" if r["p"]>=.5 else "away";od=v[side+"_ml"]
        if side!=v["model_side"] or od!=v["model_side_price"] or (-300<=od<=300)!=v["target_price"]:raise ValueError("selection mismatch")
        quotes.append(dict(id=gid,price={"phases":{"snapshot":{"home":v["home_ml"],"away":v["away_ml"]}}}))
        if not r["g"]:pending.append(gid)
    return dict(scope=snapshot["scope"],captured=len(seen),pending=pending,grades=grade(receipts,quotes,"snapshot"))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--snapshot",type=Path,required=True);p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(json.loads(a.snapshot.read_text()),load(a.archive)),indent=2)+"\n")
