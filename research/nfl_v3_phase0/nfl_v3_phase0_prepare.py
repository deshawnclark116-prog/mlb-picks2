"""Reproduce compact audit inputs from archived grade JSON + original serving ledger.
Keep source and outcome archives read-only. Output is evaluator-only, never model input."""
import argparse, json
from pathlib import Path
TARGETS={"rushing_yards","receiving_yards","passing_yards"}
VM={"rush_yds","rec_yds","pass_yds"}
def key(r): return tuple(r.get(k) for k in ("season","week","team","player_id","market"))+(r.get("original_logged_at",r.get("logged_at")),)
def prepare(serving,v2,ledger,out):
    s=json.loads(Path(serving).read_text());v=json.loads(Path(v2).read_text())
    l=[json.loads(x) for x in Path(ledger).read_text().splitlines() if x.strip()]
    lookup={key(r):r for r in l}
    a=[]
    for r in s["all_predictions"]:
        if r["market"] not in TARGETS:continue
        q=lookup.get(key(r),{})
        a.append(dict(r,starter_verified=q.get("starter_verified"),book=q.get("book"),odds=q.get("odds"),
                      quote_ts=q.get("quote_timestamp"),paired_over_odds=q.get("over_odds"),
                      paired_under_odds=q.get("under_odds"),logged_side=q.get("pick"),
                      prop_pulled=q.get("prop_pulled"),sigma=q.get("sigma"),player_snap_share=q.get("player_snap_share"),prior_vs_current_usage=q.get("prior_vs_current_usage"),matched_log=key(r) in lookup,capture_status=r.get("kickoff_evidence")))
    fields=("game_id","player_id","market","forecast_id","actual","mean","median","p10","p90","team","horizon",
            "cutoff_utc","kickoff_utc","original_batch_generated_at_utc","nominal_cutoff_satisfied","truth_source","player","status","reason")
    seen={}
    for r in v["all_graded_rows"]:
        if r["market"] not in VM:continue
        if r["forecast_id"] in seen:raise ValueError("duplicate forecast id")
        seen[r["forecast_id"]]={k:r.get(k) for k in fields}
    all_seen=dict(seen)
    for r in v["all_unverified_rows"]:
        if r["market"] not in VM:continue
        if r["forecast_id"] in all_seen:raise ValueError("duplicate forecast id in full scorecard")
        all_seen[r["forecast_id"]]={k:r.get(k) for k in fields}
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for name,rows in (("serving",a),("v2",list(seen.values())),("v2_all",list(all_seen.values()))):
        with (out/(name+".jsonl")).open("w") as h:
            for r in rows:h.write(json.dumps(r,separators=(",",":"))+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("serving","v2","ledger","out"):p.add_argument("--"+name,required=True)
    prepare(**vars(p.parse_args()))

