"""Supplement only; preserve original 338 exact-ID pairs. Current provider mapping
may not have been known at prediction time; does not alter frozen forecast values.
Quarantine all rows sharing a canonical game/player/market key.
"""
import argparse,csv,json,math,statistics
from collections import defaultdict
from pathlib import Path
from nfl_v3_cluster_inference import cr2_intercept
MARKETS={"rushing_yards":"rush_yds","receiving_yards":"rec_yds","passing_yards":"pass_yds"}
def val(x):
    try:
        n=float(x)
        return n if math.isfinite(n) else None
    except (TypeError,ValueError):return None
def run(serving,crosswalk,v2,out):
    source=Path(v2)
    v=[json.loads(x) for x in source.read_text().splitlines() if x.strip()] if source.suffix==".jsonl" else json.loads(source.read_text())["all_graded_rows"]
    ix=defaultdict(list)
    for r in v:
        if r["horizon"]=="T90" and val(r.get("actual")) is not None and r.get("status")!="UNVERIFIED":
            ix[(r["game_id"],str(r["player_id"]),r["market"])].append(r)
    cw={}
    for x in Path(crosswalk).read_text().splitlines():
        r=json.loads(x)
        if r["canonical_reason"]=="VERIFIED_ID_MISMATCH_SHARED_MEDIAN":
            assert len(r["canonical_ids"])==1
            cw[(r["game_id"],r["serving_id"],r["market"])]=r["canonical_ids"][0]
    pairs=defaultdict(list)
    for r in csv.DictReader(Path(serving).open()):
        k=(r["game_id"],r["player_id"],r["market"])
        g=r["player_id"] if r["reason"]=="MATCHED" else cw.get(k)
        if not g:continue
        a=ix.get((r["game_id"],g,MARKETS[r["market"]]),[])
        assert len(a)==1,(k,g,len(a))
        z=a[0]; actual=val(r["actual"]); med=val(r["predicted_median"]); vz=val(z["median"])
        assert actual==val(z["actual"]) and r["team"]==z["team"] and med is not None and vz is not None,k
        pairs[(r["game_id"],g,r["market"])].append({**r,"actual":actual,"predicted_median":med,"v2_median":vz,"canonical_id":g})
    total=sum(len(a) for a in pairs.values());rows=[a[0] for a in pairs.values() if len(a)==1]
    report={"raw_candidates":total,"canonical_duplicate_rows_quarantined":total-len(rows),"unique_paired_rows":len(rows),"markets":{}}
    for market in sorted({r["market"] for r in rows}):
        r=[x for x in rows if x["market"]==market]
        d=[abs(x["v2_median"]-x["actual"])-abs(x["predicted_median"]-x["actual"]) for x in r]
        report["markets"][market]={"n":len(r),"zeros":sum(x["actual"]==0 for x in r),"zero_rate":sum(x["actual"]==0 for x in r)/len(r),
             "serving_mae":statistics.mean(abs(x["predicted_median"]-x["actual"]) for x in r),"v2_mae":statistics.mean(abs(x["v2_median"]-x["actual"]) for x in r),
             "week_cr2":cr2_intercept(d,[(x["season"],x["week"]) for x in r]),"game_cr2":cr2_intercept(d,[x["game_id"] for x in r])}
    Path(out).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("serving","crosswalk","v2","out"):p.add_argument("--"+k,required=True)
    run(**vars(p.parse_args()))
