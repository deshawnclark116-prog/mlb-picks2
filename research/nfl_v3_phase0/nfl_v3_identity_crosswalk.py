"""Retrospective diagnostic using published provider-ID crosswalk, never fuzzy match.
Original exact-identifier cohort remains frozen. Only compare mapped rows with
equal game, team, market, actual and valid medians; disclose current crosswalk timestamp.
"""
import argparse,csv,hashlib,json,urllib.request,datetime,math
from pathlib import Path
from collections import defaultdict,Counter
URL="https://github.com/nflverse/nflverse-data/releases/download/players/players.csv"
MARKET={"rushing_yards":"rush_yds","receiving_yards":"rec_yds","passing_yards":"pass_yds"}
def norm(v):return str(v or "").strip().removesuffix(".0")
def num(v):
    try:
        x=float(v)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError):return None
def run(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    raw=urllib.request.urlopen(urllib.request.Request(URL,headers={"User-Agent":"nfl-phase0-ID-audit"}),timeout=120).read()
    reader=csv.DictReader(raw.decode("utf-8-sig").splitlines())
    assert {"gsis_id","espn_id"}<=set(reader.fieldnames or []),reader.fieldnames
    m=defaultdict(set)
    for r in reader:
        e,g=norm(r.get("espn_id")),norm(r.get("gsis_id"))
        if e.isdigit() and g.startswith("00-"):m[e].add(g)
    v=json.loads(Path(a.v2).read_text());idx=defaultdict(list)
    for r in v["all_graded_rows"]+v["all_unverified_rows"]:
        if r["market"] in MARKET.values():
            idx[(r["game_id"],str(r["player_id"]),r["market"])].append(r)
    detail=[]
    for r in csv.DictReader(Path(a.unmatched).open()):
        if r["reason"]=="MATCHED":continue
        pid=norm(r["player_id"]); gids=m.get(pid,set()) if pid.isdigit() else {pid} if pid.startswith("00-") else set()
        result="NO_T90_GAME_COVERAGE" if r["reason"]=="NO_T90_GAME_COVERAGE" else None
        if not result and len(gids)>1:result="AMBIGUOUS_PROVIDER_CROSSWALK"
        if not result and not gids:result="MISSING_PROVIDER_CROSSWALK"
        if result:
            found=[]
        else:
            found=idx.get((r["game_id"],next(iter(gids)),MARKET[r["market"]]),[])
            t90=[x for x in found if x["horizon"]=="T90"]
            valid_rows=[x for x in t90 if num(x.get("actual")) is not None and x.get("status")!="UNVERIFIED"]
            if not t90:result="HORIZON_MISMATCH" if found else "NO_CANONICAL_FORECAST_IN_ARCHIVE"
            elif len(valid_rows)>1:result="CANONICAL_DUPLICATE"
            elif valid_rows:
                z=valid_rows[0]
                if z.get("team")!=r["team"] or num(r["actual"])!=num(z["actual"]):result="CANONICAL_TRUTH_TEAM_CONFLICT"
                elif num(r["predicted_median"]) is None or num(z.get("median")) is None:result="CANONICAL_MISSING_MEDIAN"
                elif pid!=next(iter(gids)):result="VERIFIED_ID_MISMATCH_SHARED_MEDIAN"
                else:result="EXACT_MATCH_RECHECK"
            elif num(r["actual"])==0 and any(x.get("reason")=="NO_UNIQUE_PLAYER_ACTUAL_NOT_ZERO" for x in t90):result="CANONICAL_ZERO_TRUTH_UNVERIFIED"
            else:result="CANONICAL_T90_UNVERIFIED"
        detail.append({"game_id":r["game_id"],"market":r["market"],"player":r["player"],"serving_id":pid,"canonical_ids":sorted(gids),"actual":num(r["actual"]),
                       "original_reason":r["reason"],"canonical_reason":result,"canonical_horizons":sorted({x["horizon"] for x in found}),
                       "canonical_T90_grade_reasons":sorted({x.get("reason") or "GRADED" for x in found if x["horizon"]=="T90"})})
    def counts(rows):
        d=defaultdict(list)
        for r in rows:d[r["canonical_reason"]].append(r)
        return {k:{"n":len(a),"zeros":sum(r["actual"]==0 for r in a)} for k,a in d.items()}
    summary={"source_url":URL,"retrieved_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),"sha256":hashlib.sha256(raw).hexdigest(),
             "unmatched_n":len(detail),"canonical_reasons":counts(detail),
             "old_id_candidates":counts([r for r in detail if r["original_reason"]=="ID_MISMATCH_CANDIDATE"]),
             "scope":"Current published provider-ID mapping; supplement only, no original matched cohort rewrite. A zero with unverified truth in V2 identifies a disagreement in truth availability, not proof of missing box score."}
    (out/"canonical_reason_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    with (out/"canonical_reason_rows.jsonl").open("w") as f:
        for r in detail:f.write(json.dumps(r,separators=(",",":"))+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--unmatched",required=True);p.add_argument("--v2",required=True);p.add_argument("--out",required=True);run(p.parse_args())
