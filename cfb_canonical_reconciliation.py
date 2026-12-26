"""Reconcile the diagnostic to the exact historical canonical-selection contract.
Run with the original pinned ledger, record, grading script and SQLite schedule.
No forecasts, grades, DB writes or updated model files are produced.
"""
import argparse
import collections
import hashlib
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def key(row):
    return tuple(str(row.get(k)) for k in ("season","week","market","player_id","team","opponent","pick","logged_at"))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--repo",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    root=args.repo.resolve(); out=args.out
    files=[root/"docs/cfb_picks_log.jsonl",root/"docs/cfb_record.json",root/"cfb_models/cfb_model.sqlite",root/"cfb_grade_record_a.py"]
    ledger_path,record_path,db_path,script=files
    spec=importlib.util.spec_from_file_location("historical_cfb_grader",script)
    historical=importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode=True
    spec.loader.exec_module(historical)
    ledger=historical.load_ledger(ledger_path)
    previous=json.loads(record_path.read_bytes())
    with sqlite3.connect(db_path.as_uri()+"?mode=ro&immutable=1",uri=True) as con:
        con.row_factory=sqlite3.Row
        games, snap=historical.load_games(con)
    canonical,audit=historical.select_canonical(ledger,historical.Schedule(games))
    old_keys={r["canonical_key"] for r in previous["results"]}
    raw_rows=json.loads((out/"rows.json").read_bytes())
    diagnostics=collections.defaultdict(list)
    for row in raw_rows:
        diagnostics[key(row["original"])].append(row)
    missing=sorted(set(canonical)-old_keys)
    rows=[]
    for k in missing:
        rec=canonical[k]; e=rec["entry"]; game=rec["game"]
        matches=diagnostics.get(key(e),[])
        matched=matches[0] if len(matches)==1 else None
        rows.append({"canonical_key":k,"original":e,"original_game_resolution":rec["gstatus"],
          "historical_game_id":str(game["game_id"]) if game else None,
          "historical_schedule_status":snap.get(str(game["game_id"])) if game else None,
          "source_diagnostic":matched["status"] if matched else "RAW_DIAGNOSTIC_NOT_UNIQUE_OR_NOT_FOUND",
          "raw_unmatched_index":matched["raw_unmatched_index"] if matched else None})
    expected=previous["forward_evaluation"]["audit"]["canonical_predictions"]
    expected_missing=sum(previous["forward_evaluation"]["ungraded"].values())
    excluded=sum(previous["forward_evaluation"]["excluded"].values())
    # Canonical rows absent from current result may include historic exclusions.
    # Do not reclassify an unidentifiable excluded row by assumption.
    parity=(len(canonical)==expected and len(old_keys)==len(previous["results"]) and old_keys.issubset(canonical)
            and len(missing)==expected_missing+excluded)
    report={"dry_run":True,"production_writes":False,"manifest":{str(f.relative_to(root)):digest(f) for f in files},
       "expected_canonical":expected,"reproduced_canonical":len(canonical),"existing_grade_keys":len(old_keys),
       "recorded_ungraded":expected_missing,"recorded_excluded":excluded,"canonical_absent_from_results":len(missing),
       "parity":parity,"original_resolution_counts":dict(collections.Counter(r["original_game_resolution"] for r in rows)),
       "canonical_source_diagnostic_counts":dict(collections.Counter(r["source_diagnostic"] for r in rows)),
       "by_market":{m:dict(collections.Counter(r["source_diagnostic"] for r in rows if r["original"]["market"]==m)) for m in sorted({r["original"]["market"] for r in rows})},
       "note":"Diagnostic categories are not grades. A historical record excluded from results remains ungraded here rather than being redefined."}
    for name,data in (("canonical_reconciliation.json",report),("canonical_rows.json",rows)):
        with (out/name).open("x") as f:json.dump(data,f,indent=2)
    print(json.dumps(report,indent=2))
    if not parity:raise SystemExit("Historical canonical population did not reconcile exactly; no recovery permitted.")

if __name__=="__main__":main()
