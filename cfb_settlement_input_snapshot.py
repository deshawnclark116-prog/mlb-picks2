"""Archive the exact CFB settlement inputs from an already-run grader.

No model imports, network requests, forecasts, production grade writes or
retimestamping. Works with the historical grading contract as-is; parity
documents reproducibility, not correctness or independent-source verification.
"""
import argparse
import datetime as dt
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import cfb_grade_record_a as historical

UTC=dt.timezone.utc
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(o):return json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def write(p,b):
    with p.open("xb") as f:f.write(b)
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def grade_map(rows):
    result={r["canonical_key"]:r for r in rows}
    if len(result)!=len(rows):raise ValueError("DUPLICATE_HISTORICAL_GRADE_KEY")
    return result

def capture(db,ledger_path,record_path,out,commit,max_age=7200):
    out.mkdir(parents=True,exist_ok=False)
    before={"db":digest(db)}
    wal=Path(str(db)+"-wal")
    if wal.exists():before["wal"]=digest(wal)
    ledger_raw=ledger_path.read_bytes();record_raw=record_path.read_bytes()
    entries=[json.loads(l) for l in ledger_raw.splitlines() if l.strip()]
    prior=json.loads(record_raw);grade_src=Path(historical.__file__).read_bytes()
    with sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True) as con:
        con.row_factory=sqlite3.Row
        con.execute("PRAGMA query_only=ON");con.execute("BEGIN")
        games,snap=historical.load_games(con)
        canonical,audit=historical.select_canonical(entries,historical.Schedule(games))
        relevant={(str(r["entry"].get("player_id")),str(r["game"]["game_id"])) for r in canonical.values() if r["game"] and r["entry"].get("player_id")}
        all_player_rows=historical.load_player_rows(con,entries)
        rows={k:dict(v) for k,v in all_player_rows.items() if k in relevant}
    after={"db":digest(db)}
    if wal.exists():after["wal"]=digest(wal)
    result_rows,ungraded,excluded,replay_audit=historical.evaluate(entries,games,rows,snap)
    bykey=grade_map(prior["results"]);again=grade_map(result_rows);previous=prior["forward_evaluation"]
    now=dt.datetime.now(UTC)
    record_time=historical.parse_ts(prior.get("last_updated"))
    fresh=bool(record_time and 0<=(now-record_time).total_seconds()<=max_age)
    parity={"db_stable":before==after,"ledger_unchanged":sha(ledger_path.read_bytes())==sha(ledger_raw),
            "record_unchanged":sha(record_path.read_bytes())==sha(record_raw),
            "fresh_record":fresh,"exact_grade_map":bykey==again,"exact_ungraded_reason_counts":ungraded==previous["ungraded"],
            "exact_excluded_reason_counts":excluded==previous["excluded"],"exact_canonical_audit":audit==replay_audit==previous["audit"]}
    canonical_rows=[]
    for k,rec in sorted(canonical.items()):
        e=rec["entry"];game=rec["game"]
        canonical_rows.append({"canonical_key":k,"ledger_row_index":rec["i"],"prediction_sha256":sha(canon(e)),
          "resolved_game_id":str(game["game_id"]) if game else None,"game_resolution":rec["gstatus"],
          "original_logged_at":e.get("logged_at"),"resolved_kickoff_utc":rec["kickoff"].isoformat() if rec["kickoff"] else None,
          "grade_in_record":k in bykey})
    files={"predictions.jsonl":ledger_raw,"historical_record.json":record_raw,"historical_grader.py":grade_src,
          "outcome_inputs.json":canon({"games":games,"schedule_status":snap,"player_rows":[{"key":list(k),"row":r} for k,r in sorted(rows.items())]}),
          "canonical_identity.json":canon(canonical_rows)}
    report={"schema":"CFB_SETTLEMENT_INPUT_SNAPSHOT_V1","captured_at_utc":now.isoformat(),"git_commit":commit,
       "source_db_hashes_before":before,"source_db_hashes_after":after,"historical_record_generated_at":prior.get("last_updated"),
       "ledger_rows":len(entries),"canonical_rows":len(canonical),"historical_grade_rows":len(bykey),
       "replayed_grade_rows":len(again),"ungraded":ungraded,"excluded":excluded,"parity":parity,
       "reproducible":all(parity.values()),"production_writes":False,
       "files_sha256":{name:sha(data) for name,data in files.items()},
       "note":"Snapshot of settlement inputs from the historic grading run; no independent source quorum or new grade claim."}
    for name,data in files.items():write(out/name,data)
    write(out/"manifest.json",canon(report))
    return report

def verify(out):
    report=json.loads((out/"manifest.json").read_bytes())
    for name,expected in report["files_sha256"].items():
        if digest(out/name)!=expected:raise ValueError("SNAPSHOT_HASH_MISMATCH: "+name)
    # Never execute code from an arbitrary snapshot. Replay under the
    # exact locally trusted grader revision (or explicitly check it out).
    if sha(Path(historical.__file__).read_bytes())!=report["files_sha256"]["historical_grader.py"]:
        raise ValueError("GRADER_VERSION_MISMATCH")
    entries=[json.loads(l) for l in (out/"predictions.jsonl").read_bytes().splitlines() if l.strip()]
    prior=json.loads((out/"historical_record.json").read_bytes())
    src=json.loads((out/"outcome_inputs.json").read_bytes());rows={tuple(r["key"]):r["row"] for r in src["player_rows"]}
    results,ungraded,excluded,audit=historical.evaluate(entries,src["games"],rows,src["schedule_status"])
    c,ca=historical.select_canonical(entries,historical.Schedule(src["games"]))
    identities=json.loads((out/"canonical_identity.json").read_bytes())
    expected={r["canonical_key"]:(r["ledger_row_index"],r["prediction_sha256"],r["resolved_game_id"]) for r in identities}
    reconstructed={k:(v["i"],sha(canon(v["entry"])),str(v["game"]["game_id"]) if v["game"] else None) for k,v in c.items()}
    checks={"exact_grade_map":grade_map(results)==grade_map(prior["results"]),
       "exact_ungraded_reason_counts":ungraded==prior["forward_evaluation"]["ungraded"],
       "exact_excluded_reason_counts":excluded==prior["forward_evaluation"]["excluded"],
       "exact_canonical_audit":audit==ca==prior["forward_evaluation"]["audit"],
       "exact_canonical_identities":expected==reconstructed}
    return {"snapshot_reproducible_at_capture":report["reproducible"],"replay_checks":checks,
       "pass":report["reproducible"] and all(checks.values()),"production_writes":False}

def main():
    a=argparse.ArgumentParser();a.add_argument("--out",type=Path,required=True);a.add_argument("--verify",action="store_true")
    a.add_argument("--db",type=Path,default=Path("cfb_models/cfb_model.sqlite"))
    a.add_argument("--ledger",type=Path,default=Path("docs/cfb_picks_log.jsonl"))
    a.add_argument("--record",type=Path,default=Path("docs/cfb_record.json"))
    a.add_argument("--git-commit",default="unspecified");a.add_argument("--max-record-age-seconds",type=int,default=7200)
    args=a.parse_args()
    report=verify(args.out) if args.verify else capture(args.db,args.ledger,args.record,args.out,args.git_commit,args.max_record_age_seconds)
    print(json.dumps(report,indent=2))
    if not report.get("pass",report.get("reproducible",False)):raise SystemExit("CFB settlement snapshot failed parity; evidence preserved but not eligible for recovery")
if __name__=="__main__":main()
