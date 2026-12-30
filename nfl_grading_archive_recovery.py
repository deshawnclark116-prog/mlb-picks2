#!/usr/bin/env python3
"""Read-only reconciliation of numeric serving grades against an existing
first-seen all-serving outcome archive. Does not change production, fill
missing stats with zero, or rewrite the original timestamp/forecast.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path

MARKETS = {"rushing_yards", "receiving_yards", "passing_yards",
           "receptions", "rushing_attempts", "passing_completions"}

def utc(s):
    try:
        d = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return d.astimezone(timezone.utc) if d.tzinfo else None
    except (AttributeError, TypeError, ValueError):
        return None

def number(x):
    return type(x) in (int, float) and math.isfinite(x)

def key(p):
    return int(p["season"]), int(p["week"]), p["market"], str(p["player_id"]), p["team"]

def original_match(p, x):
    return (p.get("opponent") == x.get("opponent")
            and p.get("player") == x.get("player")
            and utc(p.get("logged_at")) is not None
            and utc(p.get("logged_at")) == utc(x.get("original_logged_at"))
            and p.get("projected_median") == x.get("predicted_median")
            and p.get("projected_mean") == x.get("predicted_mean")
            and p.get("pick") == x.get("original_prediction"))

def reconcile(ledger, forward, archive):
    if forward.get("schema") != "NFL_NUMERICAL_FIRST_SEEN_FORWARD_GRADE_V1":
        raise ValueError("unexpected numerical grade schema")
    if archive.get("schema") != "NFL_FIRST_SEEN_ALL_SERVED_PREDICTIONS_GRADE_V1":
        raise ValueError("unexpected serving archive schema")
    now = utc(forward["graded_at_utc"])
    if not now or not utc(archive["asof_utc"]) or utc(archive["asof_utc"]) > now:
        raise ValueError("archive timestamp invalid or newer than reconciliation snapshot")
    current = {key(p) for p in forward["results"]}
    if len(current) != len(forward["results"]) or len(current) != forward["graded_count"]:
        raise ValueError("duplicate or inconsistent current grades")
    candidates, missing, seen = [], [], set()
    for p in ledger:
        if p.get("market") not in MARKETS or p.get("season") is None or p.get("week") is None or not p.get("team") or not p.get("player_id"):
            continue
        logged, kickoff = utc(p.get("logged_at")), utc(p.get("kickoff_utc"))
        if not logged or not kickoff:
            missing.append(p)
            continue
        m, a = p.get("projected_median"), p.get("projected_mean")
        if logged >= kickoff or logged > now or not number(m) or m < 0 or not number(a) or a < 0:
            continue
        k = key(p)
        if k not in seen:
            candidates.append(p)
            seen.add(k)
    if len(candidates) != forward["first_seen_count"] or not current <= seen:
        raise ValueError("ledger and forward counts disagree, use same snapshot")
    if len(missing) != forward["skipped_unverifiable_first_seen"].get("UNVERIFIED_OR_MISSING_FIRST_SEEN_TIME", 0):
        raise ValueError("missing-time count does not reconcile")
    index = defaultdict(list)
    for x in archive["all_predictions"]:
        if x.get("season") is not None and x.get("week") is not None:
            index[key(x)].append(x)
    def witness(p):
        matches = [x for x in index[key(p)] if original_match(p, x)]
        return matches[0] if len(matches) == 1 else None
    def receipt(p, x, *, status):
        return {"season":p["season"],"week":p["week"],"market":p["market"],
                "player":p.get("player"),"player_id":p["player_id"],"team":p["team"],
                "opponent":p.get("opponent"),"original_logged_at":p.get("logged_at"),
                "original_kickoff_utc":p.get("kickoff_utc"),
                "archive_verified_kickoff_utc":(x or {}).get("independently_verified_kickoff_utc"),
                "game_id":(x or {}).get("game_id"),
                "original_median":p.get("projected_median"),"original_mean":p.get("projected_mean"),
                "archive_status":(x or {}).get("status","NO_UNIQUE_EXACT_ARCHIVE_MATCH"),
                "classification":status}
    past, future, recovered, old = [], [], [], []
    used = set()
    for p in candidates:
        if key(p) in current:
            continue
        x = witness(p)
        kickoff = utc(p.get("kickoff_utc"))
        status = "FUTURE_KICKOFF" if kickoff > now else "PAST_KICKOFF_NEEDS_REVIEW"
        (future if kickoff > now else past).append(receipt(p,x,status=status))
    for p in missing:
        x = witness(p)
        med, mean = p.get("projected_median"), p.get("projected_mean")
        kind = "median_and_mean" if number(med) and number(mean) else "mean_only" if number(mean) else "no_numeric"
        row = receipt(p,x,status=kind)
        old.append(row)
        if kind != "median_and_mean" or min(med,mean) < 0 or not x:
            continue
        # Only genuinely absent kickoff is eligible; a malformed/conflicting
        # original timestamp may not be silently replaced with a new value.
        if p.get("kickoff_utc") not in (None,""):
            continue
        logged,kickoff = utc(p.get("logged_at")),utc(x.get("independently_verified_kickoff_utc"))
        if not logged or not kickoff or not logged < kickoff <= now:
            continue
        if x.get("kickoff_evidence") != "INDEPENDENT_SCHEDULE_ONLY_OLD_LEDGER_HAS_NO_KICKOFF_FIELD":
            continue
        if x.get("status") != "GRADED" or x.get("actual_source") not in ("NFLVERSE_PLAYER_GAMES","ESPN_FINAL_BOX") or not number(x.get("actual")):
            continue
        if not x.get("game_id") or key(p) in current or key(p) in used:
            continue
        used.add(key(p))
        actual=x["actual"]
        recovered.append({**row,"classification":"VERIFIED_HISTORICAL_MEDIAN_RECOVERY",
                          "actual":actual,"actual_source":x["actual_source"],
                          "absolute_median_error":abs(med-actual),"signed_median_error":med-actual})
    if len(past)+len(future)+len(current)!=len(candidates):
        raise ValueError("pending partition mismatch")
    def summarize(rows):
        return dict(Counter(r["archive_status"] for r in rows))
    metrics={}
    for m in sorted({r["market"] for r in recovered}):
        rows=[r for r in recovered if r["market"]==m]
        metrics[m]={"count":len(rows),"mae":round(sum(r["absolute_median_error"] for r in rows)/len(rows),3),
                    "signed_bias":round(sum(r["signed_median_error"] for r in rows)/len(rows),3)}
    return {"schema":"NFL_ARCHIVE_NUMERICAL_RECOVERY_V1",
            "status":"RESEARCH_ONLY_NO_PRODUCTION_GRADE_OR_MODEL_CHANGE",
            "numerical_grade_asof":forward["graded_at_utc"],"archive_asof":archive["asof_utc"],
            "current_graded":len(current),"current_valid_first_seen":len(candidates),
            "past_kickoff_pending":len(past),"future_kickoff_pending":len(future),
            "past_pending_archive_status":summarize(past),
            "missing_original_time":len(missing),
            "legacy_archive_status_by_numeric_kind":{k:summarize([r for r in old if r["classification"]==k]) for k in ("median_and_mean","mean_only","no_numeric")},
            "recovered_legacy_numeric":len(recovered),"legacy_recovery_market_metrics":metrics,
            "distinct_current_plus_recovered":len(current)+len(recovered),
            "past_pending_rows":past,"future_pending_rows":future,
            "recovered_legacy_rows":recovered,"legacy_missing_time_rows":old}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--ledger",type=Path,default=Path("docs/nfl_picks_log.jsonl"))
    ap.add_argument("--forward",type=Path,default=Path("docs/nfl_numeric_forward_grade.json"))
    ap.add_argument("--archive",type=Path,default=Path("docs/nfl_all_original_predictions_grade.json"))
    ap.add_argument("--out",type=Path,default=Path("docs/nfl_grading_archive_recovery.json"))
    a=ap.parse_args()
    paths={"ledger":a.ledger,"forward":a.forward,"archive":a.archive}
    data={k:p.read_bytes() for k,p in paths.items()}
    report=reconcile([json.loads(l) for l in data["ledger"].splitlines() if l.strip()],
                     json.loads(data["forward"]),json.loads(data["archive"]))
    report["source_sha256"]={k:sha256(v).hexdigest() for k,v in data.items()}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if not k.endswith("_rows")},indent=2))
if __name__=="__main__":
    main()
