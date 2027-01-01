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
from statistics import median
from pathlib import Path

MARKETS = {"rushing_yards", "receiving_yards", "passing_yards",
           "receptions", "rushing_attempts", "passing_completions"}

SCHEDULE_REVISIONS = {
    "2026_11_PIT_PHI": {
        "original_kickoff_utc": "2026-11-22T21:25:00Z",
        "revised_kickoff_utc": "2026-11-22T18:00:00Z",
        "announcement_date": "2026-11-09",
        "source": "https://www.nfl.com/news/week-11-schedule-change",
        "original_schedule_source": "https://media.nfl.com/content/dam/communications/football-communications/2026/news/05%2014%2026%20-%202026%20NFL%20Schedule%20-%20By%20Week.pdf#page=11",

    },
    "2026_11_JAX_NYG": {
        "original_kickoff_utc": "2026-11-22T18:00:00Z",
        "revised_kickoff_utc": "2026-11-22T21:25:00Z",
        "announcement_date": "2026-11-09",
        "source": "https://www.nfl.com/news/week-11-schedule-change",
        "original_schedule_source": "https://media.nfl.com/content/dam/communications/football-communications/2026/news/05%2014%2026%20-%202026%20NFL%20Schedule%20-%20By%20Week.pdf#page=11",
    },
}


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
    clashes, schedule_conflicts = [], []
    # Audit every current ledger key, including already-graded and future
    # records, not merely the unresolved historical subset.
    for p in candidates:
        x = witness(p)
        original, actual = utc(p.get("kickoff_utc")), utc((x or {}).get("independently_verified_kickoff_utc"))
        if original and actual and original != actual:
            row = receipt(p,x,status="SCHEDULE_TIME_DIFFERENCE")
            revision = SCHEDULE_REVISIONS.get((x or {}).get("game_id"))
            if revision and original == utc(revision["original_kickoff_utc"]) and actual == utc(revision["revised_kickoff_utc"]):
                row["schedule_revision"] = revision
                row["strictly_before_revised_kickoff"] = utc(p["logged_at"]) < actual
                row["classification"] = "OFFICIAL_FLEX_VERIFIED_TIMESTAMP_ONLY" if row["strictly_before_revised_kickoff"] else "POST_REVISED_KICKOFF_QUARANTINE"
            elif abs((original-actual).total_seconds()) > 1200:
                row["classification"] = "UNEXPLAINED_SCHEDULE_CONFLICT"
            else:
                row["classification"] = "SMALL_SCHEDULE_DIFFERENCE_REVIEW"
            schedule_conflicts.append(row)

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
        if not x.get("game_id"):
            continue
        if key(p) in seen or key(p) in used:
            clashes.append(row)
            continue
        used.add(key(p))
        actual=x["actual"]
        recovered.append({**row,"classification":"HISTORICAL_RECOVERY_CANDIDATE_PENDING_INDEPENDENT_CREATION_RECEIPT",
                          "actual":actual,"actual_source":x["actual_source"],
                          "absolute_median_error":abs(med-actual),"signed_median_error":med-actual})
    if len(past)+len(future)+len(current)!=len(candidates):
        raise ValueError("pending partition mismatch")
    # Do not declare cross-provider identities equivalent without an explicit
    # GSIS/ESPN crosswalk. Exact ID intersection is only a lower bound.
    past_unknown=[r for r in past if r["archive_status"]=="NO_VERIFIED_PLAYER_MARKET_ACTUAL_NOT_ZERO"]
    legacy_unknown=[r for r in old if r["classification"]=="median_and_mean" and r["archive_status"]=="NO_VERIFIED_PLAYER_MARKET_ACTUAL_NOT_ZERO"]
    def player_game_set(rows):
        return {(r["game_id"], str(r["player_id"])) for r in rows if r["game_id"] and r["player_id"]}
    def summarize(rows):
        return dict(Counter(r["archive_status"] for r in rows))
    metrics={}
    for m in sorted({r["market"] for r in recovered}):
        rows=[r for r in recovered if r["market"]==m]
        errors=[r["signed_median_error"] for r in rows]
        n=len(errors)
        mae=sum(abs(e) for e in errors)/n
        metrics[m]={"count":n,"mae":round(mae,3),"pinball_loss_tau_0_50":round(mae/2,3),
                    "median_residual_pred_minus_actual":round(median(errors),3),
                    "mean_signed_residual_diagnostic_not_median_bias":round(sum(errors)/n,3),
                    "actual_strictly_above_median_count":sum(e<0 for e in errors),
                    "actual_equal_median_count":sum(e==0 for e in errors),
                    "actual_strictly_below_median_count":sum(e>0 for e in errors),
                    "actual_strictly_above_median_rate":round(sum(e<0 for e in errors)/n,6),
                    "tie_aware_exceedance_interval":[round(sum(e<0 for e in errors)/n,6),round(sum(e<=0 for e in errors)/n,6)]}
    return {"schema":"NFL_ARCHIVE_NUMERICAL_RECOVERY_V1",
            "status":"RESEARCH_ONLY_NO_PRODUCTION_GRADE_OR_MODEL_CHANGE",
            "numerical_grade_asof":forward["graded_at_utc"],"archive_asof":archive["asof_utc"],
            "current_graded":len(current),"current_valid_first_seen":len(candidates),
            "past_kickoff_pending":len(past),"future_kickoff_pending":len(future),
            "past_pending_archive_status":summarize(past),
            "missing_original_time":len(missing),
            "legacy_archive_status_by_numeric_kind":{k:summarize([r for r in old if r["classification"]==k]) for k in ("median_and_mean","mean_only","no_numeric")},
            "recovered_legacy_numeric":len(recovered),"legacy_recovery_market_metrics":metrics,
            "tier_policy": {
                "prospective_strict": "Independent pregame receipt and verified actual required; this report does not certify the existing forward cohort.",
                "historical_recovered_verified": "Independent creation and outcome proof required; no candidate promoted on the basis of this archive join alone.",
                "quarantined_legacy": "No use in headline accuracy or promotion; candidate diagnostics kept separate."
            },
            "historical_recovered_verified_count_admitted_by_this_report":0,
            "full_current_key_collision_count":len(clashes),
            "pending_exact_player_game_overlap":len(player_game_set(past_unknown)&player_game_set(legacy_unknown)),
            "pending_exact_id_union_count":len(player_game_set(past_unknown)|player_game_set(legacy_unknown)),
            "pending_alias_crosswalk_and_earlier_331_not_verified":True,
            "canonical_event_player_market_scope": "Exact available player IDs only; cross-namespace alias/Gsis resolution not certified.",
            "schedule_revision_receipts":schedule_conflicts,
            "full_current_key_collisions":clashes,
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
