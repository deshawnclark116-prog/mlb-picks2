#!/usr/bin/env python3
"""Read-only NFL pending-grade reconciliation. Evidence triage, never settlement."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import sqlite3
from nfl_numeric_forward_grade import first_seen_records, grade, name_key, utc

SCHEMA = "NFL_PENDING_PARTICIPATION_TRIAGE_V1"
ALIASES = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX", "OAK": "LV"}
def team(x):
    x = str(x or "").strip().upper()
    return ALIASES.get(x, x)

def key(r):
    return (r["season"], r["week"], r["market"], r["player_id"], r["team"])

def event_key(season, week, home, away):
    return (int(season), int(week), tuple(sorted((team(home), team(away)))))

def schedule_index(rows):
    events = defaultdict(list)
    for r in rows:
        if r.get("game_type") != "REG":
            continue
        try:
            k = event_key(r["season"], r["week"], r["home_team"], r["away_team"])
        except (KeyError, ValueError):
            continue
        events[k].append(r)
    return events

def scheduled_utc(row):
    try:
        local = datetime.fromisoformat(row["gameday"]+"T"+row["gametime"])
        if int(row["week"]) == 18 and local.hour == 0 and local.minute == 0:
            return None
        if local.tzinfo is not None:
            return None
        return local.replace(tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
    except (ValueError, TypeError, KeyError):
        return None

def final_scores(row):
    try:
        a, h = float(row["away_score"]), float(row["home_score"])
        if a < 0 or h < 0 or not a.is_integer() or not h.is_integer():
            return None
        return (int(h), int(a))
    except (ValueError, TypeError, KeyError):
        return None

def snap_index(rows):
    out = defaultdict(list)
    for r in rows:
        if r.get("game_type") == "REG" and r.get("game_id") and name_key(r.get("player")):
            out[(str(r["game_id"]), team(r.get("team")), name_key(r["player"]))].append(r)
    return out

def snap_values(row):
    try:
        v = [float(row[k]) for k in ("offense_snaps","defense_snaps","st_snaps")]
        if not all(x >= 0 and x.is_integer() for x in v):
            return None
        return [int(x) for x in v]
    except (ValueError, TypeError, KeyError):
        return None

def reconcile(originals, graded, schedules, snaps, now):
    included = {key(r) for r in graded}
    if len(included) != len(graded) or not included.issubset({key(r) for r in originals}):
        raise ValueError("GRADE_KEY_CONSERVATION_FAILED")
    events = schedule_index(schedules)
    roles = snap_index(snaps)
    details = []
    for p in originals:
        if key(p) in included:
            continue
        d = {**p, "canonical_game_id": None, "candidate_only": True,
             "forecast_eligible_for_new_grade": False}
        matches = events.get(event_key(p["season"],p["week"],p["team"],p.get("opponent")), [])
        if len(matches) != 1:
            status = "SCHEDULE_MISSING_OR_AMBIGUOUS"
        else:
            g = matches[0]
            d["canonical_game_id"] = g["game_id"]
            kickoff = scheduled_utc(g)
            if kickoff is None:
                status = "SCHEDULE_TIME_UNASSIGNED"
            else:
                d["source_scheduled_kickoff_utc"] = kickoff.isoformat()
                d["recorded_kickoff_disagrees"] = kickoff != utc(p["kickoff_utc"])
                if utc(p["first_seen_at_utc"]) >= kickoff:
                    status = "SOURCE_KICKOFF_PRECEDES_OR_EQUALS_FORECAST"
                elif d["recorded_kickoff_disagrees"]:
                    status = "SCHEDULE_REVISION_REQUIRES_REVIEW"
                elif kickoff > now:
                    status = "FUTURE_SCHEDULED"
                elif final_scores(g) is None:
                    status = "SOURCE_FINAL_SCORE_UNAVAILABLE"
                else:
                    candidates = roles.get((g["game_id"],team(p["team"]),name_key(p.get("player"))), [])
                    if len(candidates) != 1:
                        status = "SNAP_SOURCE_ABSENT" if not candidates else "SNAP_IDENTITY_AMBIGUOUS"
                    else:
                        sn = candidates[0]
                        v = snap_values(sn)
                        try:
                            context_ok = (int(sn["season"]) == p["season"] and int(sn["week"]) == p["week"]
                                and team(sn["opponent"]) == team(p.get("opponent")))
                        except (KeyError, ValueError, TypeError):
                            context_ok = False
                        if not context_ok:
                            status = "SNAP_GAME_CONTEXT_CONFLICT"
                        elif v is None:
                            status = "SNAP_VALUES_INVALID"
                        else:
                            d["snap_candidate"] = {"pfr_player_id":sn.get("pfr_player_id"),
                                "source_player_name":sn["player"], "offense":v[0], "defense":v[1],
                                "special_teams":v[2], "identity_basis":"UNIQUE_SAME_GAME_TEAM_NORMALIZED_NAME_ONLY"}
                            status = "POSITIVE_SNAP_PARTICIPATION_CANDIDATE" if sum(v) else "EXPLICIT_ZERO_SNAPS_NOT_INACTIVE_PROOF"
        d["status"] = status
        details.append(d)
    counts = Counter(r["status"] for r in details)
    group = defaultdict(set)
    for d in details:
        group[(d["canonical_game_id"] or (d["season"],d["week"],d["team"],d.get("opponent")),
               d["player_id"],team(d["team"]))].add(d["status"])
    groups = Counter(next(iter(v)) if len(v)==1 else "MIXED_MARKET_STATUS" for v in group.values())
    if len(originals)!=len(graded)+len(details) or sum(counts.values())!=len(details):
        raise ValueError("ROW_CONSERVATION_FAILED")
    return {"schema":SCHEMA,"generated_at_utc":now.isoformat(),"first_seen":len(originals),
            "existing_graded":len(graded),"pending_rows":len(details),
            "forecast_rows_by_status":dict(counts),"distinct_pending_player_event_keys":len(group),
            "player_event_keys_by_status":dict(groups),"new_grades":0,
            "limitations":["Schedule source is scheduled time, not actual kickoff proof.",
                           "Unique normalized name is candidate identity, not an independent player ID crosswalk.",
                           "Positive snaps do not establish numeric stat values; zero or absent snaps do not prove inactive.",
                           "Official gamebook, independently matched player identity and outcome evidence required for settlement."],
            "rows":details}

def load_csv(path, required):
    raw = Path(path).read_bytes()
    with Path(path).open(newline="",encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError("INVALID_SOURCE_SCHEMA:"+str(path))
        rows = list(reader)
    if not rows:
        raise ValueError("EMPTY_SOURCE:"+str(path))
    return rows, {"file":Path(path).name,"sha256":hashlib.sha256(raw).hexdigest(),"rows":len(rows)}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db",default="nfl_models/nfl_model.sqlite")
    p.add_argument("--ledger",default="docs/nfl_picks_log.jsonl")
    p.add_argument("--schedule",required=True)
    p.add_argument("--snaps",required=True)
    p.add_argument("--out",required=True)
    a = p.parse_args()
    now = datetime.now(timezone.utc)
    originals, skipped = first_seen_records(Path(a.ledger),now)
    with sqlite3.connect("file:"+str(Path(a.db).absolute())+"?mode=ro",uri=True) as con:
        report = grade(a.ledger,con,now)
    if len(originals) != report["first_seen_count"]:
        raise ValueError("SOURCE_COHORT_MISMATCH")
    schedule, sr = load_csv(a.schedule, ["game_id","game_type","season","week","home_team","away_team","gameday","gametime","home_score","away_score"])
    snaps, pr = load_csv(a.snaps, ["game_id","game_type","season","week","team","opponent","player","offense_snaps","defense_snaps","st_snaps"])
    out = reconcile(originals,report["results"],schedule,snaps,now)
    out["source_receipts"] = {"schedule":sr,"snap_counts":pr,"ledger_sha256":hashlib.sha256(Path(a.ledger).read_bytes()).hexdigest()}
    out["excluded_source_rows"] = skipped
    Path(a.out).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("NFL_PENDING_TRIAGE",json.dumps({k:v for k,v in out.items() if k!="rows"},sort_keys=True))
if __name__ == "__main__":
    main()
