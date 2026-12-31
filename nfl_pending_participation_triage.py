#!/usr/bin/env python3
"""Read-only NFL pending-grade reconciliation. Evidence triage, never settlement."""
import argparse
import csv
import hashlib
import json
import math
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

def evidence_id(v):
    # Source ID fields can be serialized as integer-looking decimal values.
    x=str(v or "").strip()
    return x[:-2] if x.endswith(".0") and x[:-2].isdigit() else x

def second_pass(report, players, stats, snaps):
    """Use unique, provider-mapped immutable IDs, NOT fuzzy player names.
    Explicit numeric stats are evidence candidates; never infer missing as zero.
    """
    ids=defaultdict(list)
    for p in players:
        gsis=evidence_id(p.get("gsis_id"))
        if not gsis:
            continue
        for pid in {gsis,evidence_id(p.get("espn_id"))}-{""}:
            ids[pid].append(p)
    stat_idx=defaultdict(list)
    for st in stats:
        if st.get("season_type")!="REG":
            continue
        try:
            k=(int(st["season"]),int(st["week"]),team(st["team"]),
               team(st["opponent_team"]),evidence_id(st["player_id"]))
        except (ValueError,KeyError):
            continue
        stat_idx[k].append(st)
    snap_idx=defaultdict(list)
    for sn in snaps:
        if sn.get("game_type")=="REG" and evidence_id(sn.get("pfr_player_id")):
            snap_idx[(str(sn["game_id"]),team(sn["team"]),evidence_id(sn["pfr_player_id"]))].append(sn)
    columns={"rushing_yards":"rushing_yards","receiving_yards":"receiving_yards",
             "passing_yards":"passing_yards","receptions":"receptions",
             "rushing_attempts":"carries","passing_completions":"completions"}
    counts=Counter()
    for d in report["rows"]:
        if d["status"] not in {"POSITIVE_SNAP_PARTICIPATION_CANDIDATE","SNAP_SOURCE_ABSENT",
                               "EXPLICIT_ZERO_SNAPS_NOT_INACTIVE_PROOF","SNAP_IDENTITY_AMBIGUOUS"}:
            d["id_outcome_evidence"]={"status":"NOT_ELIGIBLE_FOR_ID_OUTCOME_REVIEW"}
            counts["NOT_ELIGIBLE_FOR_ID_OUTCOME_REVIEW"]+=1
            continue
        matches=ids.get(evidence_id(d["player_id"]),[])
        proof={}
        if len(matches)!=1:
            status="FORECAST_ID_UNMAPPED_OR_AMBIGUOUS"
        else:
            p=matches[0]
            gsis=evidence_id(p["gsis_id"])
            pfr=evidence_id(p.get("pfr_id"))
            proof.update({"gsis_id":gsis,"pfr_id":pfr,
                          "id_basis":"EXACT_GSIS_OR_ESPN_ID_IN_PLAYERS_CROSSWALK"})
            sn=snap_idx.get((d["canonical_game_id"],team(d["team"]),pfr),[])
            v=None
            if len(sn)==1:
                row=sn[0]
                try:
                    same=(int(row["season"])==d["season"] and int(row["week"])==d["week"]
                          and team(row["opponent"])==team(d.get("opponent")))
                except (KeyError,ValueError,TypeError):
                    same=False
                v=snap_values(row) if same else None
            if v is not None:
                proof["verified_id_snaps"]=v
            ss=stat_idx.get((d["season"],d["week"],team(d["team"]),team(d.get("opponent")),gsis),[])
            actual=None
            if len(ss)==1:
                try:
                    n=float(ss[0][columns[d["market"]]])
                    if math.isfinite(n):
                        actual=n
                except (TypeError,ValueError,KeyError):
                    pass
            if actual is not None:
                proof["explicit_source_actual"]=actual
            if actual is not None and v is not None and sum(v)>0:
                status="EXACT_ID_POSITIVE_SNAPS_EXPLICIT_STAT_CANDIDATE"
            elif v is not None and sum(v)>0:
                status="EXACT_ID_POSITIVE_SNAPS_STAT_NOT_ESTABLISHED"
            elif actual is not None:
                status="EXACT_ID_EXPLICIT_STAT_PARTICIPATION_NOT_ESTABLISHED"
            elif v is not None and sum(v)==0:
                status="EXACT_ID_ZERO_SNAPS_NOT_INACTIVE_PROOF"
            else:
                status="EXACT_ID_NO_TERMINAL_OUTCOME_EVIDENCE"
        proof["status"]=status
        d["id_outcome_evidence"]=proof
        counts[status]+=1
    if sum(counts.values())!=report["pending_rows"]:
        raise ValueError("SECOND_PASS_CONSERVATION_FAILED")
    report["identity_outcome_evidence_counts"]=dict(counts)
    return report

def sensitivity(report, graded):
    """Exact per-market bounds under arbitrary outcomes for the 346 eligible
    pending rows; no independence assumption or inferred actuals."""
    eligible={"EXACT_ID_POSITIVE_SNAPS_STAT_NOT_ESTABLISHED","EXACT_ID_NO_TERMINAL_OUTCOME_EVIDENCE",
              "EXACT_ID_POSITIVE_SNAPS_EXPLICIT_STAT_CANDIDATE",
              "EXACT_ID_EXPLICIT_STAT_PARTICIPATION_NOT_ESTABLISHED",
              "EXACT_ID_ZERO_SNAPS_NOT_INACTIVE_PROOF","FORECAST_ID_UNMAPPED_OR_AMBIGUOUS"}
    pending=[r for r in report["rows"] if r["id_outcome_evidence"]["status"] in eligible]
    by_market={}
    for market in sorted({r["market"] for r in graded+pending}):
        g=[r for r in graded if r["market"]==market]
        p=[r for r in pending if r["market"]==market]
        confirmed=[r for r in p if sum(r["id_outcome_evidence"].get("verified_id_snaps",[]))>0]
        n=len(g); m=len(p)
        above=sum(r["actual"]>r["median_original"] for r in g)
        ties=sum(r["actual"]==r["median_original"] for r in g)
        hypothetical_above=sum(0>r["median_original"] for r in confirmed)
        hypothetical_ties=sum(0==r["median_original"] for r in confirmed)
        den=n+m
        zden=n+len(confirmed)
        if not den or not zden:
            continue
        by_market[market]={"graded":n,"strict_above":above,"ties":ties,"pending_scope":m,
            "exact_id_positive_snap":len(confirmed),
            "positive_snap_offensive":sum(r["id_outcome_evidence"]["verified_id_snaps"][0]>0 for r in confirmed),
            "positive_snap_no_offense":sum(r["id_outcome_evidence"]["verified_id_snaps"][0]==0 for r in confirmed),
            "strict_exceedance_bounds_all_pending_played":[above/den,(above+m)/den],
            "tie_aware_outer_bounds_all_pending_played":[above/den,(above+ties+m)/den],
            "hypothetical_confirmed_zero_only":{"n":zden,"strict_above":above+hypothetical_above,
                "ties":ties+hypothetical_ties,"strict_rate":(above+hypothetical_above)/zden,
                "tie_aware_interval":[(above+hypothetical_above)/zden,
                    (above+hypothetical_above+ties+hypothetical_ties)/zden]}}
    report["sensitivity"]={"scope_pending":len(pending),"by_market":by_market,
        "assumption":"All scoped pending records are played for bound denominators; unknown outcomes may fall either side. Conditional zero scenario is not an actual grade. Future games and schedule conflicts excluded.",
        "not_a_significance_test":True}
    conflicts=Counter((r["canonical_game_id"],r["kickoff_utc"],r.get("source_scheduled_kickoff_utc"))
        for r in report["rows"] if r["status"]=="SCHEDULE_REVISION_REQUIRES_REVIEW")
    report["schedule_discrepancy_groups"]=[{"game_id":k[0],"recorded":k[1],"source_scheduled":k[2],"rows":v}
        for k,v in sorted(conflicts.items())]
    return report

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
    p.add_argument("--players",required=True)
    p.add_argument("--stats",required=True)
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
    players, ir = load_csv(a.players, ["gsis_id","espn_id","pfr_id"])
    stats, ar = load_csv(a.stats, ["season","week","season_type","team","opponent_team","player_id","rushing_yards","receiving_yards"])
    second_pass(out,players,stats,snaps)
    sensitivity(out,report["results"])
    out["source_receipts"] = {"schedule":sr,"snap_counts":pr,"players":ir,"stats_player":ar,"ledger_sha256":hashlib.sha256(Path(a.ledger).read_bytes()).hexdigest()}
    out["excluded_source_rows"] = skipped
    Path(a.out).write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("NFL_PENDING_TRIAGE",json.dumps({k:v for k,v in out.items() if k!="rows"},sort_keys=True))
if __name__ == "__main__":
    main()
