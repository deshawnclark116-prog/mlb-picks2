#!/usr/bin/env python3
"""Scheduled public tennis grader: publish strictly verified first-seen
moneyline, exact-score and totals forecast outcomes. Retain legacy helper
functions for compatibility; the production entry point uses the strict audit.
Forecast outcomes are not certified sportsbook bets. Never rewrite the ledger.
"""
import json
from collections import Counter, defaultdict
from hashlib import sha256
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from tennis_serving_builder_a import fetch_espn_schedule, SINGLES_GROUPING
import tennis_firstseen_production_backtest as strict

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

REPO = Path(__file__).resolve().parent
DOCS = REPO / "docs"
LOG_DEFAULT = DOCS / "tennis_picks_log.jsonl"
OUT_DEFAULT = DOCS / "tennis_record.json"

_EMPTY_RECORD = {
    "summary": {"total": 0, "hits": 0, "misses": 0, "hit_rate": 0},
    "by_market": {}, "results": [],
}


def now_utc():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_ledger(path):
    picks = []
    if not path.exists():
        return picks
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            picks.append(json.loads(line))
        except Exception:
            continue
    return picks


def fetch_finalized_by_competition_id(tour, espn_date):
    """Re-queries the exact same ESPN scoreboard call the builder made
    (same tour, same dates param) and returns {competition_id: comp} for
    every FINAL match in the correct singles grouping -- same grouping
    filter as extract_actionable_matches, since ESPN's per-tour endpoints
    both return the full shared bracket for combined events."""
    wanted_grouping = SINGLES_GROUPING[tour]
    out = {}
    try:
        espn_json = fetch_espn_schedule(tour, espn_date)
    except Exception as e:
        print(f"  {tour}/{espn_date}: ESPN fetch failed: {e}")
        return out
    for event in espn_json.get("events", []):
        for grouping in event.get("groupings", []):
            slug = (grouping.get("grouping", {}).get("displayName") or "").strip().lower()
            if slug != wanted_grouping:
                continue
            for comp in grouping.get("competitions", []):
                status = comp.get("status", {}).get("type", {})
                if status.get("state") != "post" or not status.get("completed"):
                    continue
                out[str(comp.get("id"))] = comp
    return out


def actual_from_competition(comp):
    """Returns (winner_name, winner_sets, loser_sets, total_games) from a
    finalized ESPN competition. Each linescore entry's own "winner" flag
    marks who won THAT SET (confirmed against a real match: Michelsen's
    linescores carried winner=true only for the 2 sets he actually won,
    even though he lost the match) -- summing it per competitor gives
    real sets won, no need to trust the top-level "winner" flag for the
    set count, only for who ultimately won."""
    total_games = 0
    winner_name = winner_sets = loser_sets = None
    for c in comp.get("competitors", []):
        linescores = c.get("linescores", [])
        sets_won = sum(1 for ls in linescores if ls.get("winner"))
        total_games += sum(ls.get("value") or 0 for ls in linescores)
        name = c.get("athlete", {}).get("displayName")
        if c.get("winner"):
            winner_name, winner_sets = name, sets_won
        else:
            loser_sets = sets_won
    if winner_name is None or winner_sets is None or loser_sets is None:
        return None
    return winner_name, winner_sets, loser_sets, total_games


def grade_total_games(pick, actual_total_games):
    p = str(pick.get("pick", "")).upper().strip()
    m = re.search(r"(OVER|UNDER)\s+(-?\d+(?:\.\d+)?)", p)
    if not m:
        return None
    side, line = m.group(1), float(m.group(2))
    hit = actual_total_games > line if side == "OVER" else actual_total_games < line
    return "hit" if hit else "miss"


def grade_set_betting(pick, winner_name, winner_sets, loser_sets):
    p = str(pick.get("pick", "")).strip()
    m = re.match(r"^(.*)\s+(\d+)-(\d+)$", p)
    if not m:
        return None, None
    picked_name, picked_w, picked_l = m.group(1).strip(), int(m.group(2)), int(m.group(3))
    winner_correct = picked_name == winner_name
    exact_score_correct = winner_correct and picked_w == winner_sets and picked_l == loser_sets
    return ("hit" if exact_score_correct else "miss"), winner_correct


def _key(row):
    return (row["tour"], str(row["competition_id"]), row["market"])


def _summary(rows):
    hits = sum(r["result"] == "hit" for r in rows)
    misses = sum(r["result"] == "miss" for r in rows)
    pushes = sum(r["result"] == "push" for r in rows)
    n = hits + misses
    return {"total": len(rows), "hits": hits, "misses": misses,
            "pushes": pushes, "settled": n,
            "hit_rate": round(100 * hits / n, 1) if n else 0}


SUPPORTED_MARKETS = frozenset(("moneyline", "total_games", "set_betting"))


def validate_markets(ledger):
    unsupported = {str(p.get("market")) for p in ledger
                   if p.get("market") not in SUPPORTED_MARKETS}
    if unsupported:
        raise ValueError(f"unhandled_market: {sorted(unsupported)}")


def _legacy_signature(row):
    return (row.get("tour"), row.get("market"), row.get("player1"),
            row.get("player2"), row.get("pick"),
            strict.moment(row.get("start_time_utc") or row.get("scheduled_start_original")))


def migrate_legacy(prior, current):
    """Preserve each legacy grade verbatim, but never use it as verified truth."""
    if prior.get("schema") == "TENNIS_VERIFIED_PUBLIC_RECORD_V2":
        return prior.get("legacy_migration", {"rows": [], "counts": {}})
    index = defaultdict(list)
    for row in current["results"]:
        index[_legacy_signature(row)].append(row)
    receipts = []
    for ordinal, row in enumerate(prior.get("results", [])):
        signature = _legacy_signature(row)
        matches = index.get(signature, []) if signature[-1] is not None else []
        if len(matches) == 1 and row.get("result") == matches[0]["result"]:
            state = "SUPERSEDED_BY_VERIFIED_SAME_OUTCOME"
        elif len(matches) == 1:
            state = "QUARANTINED_CONFLICTING_PRIOR_OUTCOME"
        elif len(matches) > 1:
            state = "QUARANTINED_AMBIGUOUS_VERIFIED_MATCH"
        else:
            state = "QUARANTINED_NO_STRICT_VERIFIED_MATCH"
        receipt = {"legacy_ordinal": ordinal, "state": state,
                   "legacy_row_sha256": sha256(json.dumps(row,sort_keys=True,ensure_ascii=False,
                       separators=(",",":")).encode()).hexdigest(),
                   "original_legacy_row": row}
        if len(matches) == 1:
            receipt["verified_event_key"] = list(_key(matches[0]))
        receipts.append(receipt)
    return {"source_last_updated": prior.get("last_updated"),
            "counts": dict(Counter(r["state"] for r in receipts)),
            "rows": receipts}


def build_verified_record(report, ledger):
    """Translate the audited source-only grades into the public record schema."""
    validate_markets(ledger)
    if report.get("unavailable_scoreboard_groups"):
        raise ValueError("source fetch failed; retain prior public record")
    if report["scored"] + sum(report["excluded_by_reason"].values()) != len(ledger):
        raise ValueError("ledger accounting mismatch")
    originals = {}
    for p in ledger:
        originals.setdefault(_key(p), p)
    rows = []
    for r in report["results"]:
        p = originals[_key(r)]
        row = {**r, "start_time_utc": r["scheduled_start_original"],
               "surface": p.get("surface"),
               "result": {"WIN": "hit", "LOSS": "miss", "PUSH": "push"}[r["result"]],
               "unagraded": True}
        if r["market"] == "set_betting":
            row["winner_correct"] = strict.norm(r["pick"].rsplit(" ", 1)[0]) == strict.norm(r["winner"])
        rows.append(row)
    if len(rows) != report["scored"] or len({_key(r) for r in rows}) != len(rows):
        raise ValueError("duplicate or missing grade rows")
    return {
        "schema": "TENNIS_VERIFIED_PUBLIC_RECORD_V2",
        "status": "MODEL_FORECAST_OUTCOMES_NOT_CERTIFIED_BOOK_BETS",
        "summary": _summary(rows),
        "by_market": {m: _summary([r for r in rows if r["market"] == m])
                      for m in ("moneyline", "total_games", "set_betting")},
        "ledger_entries": len(ledger),
        "ungraded": len(ledger) - len(rows),
        "excluded_by_reason": report["excluded_by_reason"],
        "results": rows,
        "last_updated": now_utc(),
    }


def verify_no_regression(record, previous_rows):
    """Never silently erase or change an already verified historical outcome."""
    current = {_key(r): r["result"] for r in record["results"]}
    mapping = {"WIN": "hit", "LOSS": "miss", "PUSH": "push"}
    for old in previous_rows:
        k = _key(old)
        expected = mapping.get(old["result"], old["result"])
        if current.get(k) != expected:
            raise ValueError(f"verified result missing or changed: {k}")


def main():
    # The separate first-seen audit already verifies timestamp, exact event and
    # original participants, retirement/walkover, line and push semantics.
    # Reuse it here; do not duplicate the historical grader's unsafe filtering.
    ledger = [json.loads(line) for line in LOG_DEFAULT.read_text().splitlines() if line.strip()]
    validate_markets(ledger)
    prior = json.loads(OUT_DEFAULT.read_text()) if OUT_DEFAULT.exists() else {}
    if not ledger and prior.get("results"):
        raise ValueError("empty ledger would erase existing grades")
    groups = sorted({(p["tour"], str(p["espn_date"])) for p in ledger})
    scoreboards, failed = {}, set()
    for tour, day in groups:
        try:
            scoreboards[(tour, day)] = strict.finalized_by_id(strict.fetch(tour, day), tour)
        except Exception as exc:
            print(f"ESPN source failed {tour}/{day}: {exc}", file=sys.stderr)
            failed.add((tour, day))
    report = strict.audit(ledger, scoreboards, failed_sources=failed)
    report["unavailable_scoreboard_groups"] = list(failed)
    record = build_verified_record(report, ledger)
    if prior.get("schema") == "TENNIS_VERIFIED_PUBLIC_RECORD_V2":
        verify_no_regression(record, prior["results"])
    # Migration guard: the existing independently graded archive is an
    # additional witness. Never publish a smaller or contradictory recovery.
    witness = DOCS / "tennis_firstseen_production_backtest.json"
    if witness.exists():
        existing = json.loads(witness.read_text())
        if existing.get("schema") != strict.SCHEMA:
            raise ValueError("unexpected audit witness schema")
        verify_no_regression(record, existing["results"])
    elif prior.get("results") and prior.get("schema") != "TENNIS_VERIFIED_PUBLIC_RECORD_V2":
        raise ValueError("legacy migration requires independently verified audit witness")
    record["legacy_migration"] = migrate_legacy(prior, record)
    OUT_DEFAULT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUT_DEFAULT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(OUT_DEFAULT)
    print(f"Verified {record['summary']['total']}/{len(ledger)}; {record['ungraded']} explicitly excluded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
