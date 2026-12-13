#!/usr/bin/env python3
"""CBB close-game shadow: a graded side-by-side challenger to the frozen champion.

Why: on 2026-27 games where both teams had played 7+ games and the champion projected a win by less
than 10 points, the champion gave the home team about 1.5 points too much and its margins were too
stretched (actual margins ran about 0.8x the projection). That is where its 60-80% picks fell short.
Lopsided projections (10+ points) were accurate and are left alone.

This NEVER touches the champion. It reads the frozen original receipts, applies one fixed rule, and
writes its own receipts and grades so the two records can be compared honestly.

Rule (frozen 2026-12-13, fit only on games through ISO week 49, validated on week 50+):
    non-neutral site AND min(home_prior_games, away_prior_games) >= 7 AND |projected margin| < 10
        -> adjusted margin = 0.80 * projected margin - 1.50
    every other game is left exactly as the champion had it.

No sportsbook line is used anywhere. Commands: derive | grade | report.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

SCHEMA = "cbb_closegame_shadow_v1"
RULE_ID = "CLOSEGAME_HOME_SHIFT_AND_SHRINK_V1"
SHRINK = 0.80
SHIFT = -1.50
CLOSE_MARGIN = 10.0
MIN_PRIOR_GAMES = 7


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def applies(receipt):
    """True when the champion's close-game weakness applies to this game."""
    return (not bool(receipt.get("neutral_site"))
            and min(int(receipt["home_prior_games"]), int(receipt["away_prior_games"])) >= MIN_PRIOR_GAMES
            and abs(float(receipt["projected_home_margin"])) < CLOSE_MARGIN)


def adjust(receipt):
    """(adjusted_home_margin, adjusted_p_home_win, rule_applied)."""
    margin = float(receipt["projected_home_margin"])
    used = applies(receipt)
    if used:
        margin = SHRINK * margin + SHIFT
    sd = float(receipt["estimated_margin_sd"])
    if not sd > 0:
        raise ValueError("margin sd must be positive: " + str(receipt.get("game_id")))
    return round(margin, 4), round(phi(margin / sd), 4), used


def shadow_receipt(original):
    margin, p_home, used = adjust(original)
    return {
        "schema": SCHEMA,
        "rule_id": RULE_ID,
        "rule": {"shrink": SHRINK, "shift": SHIFT, "close_margin": CLOSE_MARGIN,
                 "min_prior_games": MIN_PRIOR_GAMES, "non_neutral_only": True},
        "rule_applied": used,
        "research_only": True,
        "no_sportsbook_input": True,
        "game_id": original["game_id"],
        "home": original["home"], "away": original["away"],
        "home_team_id": original["home_team_id"], "away_team_id": original["away_team_id"],
        "tip_utc": original["tip_utc"], "first_seen_utc": original["first_seen_utc"],
        "checkpoint": original["checkpoint"], "neutral_site": original["neutral_site"],
        "home_prior_games": original["home_prior_games"], "away_prior_games": original["away_prior_games"],
        "estimated_margin_sd": original["estimated_margin_sd"],
        "champion_model_version": original["model_version"],
        "champion_projected_home_margin": original["projected_home_margin"],
        "champion_p_home_win": original["probabilities"]["home_win"],
        "projected_home_margin": margin,
        "probabilities": {"home_win": p_home, "away_win": round(1.0 - p_home, 4)},
    }


def receipts(root):
    return sorted(Path(root).rglob("*.json"))


def derive(originals, out_root):
    """Write a shadow receipt for every original that does not have one. Existing files are never rewritten."""
    written = 0
    for path in receipts(originals):
        original = json.loads(path.read_text())
        if original.get("checkpoint") is None or "projected_home_margin" not in original:
            continue
        out = Path(out_root) / path.relative_to(originals)
        if out.exists():
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(shadow_receipt(original), indent=1, sort_keys=True) + "\n")
        written += 1
    print("SHADOW_RECEIPTS_WRITTEN", written)
    return written


def grade(shadow_root, champion_grades, out_root):
    """Grade each shadow receipt against the official final already recorded by the champion's grader."""
    written = 0
    for path in receipts(shadow_root):
        rec = json.loads(path.read_text())
        gpath = Path(champion_grades) / path.relative_to(shadow_root)
        out = Path(out_root) / path.relative_to(shadow_root)
        if out.exists() or not gpath.exists():
            continue
        g = json.loads(gpath.read_text()).get("grade") or {}
        if g.get("status") != "GRADED":
            continue
        home_score, away_score = g.get("home_score"), g.get("away_score")
        if home_score is None or away_score is None or home_score == away_score:
            continue
        home_won = home_score > away_score
        p_home = float(rec["probabilities"]["home_win"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "schema": SCHEMA + "_grade",
            "rule_id": RULE_ID,
            "rule_applied": rec["rule_applied"],
            "status": "GRADED",
            "home_score": home_score, "away_score": away_score,
            "actual_margin": home_score - away_score,
            "moneyline_pick_correct": (p_home >= 0.5) == home_won,
            "champion_pick_correct": (float(rec["champion_p_home_win"]) >= 0.5) == home_won,
            "shadow_p_home_win": p_home,
            "champion_p_home_win": rec["champion_p_home_win"],
            "shadow_brier": round((p_home - (1.0 if home_won else 0.0)) ** 2, 6),
            "champion_brier": round((float(rec["champion_p_home_win"]) - (1.0 if home_won else 0.0)) ** 2, 6),
            "absolute_margin_error": round(abs((home_score - away_score) - float(rec["projected_home_margin"])), 3),
            "champion_absolute_margin_error": round(abs((home_score - away_score) - float(rec["champion_projected_home_margin"])), 3),
            "source_receipt": str(path),
        }, indent=1, sort_keys=True) + "\n")
        written += 1
    print("SHADOW_GRADES_WRITTEN", written)
    return written


def report(grades_root):
    rows = [json.loads(p.read_text()) for p in receipts(grades_root)]
    rows = [r for r in rows if r.get("status") == "GRADED"]
    if not rows:
        print("no graded shadow games yet")
        return
    n = len(rows)
    changed = [r for r in rows if r["rule_applied"]]
    def pct(key):
        return 100.0 * sum(bool(r[key]) for r in rows) / n
    print("graded games: %d  (rule applied to %d)" % (n, len(changed)))
    print("  winner picked   champion %.1f%%  shadow %.1f%%" % (pct("champion_pick_correct"), pct("moneyline_pick_correct")))
    print("  probability score (lower better)  champion %.4f  shadow %.4f"
          % (sum(r["champion_brier"] for r in rows) / n, sum(r["shadow_brier"] for r in rows) / n))
    print("  average margin miss  champion %.2f  shadow %.2f"
          % (sum(r["champion_absolute_margin_error"] for r in rows) / n,
             sum(r["absolute_margin_error"] for r in rows) / n))
    if changed:
        m = len(changed)
        print("  on the %d games the rule changed: champion %.1f%% -> shadow %.1f%%"
              % (m, 100.0 * sum(bool(r["champion_pick_correct"]) for r in changed) / m,
                 100.0 * sum(bool(r["moneyline_pick_correct"]) for r in changed) / m))
        flips = [r for r in changed if bool(r["champion_pick_correct"]) != bool(r["moneyline_pick_correct"])]
        if flips:
            print("  picked a different winner in %d games; shadow right in %d"
                  % (len(flips), sum(bool(r["moneyline_pick_correct"]) for r in flips)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("derive"); d.add_argument("--originals", required=True); d.add_argument("--out-root", required=True)
    g = sub.add_parser("grade"); g.add_argument("--shadow", required=True); g.add_argument("--champion-grades", required=True); g.add_argument("--out-root", required=True)
    r = sub.add_parser("report"); r.add_argument("--grades", required=True)
    a = ap.parse_args()
    if a.cmd == "derive":
        derive(a.originals, a.out_root)
    elif a.cmd == "grade":
        grade(a.shadow, a.champion_grades, a.out_root)
    else:
        report(a.grades)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
