"""NFL Christmas 2026 shadow recovery, never changes production or forecasts."""
import argparse
import json
import math
import shutil
from collections import Counter
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from settlement_spine import (canonical_bytes, digest, file_digest, grade_event,
                              pregame_proof, prediction_id, quorum, coverage,
                              timestamp, write_new)
from nfl_grade_all_pregame_predictions import (load_ledger, score_predictions,
                                               load_db, grade_explicit, SIDE)
from nfl_v2_firstseen_true_stats_backtest import actual as v2_actual, team
from nfl_v2_postgame_grade_coverage import finals_from_scoreboards
from nfl_recent_espn_final_truth import build
from nfl_week6_first_seen_grade import namekey

# Historical Git checkpoints independently located before each scheduled kickoff.
GAMES = {
    "2026_16_GB_CHI": ("2026-12-25T18:00:00Z", "906f5e1c0a637e57ab4971cc58aa8ec81d47a604", "3c5ccec3afb14e52b52342556202363f809ee1c8"),
    "2026_16_BUF_DEN": ("2026-12-25T21:30:00Z", "3cc0d03c604c0ab69831783f7a6179871b79f327", "efb74322464bd024fa5e0e69c826b623da35d080"),
    "2026_16_LA_SEA": ("2026-12-26T01:15:00Z", "3cc0d03c604c0ab69831783f7a6179871b79f327", "6e88a7df54b5884ce743dd3a5e5cfe89fb8dea70"),
}
ESPN = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def snapshot(root, commit, path, out):
    # Git reads pinned historical blob, not the working tree or latest branch.
    committed = git(root, "show", "-s", "--format=%cI", commit).decode().strip()
    data = git(root, "show", f"{commit}:{path}")
    target = out / f"{commit}-{Path(path).name}"
    if target.exists():
        if target.read_bytes() != data:
            raise ValueError("snapshot bytes changed")
    else:
        write_new(target, data)
    return target, {"git_commit": commit, "commit_time_utc": committed,
                    "path": path, "sha256": digest(data)}


class Vault:
    def __init__(self, root):
        self.root = root
        self.receipts = []

    def get(self, route):
        request = urllib.request.Request(ESPN + route, headers={
            "Accept": "application/json", "User-Agent": "PropEdgeSettlement/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=25) as response:
                raw = response.read()
                status = response.status
        except Exception as exc:
            self.receipts.append({"source": "ESPN", "route": route,
                "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "status": getattr(exc, "code", None), "error": str(exc)})
            raise
        sha = digest(raw)
        path = self.root / (sha + ".json")
        if not path.exists():
            write_new(path, raw)
        self.receipts.append({"source": "ESPN", "route": route, "http_status": status,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "payload_sha256": sha})
        return json.loads(raw)


def collect_espn(vault, now):
    finals, errors = {}, []
    try:
        obj = vault.get("scoreboard?dates=20261225&limit=50")
        if not isinstance(obj.get("events"), list):
            raise ValueError("ESPN scoreboard events missing")
        for event in obj["events"]:
            try:
                one = finals_from_scoreboards([("2026-12-25", {**obj, "events": [event]})], now)
                for gid, game in one.items():
                    if gid in finals and finals[gid] != game:
                        raise ValueError("duplicate conflicting event")
                    finals[gid] = game
            except (KeyError, TypeError, ValueError) as exc:
                errors.append({"event_id": event.get("id") if isinstance(event, dict) else None,
                               "reason": "PROVIDER_SCHEMA_ERROR", "detail": str(exc)})
    except Exception as exc:
        errors.append({"reason": "SCOREBOARD_FETCH_FAILED", "detail": str(exc)})
    finals = {key: val for key, val in finals.items() if key in GAMES}
    truth = build(finals, fetch_summary=vault.get, now=now)
    return finals, truth, errors


def in_game(row, gid):
    _, _, away, home = gid.split("_")
    return row.get("season") == 2026 and row.get("week") == 16 and {
        team(row.get("team")), team(row.get("opponent"))} == {away, home}


def board_rows(board, gid, proof, kickoff):
    game = [g for g in board["games"] if g["game_id"] == gid]
    if len(game) != 1:
        raise ValueError("published board game identity missing or ambiguous")
    game = game[0]
    if timestamp(game["kickoff_utc"]) != timestamp(kickoff):
        raise ValueError("published board kickoff mismatch")
    result, seen = [], set()
    for horizon, rows in board["forecasts"].items():
        meta = game.get("horizons", {}).get(horizon)
        selected = [dict(zip(board["row_fields"], r, strict=True))
                    for r in rows if r[0] == gid]
        if not selected:
            continue
        if not meta or meta["n_records"] != len(selected):
            raise ValueError("published board row count mismatch")
        for row in selected:
            model = "NEW_ENGINE:" + meta["model_version"] + ":" + horizon
            key = (model, row["id"])
            if key in seen:
                raise ValueError("duplicate published forecast id")
            seen.add(key)
            # Publication commit is latest possible creation; cutoff is NOT creation.
            status = None if pregame_proof(proof["commit_time_utc"],
                         proof["commit_time_utc"], kickoff) and timestamp(meta["cutoff"]) < timestamp(kickoff) else "UNVERIFIED_PREGAME_TIMESTAMP"
            result.append((model, meta["cutoff"], row, status))
    return result


def matching_final(espn, nfl, gid, kickoff):
    """Match exact event and score before any two-source promotion."""
    if espn and timestamp(espn["kickoff_utc"]) != timestamp(kickoff):
        return False, True
    if nfl:
        _, _, away, home = gid.split("_")
        if (nfl["game_id"] != gid or team(nfl["home_team"]) != home or
            team(nfl["away_team"]) != away or
            timestamp(nfl["kickoff_utc"]) != timestamp(kickoff)):
            return False, True
    if not espn or not nfl or nfl["home_score"] is None or nfl["away_score"] is None:
        return False, False
    agree = (espn["home_score"], espn["away_score"]) == (nfl["home_score"], nfl["away_score"])
    return agree, not agree


def board_actual(row, espn_game, players, gid):
    ep = [p for p in (espn_game or {}).get("players", [])
          if team(p["team"]) == team(row["team"]) and p["name_key"] == namekey(row["player"])]
    nv = [p for p in players if p["game_id"] == gid
          and team(p["team"]) == team(row["team"]) and namekey(p["player_name"]) == namekey(row["player"])]
    if len(ep) > 1 or len(nv) > 1:
        return {}, "IDENTITY_UNRESOLVED"
    if espn_game and players and not ep and not nv:
        return {}, "PARTICIPATION_UNVERIFIED"
    result = {}
    oc = row["outcome"]
    if ep:
        p = ep[0]
        defensive = oc in ("tackles", "sacks", "def_int")
        if p.get("defense_appeared" if defensive else "offense_appeared"):
            stat = p["stats"]
            if oc == "atd":
                a, b = stat.get("rush_td"), stat.get("rec_td")
                val = float(a > 0 or b > 0) if a is not None and b is not None else None
            else:
                val = stat.get(oc)
            if val is not None:
                result["ESPN"] = val
    if nv and oc != "tackles":
        value = v2_actual(nv[0], oc)
        if value is not None:
            result["NFLVERSE"] = value
    return result, None


def settle(obs, proof_status, event_disagreement, feeds_agree):
    if proof_status:
        return proof_status, None
    status, value = quorum(obs, event_disagreement)
    # Even identical player numbers cannot establish event quorum without matching final scores.
    if status == "VERIFIED_FINAL" and not feeds_agree:
        return "SOURCE_DISAGREEMENT", None
    return status, value


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--db", type=Path)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "pregame_inputs"; inputs.mkdir()
    raw = out / "raw_espn"; raw.mkdir()
    now = datetime.now(timezone.utc)
    vault = Vault(raw)
    finals, truth, errors = collect_espn(vault, now)
    games, players = [], []
    if args.db and args.db.exists():
        # Preserve the exact normalized NFLverse ingestion input, not mislabelled raw provider bytes.
        shutil.copyfile(args.db, out / "nflverse_normalized.sqlite")
        games, players = load_db(out / "nflverse_normalized.sqlite")
    else:
        errors.append({"reason": "NFLVERSE_UNAVAILABLE"})
    proofs, grades, original_ids, populations = [], [], set(), []
    for gid, (kickoff, old_commit, new_commit) in GAMES.items():
        es = finals.get(gid)
        eg = truth["games"].get(gid)
        ng = [g for g in games if g["game_id"] == gid]
        nfl = ng[0] if len(ng) == 1 else None
        agree, conflict = matching_final(es, nfl, gid, kickoff)
        conflict = conflict or len(ng) > 1
        closed_nfl = nfl is not None and nfl["home_score"] is not None and nfl["away_score"] is not None
        np = [x for x in players if x.get("game_id") == gid] if closed_nfl else []

        def emit(model, cutoff, row, receipt, proof_status, observations, extra):
            pid = prediction_id(model, gid, row.get("id") or
                [row.get("player_id"), row.get("market")], cutoff, row)
            if pid in original_ids:
                raise ValueError("duplicate recovery prediction")
            original_ids.add(pid)
            status, actual = settle(observations, proof_status, conflict, agree)
            if actual is None and status == "AWAITING_OFFICIAL" and (es or closed_nfl):
                status = "AWAITING_BOXSCORE"
            settled = grade_event(pid, status, actual, observations, now.isoformat(),
                model_version=model, sport="NFL", game_id=gid, prediction_sha256=digest(canonical_bytes(row)),
                pregame_receipt=receipt, original_prediction=row, **extra)
            grades.append(settled)

        try:
            path, receipt = snapshot(args.repo, old_commit, "docs/nfl_picks_log.jsonl", inputs)
            proofs.append(receipt)
            old_rows = [x for x in load_ledger(path) if in_game(x, gid)]
            populations.append({"game_id":gid,"stream":"SERVING_FIRST_SEEN","predictions":len(old_rows)})
            if not old_rows:
                errors.append({"game_id": gid, "reason": "NO_PREGAME_SERVING_LEDGER_ROWS"})
            er = score_predictions(old_rows, [], [], {"games": {gid:eg}} if eg else {}, now)["all_predictions"]
            nr = score_predictions(old_rows, [nfl] if closed_nfl else [], np, {}, now)["all_predictions"]
            for row, e, n in zip(old_rows, er, nr, strict=True):
                try:
                    valid = pregame_proof(row["logged_at"], receipt["commit_time_utc"], kickoff)
                except (KeyError, TypeError, ValueError):
                    valid = False
                observations = {name: result["actual"] for name, result in (("ESPN",e),("NFLVERSE",n))
                                if result["status"] == "GRADED"}
                reason = None if valid else "UNVERIFIED_PREGAME_TIMESTAMP"
                if e["status"] == "AMBIGUOUS_PLAYER_IDENTITY" or n["status"] == "AMBIGUOUS_PLAYER_IDENTITY":
                    reason = "IDENTITY_UNRESOLVED"
                if not reason and not observations and eg and np:
                    matching = [p for p in eg["players"] if team(p["team"]) == team(row["team"])
                                and p["name_key"] == namekey(row["player"])]
                    matching_nv = [p for p in np if team(p["team"]) == team(row["team"])
                                   and (str(p["player_id"]) == str(row["player_id"])
                                        or namekey(p["player_name"]) == namekey(row["player"]))]
                    if not matching and not matching_nv:
                        reason = "PARTICIPATION_UNVERIFIED"
                # No invented thresholds. Existing explicitly recorded direction only.
                extra = {"source_grade_statuses": {"ESPN":e["status"],"NFLVERSE":n["status"]}}
                emit("SERVING_FIRST_SEEN:"+str(row.get("model_source")), row.get("logged_at"),
                     row, receipt, reason, observations, extra)
                grade = grades[-1]
                if grade["actual"] is not None:
                    side = SIDE.search(str(row.get("pick") or ""))
                    if side and row.get("line") == float(side.group(2)):
                        grade["direction_grade"] = grade_explicit(side.group(1).upper(),
                                                                   float(side.group(2)), grade["actual"])
                    grade["grade_id"] = digest(canonical_bytes({k:v for k,v in grade.items() if k!="grade_id"}))
        except Exception as exc:
            errors.append({"game_id":gid,"stream":"SERVING_FIRST_SEEN","reason":"RECOVERY_INPUT_ERROR","detail":str(exc)})
        try:
            path, receipt = snapshot(args.repo, new_commit, "docs/nfl_phase1_shadow.json", inputs)
            proofs.append(receipt)
            records = board_rows(json.loads(path.read_bytes()), gid, receipt, kickoff)
            populations.append({"game_id":gid,"stream":"NEW_ENGINE_PUBLISHED","predictions":len(records)})
            if not records:
                errors.append({"game_id":gid,"reason":"NO_PREGAME_NEW_ENGINE_PUBLICATION"})
            for model, cutoff, row, status in records:
                try:
                    observations, identity = board_actual(row, eg, np, gid)
                    if not isinstance(row.get("median"), (int, float)) or not math.isfinite(row["median"]):
                        identity = "INVALID_NUMERIC_PROJECTION"
                    emit(model, cutoff, row, receipt, status or identity, observations,
                         {"metric":"NUMERIC_PROJECTION_ONLY"})
                except (KeyError, TypeError, ValueError) as exc:
                    emit(model, cutoff, row, receipt, "IDENTITY_UNRESOLVED", {},
                         {"metric":"NUMERIC_PROJECTION_ONLY", "detail":str(exc)})
                grade = grades[-1]
                if grade["actual"] is not None:
                    grade["absolute_stat_error"] = abs(row["median"]-grade["actual"])
                    grade["grade_id"] = digest(canonical_bytes({k:v for k,v in grade.items() if k!="grade_id"}))
        except Exception as exc:
            errors.append({"game_id":gid,"stream":"NEW_ENGINE_PUBLISHED","reason":"RECOVERY_INPUT_ERROR","detail":str(exc)})
    # Compare only prior grade facts from the pinned baseline; no grade replacement.
    prior = {}
    for filename, lane, field in (
        ("docs/nfl_all_original_predictions_grade.json", "SERVING", "all_predictions"),
        ("docs/nfl_v2_firstseen_real_stat_backtest.json", "NEW", "all_graded_rows"),
    ):
        path, receipt = snapshot(args.repo, "38369190efbfd5d8e3838ffb4119def056115586", filename, inputs)
        proofs.append(receipt)
        for grade in json.loads(path.read_bytes()).get(field, []):
            if grade.get("actual") is None or grade.get("game_id") not in GAMES:
                continue
            if lane == "SERVING" and grade.get("status") != "GRADED":
                continue
            key = (lane, grade["game_id"], grade.get("forecast_id") if lane == "NEW" else
                   str(grade.get("player_id")) + "|" + str(grade.get("market")))
            prior.setdefault(key, []).append(grade["actual"])
    comparison = Counter()
    for grade in grades:
        row = grade["original_prediction"]
        lane = "NEW" if grade["model_version"].startswith("NEW_ENGINE:") else "SERVING"
        key = (lane, grade["game_id"], row.get("id") if lane == "NEW" else
               str(row.get("player_id")) + "|" + str(row.get("market")))
        values = prior.get(key, [])
        if grade["actual"] is None:
            comparison["unsettled_candidate"] += 1
        elif not values:
            comparison["new_candidate_actual"] += 1
        elif all(abs(v - grade["actual"]) <= 1e-8 for v in values):
            comparison["agrees_with_existing_grade"] += 1
        else:
            comparison["candidate_disagrees_with_existing_grade"] += 1
            errors.append({"game_id":grade["game_id"],"prediction_id":grade["prediction_id"],
                           "reason":"EXISTING_GRADE_DISAGREEMENT"})
    pending = [g for g in grades if g["settlement_status"] == "PARTICIPATION_UNVERIFIED"]
    participation_audit = {"rows":len(pending),
        "unique_player_games":len({(g["game_id"], team(g["original_prediction"].get("team")),
                                    namekey(g["original_prediction"].get("player"))) for g in pending}),
        "new_engine_p_active_at_least_075":sum(
            (g["original_prediction"].get("p_active") or 0)>=.75 for g in pending
            if g["model_version"].startswith("NEW_ENGINE:")),
        "note":"No exact matched player-game observation in either available feed. Not proof of DNP or zero performance."}
    write_new(out / "grades.jsonl", b"".join(canonical_bytes(g)+b"\n" for g in grades))
    write_new(out / "source_receipts.json", canonical_bytes(vault.receipts))
    write_new(out / "pregame_manifest.json", canonical_bytes(proofs))
    report = {"schema":"NFL_SETTLEMENT_SHADOW_V1", "dry_run":True, "production_writes":False,
        "production_grade_rows_mutated":0, "existing_grade_diff_performed":True, "existing_grade_comparison":dict(comparison),
        "participation_audit": participation_audit, "generated_65_percent_hypotheticals":0, "grade_rows":len(grades),
        "expected_games":list(GAMES), "observed_espn_final_games":list(finals),
        "populations":populations,"coverage":coverage(grades), "errors":errors,
        "espn_boxscore_errors":truth["games_missing_verifiable_boxscore"],
        "scope":"First-seen serving ledger and archived published New Engine numerical predictions; no unpublished or reconstructed selections.",
        "normalized_nflverse_sha256":file_digest(out/"nflverse_normalized.sqlite") if (out/"nflverse_normalized.sqlite").exists() else None}
    write_new(out/"recovery_diff_report.json", canonical_bytes(report))
    print(json.dumps(report, indent=2))
    if (errors or len(finals) != len(GAMES) or not grades or
            len(grades) != sum(x["predictions"] for x in populations) or
            any(g["settlement_status"] != "VERIFIED_FINAL" for g in grades)):
        raise SystemExit("Recovery has unresolved input/source/accounting gaps; inspect artifacts.")


if __name__ == "__main__":
    main()
