#!/usr/bin/env python3
"""Builds the NHL V2 Phase1A-SOG engine lock v1.3 (DATA_FETCH_PAGINATION_ONLY).

Why: in late 2026 the NHL stats REST API began returning at most 100 rows even for limit=-1. The engine's
completeness guard correctly refused every truncated window, so no forecast could be produced. v1.3 fetches
each window in fixed-order pages of 100 (every page stored and hashed) and stitches them; the completeness
guard is unchanged and still has to pass.

Nothing about forecasting changes. This builder refuses to write the lock unless every model file, every
science module and every protocol file is byte-identical to the v1.2 lock, and nhl_v2_phase1a_sog_grade.py
is unchanged. Only nhl_v2_phase1a_sog_forward.py may differ, and only in data fetching."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nhl_v2_phase1a_sog_forward as F

OUT = F.OUT
CHANGED_ALLOWED = ("nhl_v2_phase1a_sog_forward.py",)


def main():
    v11 = json.loads(F.LOCK_V1_2.read_text())
    problems = []
    for f, h in v11["model_sha256"].items():
        if F.sha_file(OUT / "phase1a_sog_models" / f) != h:
            problems.append("model changed: " + f)
    for f, h in v11["protocol_sha256"].items():
        if F.sha_file(OUT / f) != h:
            problems.append("protocol changed: " + f)
    changed = []
    for f, h in v11["code_sha256"].items():
        if F.sha_file(F.REPO / f) != h:
            changed.append(f)
    if [c for c in changed if c not in CHANGED_ALLOWED]:
        problems.append("non-storage code changed: %s" % [c for c in changed if c not in CHANGED_ALLOWED])
    if problems:
        raise SystemExit("refusing to lock v1.3: %s" % problems)
    rows = F.Ledger().verify()
    lock = dict(v11)
    lock.update({
        "artifact": "phase1a_sog_engine_lock_v1_3",
        "lock_id": "nhl-v2-sog-engine-lock-1.3",
        "engine_version": F.ENGINE_VERSION,
        "supersedes": v11["lock_id"],
        "supersedes_lock_file": F.LOCK_V1_2.name,
        "reason": "DATA_FETCH_PAGINATION_ONLY",
        "reissue_reason": "NHL stats API began capping responses at 100 rows; the completeness guard refused every truncated window, so no forecast could be made",
        "changes": ["NHL stats windows fetched in fixed-order pages of %d rows, every page stored and hashed; completeness guard unchanged" % F.STATS_PAGE],
        "forecasting_changes": [],
        "model_files_byte_identical_to_v1_2": True,
        "science_and_grade_code_byte_identical_to_v1_2": True,
        "protocol_files_byte_identical_to_v1_2": True,
        "changed_code_files": changed,
        "ledger_rows_verified_at_lock": rows,
        "locked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_sha256": {f: F.sha_file(F.REPO / f) for f in v11["code_sha256"]},
        "protocol_sha256": dict(v11["protocol_sha256"], **{F.LOCK_V1_2.name: F.sha_file(F.LOCK_V1_2)}),
    })
    lock.pop("reissued_before_any_forecast", None)
    lock.pop("v1_0_real_forecasts", None)
    lock.pop("prior_v1_1_lock_text_sha256", None)
    F.LOCK.write_text(json.dumps(lock, indent=1, sort_keys=True) + "\n")
    print("wrote", F.LOCK, "| changed code:", changed, "| ledger rows verified:", rows)


if __name__ == "__main__":
    main()
