#!/usr/bin/env python3
"""Builds the NHL V2 Phase1A-SOG engine lock v1.2 (STORAGE_ONLY_LEDGER_SEGMENTATION).

Why: the append-only forecast ledger reached GitHub's 100 MiB per-file limit, so every forecast push
from mid-November 2026 was rejected and no new forecast could be preserved. v1.2 changes ONLY how the
ledger is stored: the original ledger.jsonl is left byte-for-byte untouched and new rows go to numbered
continuation segments, with the hash chain unbroken across them.

Nothing about forecasting changes. This builder refuses to write the lock unless every model file, every
science module and every protocol file is byte-identical to the v1.1 lock, and nhl_v2_phase1a_sog_grade.py
is unchanged. Only nhl_v2_phase1a_sog_forward.py may differ, and only in storage code."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nhl_v2_phase1a_sog_forward as F

OUT = F.OUT
CHANGED_ALLOWED = ("nhl_v2_phase1a_sog_forward.py",)


def main():
    v11 = json.loads(F.LOCK_V1_1.read_text())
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
        raise SystemExit("refusing to lock v1.2: %s" % problems)
    rows = F.Ledger().verify()
    lock = dict(v11)
    lock.update({
        "artifact": "phase1a_sog_engine_lock_v1_2",
        "lock_id": "nhl-v2-sog-engine-lock-1.2",
        "engine_version": F.ENGINE_VERSION,
        "supersedes": v11["lock_id"],
        "supersedes_lock_file": F.LOCK_V1_1.name,
        "reason": "STORAGE_ONLY_LEDGER_SEGMENTATION",
        "reissue_reason": "forecast ledger reached GitHub's 100 MiB file limit; every forecast push was rejected from mid-November 2026",
        "changes": ["ledger stored as original file plus numbered continuation segments (<stem>.part-NNNN<suffix>, max %d bytes each); hash chain unbroken across segments" % F.SEGMENT_MAX_BYTES],
        "forecasting_changes": [],
        "model_files_byte_identical_to_v1_1": True,
        "science_and_grade_code_byte_identical_to_v1_1": True,
        "protocol_files_byte_identical_to_v1_1": True,
        "changed_code_files": changed,
        "ledger_rows_verified_at_lock": rows,
        "locked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code_sha256": {f: F.sha_file(F.REPO / f) for f in v11["code_sha256"]},
        "protocol_sha256": dict(v11["protocol_sha256"], **{F.LOCK_V1_1.name: F.sha_file(F.LOCK_V1_1)}),
    })
    lock.pop("reissued_before_any_forecast", None)
    lock.pop("v1_0_real_forecasts", None)
    lock.pop("prior_v1_1_lock_text_sha256", None)
    F.LOCK.write_text(json.dumps(lock, indent=1, sort_keys=True) + "\n")
    print("wrote", F.LOCK, "| changed code:", changed, "| ledger rows verified:", rows)


if __name__ == "__main__":
    main()
