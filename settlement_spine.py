"""Read-only settlement primitives, independent of any prediction model.

This pilot uses an isolated, create-only output directory. Production WORM
storage, durable concurrency and access-control policy are intentionally not
implemented here.
"""
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def timestamp(value):
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("timezone missing")
    return dt.astimezone(timezone.utc)


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pregame_proof(created, commit_time, kickoff):
    return timestamp(created) <= timestamp(commit_time) < timestamp(kickoff)


def write_new(path, data):
    with Path(path).open("xb") as handle:
        handle.write(data)


def quorum(observations, identity_conflict=False):
    """Observations are mapping independent source label -> finite actual."""
    if identity_conflict:
        return "SOURCE_DISAGREEMENT", None
    valid = {key: value for key, value in observations.items()
             if isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value)}
    if not valid:
        return "AWAITING_OFFICIAL", None
    values = list(valid.values())
    if any(abs(value - values[0]) > 1e-8 for value in values[1:]):
        return "SOURCE_DISAGREEMENT", None
    return ("VERIFIED_FINAL" if len(valid) >= 2 else
            "SINGLE_SOURCE_PROVISIONAL"), values[0]


def prediction_id(model, game, selection, cutoff, original):
    return digest(canonical_bytes([model, game, selection, cutoff,
                                   digest(canonical_bytes(original))]))


def grade_event(prediction, status, actual, observations, now, prior=None, **details):
    """Create an immutable revision; an identical repeat does not append."""
    if status not in {"VERIFIED_FINAL", "SINGLE_SOURCE_PROVISIONAL"} and actual is not None:
        raise ValueError("unsettled outcome cannot have an actual")
    item = {"prediction_id": prediction, "settlement_status": status,
            "actual": actual, "observations": observations, **details}
    if prior is not None:
        if prior["prediction_id"] != prediction:
            raise ValueError("revision belongs to another forecast")
        if all(prior.get(key) == val for key, val in item.items()):
            return None
    item.update(grade_revision=1 if prior is None else prior["grade_revision"] + 1,
                supersedes_grade_id=None if prior is None else prior["grade_id"],
                graded_at_utc=now, grade_origin="BACKFILL_RECOVERY")
    item["grade_id"] = digest(canonical_bytes(item))
    return item


def coverage(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model_version"], row["game_id"])].append(row)
    result = []
    for (model, game), part in sorted(groups.items()):
        counts = Counter(row["settlement_status"] for row in part)
        verified = counts["VERIFIED_FINAL"]
        provisional = counts["SINGLE_SOURCE_PROVISIONAL"]
        result.append({"model_version": model, "game_id": game,
                       "eligible_recovery_predictions": len(part),
                       "verified_final": verified,
                       "provisional": provisional,
                       "coverage_ratio": verified / len(part),
                       "provisional_or_verified_ratio": (verified + provisional) / len(part),
                       "status_counts": dict(counts)})
    return result
