"""Research payload classifier. Never equate an empty response to healthy players."""
from hashlib import sha256
import json

def classify(content_type,raw,scope,submission_evidence=None):
    if not isinstance(raw,bytes):raise ValueError("bytes required")
    digest=sha256(raw).hexdigest()
    t=str(content_type).lower().split(";")[0].strip()
    start=raw.lstrip()[:256].lower()
    out={"raw_sha256":digest,"bytes":len(raw),"scope":scope,"certified":False}
    if t in ("text/html","application/xhtml+xml") or start.startswith((b"<!doctype html",b"<html",b"<head",b"<body")):
        return dict(out,state="APP_SHELL_UNRESOLVED")
    if not (t=="application/json" or t.endswith("+json")):
        return dict(out,state="NON_DATA_CONTENT_TYPE")
    try:obj=json.loads(raw)
    except (UnicodeDecodeError,ValueError):return dict(out,state="INVALID_JSON")
    if obj is None or obj==[] or obj=={}:
        if scope=="nonconference":
            return dict(out,state="NO_APPLICABLE_REPORT")
        if scope=="official_conference_report" and submission_evidence=="explicit_not_submitted":
            return dict(out,state="REPORT_NOT_SUBMITTED")
        return dict(out,state="EMPTY_DATA_UNEXPLAINED")
    # A JSON dictionary could be a config or an error, not a report. Only a
    # source-specific schema validator can advance beyond CANDIDATE_JSON.
    return dict(out,state="CANDIDATE_JSON",json_type=type(obj).__name__)

def conflicting_nonempty_hashes(entries):
    """Cross-tenant duplicate nonempty candidate data requires inspection, not
    an assertion of corruption. Empty null / [] and HTML shells are exempt.
    """
    grouped={}
    for x in entries:
        if x["state"]=="CANDIDATE_JSON":
            grouped.setdefault(x["raw_sha256"],set()).add(x["conference"])
    return {k:sorted(v) for k,v in grouped.items() if len(v)>1}

def regulation_minutes(team_rows, duration, coverage_verified):
    """Normalize actual complete team-minute ledger to 200. Reject bad totals
    instead of scaling partial rosters; allow small source rounding drift.
    """
    import math
    if coverage_verified is not True or len(team_rows)<5:
        raise ValueError("team roster-minute coverage not verified")
    if not math.isfinite(duration) or duration<40 or (duration-40)%5!=0:
        raise ValueError("invalid team game duration")
    if any(not isinstance(k,str) or not k for k in team_rows):
        raise ValueError("invalid athlete identity")
    if any(not math.isfinite(v) or v<0 or v>duration for v in team_rows.values()):
        raise ValueError("invalid minutes")
    expected=5*duration
    total=sum(team_rows.values())
    # 2 minute tolerance for provider rounding, not silently repair missing players.
    if abs(total-expected)>2+1e-9:
        raise ValueError("incomplete or inconsistent team minutes")
    return {k:200*v/total for k,v in team_rows.items()}
