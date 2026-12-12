"""Start the NHL V2 collector shortly before every real forecast cutoff.

GitHub's own schedule fires only a few times a day, so the collector kept missing the narrow
24h / 90min / 30min windows. This watcher reads the official NHL schedule, waits until about
10 minutes before each upcoming cutoff and dispatches the existing collector workflow, whose own
gate (nhl_v2_secondary_cutoff_gate.py) still decides whether a window is open. It never makes a
forecast itself and cannot create one after a cutoff.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import time
import urllib.request

SCHEDULE = "https://api-web.nhle.com/v1/schedule/now"
HORIZON_MIN = (1440, 90, 30)
LEAD_MINUTES = 10
MERGE_SECONDS = 120


def utc(text):
    v = dt.datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    return v if v.tzinfo else v.replace(tzinfo=dt.timezone.utc)


def wake_times(schedule, now, lead=LEAD_MINUTES):
    """Future dispatch times (cutoff minus lead), merged when within two minutes; regular season, not started."""
    times = []
    for day in schedule.get("gameWeek", []):
        for g in day.get("games", []):
            if g.get("gameType") != 2 or g.get("gameState") not in ("FUT", "PRE") or not g.get("startTimeUTC"):
                continue
            start = utc(g["startTimeUTC"])
            for h in HORIZON_MIN:
                at = start - dt.timedelta(minutes=h + lead)
                if at > now:
                    times.append(at)
    times.sort()
    merged = []
    for t in times:
        if not merged or (t - merged[-1]).total_seconds() > MERGE_SECONDS:
            merged.append(t)
    return merged


def fetch_schedule():
    req = urllib.request.Request(SCHEDULE, headers={"User-Agent": "nhl-v2-cutoff-watch"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workflow", default="nhl_v2_prospective_delivery.yml")
    ap.add_argument("--max-seconds", type=float, default=5.5 * 3600)
    a = ap.parse_args()
    started = time.time()
    plan = wake_times(fetch_schedule(), dt.datetime.now(dt.timezone.utc))
    print("NHL_CUTOFF_WATCH_PLAN", [t.isoformat() for t in plan[:40]], flush=True)
    for at in plan:
        wait = (at - dt.datetime.now(dt.timezone.utc)).total_seconds()
        if wait > 0:
            if time.time() - started + wait > a.max_seconds:
                print("NHL_CUTOFF_WATCH_STOP_BEFORE_RUNTIME_LIMIT; next watcher resumes", flush=True)
                return 0
            time.sleep(wait)
        print("NHL_CUTOFF_WATCH_DISPATCH", dt.datetime.now(dt.timezone.utc).isoformat(), flush=True)
        subprocess.run(["gh", "workflow", "run", a.workflow, "--ref", "main"], check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
