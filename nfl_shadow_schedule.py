"""Live-only, audited schedule acquisition. No fitted model or frozen CAS code changes."""
import csv
import hashlib
import io
import urllib.error
from datetime import datetime, timedelta, timezone
from nfl_verified_kickoff import reconcile_shadow_source_row, VERSION as OFFICIAL_REVISION

URL = 'https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv'
FIELDS = ('game_id', 'season', 'game_type', 'week', 'gameday', 'gametime', 'away_team', 'home_team',
          'home_rest', 'away_rest', 'home_coach', 'away_coach')


def provider_url(name):
    import nfl_phase1d_cas as CAS
    return URL if name == 'games.csv' else CAS.provider_url(name)


def provider_id(name):
    import nfl_phase1d_cas as CAS
    return "nflverse:nfldata:games.csv" if name == "games.csv" else CAS.provider_id(name)


def sanitize(raw, now=None):
    """Only consumed schedule metadata; retain historical completion BOOLEAN for loader compatibility.

    The frozen loader tests nonempty `result`, never its numeric value. Future/unfinished
    games always have blank result; no score, QB starter, odds, weather or result value survives.
    """
    import nfl_phase1_data as P1
    now = now or datetime.now(timezone.utc)
    rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
    if not rows or not set(FIELDS[:8]).issubset(rows[0]):
        raise RuntimeError('DATA_UNAVAILABLE: schedule metadata schema missing required columns')
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=[*FIELDS, 'result'], lineterminator='\n'); w.writeheader()
    corrections = 0
    unassigned = 0
    for r in rows:
        # Apply a narrowly primary-source-verified CURRENT kickoff revision
        # to the sanitized future source only. Never mutate the raw download,
        # the true retrieval timestamp, or prior stored snapshot blobs.
        corrected,proof=reconcile_shadow_source_row(r)
        if proof and not proof["already_correct"]:
            corrections += 1
        # Never pass an unfinished fixture's unassigned time into the frozen
        # historical parser (which defaults missing time to 13:00).
        # Preserve historical completed rows and original raw bytes.
        if corrected.get('game_type') == 'REG' and corrected.get('result') in ('', 'NA', None):
            local_time = (corrected.get('gametime') or '').strip()
            try:
                parsed = datetime.strptime(local_time, '%H:%M')
            except ValueError:
                unassigned += 1
                continue
            if str(corrected.get('week')) == '18' and parsed.hour == 0 and parsed.minute == 0:
                unassigned += 1
                continue
            if not corrected.get('gameday'):
                unassigned += 1
                continue
        completed = (r.get('result') not in ('', 'NA', None) and
                     P1.kickoff_utc(r['gameday'], r['gametime']) + timedelta(hours=24) <= now)
        w.writerow({**{k: corrected.get(k, "") for k in FIELDS},
                    'result': 'COMPLETED' if completed else ''})
    return (out.getvalue().encode(),hashlib.sha256(raw).hexdigest(),
            'live_schedule_metadata_v1+historical_completion_boolean'
            + ('+'+OFFICIAL_REVISION if corrections else '')
            + (f'+unassigned_regular_fixtures_excluded={unassigned}' if unassigned else ''))


def fetch():
    import nfl_phase1e_live as LIVE
    try:
        raw, lm, final = LIVE.http_get(URL)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'SCHEDULE_FETCH_{e.code}: {URL}') from e
    if final != URL:
        raise RuntimeError(f'DATA_UNAVAILABLE: unexpected schedule origin {final}')
    # Validate before any usable probe is logged.
    sanitize(raw)
    return raw, lm
