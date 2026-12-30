"""Read-only ledger diff for league-confirmed schedule revisions.
No interpolation for unknown or TBD kickoff dates; no grades emitted.
"""
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

SOURCES={
 5:"https://media.nfl.com/news-and-releases/week-5-schedule-change--bears-packers-to-1-p-m--et",
 9:"https://www.nfl.com/news/nfl-how-to-watch-week-9-nfl-games-schedule-madrid-game-details-and-more",
 11:"https://www.nfl.com/news/week-11-schedule-change",
 12:"https://www.nfl.com/news/week-12-schedule-change",
 14:"https://media.nfl.com/news-and-releases/week-14-schedule-change--chiefs-bengals-to-1-p-m--et",
 17:"https://www.nfl.com/news/week-17-schedule-change"}
# Explicit schedule revisions plus reported Week 9 slots. No guess for other fixtures.
MATCHES=[
(5,"CHI","GB","2026-10-11T17:00:00Z"),
(9,"LV","SF","2026-11-08T21:25:00Z"),
(9,"HOU","LAC","2026-11-08T21:05:00Z"),
(9,"DET","MIA","2026-11-08T18:00:00Z"),
(11,"PIT","PHI","2026-11-22T18:00:00Z"),
(11,"JAX","NYG","2026-11-22T21:25:00Z"),
(12,"LV","CLE","2026-11-30T01:20:00Z"),
(12,"NE","LAC","2026-11-29T21:05:00Z"),
(12,"TEN","JAX","2026-11-29T18:00:00Z"),
(14,"KC","CIN","2026-12-13T18:00:00Z"),
(17,"WAS","JAX","2027-01-02T21:30:00Z"),
(17,"KC","LAC","2027-01-03T01:00:00Z"),
(17,"DEN","NE","2027-01-04T01:20:00Z"),
(17,"PHI","SF","2027-01-03T21:25:00Z"),
(17,"LA","TB","2027-01-03T18:00:00Z"),
(17,"SEA","CAR","2027-01-03T18:00:00Z"),
(17,"BAL","CIN","2027-01-01T01:15:00Z")]

def stamp(s):
    try:
        d=datetime.fromisoformat(s.replace('Z','+00:00'))
        return d if d.tzinfo else None
    except (AttributeError,ValueError,TypeError): return None

def compare(row, official):
    t=stamp(official)
    if not t: return 'OFFICIAL_KICKOFF_UNASSIGNED_NO_GRADE'
    logged,old=stamp(row.get('logged_at')),stamp(row.get('kickoff_utc'))
    if not logged or logged>=t: return 'NO_STRICT_PREGAME_CREATION'
    if old is None: return 'ORIGINAL_KICKOFF_ABSENT_OR_INVALID_REMAIN_QUARANTINED'
    return 'SCHEDULE_MATCH' if old==t else 'OFFICIAL_SCHEDULE_REVISION_PREGAME_RECORDED_TIME_ONLY'

def audit(rows):
    scope=[r for r in rows if r['season']==2026 and 5<=r['week']<=17]
    receipts=[]; matched=0; summaries=[]
    for w,a,b,official in MATCHES:
        selected=[r for r in scope if r['week']==w and {r['team'],r['opponent']}=={a,b}]
        matched+=len(selected); c=Counter()
        for r in selected:
            status=compare(r,official);c[status]+=1
            if status!='SCHEDULE_MATCH':
                receipts.append({**r,'official_kickoff_utc':official,'schedule_source':SOURCES[w],'status':status})
        summaries.append({'week':w,'teams':[a,b],'official_kickoff_utc':official,'source':SOURCES[w],'counts':dict(c)})
    return {'scope':'selected league-confirmed schedule games, not exhaustive finalized schedule diff',
            'week_5_17_ledger_rows':len(scope),'rows_compared':matched,
            'rows_not_compared':len(scope)-matched,'schedule_games':summaries,'nonmatching_receipts':receipts,
            'week_18_tbd_guard':compare({'logged_at':'2027-01-04T00:00:00Z','kickoff_utc':None},None),
            'no_outcome_or_creation_receipt_certification':True}

if __name__=='__main__':
    import sys
    rows=[json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
    print(json.dumps(audit(rows),indent=2))
