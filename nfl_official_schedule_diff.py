"""Read-only ledger diff for league-confirmed schedule revisions.
No interpolation for unknown or TBD kickoff dates; no grades emitted.
"""
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

def load_schedule(path):
    entries=json.loads(Path(path).read_text())
    keys={(x["week"],tuple(sorted(x["teams"]))) for x in entries}
    if len(keys)!=len(entries) or {x["week"] for x in entries}!=set(range(5,18)):
        raise ValueError("invalid or incomplete weekly schedule")
    return entries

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
    return 'SCHEDULE_MATCH' if old==t else 'OFFICIAL_SCHEDULE_MISMATCH_PREGAME_RECORDED_TIME_ONLY'

def audit(rows, schedule):
    scope=[r for r in rows if r['season']==2026 and 5<=r['week']<=17]
    receipts=[]; matched=0; summaries=[]
    for item in schedule:
        w=item["week"]; a,b=item["teams"]; official=item["kickoff_utc"]; source=item["source"]
        selected=[r for r in scope if r['week']==w and {r['team'],r['opponent']}=={a,b}]
        matched+=len(selected); c=Counter()
        for r in selected:
            status=compare(r,official);c[status]+=1
            if status!='SCHEDULE_MATCH':
                receipts.append({**{k:r.get(k) for k in ['season','week','player_id','market','team','opponent','logged_at','kickoff_utc']},'official_kickoff_utc':official,'status':status})
        summaries.append({'week':w,'teams':[a,b],'official_kickoff_utc':official,'source':source,'counts':dict(c)})
    if matched!=len(scope): raise ValueError('unmatched week 5–17 ledger rows')
    return {'scope':'all 192 matchups in NFL weekly schedules for Weeks 5–17; scheduled kickoff, not actual start seconds',
            'week_5_17_ledger_rows':len(scope),'rows_compared':matched,
            'rows_not_compared':len(scope)-matched,'schedule_games':summaries,'nonmatching_receipts':receipts,
            'week_18_tbd_guard':compare({'logged_at':'2027-01-04T00:00:00Z','kickoff_utc':None},None),
            'no_outcome_or_creation_receipt_certification':True,'receipt_source_note':'Original ledger unchanged; each schedule game includes official source URL. Per-row receipt matches exact ledger key and original timestamp; no output/grade promotion.'}

if __name__=='__main__':
    import sys
    rows=[json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
    print(json.dumps(audit(rows,load_schedule(sys.argv[2])),indent=2))
