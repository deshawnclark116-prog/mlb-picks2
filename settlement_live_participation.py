"""Read-only public-source qualification for NFL Christmas and NHL current slate.

No DNP inferred from absence; name-only candidate matches are never settled.
The raw downloads and provenance are archived, with schema failures visible.
"""
import argparse,csv,gzip,hashlib,io,json,re,unicodedata,urllib.request
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path

class Vault:
    def __init__(self,out):self.out=out;self.receipts=[]
    def get(self,url):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'PropEdgeSettlementShadow/1.0'}),timeout=40) as r:
                data=r.read(45_000_001);status=r.status
            if len(data)>45_000_000:raise ValueError('response too large')
            sha=hashlib.sha256(data).hexdigest();(self.out/sha).write_bytes(data)
            self.receipts.append(dict(url=url,status=status,sha256=sha,retrieved_utc=datetime.now(timezone.utc).isoformat()))
            return data
        except Exception as e:
            self.receipts.append(dict(url=url,status=getattr(e,'code',None),error=str(e),retrieved_utc=datetime.now(timezone.utc).isoformat()))
            raise
    def csv(self,url):
        return list(csv.DictReader(io.StringIO(gzip.decompress(self.get(url)).decode('utf-8-sig'))))
    def json(self,url):return json.loads(self.get(url))

def compact(n):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',str(n).lower()).encode('ascii','ignore').decode())
def club(n):return 'LA' if n=='LAR' else n

def nfl(vault,grades):
    host='https://github.com/nflverse/nflverse-data/releases/download/'
    snaps=vault.csv(host+'snap_counts/snap_counts_2026.csv.gz')
    roster=vault.csv(host+'weekly_rosters/roster_weekly_2026.csv.gz')
    players=vault.csv(host+'players/players.csv.gz')
    for rows,keys in [(snaps,{'season','week','team','opponent','player','pfr_player_id','offense_snaps','defense_snaps','st_snaps'}),(roster,{'season','week','team','gsis_id','status'}),(players,{'gsis_id','pfr_id'})]:
        if not rows or not keys<=set(rows[0]):raise ValueError('provider schema missing: '+str(keys-set(rows[0] if rows else {})))
    gsis=defaultdict(set)
    for p in players:
        if p['gsis_id'] and p['pfr_id']:gsis[p['gsis_id']].add(p['pfr_id'])
    rindex=defaultdict(list)
    for r in roster:
        if r['season']=='2026' and r['week']=='16':rindex[(club(r['team']),r['gsis_id'])].append(r['status'])
    idx=defaultdict(list)
    for s in snaps:
        if s['season']=='2026' and s['week']=='16':idx[(club(s['team']),club(s['opponent']))].append(s)
    counts=Counter();items=[]
    def num(s,k):return int(float(s[k] or 0))
    for row in grades:
        if row['settlement_status'] not in ('PARTICIPATION_UNVERIFIED','SINGLE_SOURCE_PROVISIONAL'):continue
        o=row['original_prediction'];tm=club(o['team']);opp=club(o.get('opponent') or o.get('opp'));pid=o.get('player_id');matches=idx[(tm,opp)]
        pfr=gsis.get(str(pid),set())
        candidates=[s for s in matches if s['pfr_player_id'] in pfr] if len(pfr)==1 else []
        named=[s for s in matches if compact(s['player'])==compact(o['player'])]
        evidence=None
        if len(candidates)==1:
            s=candidates[0];evidence={k:s.get(k) for k in ('game_id','pfr_game_id','pfr_player_id','offense_snaps','defense_snaps','st_snaps')}
            status='EXACT_GSIS_PFR_POSITIVE_SNAPS' if sum(num(s,k) for k in ('offense_snaps','defense_snaps','st_snaps'))>0 else 'EXACT_ID_ZERO_SNAPS_REVIEW'
        elif len(candidates)>1:status='AMBIGUOUS_SNAP_ROWS'
        elif len(named)==1:status='UNIQUE_NAME_SNAP_CANDIDATE_NEEDS_ARCHIVED_ID'
        elif len(named)>1:status='AMBIGUOUS_NAME_CANDIDATE'
        elif not matches:status='AWAITING_SNAP_SOURCE_FOR_GAME'
        else:status='NO_SNAP_MATCH_NOT_DNP'
        counts[(row['settlement_status'],status)]+=1
        items.append(dict(prediction_id=row['prediction_id'],game_id=row['game_id'],status=status,previous_status=row['settlement_status'],roster_statuses=rindex.get((tm,str(pid)),[]),snap_evidence=evidence))
    return dict(status_counts={a+'|'+b:n for (a,b),n in counts.items()},rows=items,settlement_changed=0)

def nhl(vault,day):
    host='https://api-web.nhle.com/v1/'
    score=vault.json(host+'score/'+day)
    if not isinstance(score.get('games'),list):raise ValueError('scoreboard schema')
    out=[]
    for g in score['games']:
        gid=g['id'];state=g.get('gameState')
        if state not in ('LIVE','CRIT','FINAL','OFF'):
            out.append(dict(game_id=gid,state=state,diagnostic='AWAITING_START_OR_FINAL'));continue
        try:
            box=vault.json(host+f'gamecenter/{gid}/boxscore')
            pbp=vault.json(host+f'gamecenter/{gid}/play-by-play')
            if box['id']!=gid or pbp['id']!=gid:raise ValueError('event identity')
            ids={str(a['playerId']) for a in pbp['rosterSpots']}
            boxids={str(a['playerId']) for side in box['playerByGameStats'].values() for group in side.values() for a in group}
            out.append(dict(game_id=gid,state=state,roster_count=len(ids),box_count=len(boxids),box_ids_not_in_roster=sorted(boxids-ids),roster_only_ids=sorted(ids-boxids),diagnostic='SAME_PROVIDER_DIAGNOSTIC_ONLY'))
        except Exception as e:out.append(dict(game_id=gid,state=state,diagnostic='PROVIDER_OR_SCHEMA_ERROR',error=str(e)))
    return dict(day=day,game_count=len(out),games=out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--grades',type=Path,required=True);p.add_argument('--date',default='2026-12-26');a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);v=Vault(a.out);report={'shadow':True,'production_writes':False}
    for sport,fn in [('nfl',lambda:nfl(v,[json.loads(x) for x in a.grades.read_text().splitlines()])),('nhl',lambda:nhl(v,a.date))]:
        try:report[sport]=fn()
        except Exception as e:report[sport]={'error':str(e)}
    (a.out/'report.json').write_text(json.dumps(report,indent=2))
    (a.out/'receipts.json').write_text(json.dumps(v.receipts,indent=2))
    print(json.dumps({k:{x:y for x,y in z.items() if x!='rows'} if isinstance(z,dict) else z for k,z in report.items()},indent=2))
    if any('error' in report[k] for k in ('nfl','nhl')):raise SystemExit(1)
