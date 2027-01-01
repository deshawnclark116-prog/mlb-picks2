"""Cross-provider score qualification only; no prediction or grade mutation."""
import argparse,collections,datetime,hashlib,json,re,unicodedata
from pathlib import Path
from settlement_live_participation import Vault,nhl

def utc(v):
    d=datetime.datetime.fromisoformat(v.replace('Z','+00:00'))
    if d.tzinfo is None:raise ValueError('timezone absent')
    return d.astimezone(datetime.timezone.utc)
def norm(v):
    return ''.join(c for c in unicodedata.normalize('NFKD',str(v)).lower() if c.isascii() and c.isalnum())
def club(v):
    x=str(v).upper()
    return {'LA':'LAK','SJ':'SJS','NJ':'NJD','TB':'TBL','MON':'MTL','WAS':'WSH','UTAH':'UTA','VEG':'VGK'}.get(x,x)
def number(v):
    if isinstance(v,bool) or not str(v).isdecimal():raise ValueError('invalid score')
    return int(v)
def nhl_cross(vault,day):
    report=nhl(vault,day)
    official=vault.json('https://api-web.nhle.com/v1/score/'+day)
    espn=vault.json('https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard?dates='+day.replace('-',''))
    if not isinstance(espn.get('events'),list):raise ValueError('ESPN event schema')
    rows=[];counts=collections.Counter()
    for g in official['games']:
        gid=g['id'];state=g['gameState'];row={'game_id':gid,'state':state}
        try:
            clubs=(club(g['awayTeam']['abbrev']),club(g['homeTeam']['abbrev']))
            matches=[];same_clubs=[]
            row.update(nhl_teams=list(clubs),nhl_start_utc=g['startTimeUTC'],nhl_last_period_type=(g.get('gameOutcome') or {}).get('lastPeriodType') or (g.get('periodDescriptor') or {}).get('periodType'))
            for e in espn['events']:
                c=e['competitions'][0];s={x['homeAway']:x for x in c['competitors']}
                if set(s)!={'away','home'}:continue
                if tuple(club(s[x]['team']['abbreviation']) for x in ('away','home'))==clubs:
                    same_clubs.append({'espn_event_id':e['id'],'start_utc':e['date']})
                    if utc(e['date'])==utc(g['startTimeUTC']):matches.append((e,s))
            if len(matches)!=1:
                row['same_team_pair_candidates']=same_clubs;status='IDENTITY_UNRESOLVED'
            else:
                e,s=matches[0];row['espn_event_id']=e['id']
                if state not in ('FINAL','OFF') or e['status']['type']['completed'] is not True:status='AWAITING_BOTH_FINAL'
                else:
                    one=tuple(number(g[k]['score']) for k in ('awayTeam','homeTeam'))
                    two=tuple(number(s[k]['score']) for k in ('away','home'))
                    row.update(nhl_score=one,espn_score=two)
                    status='TWO_SOURCE_FINAL_SCORE_AGREEMENT' if one==two and one[0]!=one[1] else 'SOURCE_DISAGREEMENT'
        except (KeyError,TypeError,ValueError) as exc:status='PROVIDER_SCHEMA_ERROR';row['error']=str(exc)
        row['status']=status;counts[status]+=1;rows.append(row)
    return {'event_count':len(rows),'status_counts':dict(counts),'score_rows':rows,'roster_diagnostics':report,'grade_writes':0}

def ncaa_team_names(side):
    names=side.get('names',{})
    # NCAA display names sometimes omit mascots; only exact full or short strings
    # qualify a possible crosswalk; never fuzzy-match or assume an alias.
    return {norm(v) for v in names.values() if isinstance(v,str) and norm(v)}

def ncaa_compare(candidate,scoreboard):
    event=candidate['event'];n=[]
    for wrapper in scoreboard.get('games',[]):
        g=wrapper.get('game',wrapper)
        a=g.get('away',{});h=g.get('home',{})
        if norm(event['away']) in ncaa_team_names(a) and norm(event['home']) in ncaa_team_names(h):n.append(g)
    if len(n)!=1:return {'status':'NO_UNIQUE_EXACT_NCAA_TEAM_MATCH','candidate_matches':len(n)}
    g=n[0];r={'ncaa_game_id':g.get('gameID'),'ncaa_state':g.get('gameState')}
    if str(g.get('gameState','')).lower() not in ('final','post'):return {**r,'status':'AWAITING_NCAA_FINAL'}
    try:
        expected=(number(event['away_score']),number(event['home_score']))
        actual=(number(g['away']['score']),number(g['home']['score']))
        return {**r,'status':'DISTINCT_PUBLISHER_SCORE_AGREEMENT' if expected==actual else 'SOURCE_DISAGREEMENT','espn_score':expected,'ncaa_score':actual}
    except (KeyError,ValueError,TypeError):return {**r,'status':'PROVIDER_SCHEMA_ERROR'}

def cfb_cross(vault,diag,proof):
    original=json.loads((diag/'rows.json').read_text());proofrows=json.loads((proof/'report.json').read_text())['rows']
    accepted={r['raw_unmatched_index']:r for r in proofrows if r['status']=='EXACT_ARCHIVED_PREGAME_ROW'}
    if len(accepted)!=90:raise ValueError('expected 90 archived original proof rows')
    counts=collections.Counter();out=[];boards={}
    for x in original:
        if x['raw_unmatched_index'] not in accepted:continue
        o=x['original'];p=accepted[x['raw_unmatched_index']]
        raw=(diag/'raw'/(str(o['game_id'])+'.json')).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=x['source_sha256'] or p['prediction_sha256']!=x['prediction_sha256']:raise ValueError('input receipt mismatch')
        if not utc(o['logged_at'])<=utc(p['commit_time_utc'])<utc(p['conservative_cutoff_utc']):raise ValueError('invalid archived timing')
        # College events can occur after UTC midnight; scoreboard date is Eastern
        # and adjacent dates are consulted only when necessary.
        from zoneinfo import ZoneInfo
        day=utc(o['kickoff_utc']).astimezone(ZoneInfo('America/New_York')).date()
        key=day.isoformat()
        if key not in boards:
            try:
                url='https://data.ncaa.com/casablanca/scoreboard/football/fbs/'+day.strftime('%Y/%m/%d')+'/scoreboard.json'
                obj=vault.json(url)
                if not isinstance(obj.get('games'),list):raise ValueError('NCAA games schema')
                boards[key]=(obj,None)
            except Exception as exc:boards[key]=(None,str(exc))
        board,err=boards[key]
        r=ncaa_compare(x,board) if board is not None else {'status':'NCAA_SOURCE_UNAVAILABLE','error':err}
        r.update(raw_unmatched_index=x['raw_unmatched_index'],game_id=o['game_id'],market=o['market'],pregame_proof=True)
        # Score agreement is not player-stat agreement or a canonical ledger match.
        r['player_stat_quorum']='NOT_TESTED' if x['status']=='EXACT_PLAYER_STAT_AVAILABLE' else 'NOT_APPLICABLE'
        counts[r['status']]+=1;out.append(r)
    return {'rows':out,'status_counts':dict(counts),'canonical_membership':'NOT_ESTABLISHED','grade_writes':0,'note':'NCAA and ESPN distinct publishers; feed independence and exact pregame crosswalk remain unverified. No player-stat grades.'}

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--diag',type=Path,required=True);a.add_argument('--proof',type=Path,required=True);a.add_argument('--date',default='2026-12-26');x=a.parse_args()
    x.out.mkdir(parents=True,exist_ok=False);v=Vault(x.out);r={'shadow':True,'production_writes':False}
    for label,fn in [('nhl',lambda:nhl_cross(v,x.date)),('cfb',lambda:cfb_cross(v,x.diag,x.proof))]:
        try:r[label]=fn()
        except Exception as exc:r[label]={'error':str(exc)}
    (x.out/'report.json').write_text(json.dumps(r,indent=2));(x.out/'receipts.json').write_text(json.dumps(v.receipts,indent=2))
    print(json.dumps({k:{a:b for a,b in val.items() if a not in ('rows','score_rows')} if isinstance(val,dict) else val for k,val in r.items()},indent=2))
    if any('error' in r[k] for k in ('nhl','cfb')):raise SystemExit(1)
