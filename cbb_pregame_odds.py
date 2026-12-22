"""Optional, capped, batch-only pregame odds capture. No odds in model features.
Only exact normalized home/away and scheduled start matches; never fuzzy.
"""
import hashlib,json,math,os,re,unicodedata
from datetime import datetime,timedelta,timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from cbb_tipoff_capture import utc,decimal_price_ok
SPORT='basketball_ncaab'
DAILY_LIMIT=4
MONTHLY_LIMIT=100
RESERVE=100
BOOK='draftkings'
ET=ZoneInfo('America/New_York')
def now():return datetime.now(timezone.utc)
def normalized(name):
    s=unicodedata.normalize('NFKD',str(name)).encode('ascii','ignore').decode().casefold()
    return re.sub(r'[^a-z0-9]','',s)
def implied(x):return 1/float(x)
def quote_for(job,forecast,rows,retrieved,source_sha):
    read=utc(retrieved); start=utc(job['start_utc']); cut=utc(job['cutoff_utc']);tip=utc(job['tip_utc'])
    if not start<=read<=cut<tip:return None
    h,a=normalized(forecast['home']),normalized(forecast['away'])
    if not h or not a or h==a:return None
    matches=[]
    for e in rows:
        try:
            if e['sport_key']!=SPORT or normalized(e['home_team'])!=h or normalized(e['away_team'])!=a:continue
            if abs((utc(e['commence_time'])-tip).total_seconds())>900 or utc(e['commence_time'])<=read:continue
            if not e.get('id'):continue
            matches.append(e)
        except (KeyError,TypeError,ValueError):continue
    if len(matches)!=1:return None
    e=matches[0];books=[b for b in e.get('bookmakers',[]) if b.get('key')==BOOK]
    if len(books)!=1:return None
    b=books[0];markets=[m for m in b.get('markets',[]) if m.get('key')=='h2h']
    if len(markets)!=1:return None
    m=markets[0]
    try:
        mq=utc(m['last_update']) # Only market-level observation establishes freshness.
        if mq>read or read-mq>timedelta(minutes=30):return None
        try:q=utc(b['last_update']).isoformat()
        except (KeyError,TypeError,ValueError):q=None
        outcomes=m['outcomes'];pm={}
        if len(outcomes)!=2:return None
        for o in outcomes:
            n=normalized(o['name']);v=o['price']
            if n in pm or not decimal_price_ok(v):return None
            pm[n]=v
        if set(pm)!={h,a}:return None
        hp,ap=pm[h],pm[a];hi,ai=implied(hp),implied(ap)
        return dict(provider='The Odds API',sport_key=SPORT,bookmaker=BOOK,bookmaker_title=b.get('title','DraftKings'),event_id=str(e['id']),game_id=str(job['game_id']),home_team_id=str(job['home_team_id']),away_team_id=str(job['away_team_id']),source_home_team=e['home_team'],source_away_team=e['away_team'],source_event_start_utc=utc(e['commence_time']).isoformat(),retrieved_utc=read.isoformat(),bookmaker_last_update_utc=q,market_last_update_utc=mq.isoformat(),home_ml_decimal=hp,away_ml_decimal=ap,odds_format='decimal',timestamp_semantics='provider_market_observation_not_line_change',p_home_no_vig=hi/(hi+ai),response_sha256=source_sha,match_rule='unique exact normalized oriented team names + <=15min official scheduled start',price_phase='pregame_observed')
    except (KeyError,TypeError,ValueError,OverflowError):return None
def peak_t15(due):
    return any(j['horizon']==15 and utc(j['tip_utc']).astimezone(ET).hour>=18 for j in due)
def permitted(root,t,due):
    month=t.astimezone(timezone.utc).date().isoformat()[:7]
    day=t.astimezone(ET).date()
    entries=sorted(root.glob('*.json'))
    month_entries=[p for p in entries if p.name.startswith(month+'-')]
    if len(month_entries)>=MONTHLY_LIMIT:return False,'monthly_cap'
    try:
        # Ledger filenames are UTC. The daily cap follows Eastern local dates,
        # including at UTC midnight so evening coverage does not get a new budget.
        daily=[p for p in entries if datetime.strptime(p.stem[:15],'%Y-%m-%dT%H%M').replace(tzinfo=timezone.utc).astimezone(ET).date()==day]
        if len(daily)>=DAILY_LIMIT:return False,'daily_cap'
        if len(daily)>=DAILY_LIMIT-1 and not peak_t15(due):return False,'reserved_evening_T15'
        if len(daily)>=DAILY_LIMIT-2 and not any(j['horizon']==15 for j in due):return False,'reserved_T15'
        for p in reversed(month_entries):
            v=json.loads(p.read_text()).get('remaining')
            if v is not None:
                if int(v)<=RESERVE:return False,'quota_reserve'
                break
    except (ValueError,TypeError,KeyError,IndexError):return False,'ledger_invalid'
    return True,'allowed'
def fetch_batch(state,due,emit):
    key=os.getenv('CBB_ODDS_API_KEY','').strip()
    def skip(why):
        emit('ODDS_BATCH_SKIPPED',reason=why,eligible_jobs=len(due))
        return None,why
    if not due:return None,'no_verified_D_I_due'
    if not key:return skip('missing_configured_secret')
    t=now()
    if min(utc(j['cutoff_utc']) for j in due)-t<timedelta(seconds=45):return skip('insufficient_time')
    root=Path(state)/'cbb_checkpoints'/'odds_attempts';root.mkdir(parents=True,exist_ok=True)
    ok,why=permitted(root,t,due)
    if not ok:return skip(why)
    p=root/(t.strftime('%Y-%m-%dT%H%M%S%fZ')+'.json')
    rec=dict(attempt_utc=t.isoformat(),status='attempted',game_keys=sorted(j['key'] for j in due),remaining=None,used=None,cost=None,priority='evening_T15' if peak_t15(due) else 'T15' if any(j['horizon']==15 for j in due) else 'general',odds_format='decimal',bookmakers=[BOOK])
    with p.open('x') as f:json.dump(rec,f,sort_keys=True)
    try:
        params=urlencode(dict(apiKey=key,bookmakers=BOOK,markets='h2h',oddsFormat='decimal',dateFormat='iso'))
        with urlopen(Request('https://api.the-odds-api.com/v4/sports/'+SPORT+'/odds?'+params,headers={'User-Agent':'CBB research capture'}),timeout=4) as resp:
            raw=resp.read();retrieved=now();headers=resp.headers
        for out,header in [('remaining','x-requests-remaining'),('used','x-requests-used'),('cost','x-requests-last')]:
            try:rec[out]=int(headers.get(header))
            except (TypeError,ValueError):pass
        rows=json.loads(raw)
        if not isinstance(rows,list):raise ValueError('invalid slate')
        rec.update(status='retrieved',retrieved_utc=retrieved.isoformat(),response_sha256=hashlib.sha256(raw).hexdigest(),event_count=len(rows))
        return (rows,retrieved.isoformat(),rec['response_sha256']),'batch_retrieved'
    except HTTPError as e:
        rec.update(status='http_error',http_status=e.code)
        if e.code in (401,403,429):rec['remaining']=0
        return None,'http_error'
    except Exception as e:
        rec.update(status='unavailable',error_type=type(e).__name__);return None,'unavailable'
    finally:
        p.write_text(json.dumps(rec,sort_keys=True));emit('ODDS_BATCH',**{k:v for k,v in rec.items() if k!='game_keys'})
