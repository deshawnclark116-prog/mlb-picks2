"""Optional, capped, batch-only pregame odds capture. No odds in model features.
Only exact normalized home/away and scheduled start matches; never fuzzy.
"""
import hashlib,json,math,os,re,unicodedata
from datetime import datetime,timedelta,timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from cbb_tipoff_capture import utc,price_ok
SPORT='basketball_ncaab'
DAILY_LIMIT=4
MONTHLY_LIMIT=100
RESERVE=100
BOOK='draftkings'
def now():return datetime.now(timezone.utc)
def normalized(name):
    s=unicodedata.normalize('NFKD',str(name)).encode('ascii','ignore').decode().casefold()
    return re.sub(r'[^a-z0-9]','',s)
def implied(x):return -x/(-x+100) if x<0 else 100/(x+100)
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
        q=utc(b['last_update']);mq=utc(m['last_update']) if m.get('last_update') else None
        if not q<=read or read-q>timedelta(minutes=30):return None
        if mq is not None and (mq>read or read-mq>timedelta(minutes=30)):return None
        outcomes=m['outcomes'];pm={}
        if len(outcomes)!=2:return None
        for o in outcomes:
            n=normalized(o['name']);v=o['price']
            if n in pm or not price_ok(v) or isinstance(v,bool) or not float(v).is_integer():return None
            pm[n]=int(v)
        if set(pm)!={h,a}:return None
        hp,ap=pm[h],pm[a];hi,ai=implied(hp),implied(ap)
        return dict(provider='The Odds API',sport_key=SPORT,bookmaker=BOOK,bookmaker_title=b.get('title','DraftKings'),event_id=str(e['id']),game_id=str(job['game_id']),home_team_id=str(job['home_team_id']),away_team_id=str(job['away_team_id']),source_home_team=e['home_team'],source_away_team=e['away_team'],source_event_start_utc=utc(e['commence_time']).isoformat(),retrieved_utc=read.isoformat(),bookmaker_last_update_utc=q.isoformat(),market_last_update_utc=mq.isoformat() if mq else None,home_ml_american=hp,away_ml_american=ap,p_home_no_vig=hi/(hi+ai),response_sha256=source_sha,match_rule='unique exact normalized oriented team names + <=15min official scheduled start',price_phase='pregame_observed')
    except (KeyError,TypeError,ValueError,OverflowError):return None
def permitted(root,t):
    day=t.date().isoformat();month=day[:7]
    entries=sorted(root.glob(month+'-*.json'))
    if len(entries)>=MONTHLY_LIMIT:return False,'monthly_cap'
    if sum(p.name.startswith(day+'T') for p in entries)>=DAILY_LIMIT:return False,'daily_cap'
    # Last reported remaining quota is a conservative stop for the remainder of the month.
    for p in (entries[-1:] if entries else []):
        try:
            v=json.loads(p.read_text()).get('remaining')
            if v is not None and int(v)<=RESERVE:return False,'quota_reserve'
        except (ValueError,TypeError):return False,'ledger_invalid'
    return True,'allowed'
def fetch_batch(state,due,emit):
    key=os.getenv('CBB_ODDS_API_KEY','').strip()
    if not key:return None
    if not due:return None
    t=now()
    if min(utc(j['cutoff_utc']) for j in due)-t<timedelta(seconds=45):return None
    root=Path(state)/'cbb_checkpoints'/'odds_attempts';root.mkdir(parents=True,exist_ok=True)
    ok,why=permitted(root,t)
    if not ok:emit('ODDS_BATCH_SKIPPED',reason=why);return None
    p=root/(t.strftime('%Y-%m-%dT%H%M%S%fZ')+'.json')
    rec=dict(attempt_utc=t.isoformat(),status='attempted',game_keys=sorted(j['key'] for j in due),remaining=None,used=None,cost=None)
    # Reserve once before requesting; no retry or automatic plan change.
    with p.open('x') as f:json.dump(rec,f,sort_keys=True)
    try:
        params=urlencode(dict(apiKey=key,regions='us',markets='h2h',oddsFormat='american',dateFormat='iso'))
        with urlopen(Request('https://api.the-odds-api.com/v4/sports/'+SPORT+'/odds?'+params,headers={'User-Agent':'CBB research capture'}),timeout=4) as resp:
            raw=resp.read();retrieved=now();headers=resp.headers
        for out,header in [('remaining','x-requests-remaining'),('used','x-requests-used'),('cost','x-requests-last')]:
            try:rec[out]=int(headers.get(header))
            except (TypeError,ValueError):pass
        rows=json.loads(raw)
        if not isinstance(rows,list):raise ValueError('invalid slate')
        rec.update(status='retrieved',retrieved_utc=retrieved.isoformat(),response_sha256=hashlib.sha256(raw).hexdigest(),event_count=len(rows))
        return rows,retrieved.isoformat(),rec['response_sha256']
    except HTTPError as e:
        rec.update(status='http_error',http_status=e.code)
        if e.code in (401,403,429):rec['remaining']=0
        return None
    except Exception as e:
        rec.update(status='unavailable',error_type=type(e).__name__);return None
    finally:
        p.write_text(json.dumps(rec,sort_keys=True));emit('ODDS_BATCH',**{k:v for k,v in rec.items() if k!='game_keys'})
