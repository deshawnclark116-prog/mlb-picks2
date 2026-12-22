"""Research-only event-time checkpoint contract. Not a live worker.
No changes to existing T24/T90 receipts or serving model.
A worker feeds a fresh authoritative schedule and independent capture payloads.
"""
from datetime import datetime,timedelta,timezone
from pathlib import Path
import hashlib,json,os,re,tempfile,math

HORIZONS=(120,60,15)
LEAD_MINUTES=8
ACCEPT_MINUTES=5

def utc(value):
    d=datetime.fromisoformat(str(value).replace('Z','+00:00'))
    if d.tzinfo is None:raise ValueError('timezone required')
    return d.astimezone(timezone.utc)

def now_timestamp(d):
    if d.tzinfo is None:raise ValueError('timezone required')
    return d.astimezone(timezone.utc).isoformat()

def schedule_jobs(events,now):
    """Tasks are keyed by (game, official tip, horizon); revised tips never
    overwrite earlier tasks/receipts. Missing/cancelled events are not predictions."""
    now=utc(now);jobs={}
    for e in events:
        if e['status']!='scheduled':continue
        gid=str(e['game_id'])
        if not re.fullmatch(r'[A-Za-z0-9_-]+',gid):raise ValueError('unsafe game id')
        tip=utc(e['tip_utc'])
        for h in HORIZONS:
            cutoff=tip-timedelta(minutes=h)
            begin=cutoff-timedelta(minutes=LEAD_MINUTES)
            key=f'{gid}__{tip.strftime("%Y%m%dT%H%M%SZ")}__T{h}'
            job=dict(key=key,game_id=gid,tip_utc=tip.isoformat(),horizon=h,
                home_team_id=str(e['home_team_id']),away_team_id=str(e['away_team_id']),
                start_utc=begin.isoformat(),cutoff_utc=cutoff.isoformat(),
                status='future' if now<begin else ('due' if now<=cutoff else 'missed'))
            if key in jobs and jobs[key]!=job:raise ValueError('conflicting event identity')
            jobs[key]=job
    return sorted(jobs.values(),key=lambda j:(j['cutoff_utc'],j['key']))

def price_ok(p):
    try:v=float(p)
    except (ValueError,TypeError):return False
    return math.isfinite(v) and abs(v)>=100

def decimal_price_ok(p):
    try:return not isinstance(p,bool) and isinstance(p,(int,float)) and math.isfinite(p) and p>1
    except (ValueError,TypeError,OverflowError):return False

def certify(job,payload,now):
    """Requires independently timestamped, pre-cutoff capture. A missing quote
    never invalidates a forecast, but is explicitly ineligible for value/CLV analysis.
    """
    capture=utc(now);cutoff=utc(job['cutoff_utc']);start=utc(job['start_utc'])
    if not cutoff-timedelta(minutes=ACCEPT_MINUTES)<=capture<=cutoff:
        raise ValueError('outside strict checkpoint capture window')
    forecast=payload['forecast']
    for k in ('game_id','home_team_id','away_team_id'):
        if str(forecast[k])!=str(job[k]):raise ValueError('forecast event mismatch')
    if utc(forecast['tip_utc'])!=utc(job['tip_utc']):raise ValueError('revised tip mismatch')
    model=utc(payload['model_generated_utc'])
    retrieved=utc(payload['input_retrieved_utc'])
    if not start<=retrieved<=model<=capture:raise ValueError('stale or post-cutoff input/model')
    if forecast['model_version']!='CBB_HYBRID_V1':raise ValueError('unexpected champion')
    p=float(forecast['p_home_win']);m=float(forecast['projected_home_margin'])
    if not 0<=p<=1 or not math.isfinite(m):raise ValueError('invalid forecast')
    quote=payload.get('quote')
    quote_status='missing'
    if quote:
        try:
            qread=utc(quote['retrieved_utc']);qtip=utc(quote['source_event_start_utc'])
            ok=(bool(quote['provider']) and bool(quote['bookmaker']) and bool(quote['event_id'])
                and str(quote['game_id'])==str(job['game_id'])
                and start<=qread<=capture and abs((qtip-utc(job['tip_utc'])).total_seconds())<=900)
            if quote.get('provider')=='The Odds API':
                mq=utc(quote['market_last_update_utc'])
                hp,ap=quote['home_ml_decimal'],quote['away_ml_decimal']
                ok=ok and qread<=model and qread<qtip and mq<=qread and qread-mq<=timedelta(minutes=30) and quote.get('odds_format')=='decimal' and decimal_price_ok(hp) and decimal_price_ok(ap) and quote.get('sport_key')=='basketball_ncaab' and quote.get('bookmaker')=='draftkings' and quote.get('price_phase')=='pregame_observed' and all(str(quote[k])==str(job[k]) for k in ('home_team_id','away_team_id')) and bool(re.fullmatch(r'[0-9a-f]{64}',str(quote.get('response_sha256',''))))
                if ok:ok=abs(float(quote['p_home_no_vig'])-(1/hp)/(1/hp+1/ap))<1e-12
            else:
                qtime=utc(quote['bookmaker_last_update_utc'])
                ok=ok and price_ok(quote['home_ml_american']) and price_ok(quote['away_ml_american']) and qtime<=qread and qread-qtime<=timedelta(minutes=30)
        except (KeyError,TypeError,ValueError):ok=False
        quote_status='matched_two_way' if ok else 'invalid_or_stale'
    row=dict(schema='cbb_checkpoint_shadow_v1',job=job,first_seen_utc=capture.isoformat(),
             model_generated_utc=model.isoformat(),input_retrieved_utc=retrieved.isoformat(),
             forecast=forecast,quote=quote if quote_status=='matched_two_way' else None,
             odds_status=quote_status,eligible_for_market_evaluation=quote_status=='matched_two_way',
             research_only=True)
    if 'odds_capture_reason' in payload:row['odds_capture_reason']=payload['odds_capture_reason']
    row['receipt_sha256']=hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return row

def append_receipt(root,row):
    """Atomic exclusive link: completed JSON becomes visible all at once;
    retries will never overwrite original bytes."""
    key=row['job']['key']
    if not re.fullmatch(r'[A-Za-z0-9_-]+',key):raise ValueError('unsafe job key')
    root=Path(root);root.mkdir(parents=True,exist_ok=True);path=root/(key+'.json')
    fd,tmp=tempfile.mkstemp(dir=root,prefix='.pending_')
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(row,f,sort_keys=True,allow_nan=False);f.flush();os.fsync(f.fileno())
        try:os.link(tmp,path);return 'created'
        except FileExistsError:
            old=json.loads(path.read_text())
            original=old.pop('receipt_sha256',None)
            expected=hashlib.sha256(json.dumps(old,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
            if original!=expected or old['job']['key']!=key:raise ValueError('existing receipt invalid')
            return 'unchanged_existing'
    finally:os.unlink(tmp)

