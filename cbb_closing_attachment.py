"""Postgame benchmark sidecar. Never modifies/retimestamps forecast receipts."""
import argparse, hashlib, json, math, os, re, tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.request import Request, urlopen

UTC=timezone.utc
def now(): return datetime.now(UTC)
def dt(x):
    t=datetime.fromisoformat(str(x).replace('Z','+00:00'))
    if t.tzinfo is None: raise ValueError('naive timestamp')
    return t.astimezone(UTC)
def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def checked(row):
    x=dict(row); h=x.pop('receipt_sha256')
    if h!=digest(x): raise ValueError('receipt hash mismatch')
    return row
def read(path): return checked(json.loads(path.read_text()))
def parent_ok(r):
    checked(r); j=r['job']; f=r['forecast']
    tip,cut,cap,gen,inp,start=map(dt,(j['tip_utc'],j['cutoff_utc'],r['first_seen_utc'],r['model_generated_utc'],r['input_retrieved_utc'],j['start_utc']))
    if not start<=inp<=gen<=cap<=cut<tip or cut-cap>timedelta(minutes=5): raise ValueError('parent timestamps')
    if tip-cut!=timedelta(minutes=j['horizon']) or j['horizon'] not in (120,60,15): raise ValueError('bad horizon')
    if any(str(j[k])!=str(f[k]) for k in ('game_id','home_team_id','away_team_id')) or dt(f['tip_utc'])!=tip: raise ValueError('parent identity')
    if not re.fullmatch(r'\d+',str(j['game_id'])): raise ValueError('bad game id')
    if j['key']!=event_key(j)+'__T'+str(j['horizon']): raise ValueError('bad key')
    if f['model_version']!='CBB_HYBRID_V1': raise ValueError('wrong model')
    return r
def event_key(j): return str(j['game_id'])+'__'+dt(j['tip_utc']).strftime('%Y%m%dT%H%M%SZ')
def get(url):
    with urlopen(Request(url,headers={'User-Agent':'CBB public archival research'}),timeout=12) as r: b=r.read()
    return json.loads(b),now().isoformat(),hashlib.sha256(b).hexdigest()
def summary_url(gid): return 'https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/summary?event='+gid
def odds_url(gid): return f'https://sports.core.api.espn.com/v2/sports/basketball/leagues/mens-college-basketball/events/{gid}/competitions/{gid}/odds'
def moneyline(v):
    if isinstance(v,dict):
        for k in ('american','americanOdds','displayValue','value'):
            if k in v:
                n=moneyline(v[k])
                if n is not None:return n
        return None
    try:
        if str(v).upper() in ('EVEN','EV','EVS'):return 100
        n=float(v)
    except (ValueError,TypeError):return None
    return int(n) if math.isfinite(n) and n.is_integer() and 100<=abs(n)<=1000000 else None
def phase_line(item,side,phase):
    team=item.get(side+'TeamOdds') or {}
    for v in (team.get(phase), (item.get(phase) or {}).get(side+'TeamOdds'), (item.get(phase) or {}).get(side)):
        if isinstance(v,dict):
            for k in ('moneyLine','moneyline','moneyLineOdds'):
                n=moneyline(v.get(k))
                if n is not None:return n
    for k in ('moneyLine','moneyline'):
        v=team.get(k)
        if isinstance(v,dict):
            n=moneyline(v.get(phase))
            if n is not None:return n
    return None
def parse_close(payload,j):
    matches=[]
    for item in payload.get('items') or []:
        p=item.get('provider') or {}
        if re.sub('[^a-z]','',str(p.get('name','')).lower())!='draftkings' or not p.get('id'):continue
        valid=True
        for side in ('home','away'):
            t=(item.get(side+'TeamOdds') or {}).get('team') or {}
            tid=t.get('id'); m=re.search(r'/teams/(\d+)(?:[/?]|$)',str(t.get('$ref','')))
            if not tid and m:tid=m.group(1)
            if str(tid)!=str(j[side+'_team_id']):valid=False
        h,a=(phase_line(item,s,'close') for s in ('home','away'))
        if valid and h is not None and a is not None:matches.append(dict(bookmaker=p['name'],bookmaker_id=str(p['id']),home_ml_american=h,away_ml_american=a))
    if not matches or any(m!=matches[0] for m in matches): return None
    return matches[0]
def parse_final(summary,j):
    hdr=summary.get('header') or {}
    comps=hdr.get('competitions') or []
    if str(hdr.get('id'))!=str(j['game_id']) or len(comps)!=1: raise ValueError('summary event mismatch')
    c=comps[0]
    if str(c.get('id'))!=str(j['game_id']) or dt(c['date'])!=dt(j['tip_utc']):raise ValueError('summary tip mismatch')
    t=(c.get('status') or {}).get('type') or {}
    if not (t.get('completed') is True and t.get('state')=='post' and t.get('name')=='STATUS_FINAL'):return None
    scores={}
    for team in c.get('competitors') or []:
        side=team.get('homeAway')
        tid=str((team.get('team') or {}).get('id',team.get('id')))
        if side not in ('home','away') or side in scores or tid!=str(j[side+'_team_id']):raise ValueError('summary team mismatch')
        scores[side]=int(team['score'])
    if set(scores)!=set(('home','away')) or min(scores.values())<0 or scores['home']==scores['away']:raise ValueError('invalid final score')
    return scores
def implied(x):return -x/(-x+100) if x<0 else 100/(x+100)
def attachment(j,parents,summary,odds,observed,summary_sha,odds_sha):
    scores=parse_final(summary,j)
    if scores is None:return None,'not_final'
    q=parse_close(odds,j)
    if q is None:return None,'no_verified_explicit_close'
    h,a=implied(q['home_ml_american']),implied(q['away_ml_american'])
    if not all(parent_ok(r)['job']['game_id']==j['game_id'] and event_key(r['job'])==event_key(j) and all(str(r['job'][k])==str(j[k]) for k in ('home_team_id','away_team_id')) for r in parents):raise ValueError('parent event mismatch')
    if dt(observed)<=dt(j['tip_utc']):raise ValueError('postgame observation required')
    out=dict(schema='cbb_explicit_closing_benchmark_v1',research_only=True,event_key=event_key(j),game_id=j['game_id'],tip_utc=j['tip_utc'],home_team_id=j['home_team_id'],away_team_id=j['away_team_id'],parent_receipt_sha256=sorted(r['receipt_sha256'] for r in parents),provider='ESPN core public event odds',**q,source_phase='explicit_close',provider_quote_timestamp_utc=None,retrieved_utc=observed,summary_source=summary_url(j['game_id']),odds_source=odds_url(j['game_id']),summary_response_sha256=summary_sha,odds_response_sha256=odds_sha,p_home_no_vig=h/(h+a),final_home_score=scores['home'],final_away_score=scores['away'],closing_benchmark_eligible=True,prediction_time_eligible=False,clv_eligible=False)
    out['receipt_sha256']=digest(out);return out,'matched'
def append(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.pending_')
    try:
        with os.fdopen(fd,'w') as f:json.dump(obj,f,sort_keys=True,allow_nan=False);f.flush();os.fsync(f.fileno())
        try:os.link(tmp,path);return 'created'
        except FileExistsError:read(path);return 'existing'
    finally:os.unlink(tmp)
def fetch_group(key,parents,out):
    j=parents[0]['job'];path=out/(key+'.json')
    if path.exists():read(path);return key,'existing'
    if now()<dt(j['tip_utc']):return key,'not_started'
    try:
        summary,final_seen,sh=get(summary_url(j['game_id']))
        scores=parse_final(summary,j)
        if scores is None:return key,'not_final'
        # A result receipt is independent of the presence of a closing quote.
        result=dict(schema='cbb_final_result_v1',event_key=key,game_id=j['game_id'],tip_utc=j['tip_utc'],home_team_id=j['home_team_id'],away_team_id=j['away_team_id'],parent_receipt_sha256=sorted(r['receipt_sha256'] for r in parents),final_home_score=scores['home'],final_away_score=scores['away'],retrieved_utc=final_seen,summary_source=summary_url(j['game_id']),summary_response_sha256=sh)
        result['receipt_sha256']=digest(result);append(out.parent/'finals'/(key+'.json'),result)
        odds,observed,oh=get(odds_url(j['game_id']))
        row,status=attachment(j,parents,summary,odds,observed,sh,oh)
        if row:status=append(path,row)
        return key,status
    except Exception as e:return key,'rejected_'+type(e).__name__+':'+str(e)[:100]
def report(groups,root,shadowdir):
    counts=Counter();event_coverage=Counter();quote_coverage=Counter();rows=defaultdict(list);clv=defaultdict(list)
    for key,parents in groups.items():
        path=root/(key+'.json');result_path=root.parent/'finals'/(key+'.json')
        q=read(path) if path.exists() else None
        result=q or (read(result_path) if result_path.exists() else None)
        # All eligible parents, including unanswered future games: missing
        # quote reasons are a coverage metric, not a result-dependent filter.
        for r in parents:
            tag=r['forecast'].get('checkpoint_scope') or {}
            if tag.get('di_graph_training_edge_eligible') is True:
                h=r['job']['horizon'];reason=r.get('odds_capture_reason','legacy_no_reason')
                quote_coverage[f'T{h}:eligible_parents']+=1
                quote_coverage[f'T{h}:reason:{reason}']+=1
                if r.get('eligible_for_market_evaluation') is True:quote_coverage[f'T{h}:matched']+=1
        if result is None:continue
        scopes={(r['forecast'].get('checkpoint_scope') or {}).get('di_graph_training_edge_eligible') for r in parents}-{None}
        scope='D_I' if scopes=={True} else 'non_D_I' if scopes=={False} else 'unverified_or_conflicting'
        event_coverage[scope+'_finals']+=1
        if scope=='unverified_or_conflicting':
            tags=[r['forecast'].get('checkpoint_scope') for r in parents]
            detail='legacy_no_membership_metadata' if not any(tags) else 'conflicting_membership' if scopes=={True,False} else 'current_membership_unresolved'
            event_coverage[detail+'_finals']+=1
            event_coverage[detail+('_with_close' if q else '_without_close')]+=1
        if q:event_coverage[scope+'_with_close']+=1
        else:event_coverage[scope+'_without_close']+=1
        for r in parents:
            j=r['job'];scope=r['forecast'].get('checkpoint_scope') or {}
            if r['receipt_sha256'] not in result['parent_receipt_sha256']:counts['unlinked_parent']+=1;continue
            if q:counts['closing_attached_parents']+=1
            if scope.get('di_graph_training_edge_eligible') is not True:counts['scope_not_verified_D_I']+=1;continue
            counts['D_I_final_parents']+=1
            if q:counts['D_I_closing_attached']+=1
            s=shadowdir/(j['key']+'.json')
            if not s.exists():counts['missing_shadow']+=1;continue
            ss=read(s)
            if ss['parent_receipt_sha256']!=r['receipt_sha256'] or ss['job']!=j or ss.get('source_provenance')!=r['forecast'].get('checkpoint_source_provenance') or ss.get('input_retrieved_utc')!=r['input_retrieved_utc'] or not dt(r['first_seen_utc'])<=dt(ss['model_generated_utc'])<=dt(ss['first_seen_utc'])<=dt(j['cutoff_utc']):counts['shadow_mismatch']+=1;continue
            models={k:float(v['p_home_win']) for k,v in ss['models'].items()}
            if set(models)!= {'Original_Hybrid_V1','R2','R4','R4_net','G_raw_Elo50'} or not all(0<=p<=1 for p in models.values()):continue
            y=int(result['final_home_score']>result['final_away_score'])
            h=j['horizon']
            rows[(h,'outcome_only','all_D_I')].append((models,y))
            if (models['R4']>=.5)!=(models['G_raw_Elo50']>=.5):rows[(h,'outcome_only','R4_vs_Elo_disagreement')].append((models,y))
            entry=r.get('quote') or {};pre=None
            if r.get('eligible_for_market_evaluation') is True and r.get('odds_status')=='matched_two_way' and entry.get('provider')=='The Odds API' and entry.get('bookmaker')=='draftkings':
                try:
                    hp,ap=float(entry['home_ml_decimal']),float(entry['away_ml_decimal'])
                    quote_read=dt(entry['retrieved_utc']);mq=dt(entry['market_last_update_utc'])
                    if entry.get('odds_format')=='decimal' and hp>1 and ap>1 and math.isfinite(hp) and math.isfinite(ap) and mq<=quote_read<=dt(r['model_generated_utc']) and quote_read-mq<=timedelta(minutes=30):pre=(1/hp)/(1/hp+1/ap)
                except (KeyError,ValueError,TypeError,ZeroDivisionError):pass
            for phase,market in [('closing',q['p_home_no_vig'] if q else None),('prediction_time',pre)]:
                if market is None:continue
                gap=abs(models['R4']-market);m=dict(models,market=market)
                buckets=['all_D_I', 'gap_lt_10pp' if gap<.10 else 'gap_ge_10pp']
                if gap>=.15:buckets+=['gap_ge_15pp']
                if max(market,1-market)<=.65:
                    buckets+=['market_competitive','competitive_gap_lt_10pp' if gap<.10 else 'competitive_gap_ge_10pp']
                    if gap>=.15:buckets+=['competitive_gap_ge_15pp']
                for b in buckets:rows[(h,phase,b)].append((m,y))
            # Same-book probability movement, not proof of realized wagering edge.
            if pre is not None and q and re.sub('[^a-z]','',str(q['bookmaker']).lower())=='draftkings':
                for k,p in models.items():clv[(h,k)].append((q['p_home_no_vig']-pre)*(1 if p>=.5 else -1))
    metrics={}
    for (h,phase,b),pairs in rows.items():
        m={}
        for k in pairs[0][0]:
            pp=[(r[k],y) for r,y in pairs];n=len(pp)
            m[k]=dict(n=n,wins=sum((p>=.5)==bool(y) for p,y in pp),brier=sum((p-y)**2 for p,y in pp)/n,logloss=-sum(math.log(max(1e-15,p if y else 1-p)) for p,y in pp)/n)
        metrics[f'T{h}:{phase}:{b}']=m
    return dict(coverage=dict(counts),unique_final_game_closing_coverage=dict(event_coverage),prediction_time_quote_coverage=dict(quote_coverage),paired_metrics=metrics,same_book_no_vig_closing_movement={f'T{h}:{k}':dict(n=len(v),mean_probability_points=100*sum(v)/len(v)) for (h,k),v in clv.items()})
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoints',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    groups=defaultdict(list);invalid=0
    for path in sorted((a.checkpoints/'receipts').glob('*.json')):
        try:r=parent_ok(read(path));groups[event_key(r['job'])].append(r)
        except Exception:invalid+=1
    # Retry missing finals during the first seven days; report older coverage rather than silently dropping them.
    recent=[(k,v) for k,v in groups.items() if now()-dt(v[0]['job']['tip_utc'])<=timedelta(days=7)]
    with ThreadPoolExecutor(max_workers=6) as pool:statuses=list(pool.map(lambda kv:fetch_group(*kv,a.out),recent))
    doc=dict(as_of=now().isoformat(),parent_count=sum(map(len,groups.values())),invalid_parents=invalid,event_count=len(groups),statuses=dict(Counter(s for _,s in statuses)),status_by_event=dict(statuses),**report(groups,a.out,a.checkpoints/'shadow_receipts'))
    a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(doc,indent=2,sort_keys=True));print(json.dumps(doc,sort_keys=True))
if __name__=='__main__':main()

