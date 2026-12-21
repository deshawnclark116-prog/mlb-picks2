"""Read-only A/B crossover from immutable first-seen receipts, no current training data."""
import argparse, json, math, statistics, hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from scipy.special import ndtr
from collections import defaultdict

def dt(s):return datetime.fromisoformat(s.replace("Z","+00:00"))
def conf(r):return max(r['ph'],1-r['ph'])
def pdevig(q):
    def imp(o):return 100/(100+o) if o>0 else -o/(100-o)
    h,a=imp(q['home']),imp(q['away'])
    return h/(h+a)
def score(rows, key):
    if not rows:return None
    y=np.asarray([r['actual'] for r in rows]);m=np.asarray([r[key+'_margin'] for r in rows])
    p=np.asarray([r[key+'_prob'] for r in rows]);truth=y>0;win=(p>=.5)==truth
    x=np.column_stack((np.ones(len(y)),m));coef=np.linalg.lstsq(x,y,rcond=None)[0]
    pr=np.clip(p,1e-9,1-1e-9);mk=[r for r in rows if r.get('market_ph') is not None]
    d=[r for r in mk if (r[key+'_prob']>=.5)!=(r['market_ph']>=.5)]
    return dict(n=len(rows),wins=int(win.sum()),accuracy=float(win.mean()),brier=float(np.mean((p-truth)**2)),
        logloss=float(np.mean(-np.where(truth,np.log(pr),np.log1p(-pr)))),margin_mae=float(np.abs(m-y).mean()),
        slope=float(coef[1]),intercept=float(coef[0]),market_n=len(mk),disagree_n=len(d),
        disagree_model_wins=sum((r[key+'_prob']>=.5)==(r['actual']>0) for r in d),
        disagree_market_wins=sum((r['market_ph']>=.5)==(r['actual']>0) for r in d))
def date(r):return dt(r['tip']).astimezone(ZoneInfo('America/New_York')).date().isoformat()
def cluster_ci(rows,key='B',ref='A',seed=20261221):
    if not rows:return None
    groups=defaultdict(list)
    for r in rows:
        y=r['actual']>0
        groups[date(r)].append(((r[key+'_prob']-y)**2-(r[ref+'_prob']-y)**2,int((r[key+'_prob']>=.5)==y)-int((r[ref+'_prob']>=.5)==y)))
    a=np.array([np.sum(x,axis=0) for x in groups.values()]);n=np.array([len(x) for x in groups.values()])
    rng=np.random.default_rng(seed);ix=rng.integers(0,len(n),(5000,len(n)));b=a[ix].sum(axis=1)/n[ix].sum(axis=1)[:,None]
    return dict(clusters=len(n),brier_delta=list(np.quantile(b[:,0],[.025,.975])),accuracy_delta=list(np.quantile(b[:,1],[.025,.975])))
def add_b(rows,min_train=80):
    # One fold per UTC first-seen day. Train on actual grades available strictly
    # before the earliest first-seen timestamp of ANY evaluated game that day.
    groups=defaultdict(list)
    for r in rows:groups[dt(r['first_seen']).date()].append(r)
    folds=[]
    for day,group in sorted(groups.items()):
        cutoff=min(dt(r['first_seen']) for r in group)
        train=[r for r in rows if not r['neutral'] and dt(r['graded_at'])<cutoff and dt(r['first_seen'])<cutoff]
        if len(train)>=min_train:
            x=np.column_stack((np.ones(len(train)),[r['margin'] for r in train]))
            a,b=np.linalg.lstsq(x,[r['actual'] for r in train],rcond=None)[0];a,b=float(a),float(b)
        else:a,b=0.,1.
        folds.append(dict(day=str(day),cutoff=cutoff.isoformat(),train=len(train),a=a,b=b,active=len(train)>=min_train))
        for r in group:
            r['A_margin'],r['A_prob']=r['margin'],r['ph']
            r['B_active']=not r['neutral'] and len(train)>=min_train
            r['B_margin']=a+b*r['margin'] if r['B_active'] else r['margin']
            r['B_prob']=float(ndtr(r['B_margin']/r['sd'])) if r['B_active'] else r['ph']
    return folds

def run(rows, quotes):
    assert len(rows)==878==len(set(r['id'] for r in rows))
    assert sum(0.5<=conf(r)<.7 for r in rows)==318
    assert sum(not r['neutral'] and conf(r)<.7 for r in rows)==251
    ix={q['id']:q for q in quotes};assert len(ix)==len(quotes)==878
    for r in rows:
        q=ix[r['id']];p=(q.get('price') or {}).get('phases',{}).get('close')
        r['market_ph']=pdevig(p) if p else None
    folds=add_b(rows)
    groups={'all':rows,'all_nonneutral':[r for r in rows if not r['neutral']],
       'frozen_318':[r for r in rows if conf(r)<.7],'frozen_251_nonneutral':[r for r in rows if not r['neutral'] and conf(r)<.7],
       'market_balanced_nonneutral':[r for r in rows if not r['neutral'] and r['market_ph'] is not None and max(r['market_ph'],1-r['market_ph'])<=.65],
       'active_frozen_251':[r for r in rows if r['B_active'] and conf(r)<.7],
       'active_nonneutral':[r for r in rows if r['B_active']]}
    metrics={k:{'A':score(a,'A'),'B':score(a,'B'),'B_minus_A_day_bootstrap':cluster_ci(a),'B_active':sum(r['B_active'] for r in a)} for k,a in groups.items()}
    # Market close moneyline probability gap, NOT sportsbook spread gap.
    d=[r for r in groups['frozen_318'] if r['market_ph'] is not None and (r['ph']>=.5)!=(r['market_ph']>=.5)]
    d.sort(key=lambda r:(-abs(r['ph']-r['market_ph']),r['id']))
    top=[]
    for r in d[:20]:
        home=r['home_off'] or {};away=r['away_off'] or {}
        top.append(dict(id=r['id'],home=r['home'],away=r['away'],tip=r['tip'],neutral=r['neutral'],
            model_ph=r['ph'],market_ph=r['market_ph'],gap=abs(r['ph']-r['market_ph']),model_margin=r['margin'],actual_margin=r['actual'],
            model_won=(r['ph']>=.5)==(r['actual']>0),home_prior=r['home_prior'],away_prior=r['away_prior'],pace=r['pace'],
            home_recent_raw_net=home.get('recent_3_game_raw_net_rating'),away_recent_raw_net=away.get('recent_3_game_raw_net_rating'),
            home_efg_proxy=home.get('shooting_efficiency_vs_defensive_allowance_proxy_pct_points'),away_efg_proxy=away.get('shooting_efficiency_vs_defensive_allowance_proxy_pct_points'),
            verified_injury_data=r['injury_verified'],confirmed_lineup=r['confirmed_lineup'],quote_at_receipt_present=r['market_present'],receipt_sha=r['receipt_sha']))
    return dict(status='A_B_EXECUTED_C_D_PENDING',scope='Retrospective archived T24 A/B, fixed cohorts; nonneutral only calibration; neutral original unchanged; no market input',
        min_training=80,folds=folds,metrics=metrics,market_disagreements_318=len(d),top20_probability_disagreements=top,
        limitations=['Original receipts and verified-grade receipt hashes matched. The first insufficient-data folds use A unchanged, separately reported as inactive.','Date-cluster percentile intervals descriptive; archive repeatedly inspected.','Price artifact contains closing moneylines, not spreads; market balanced means no-vig favorite <=65%, not spread <=6.5.','Unverified injury/lineup data are missing evidence, not confirmed causes. Top 20 ranks probability gap, not spread gap.'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--quotes',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    rows=[json.loads(l) for l in Path(a.archive).read_text().splitlines()];q=json.loads(Path(a.quotes).read_text());result=run(rows,q)
    result['inputs_sha256']={k:hashlib.sha256(Path(v).read_bytes()).hexdigest() for k,v in [('archive',a.archive),('quotes',a.quotes)]}
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'folds':result['folds'],'metrics':result['metrics'],'top20':{'n':len(result['top20_probability_disagreements']),'wins':sum(x['model_won'] for x in result['top20_probability_disagreements'])}},indent=2))
