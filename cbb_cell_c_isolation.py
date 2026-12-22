"""Predeclared research-only Cell C component experiment, no router or serving changes."""
import argparse,hashlib,json
from pathlib import Path
from datetime import timedelta
from collections import defaultdict
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.optimize import minimize_scalar
import cbb_crossover_cd as cd
from cbb_crossover_ab import score,cluster_ci,conf,dt
import cbb_game_engine_v0 as eng
import cbb_neutral_challenger as ns
import cbb_probability_stress as ps

HCA=3.0
SD_NEUTRAL=13.515665368326685
MANIFEST_SHA='0d0e909ce3b33f92c565f8761ce3caada1aabbeb42e592fc5e338ff9dcd9ccfa'
QUARANTINE={'401920859','401917570','401919213','401928625'}
CELLS=['A','B','C35','C1carry','C1reset','C2','C3','C4','C5','D']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_manifest(path):
    assert sha(path)==MANIFEST_SHA, 'frozen grade timestamps altered'
    return json.loads(Path(path).read_text())
def as_margin(prob,sd):
    return float(sd*ndtri(np.clip(prob,1e-8,1-1e-8)))
def ridge_neutral(model,x):
    return float(ns.symmetric_predict(model,cd.neutral_x(x))[0,0])
def blended_neutral(rm,ep,sd):
    return as_margin(.5*ndtr(rm/sd)+.5*ep,sd)
def prob(p,sd):return float(ndtr(p/sd))
def assign(r,key,m,p=None):
    r[key+'_margin']=float(m);r[key+'_prob']=prob(m,r['sd']) if p is None else float(p)

def reset_elo(completed,queries):
    """Exact Cell C Elo update rule, but season-2027 starts at 1500 for every team."""
    groups=defaultdict(list)
    for r in completed:
        if int(r['season'])==2027:groups[cd.day(r)].append(r)
    groups=sorted(groups.items());i=0;ratings={}
    for row in sorted(queries,key=lambda r:(dt(r['first_seen']),r['id'])):
        cut=dt(row['first_seen']).date()-timedelta(days=1)
        while i<len(groups) and groups[i][0]<cut:
            changes=defaultdict(float)
            for r in groups[i][1]:
                h,a=r['home_team_id'],r['away_team_id']
                diff=ratings.get(h,1500)-ratings.get(a,1500)+(0 if r['neutral_site'] else ps.ELO_HOME_ADVANTAGE)
                p=1/(1+10**(-diff/400))
                delta=ps.ELO_K*(float(r['y'][0]>0)-p)
                changes[h]+=delta;changes[a]-=delta
            for t,d in changes.items():ratings[t]=ratings.get(t,1500)+d
            i+=1
        d=ratings.get(row['home_id'],1500)-ratings.get(row['away_id'],1500)
        yield row['id'],1/(1+10**(-d/400))

def fit_scale(z,y):
    """Positive probit multiplier, optimized Brier only on training labels.
    Scaling changes probabilities, not the ranking/sign or projected margins."""
    z=np.asarray(z,dtype=float);y=np.asarray(y,dtype=float)
    if len(z)==0:raise ValueError('no scale-training rows')
    f=lambda s:float(np.mean((ndtr(s*z)-y)**2))
    fit=minimize_scalar(f,bounds=(.25,4.),method='bounded',options={'xatol':1e-9})
    if not fit.success:raise ValueError('scale fit failed')
    return float(fit.x)

def wf_scale(rows,z0,y0,manifest):
    groups=defaultdict(list)
    for r in rows:groups[dt(r['first_seen']).date()].append(r)
    folds=[];prior=[]
    for day,group in sorted(groups.items()):
        cutoff=min(dt(r['first_seen']) for r in group)
        known=[r for r in prior if dt(manifest['grades'][r['id']])<cutoff and dt(r['first_seen'])<cutoff]
        z=np.r_[z0,[r['C3_margin']/r['sd'] for r in known]]
        y=np.r_[y0,[int(r['actual']>0) for r in known]]
        s=fit_scale(z,y)
        for r in group:assign(r,'C4',r['C3_margin'],ndtr(s*r['C3_margin']/r['sd']))
        assert all((r['C4_prob']>=.5)==(r['C3_prob']>=.5) for r in group)
        folds.append(dict(date=str(day),cutoff=cutoff.isoformat(),historical_n=len(z0),archived_prior_n=len(known),scale=s))
        prior+=group
    return folds

def market_score(rr):
    t=[r for r in rr if r['market_ph'] is not None]
    if not t:return None
    p=np.array([r['market_ph'] for r in t]);y=np.array([r['actual']>0 for r in t]);pclip=np.clip(p,1e-9,1-1e-9)
    return dict(n=len(t),wins=int(((p>=.5)==y).sum()),brier=float(np.mean((p-y)**2)),logloss=float(np.mean(-np.where(y,np.log(pclip),np.log1p(-pclip)))))
def main(args):
    manifest=read_manifest(args.manifest);rows=cd.load_archive()
    folder=Path(args.data)
    hashes={p.name:sha(p) for p in folder.glob('*.parquet')}
    differing={k:dict(previous=v,current=hashes.get(k)) for k,v in manifest['previous_data_hashes'].items() if v!=hashes.get(k)}
    # Prior seasons must be exact: if not, abort rather than silently move training.
    assert not any(not k.endswith('2027.parquet') for k in differing),differing
    schedule=eng.read_data([folder/f'mbb_schedule_{s}.parquet' for s in range(2023,2028)])
    boxes=eng.read_data([folder/f'team_box_{s}.parquet' for s in range(2023,2028)])
    players=eng.read_data([folder/f'player_box_{s}.parquet' for s in range(2023,2028)])
    completed,_=eng.build_rows(schedule,boxes,players)
    boxmap,playerstats=eng.box_data(boxes,players)
    history=[r for r in completed if int(r['season'])<=2026]
    train=[r for r in history if int(r['season'])<=2025]
    hold=[r for r in history if int(r['season'])==2026]
    historic_elo=ps.elo_predict_all(history)
    pre=ns.neutral_specialist(train);specialist=ns.neutral_specialist(history)
    # Historical out-of-season predictions: no holdout outcome fits its estimator.
    # Neutral Elo strips only the venue increment, keeping historically chronological ratings.
    z0=[];y0=[];hca_all=[];hca_close=[];hca_bins=defaultdict(list)
    for r in hold:
        n=r['neutral_site'];sd=SD_NEUTRAL if n else cd.SD_NON
        ep=cd.elo_neutral(historic_elo[r['game_id']],n)
        m=blended_neutral(ridge_neutral(pre,r['x']),ep,sd)
        z0.append((m+(0 if n else HCA))/sd);y0.append(int(r['y'][0]>0))
        if not n:
            residual=float(r['y'][0])-m
            hca_all.append(residual)
            # Externally fixed pregame Elo strength screen, no final margin filter.
            # A competitive-strength proxy, NOT verified buy-game metadata.
            if .35<=ep<=.65:hca_close.append(residual)
            hca_bins['neutral_elo_home_lt_35' if ep<.35 else ('neutral_elo_home_gt_65' if ep>.65 else 'neutral_elo_balanced')].append(residual)
    assert len(hca_close)>100
    full_hca=float(np.mean(hca_all));restricted_hca=float(np.mean(hca_close))
    ix={r['game_id']:r for r in completed};matched=[];extra=[]
    for r in rows:
        if r['id'] in QUARANTINE:continue
        g=ix.get(r['id'])
        if not g or (g['home_team_id'],g['away_team_id'])!=(r['home_id'],r['away_id']) or g['neutral_site']!=r['neutral'] or abs(float(g['y'][0])-r['actual'])>.001 or abs((dt(g['tip_utc'])-dt(r['tip'])).total_seconds())>3600:
            extra.append(r['id']);continue
        matched.append(r)
    assert len(matched)==874 and not extra,('revised source fails frozen cohort',extra)
    reset=dict(reset_elo(completed,matched))
    for r,x,ep in cd.replay_features(completed,boxmap,playerstats,matched):
        rm=ridge_neutral(specialist,x);sd=r['sd'];m=blended_neutral(rm,ep,sd)
        h=0 if r['neutral'] else HCA
        for key,pred in [('C35',m+(0 if r['neutral'] else 3.5)),('C1carry',as_margin(ep,sd)+h),('C1reset',as_margin(reset[r['id']],sd)+h),('C2',rm+h),('C3',m+h),('C5',m+(0 if r['neutral'] else restricted_hca)),('D',m+(0 if r['neutral'] else full_hca))]:
            assign(r,key,pred)
        r['elo_carry_neutral_prob']=ep;r['elo_reset_neutral_prob']=reset[r['id']]
    folds=wf_scale(matched,z0,y0,manifest)
    cohorts=dict(all=matched,competitive=[r for r in matched if not r['neutral'] and conf(r)<.7],
        market_balanced=[r for r in matched if not r['neutral'] and r['market_ph'] is not None and max(r['market_ph'],1-r['market_ph'])<=.65],
        remainder=[r for r in matched if r['neutral'] or conf(r)>=.7],
        original_318=[r for r in matched if conf(r)<.7])
    assert [len(cohorts[k]) for k in ('all','competitive','market_balanced','remainder','original_318')]==[874,250,216,624,316]
    metrics={}
    for k,rr in cohorts.items():
        val={c:score(rr,c) for c in CELLS};val['market']=market_score(rr)
        val['paired_day_ci']={f'{a}_minus_{b}':cluster_ci(rr,a,b) for a,b in [('C1carry','C1reset'),('C1carry','C2'),('C3','C1carry'),('C3','C2'),('C4','C3'),('C4','A'),('C5','D')]}
        metrics[k]=val
    top20=sorted([r for r in matched if conf(r)<.7 and r['market_ph'] is not None and (r['ph']>=.5)!=(r['market_ph']>=.5)],key=lambda r:-abs(r['ph']-r['market_ph']))[:20]
    old=json.loads(Path(args.previous).read_text())
    assert {r['id'] for r in top20}=={r['id'] for r in old['top20']}, 'top 20 cohort changed'
    t20={c:sum((r[c+'_prob']>=.5)==(r['actual']>0) for r in top20) for c in CELLS};t20['market']=sum((r['market_ph']>=.5)==(r['actual']>0) for r in top20)
    prev=old['metrics']['all_matched']['C'];rep=metrics['all']['C35']
    replication=dict(previous_wins=prev['wins'],current_wins=rep['wins'],previous_brier=prev['brier'],current_brier=rep['brier'],exact_metric_match=bool(rep['wins']==prev['wins'] and abs(rep['brier']-prev['brier'])<1e-12))
    # Do not describe updated-source reconstruction as exact if hash or metrics differ.
    result=dict(status='COMPLETED_RECONSTRUCTED_NOT_PROSPECTIVE',cohorts={k:len(v) for k,v in cohorts.items()},source_changes=differing,replication=replication,training_n=len(history),scale_holdout_n=len(z0),holdout_full_hca=full_hca,holdout_screened_hca=restricted_hca,holdout_hca_n=len(hca_all),holdout_screened_n=len(hca_close),hca_bins={k:dict(n=len(v),mean_residual=float(np.mean(v))) for k,v in hca_bins.items()},elo_rules=dict(k=ps.ELO_K,update_hca=ps.ELO_HOME_ADVANTAGE,retain_prior_fraction=1-ps.ELO_REGRESSION_TO_MEAN),scale_folds=folds,metrics=metrics,top20=t20,
    limitations=['C35 anchors previous 3.5-point fixed HCA; C1/C2/C3/C4 use requested 3.0; C4 scale positive and does not change projected margin or signs.','2027 source files may be updated; prior 2023–26 source hashes must match. All 874 identical IDs retained, not contemporaneous feature receipts.','C5 screen uses neutral Elo probability 35–65%, not actual verified buy-game classifications. Residual does not identify causal venue advantage.','Historical calibration holdout uses 2026 out-of-season Ridge (trained through 2025), chronological Elo. Each subsequent fold adds only prior archived games graded before its earliest receipt, not same-day or future labels.','Market only evaluates, never inputs; historical 217 market cohort has 216 matched games. All repeated archive comparisons exploratory, not a new independent validation.'])
    Path(args.out).write_text(json.dumps(result,indent=2)+'\n')
    compact=dict(result);compact['metrics']={k:{c:{v:m[v] for v in ['n','wins','brier','logloss','margin_mae','slope','intercept','disagree_model_wins','disagree_market_wins'] if v in m} for c,m in d.items() if c!='paired_day_ci' and m is not None} for k,d in metrics.items()}
    compact['paired_day_ci']={k:metrics[k]['paired_day_ci'] for k in ('all','competitive','market_balanced','remainder')}
    print(json.dumps(compact,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--manifest',required=True);p.add_argument('--previous',required=True);p.add_argument('--out',required=True);main(p.parse_args())
