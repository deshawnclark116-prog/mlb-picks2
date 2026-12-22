"""Isolated Phase 0 2x2: score loss x fold-normalized recency.
Preseason graph prior fixed. No roster, market or live Elo model inputs."""
import argparse,json
from pathlib import Path
from collections import defaultdict
from datetime import timedelta
import numpy as np
from scipy.sparse.linalg import spsolve
from scipy.special import ndtr,ndtri
from cbb_graph_hygiene import load,metric,SIGMA,YEARS
from cbb_opponent_graph_v0 import Graph,RETENTION,targets_historical,err
from cbb_graph_frozen_prior import freeze_priors,prior_predictions,net_only,GRID
from cbb_graph_regularization import DELTA
from cbb_component_margin_audit import cohorts
from cbb_crossover_ab import cluster_ci,dt
import cbb_cell_c_isolation as iso
import cbb_crossover_cd as cd
import cbb_neutral_challenger as ns
ALPHA=.25
LAMBDA=3.75
HALF_LIFE=60.
# Controls preserve the same historical graph; stiffness-only matches raw
# recency's fold-specific penalty boost without changing relative row weights.
CELLS={
'R1':('squared','uniform','graph'),
'R2':('huber','uniform','graph'),
'R3':('squared','normalized','graph'),
'R4':('huber','normalized','graph'),
'raw_recency':('squared','raw','graph'),
'stiffness_only':('squared','stiffness_only','graph'),
'R1_net':('squared','uniform','net'),
'R2_net':('huber','uniform','net'),
'R4_net':('huber','normalized','net'),
}
def game_weights(days,cut,mode):
    if not len(days):return np.ones(0),1.
    raw=np.exp2(-(cut.toordinal()-days)/HALF_LIFE);mu=float(raw.mean())
    assert np.all((raw>0)&(raw<=1))
    if mode=='normalized':
        w=raw/mu
        assert abs(float(w.mean())-1)<1e-12
    elif mode=='raw':w=raw
    else:w=np.ones(len(days))
    return w,mu
def fixed_fit(g,p,c,cut,loss,mode,diag):
    weights,mu=game_weights(g.days[:c],cut,mode)
    # When raw decay is divided by its mean, both penalty terms are scaled
    # by 1/mean. This control replicates JUST that curvature and anchor shift.
    mult=1/mu if mode=='stiffness_only' else 1.
    k=(ALPHA+LAMBDA)*mult
    rhs=LAMBDA*mult*p
    if not c:return rhs/k
    X=g.X[:2*c];y=g.y[:2*c];w=np.repeat(weights,2)
    q=spsolve((X.T@X.multiply(w[:,None])).tocsc()+k*g.eye,X.T@(w*y)+rhs)
    diag['calls']+=1
    if loss=='squared':return q
    # IRLS uses product of fixed normalized age weights and Huber influence
    # weights. Do NOT renormalize the robust weights; that would change loss.
    for it in range(100):
        h=np.minimum(1.,DELTA/np.maximum(abs(y-X@q),1e-12))
        ww=w*h
        v=spsolve((X.T@X.multiply(ww[:,None])).tocsc()+k*g.eye,X.T@(ww*y)+rhs)
        if np.max(abs(v-q))<.005:
            diag['max_iterations']=max(diag['max_iterations'],it+1)
            return v
        q=v
    diag['nonconverged']+=1
    return q
def replay(g,p,queries,loss,mode):
    grp=defaultdict(list)
    for r in queries:grp[dt(r['first_seen']).date()-timedelta(days=1)].append(r)
    out={};diag=dict(calls=0,nonconverged=0,max_iterations=0);folds=[]
    for cut,rs in sorted(grp.items()):
        c=g.count_before(cut)
        w,mu=game_weights(g.days[:c],cut,mode)
        q=fixed_fit(g,p,c,cut,loss,mode,diag)
        folds.append(dict(cut=str(cut),training_games=c,targets=len(rs),raw_mean=mu,applied_mean=float(w.mean()) if c else None,effective_kappa=(ALPHA+LAMBDA)/mu if mode in ('raw','stiffness_only') else ALPHA+LAMBDA))
        for r in rs:out[r['id']]=g.predict(q,None,r['home_id'],r['away_id'],r['neutral'])
    assert len(out)==len(queries)
    if diag['nonconverged']:raise RuntimeError(diag)
    return out,diag,folds
def main(a):
    rr,completed,bm,pm,by,clean,teams,members,audit,changes=load(a)
    old=json.loads(Path(a.previous_prior).read_text())
    for typ,t in old['training'].items():
        assert float(t['picks']['selected'])==LAMBDA
        assert min(map(float,t['validation']))<LAMBDA<max(map(float,t['validation']))
    graphs={s:Graph(teams,clean[s],bm,'raw') for s in YEARS}
    priors,paudit=freeze_priors(graphs,members,teams)
    t26=targets_historical(clean[2026]);config={};rows={}
    for label,(loss,mode,prior) in CELLS.items():
        p26=priors[2026]['graph'];p27=priors[2027]['graph']
        # Exact change of basis (no centering) to isolate O/D decomposition
        # while holding every team's net prior invariant.
        if prior=='net':p26=net_only(p26);p27=net_only(p27)
        v26,d26,f26=replay(graphs[2026],p26,t26,loss,mode)
        h=err(t26,v26);sd=h['residual_sd']
        v27,d27,f27=replay(graphs[2027],p27,rr,loss,mode)
        for r in rr:iso.assign(r,label,v27[r['id']],ndtr(v27[r['id']]/sd))
        config[label]=dict(loss=loss,mode=mode,prior=prior,alpha=ALPHA,lambda_prior=LAMBDA,huber_delta=DELTA if loss=='huber' else None,sd26=sd,historical_holdout=h,convergence={'2026':d26,'2027':d27},folds_2027=f27)
        def wr(f):return {k:float(np.average([x[k] for x in f],weights=[x['targets'] for x in f])) for k in ('raw_mean','effective_kappa')}
        print('CELL '+json.dumps(dict(label=label,sd26=sd,holdout=h,diagnostics=[d26,d27],fold_weight_summary=wr(f27),all_eval=metric(rr,label))),flush=True)
        rows[label]=v27
    assert max(abs(rows['R1'][i]-rows['R1_net'][i]) for i in rows['R1'])<1e-8
    # Existing archive parity checks, not refitting on the 2027 evaluation slab.
    assert abs(metric(rr,'R1')['brier']-old['metrics']['all']['graph_selected']['brier'])<1e-8
    assert abs(metric(rr,'raw_recency')['brier']-old['metrics']['all']['recency_selected']['brier'])<1e-8
    allg={s:Graph(teams,by[s],bm,'raw') for s in YEARS};p=np.zeros(2*len(teams))
    for s in range(2023,2027):p=RETENTION*allg[s].fit(.5,p)
    full=prior_predictions(allg[2027],p,rr,0.,.5)
    specialist=ns.neutral_specialist([r for r in completed if int(r['season'])<=2026])
    for r,x,ep in cd.replay_features(completed,bm,pm,rr):
        h=0 if r['neutral'] else iso.HCA
        iso.assign(r,'Elo',iso.as_margin(ep,r['sd'])+h)
        m=full[r['id']];iso.assign(r,'G_raw',m,ndtr(m/SIGMA))
        prob=.5*(r['G_raw_prob']+r['Elo_prob'])
        iso.assign(r,'G_raw_Elo50',SIGMA*ndtri(np.clip(prob,1e-8,1-1e-8)),prob)
    assert abs(metric(rr,'G_raw')['brier']-.13841046673473723)<1e-8
    cs=cohorts(rr);cs['listed_all']=[r for r in rr if r['home_id'] in members[2027] and r['away_id'] in members[2027]]
    assert len(cs['listed_all'])==729 and len(cs['market_balanced'])==216
    assert abs(metric(cs['market_balanced'],'G_raw_Elo50')['brier']-.2506501417540047)<1e-8
    pairs=[('R4','R1'),('R4','R2'),('R4','R3'),('R2','R1'),('R3','R1'),('raw_recency','R3'),('stiffness_only','R1'),('raw_recency','stiffness_only'),('R2_net','R2'),('R4_net','R4'),('R4','G_raw_Elo50'),('R2','G_raw_Elo50'),('R3','G_raw_Elo50')]
    cells=['A','G_raw','G_raw_Elo50']+list(CELLS)
    metrics={k:{c:metric(rs,c) for c in cells} for k,rs in cs.items()}
    paired={k:{u+'-'+v:cluster_ci(rs,u,v) for u,v in pairs} for k,rs in cs.items()}
    max_net_diff={c:float(max(abs(rows[c][k]-rows[c+'_net'][k]) for k in rows[c])) for c in ['R1','R2','R4']}
    result=dict(status='EXPLORATORY_RECONSTRUCTED_NOT_PROSPECTIVE',config=config,metrics=metrics,paired=paired,net_prior_max_margin_difference=max_net_diff,prior_audit=paudit,membership=audit,source_changes=changes,limitations=['The four factorial cells freeze prior snapshots, alpha=.25, lambda=3.75, HCA=3, and 60-day half-life; no 2027 outcomes optimize parameters. Each cell estimates residual SD from the same 5752 historical 2025–26 D-I pregame targets.','Normalized exponential weights have average exactly one per training fold. Huber weights multiply age weights, threshold 15 on individual score residuals; actual garbage-time leverage not modeled.','Stiffness-only control applies alpha and lambda divided by RAW age-weight mean; same prior ratio, uniform game weights. Raw recency and R1 match archived controls.','Net-only prior retains each team net exactly, so squared-loss margin invariance is checked numerically. Relative Huber influence may depend on point-total residuals.','Main cohorts 729 provider-listed and 216 market-defined; 874 continuity only. Repeated retrospective archive, no prospective promotion.'])
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n')
    # Avoid truncating log with many per-fold audit rows: full audit in artifact.
    short=dict(result);short['config']={k:{a:v for a,v in c.items() if a!='folds_2027'} for k,c in config.items()}
    short['fold_summary']={k:{'raw_mean_target_weighted':float(np.average([x['raw_mean'] for x in c['folds_2027']],weights=[x['targets'] for x in c['folds_2027']])),'effective_kappa_target_weighted':float(np.average([x['effective_kappa'] for x in c['folds_2027']],weights=[x['targets'] for x in c['folds_2027']])),'normalized_mean_minmax':[min(x['applied_mean'] for x in c['folds_2027'] if x['applied_mean'] is not None),max(x['applied_mean'] for x in c['folds_2027'] if x['applied_mean'] is not None)]} for k,c in config.items()}
    print('RESULT '+json.dumps(short),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','manifest','previous-prior','out'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
