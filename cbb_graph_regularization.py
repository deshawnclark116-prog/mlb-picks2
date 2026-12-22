"""Phase 0 step 2/3: regularization and robust-loss controls on cleaned graph.
No possession leverage claims; Huber acts on team score residuals only.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
from datetime import timedelta
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.special import ndtr,ndtri
from cbb_graph_hygiene import load, metric, SIGMA, LAMBDA, YEARS, graph_forecasts
from cbb_opponent_graph_v0 import Graph,RETENTION,targets_historical,err,predictions
from cbb_component_margin_audit import cohorts,deciles
from cbb_crossover_ab import score,cluster_ci,dt
import cbb_crossover_cd as cd
import cbb_cell_c_isolation as iso
import cbb_neutral_challenger as ns
GRID=(.25,.5,1.,2.,4.,8.,16.,32.,64.)
DELTA=15.
class RobustGraph(Graph):
    def __init__(self,*args):
        super().__init__(*args);self.calls=0;self.nonconverged=0
    def fit(self,lam,prior,count=None):
        c=len(self.rows) if count is None else int(count)
        X=self.X[:2*c];y=self.y[:2*c]
        ridge=lam*self.eye;rhs=lam*prior
        p=spsolve((X.T@X).tocsc()+ridge,X.T@y+rhs)
        if not c:return p
        self.calls+=1
        # Convex Huber loss in individual adjusted team scores, irrespective of the actual
        # final blowout size. A true expected 40-point margin is not itself penalized.
        for _ in range(20):
            res=np.abs(y-X@p);w=np.minimum(1.,DELTA/np.maximum(res,1e-12))
            wx=X.multiply(w[:,None])
            new=spsolve((X.T@wx).tocsc()+ridge,X.T@(w*y)+rhs)
            if np.max(np.abs(new-p))<.005:return new
            p=new
        self.nonconverged+=1
        return p
def target_scores(rr,vals,sd):
    e=np.array([r['actual']-vals[r['id']] for r in rr]);y=np.array([r['actual']>0 for r in rr])
    p=np.clip(ndtr(np.array([vals[r['id']] for r in rr])/sd),1e-9,1-1e-9)
    s=np.abs(e)
    return err(rr,vals)|dict(huber_margin=float(np.mean(np.where(s<=DELTA,.5*s*s,DELTA*(s-.5*DELTA)))),brier=float(np.mean((p-y)**2)),logloss=float(np.mean(-np.where(y,np.log(p),np.log1p(-p)))))
def history_fit(gr,lam,prior):
    return RETENTION*gr.fit(lam,prior)
def main(a):
    rr,completed,bm,pm,by,clean,teams,membership,audit,changes=load(a)
    val=targets_historical(clean[2025]);cal=targets_historical(clean[2026]);basecal=targets_historical(clean[2024])
    diagnostics={};cells=[];chosen={}
    for loss,cls in [('ridge',Graph),('huber',RobustGraph)]:
        graphs={s:cls(teams,clean[s],bm,'raw') for s in YEARS}
        # Use the already completed 2023 season to seed pregame 2024 forecasts.
        # Fit validation probability conversion on 2024 only; choose alpha on 2025 only.
        candidates={}
        for lam in GRID:
            prior24=history_fit(graphs[2023],lam,np.zeros(2*len(teams)))
            v24=predictions(graphs[2024],lam,prior24,basecal,None)
            sd24=err(basecal,v24)['residual_sd']
            p25=history_fit(graphs[2024],lam,prior24)
            v25=predictions(graphs[2025],lam,p25,val,None)
            vs=target_scores(val,v25,sd24)
            candidates[lam]=(vs,p25,sd24)
            print('CANDIDATE '+json.dumps(dict(loss=loss,alpha=lam,sd24=sd24,validation=vs)),flush=True)
        # One fixed cell per loss and three independently selected 2025 objectives.
        objs=('mse','brier','logloss') if loss=='ridge' else ('huber_margin','brier','logloss')
        pick={'fixed':LAMBDA}|{o:min(candidates,key=lambda l:candidates[l][0][o]) for o in objs}
        diagnostics[loss]=dict(validation={str(l):dict(v[0],sd24=v[2]) for l,v in candidates.items()},selected=pick)
        selected={}
        for objective,lam in pick.items():
            if lam not in selected:
                p26=history_fit(graphs[2025],lam,candidates[lam][1])
                v26=predictions(graphs[2026],lam,p26,cal,None)
                sd26=err(cal,v26)['residual_sd']
                p27=history_fit(graphs[2026],lam,p26)
                v27=predictions(graphs[2027],lam,p27,rr,None)
                selected[lam]=(sd26,v27,err(cal,v26))
            sd26,v27,stats=selected[lam]
            key=('R_' if loss=='ridge' else 'H_')+objective
            cells.append(key);chosen[key]=dict(alpha=lam,sd26=sd26,holdout=stats)
            for r in rr:iso.assign(r,key,v27[r['id']],ndtr(v27[r['id']]/sd26))
            # An additional fixed-sigma variant isolates only the estimator/loss
            # rather than allowing changes from refitting the probability link.
            if objective=='fixed':
                anchor=key+'_frozen_sd';cells.append(anchor);chosen[anchor]=dict(alpha=lam,sd26=SIGMA,holdout=stats)
                for r in rr:iso.assign(r,anchor,v27[r['id']],ndtr(v27[r['id']]/SIGMA))
        if loss=='huber':diagnostics[loss]['irls']={s:dict(calls=g.calls,nonconverged=g.nonconverged) for s,g in graphs.items()}
    # All-edge benchmark and fixed-alpha Huber control, identical sigma and
    # training edges. This separately quantifies robust estimation independent
    # of D-I coverage loss.
    for cls,key in [(Graph,'R_all_frozen_sd'),(RobustGraph,'H_all_frozen_sd')]:
        pp=graph_forecasts(by,teams,bm,rr,lam=LAMBDA,fit_class=cls)
        for r in rr:iso.assign(r,key,pp[r['id']],ndtr(pp[r['id']]/SIGMA))
        cells.append(key);chosen[key]=dict(alpha=LAMBDA,sd26=SIGMA,all_edges=True)
    assert abs(metric(rr,'R_all_frozen_sd')['brier']-.13841046673473723)<1e-8
    assert abs(metric(rr,'R_fixed_frozen_sd')['brier']-.19503570577273274)<1e-8
    # Independent diagnostic blending only, no optimization on final cohort.
    # Elo's historical implementation remains frozen and is not a feature in graph fit.
    specialist=ns.neutral_specialist([r for r in completed if int(r['season'])<=2026])
    for r,x,ep in cd.replay_features(completed,bm,pm,rr):
        h=0 if r['neutral'] else iso.HCA;sd=r['sd'];rm=iso.ridge_neutral(specialist,x)
        iso.assign(r,'Elo',iso.as_margin(ep,sd)+h)
        iso.assign(r,'C3',iso.blended_neutral(rm,ep,sd)+h)
        # 50/50 fixed probability blend of cleaned raw graph anchor + frozen Elo.
        for anchor,key in [('R_fixed_frozen_sd','R_Elo50'),('R_all_frozen_sd','G_raw_Elo50')]:
            p=.5*(r[anchor+'_prob']+r['Elo_prob'])
            iso.assign(r,key,SIGMA*ndtri(np.clip(p,1e-8,1-1e-8)),p)
    cells=['A','C3','Elo']+cells+['R_Elo50','G_raw_Elo50']
    cs=cohorts(rr);cs|={'listed_all':[r for r in rr if r['home_id'] in membership[2027] and r['away_id'] in membership[2027]],'unlisted_targets':[r for r in rr if r['home_id'] not in membership[2027] or r['away_id'] not in membership[2027]]}
    metrics={k:{c:metric(rows,c) for c in cells} for k,rows in cs.items()}
    result=dict(status='EXPLORATORY_RECONSTRUCTED_NOT_PROSPECTIVE',training=diagnostics,chosen=chosen,metrics=metrics,paired={k:{c:cluster_ci(rows,c,'R_fixed_frozen_sd') for c in cells if c!='R_fixed_frozen_sd'} for k,rows in cs.items() if rows},deciles={c:deciles(rr,c) for c in cells},membership=audit,source_changes=changes,limitations=['2024 pregame residual SD calibrates 2025 validation Brier/logloss without future outcomes. 2025 chronological D-I-only validation selects penalties separately. 2026 historical D-I-only holdout calibrates selected candidate probability conversion. 2027 archive only evaluates.','Huber delta 15 on team-score residuals; not actual garbage-time filtering. Fixed-alpha fixed-sigma variant isolates fit loss. 75% carryover and fixed 3-point HCA unchanged. Non-D-I crosswalk unlisted teams are excluded in graph fitting, not selectively routed at evaluation.','Extreme rows and all 874 forecast IDs retained. No market inputs; results exploratory on reused archive. No roster or serving changes.'])
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n');print('RESULT '+json.dumps(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','manifest','out'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
