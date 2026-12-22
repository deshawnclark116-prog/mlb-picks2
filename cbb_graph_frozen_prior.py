"""Phase 0: frozen preseason priors, independent zero and temporal penalties.
No current-season Elo, roster data, market inputs, or serving changes."""
import argparse,json
from pathlib import Path
from collections import defaultdict
from datetime import timedelta
import numpy as np
from scipy.sparse.linalg import spsolve
from scipy.special import ndtr,ndtri
from cbb_graph_hygiene import load,metric,SIGMA,YEARS
from cbb_opponent_graph_v0 import Graph,RETENTION,targets_historical,err
from cbb_graph_regularization import target_scores
from cbb_component_margin_audit import cohorts,deciles
from cbb_crossover_ab import cluster_ci,dt
import cbb_cell_c_isolation as iso
import cbb_crossover_cd as cd
import cbb_neutral_challenger as ns
import cbb_probability_stress as ps

# Freeze the historical graph construction independently of all current-year fits.
HIST_ALPHA=4.
ZERO_ALPHA=.25
GRID=(0.,.25,.75,1.75,3.75,7.75,15.75,31.75,63.75)
HALF_LIFE=60.
def net(p):
    n=len(p)//2
    return p[:n]-p[n:]
def net_only(p):
    x=net(p)/2
    return np.r_[x,-x]
def prior_fit(g,p,alpha,lam,c,cut=None,recency=False):
    X=g.X[:2*c];y=g.y[:2*c];rhs=lam*p
    if recency:
        w=np.repeat(np.exp2(-(cut.toordinal()-g.days[:c])/HALF_LIFE),2)
        return spsolve((X.T@X.multiply(w[:,None])).tocsc()+(alpha+lam)*g.eye,X.T@(w*y)+rhs)
    return spsolve((X.T@X).tocsc()+(alpha+lam)*g.eye,X.T@y+rhs)
def prior_predictions(g,p,queries,alpha,lam,recency=False):
    groups=defaultdict(list)
    for r in queries:groups[dt(r['first_seen']).date()-timedelta(days=1)].append(r)
    out={}
    for cut,rs in sorted(groups.items()):
        c=g.count_before(cut);params=prior_fit(g,p,alpha,lam,c,cut,recency)
        for r in rs:out[r['id']]=g.predict(params,None,r['home_id'],r['away_id'],r['neutral'])
    assert len(out)==len(queries)
    return out
def freeze_priors(graphs,members,teams):
    n=len(teams);p=np.zeros(2*n);rating=np.full(n,1500.);out={};audit={}
    for season in range(2023,2027):
        g=graphs[season]
        # No candidate's validation or current-season lambda enters these snapshots.
        p=g.fit(HIST_ALPHA,p);nr=RETENTION*p
        prev=np.array([t in members[season] for t in teams])
        nr[~np.r_[prev,prev]]=0.
        groups=defaultdict(list)
        for row in g.rows:groups[dt(row['tip_utc']).date()].append(row)
        for date,rs in sorted(groups.items()):
            updates=np.zeros(n)
            for row in rs:
                h,a=g.index[row['home_team_id']],g.index[row['away_team_id']]
                diff=rating[h]-rating[a]+(0 if row['neutral_site'] else ps.ELO_HOME_ADVANTAGE)
                d=ps.ELO_K*(float(row['y'][0]>0)-1/(1+10**(-diff/400)))
                updates[h]+=d;updates[a]-=d
            rating+=updates
        rating=1500+RETENTION*(rating-1500)
        rating[~prev]=1500.
        # Same point scale and net-only degrees of freedom as graph-net.
        e=rating-1500.;en=e[prev]-e[prev].mean()
        gn=net(nr)[prev];gn=gn-gn.mean()
        beta=float(en@gn/(en@en))
        el=np.zeros(n);el[prev]=beta*en
        ep=np.r_[el/2,-el/2]
        gnet=np.zeros(n);gnet[prev]=gn
        out[season+1]={'graph':nr.copy(),'graph_net':np.r_[gnet/2,-gnet/2],'elo_net':ep,'recency':nr.copy()}
        audit[season+1]=dict(graph_source_season=season,graph_alpha=HIST_ALPHA,prior_retention=RETENTION,elo_point_per_rating=beta,graph_net_sd=float(net(nr)[prev].std()),elo_net_sd=float(el[prev].std()),last_source_tip=g.rows[-1]['tip_utc'],source_n=len(g.rows))
        p=nr
    return out,audit
def leaf_audit(by,teams,bm,rr):
    r=next(r for r in rr if r['id']=='401925882')
    h,a=r['home_id'],r['away_id'];p=np.zeros(2*len(teams));history=[]
    def vals(g,q,t):
        i=g.index[t];return dict(offense=float(q[i]),defense_allowance=float(q[g.n+i]),net=float(q[i]-q[g.n+i]))
    def edges(g,rs):
        return [dict(id=x['game_id'],tip=x['tip_utc'],home=x['home'],away=x['away'],margin=float(x['y'][0])) for x in rs if a in (x['home_team_id'],x['away_team_id'])]
    for s in range(2023,2027):
        g=Graph(teams,by[s],bm,'raw')
        e=edges(g,g.rows);p=RETENTION*g.fit(.5,p)
        history.append(dict(season=s,away_edges=e,retained_away=vals(g,p,a),retained_home=vals(g,p,h)))
    g=Graph(teams,by[2027],bm,'raw')
    cut=dt(r['first_seen']).date()-timedelta(days=1)
    c=g.count_before(cut);q=g.fit(.5,p,c)
    assert all(dt(x['tip_utc']).date()<cut and x['game_id']!=r['id'] for x in g.rows[:c])
    m=g.predict(q,None,h,a,r['neutral']);assert abs(m-79.18796746288173)<1e-8,m
    return dict(id=r['id'],tip=r['tip'],first_seen=r['first_seen'],training_day_before=str(cut),training_n=c,most_recent_training_tip=g.rows[c-1]['tip_utc'] if c else None,actual=r['actual'],prediction=m,prior_history=history,eligible_current_away_edges=edges(g,g.rows[:c]),prior_only_home=vals(g,p,h),prior_only_away=vals(g,p,a),pregame_home=vals(g,q,h),pregame_away=vals(g,q,a),excluded_target_and_later=True)
def main(a):
    rr,completed,bm,pm,by,clean,teams,members,audit,changes=load(a)
    leaf=leaf_audit(by,teams,bm,rr);print('LEAF '+json.dumps(leaf),flush=True)
    graphs={s:Graph(teams,clean[s],bm,'raw') for s in YEARS}
    priors,paudit=freeze_priors(graphs,members,teams)
    t24=targets_historical(clean[2024]);t25=targets_historical(clean[2025]);t26=targets_historical(clean[2026])
    # Identical fixed HCA, source graph, zero alpha and historical candidates in
    # all four cells. Include net-only graph to isolate Elo information from offense/defense separation.
    chosen={};training={};models={}
    for kind in ('graph','graph_net','elo_net','recency'):
        results={};rec=kind=='recency'
        for lam in GRID:
            p24=prior_predictions(graphs[2024],priors[2024][kind],t24,ZERO_ALPHA,lam,rec)
            sd24=err(t24,p24)['residual_sd']
            p25=prior_predictions(graphs[2025],priors[2025][kind],t25,ZERO_ALPHA,lam,rec)
            results[lam]=target_scores(t25,p25,sd24)
            print('CANDIDATE '+json.dumps(dict(kind=kind,lam=lam,**results[lam])),flush=True)
        picks={'selected':min(results,key=lambda v:results[v]['brier'])}
        if kind=='graph':picks|={'equal_total_4':3.75,'zero_prior':0.}
        training[kind]=dict(validation=results,picks=picks)
        for key,lam in picks.items():
            label=kind+'_'+key
            p26=prior_predictions(graphs[2026],priors[2026][kind],t26,ZERO_ALPHA,lam,rec)
            sd26=err(t26,p26)['residual_sd']
            p27=prior_predictions(graphs[2027],priors[2027][kind],rr,ZERO_ALPHA,lam,rec)
            for r in rr:iso.assign(r,label,p27[r['id']],ndtr(p27[r['id']]/sd26))
            chosen[label]=dict(alpha=ZERO_ALPHA,lambda_prior=lam,recency_half_life=HALF_LIFE if rec else None,sd26=sd26,historical_holdout=err(t26,p26))
            models[label]=True
    # Rerun matched coupled alpha=4 control, same historical calibration.
    p25=priors[2025]['graph'];p26=priors[2026]['graph'];p27=priors[2027]['graph']
    v26=prior_predictions(graphs[2026],p26,t26,0.,4.);sd26=err(t26,v26)['residual_sd']
    v27=prior_predictions(graphs[2027],p27,rr,0.,4.)
    for r in rr:iso.assign(r,'coupled4',v27[r['id']],ndtr(v27[r['id']]/sd26))
    chosen['coupled4']=dict(alpha=0.,lambda_prior=4.,sd26=sd26,historical_holdout=err(t26,v26),historical_membership_mask=True)
    # Use frozen historical regularization artifact for comparison reporting;
    # recompute all-edge Elo blend to enable paired intervals on the exact rows.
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
    cells=['A','G_raw','G_raw_Elo50','coupled4']+list(models)
    metrics={k:{c:metric(rs,c) for c in cells} for k,rs in cs.items()}
    result=dict(status='EXPLORATORY_RECONSTRUCTED_NOT_PROSPECTIVE',prior_audit=paudit,leaf=leaf,training=training,chosen=chosen,metrics=metrics,paired={k:{c:cluster_ci(rs,c,'G_raw_Elo50') for c in models} for k,rs in cs.items()},deciles={c:deciles(cs['listed_all'],c) for c in cells},membership=audit,source_changes=changes,limitations=['2024 pregame SD calibrates 2025 validation; 2025 Brier selects lambda; 2026 historical pregame SD calibrates 2027; reused 2027 archive only evaluates.','Historical graph alpha=4 and 75% retention frozen separately; current zero alpha=.25 fixed, temporal lambda swept independently. Loss sum of squared team-score residuals, fixed 3 HCA.','Elo uses only completed preceding seasons, K=20 and 80 Elo home edge, scaled with preceding-season centered graph-net rating regression; graph-net control isolates point scale and dimensionality. Recency fixed 60-day half-life.','D-I-only prior graph and Elo membership provider crosswalk; unknown teams zero. All 874 only historical continuity; primary 729 listed and 216 market-defined. No deployment or new prospective evidence.'])
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n');print('RESULT '+json.dumps(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','manifest','out'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
