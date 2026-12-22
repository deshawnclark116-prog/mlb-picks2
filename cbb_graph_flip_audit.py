"""Frozen R4/R2 forensic audit. No fitting or probability tuning on evaluation."""
import argparse,json
from pathlib import Path
from collections import Counter
from zoneinfo import ZoneInfo
import numpy as np
from scipy.special import ndtr,ndtri
from cbb_graph_hygiene import load,metric,SIGMA,YEARS
from cbb_opponent_graph_v0 import Graph,RETENTION
from cbb_graph_frozen_prior import freeze_priors,prior_predictions,net_only
from cbb_graph_recency_factorial import replay
from cbb_component_margin_audit import cohorts
from cbb_crossover_ab import dt,cluster_ci
import cbb_cell_c_isolation as iso
import cbb_crossover_cd as cd
import cbb_neutral_challenger as ns
CELLS=('A','R2','R4','R4_net','G_raw_Elo50')
def pp(rows,c):return np.array([r[c+'_prob'] for r in rows])
def y(rows):return np.array([r['actual']>0 for r in rows])
def pick(p):return p>=.5
def decomposition(rows,c):
    p=pp(rows,c);d=abs(p-.5);ok=pick(p)==y(rows)
    return dict(n=len(rows),wins=int(ok.sum()),brier=float(np.mean((p-y(rows))**2)),mean_confidence=float(.5+d.mean()),mean_abs=float(d.mean()),sd_home_prob=float(p.std()),sd_pick_confidence=float(d.std()),mean_d_squared=float(np.mean(d*d)),signed_signal=float(np.mean(d*np.where(ok,1,-1))),mean_confidence_correct=float(.5+d[ok].mean()) if ok.any() else None,mean_confidence_wrong=float(.5+d[~ok].mean()) if (~ok).any() else None)
def bins(rows,c,edges):
    p=pp(rows,c);conf=.5+abs(p-.5);ok=pick(p)==y(rows)
    out=[]
    for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
        mask=(conf>=lo)&((conf<hi) if i<len(edges)-2 else (conf<=hi))
        if not mask.any():out.append(dict(lo=lo,hi=hi,n=0));continue
        out.append(dict(lo=lo,hi=hi,n=int(mask.sum()),mean_conf=float(conf[mask].mean()),hit_rate=float(ok[mask].mean()),wins=int(ok[mask].sum()),brier=float(np.mean((p[mask]-y(rows)[mask])**2))))
    return out
def day(r):return dt(r['tip']).astimezone(ZoneInfo('America/New_York')).date().isoformat()
def rowdata(r):
    out={k:r[k] for k in ('id','home','away','actual','tip','first_seen','home_id','away_id','market_ph','neutral')}
    out['date_et']=day(r);out['models']={c:dict(margin=r[c+'_margin'],p_home=r[c+'_prob'],correct=bool((r[c+'_prob']>=.5)==(r['actual']>0))) for c in CELLS}
    return out
def flips(rows,a,b):
    f=[r for r in rows if (r[a+'_prob']>=.5)!=(r[b+'_prob']>=.5)]
    def avg(z,c):return float(np.mean([abs(r[c+'_margin']) for r in z])) if z else None
    wins=[r for r in f if (r[a+'_prob']>=.5)==(r['actual']>0)]
    losses=[r for r in f if r not in wins]
    team=Counter(t for r in f for t in (r['home'],r['away']))
    return dict(n=len(f),a_wins=len(wins),b_wins=len(losses),mean_abs_margin={c:avg(f,c) for c in (a,b)},by_date={d:dict(total=sum(day(r)==d for r in rows),flips=sum(day(r)==d for r in f),a_wins=sum(day(r)==d for r in wins),b_wins=sum(day(r)==d for r in losses)) for d in sorted(set(day(r) for r in rows))},teams=team.most_common(),rows=[rowdata(r) for r in f])
def main(a):
    rr,completed,bm,pm,by,clean,teams,members,audit,changes=load(a)
    old=json.loads(Path(a.previous).read_text())
    graphs={s:Graph(teams,clean[s],bm,'raw') for s in YEARS}
    priors,_=freeze_priors(graphs,members,teams)
    for cell,mode in [('R2','uniform'),('R4','normalized'),('R4_net','normalized')]:
        p=priors[2027]['graph'];p=net_only(p) if cell=='R4_net' else p
        ppred,diag,_=replay(graphs[2027],p,rr,'huber',mode)
        sd=old['config'][cell]['sd26']
        for r in rr:iso.assign(r,cell,ppred[r['id']],ndtr(ppred[r['id']]/sd))
        assert abs(metric(rr,cell)['brier']-old['metrics']['all'][cell]['brier'])<1e-8
    allg={s:Graph(teams,by[s],bm,'raw') for s in YEARS};p=np.zeros(2*len(teams))
    for s in range(2023,2027):p=RETENTION*allg[s].fit(.5,p)
    full=prior_predictions(allg[2027],p,rr,0.,.5)
    # Exact previously archived blend; not optimized or rescaled.
    for r,x,ep in cd.replay_features(completed,bm,pm,rr):
        h=0 if r['neutral'] else iso.HCA
        iso.assign(r,'Elo',iso.as_margin(ep,r['sd'])+h)
        m=full[r['id']];prob=.5*(ndtr(m/SIGMA)+r['Elo_prob'])
        iso.assign(r,'G_raw_Elo50',SIGMA*ndtri(np.clip(prob,1e-8,1-1e-8)),prob)
    cs=cohorts(rr);cs['listed_all']=[r for r in rr if r['home_id'] in members[2027] and r['away_id'] in members[2027]]
    assert len(cs['listed_all'])==729 and len(cs['market_balanced'])==216
    for k in ('listed_all','market_balanced'):
        for c in CELLS:assert abs(metric(cs[k],c)['brier']-old['metrics'][k][c]['brier'])<1e-8
    metrics={k:{c:decomposition(rs,c) for c in CELLS} for k,rs in cs.items()}
    # Fixed predeclared equal-width confidence bins, not fitted bins.
    edges=np.linspace(.5,1,11).tolist()
    calibration={k:{c:bins(cs[k],c,edges) for c in CELLS} for k in ('listed_all','market_balanced')}
    fl={k:{'R4-R2':flips(cs[k],'R4','R2'),'R4-G_raw_Elo50':flips(cs[k],'R4','G_raw_Elo50')} for k in ('listed_all','market_balanced')}
    # Split Brier contributions by whether R4 and Elo pick the same winner.
    cmp={}
    for k in ('listed_all','market_balanced'):
        rs=cs[k];same=[r for r in rs if (r['R4_prob']>=.5)==(r['G_raw_Elo50_prob']>=.5)]
        other=[r for r in rs if r not in same]
        cmp[k]={label:{c:decomposition(z,c) for c in ('R4','G_raw_Elo50')} for label,z in [('agree',same),('disagree',other)]}
    result=dict(status='EXPLORATORY_RECONSTRUCTED_NOT_PROSPECTIVE',metrics=metrics,calibration=calibration,flips=fl,agree_disagree=cmp,source_changes=changes,limitations=['No new parameter fitting or scaling. Fixed 2025–26 residual SDs from archived factorial and exact replay parity.','Equal-width predicted pick-confidence bins. Market-filtered cohort is selected by closing no-vig probability, not used as input.','Game/team names and outcomes from reconciled sources; no player injury or lineup causal verification.','Retrospective outcome inspection, not prospective validation.'])
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n')
    short=dict(result);short['flips']={k:{c:dict(v,rows=v['rows'] if k=='market_balanced' and c=='R4-R2' else []) for c,v in f.items()} for k,f in fl.items()}
    print('RESULT '+json.dumps(short),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','manifest','previous','out'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
