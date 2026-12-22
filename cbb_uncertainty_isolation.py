"""Research only: raw margin audit first, then independent blend/scale ablations."""
import argparse,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.special import ndtr,ndtri
from scipy.optimize import minimize
import cbb_cell_c_isolation as iso
import cbb_crossover_cd as cd
from cbb_crossover_ab import score,cluster_ci,conf,dt
from cbb_game_engine_v0 import read_data,build_rows,box_data
import cbb_neutral_challenger as ns
import cbb_probability_stress as ps

CELLS=['A','C3','C4','M','Mscale','H','S']
def fit2(z,y,h,kind):
    z=np.array(z);y=np.array(y);h=np.array(h)
    # H: sigma/sd=sqrt(a^2+b^2*(1/N_home+1/N_away)), N>=1.
    # S: sigma/sd=exp(a+b*abs(z)), independent, signed slope allowed.
    def f(t):
        denom=np.sqrt(t[0]**2+t[1]**2*h) if kind=='H' else np.exp(t[0]+t[1]*np.abs(z))
        return float(np.mean((ndtr(z/denom)-y)**2))
    base=iso.fit_scale(z,y)
    starts=[(1/base,0),(1/base,.2),(.4,1)] if kind=='H' else [(-np.log(base),0),(-np.log(base),.2),(-np.log(base),-.2)]
    bounds=[(.25,4),(0,8)] if kind=='H' else [(-1.3863,1.3863),(-1,1)]
    fits=[minimize(f,t,method='L-BFGS-B',bounds=bounds) for t in starts]
    good=[r for r in fits if r.success and np.isfinite(r.fun)]
    if not good:raise RuntimeError('variance optimization failed')
    return [float(x) for x in min(good,key=lambda r:r.fun).x]
def v_ratio(t,z,h,kind):
    return np.sqrt(t[0]**2+t[1]**2*h) if kind=='H' else np.exp(t[0]+t[1]*np.abs(z))
def terms(rm,ep,sd,x,neutral):
    pm=iso.blended_neutral(rm,ep,sd)
    mm=.5*(rm+iso.as_margin(ep,sd))
    h=0 if neutral else iso.HCA
    n1,n2=float(x[16]),float(x[17])
    return dict(raw_margin=pm+h,margin_blend=mm+h,neutral_margin=pm,ridge_margin=rm,elo_margin=iso.as_margin(ep,sd),
                z=(pm+h)/sd,mz=(mm+h)/sd,hist=1/max(1,n1)+1/max(1,n2),n_home=n1,n_away=n2,elo_neutral=ep)
def mean_diag(rr):
    if not rr:return None
    def m(k):return float(np.mean([r[k] for r in rr]))
    return dict(n=len(rr),actual_home_margin=m('actual'),neutral_model_margin=m('neutral_margin'),
        margin_residual=m('actual')-m('neutral_margin'),ridge_neutral_margin=m('ridge_margin'),elo_neutral_margin=m('elo_margin'),
        home_win_rate=float(np.mean([r['actual']>0 for r in rr])),mean_elo_neutral=m('elo_neutral'),mean_home_games=m('n_home'),mean_away_games=m('n_away'))
def deciles(rr):
    res=[]
    for g in np.array_split(sorted(rr,key=lambda r:r['z']),10):
        a=np.array([r['actual'] for r in g]);m=np.array([r['raw_margin'] for r in g]);z=np.array([r['z'] for r in g])
        res.append(dict(n=len(g),z_min=float(z.min()),z_max=float(z.max()),z_mean=float(z.mean()),mean_actual=float(a.mean()),mean_predicted=float(m.mean()),residual_sd=float(np.std(a-m,ddof=1)),home_win_rate=float(np.mean(a>0)),predicted_home_win_rate=float(np.mean(ndtr(z)))))
    return res
def scale_walk(rows,hist,manifest):
    by=defaultdict(list)
    for r in rows:by[dt(r['first_seen']).date()].append(r)
    folds=[];prior=[]
    for day,g in sorted(by.items()):
        cut=min(dt(r['first_seen']) for r in g)
        known=[r for r in prior if dt(manifest['grades'][r['id']])<cut and dt(r['first_seen'])<cut];cal=hist+known
        z=np.array([r['z'] for r in cal]);mz=np.array([r['mz'] for r in cal]);h=np.array([r['hist'] for r in cal]);y=np.array([r['actual']>0 for r in cal])
        c=iso.fit_scale(z,y);ms=iso.fit_scale(mz,y);hp=fit2(z,y,h,'H');sp=fit2(z,y,h,'S')
        for r in g:
            for k,v,mu in [('C4',ndtr(c*r['z']),r['raw_margin']),('Mscale',ndtr(ms*r['mz']),r['margin_blend']),('H',ndtr(r['z']/v_ratio(hp,r['z'],r['hist'],'H')),r['raw_margin']),('S',ndtr(r['z']/v_ratio(sp,r['z'],r['hist'],'S')),r['raw_margin'])]:iso.assign(r,k,mu,v)
            for k in ('H','S','C4'):assert (r[k+'_prob']>=.5)==(r['C3_prob']>=.5)
        folds.append(dict(date=str(day),cutoff=cut.isoformat(),past_n=len(known),constant=c,margin_constant=ms,history_params=hp,strength_params=sp))
        prior+=g
    return folds
def main(args):
    st=iso.read_manifest(args.manifest);rows=cd.load_archive();folder=Path(args.data)
    hashes={p.name:iso.sha(p) for p in folder.glob('*.parquet')};diff={k:dict(previous=v,current=hashes.get(k)) for k,v in st['previous_data_hashes'].items() if v!=hashes.get(k)}
    assert not any(not k.endswith('2027.parquet') for k in diff),diff
    sch=read_data([folder/f'mbb_schedule_{s}.parquet' for s in range(2023,2028)])
    box=read_data([folder/f'team_box_{s}.parquet' for s in range(2023,2028)])
    pl=read_data([folder/f'player_box_{s}.parquet' for s in range(2023,2028)])
    completed,_=build_rows(sch,box,pl);bm,pm=box_data(box,pl)
    hist=[r for r in completed if int(r['season'])<=2026];pre=ns.neutral_specialist([r for r in hist if int(r['season'])<=2025]);spec=ns.neutral_specialist(hist);he=ps.elo_predict_all(hist)
    hold=[]
    for r in hist:
        if int(r['season'])!=2026:continue
        n=r['neutral_site'];sd=iso.SD_NEUTRAL if n else cd.SD_NON
        ep=cd.elo_neutral(he[r['game_id']],n);tx=terms(iso.ridge_neutral(pre,r['x']),ep,sd,r['x'],n)
        hold.append(dict(tx,actual=float(r['y'][0]),neutral=n,tip=r['tip_utc']))
    home=[r for r in hold if not r['neutral']]
    bal=[r for r in home if .35<=r['elo_neutral']<=.65]
    audit={'all':mean_diag(home),'balanced':mean_diag(bal),'away_favored':mean_diag([r for r in home if r['elo_neutral']<.35]),'home_favored':mean_diag([r for r in home if r['elo_neutral']>.65]),'balanced_nov_dec':mean_diag([r for r in bal if dt(r['tip']).month in (11,12)]),'balanced_other_months':mean_diag([r for r in bal if dt(r['tip']).month not in (11,12)])}
    assert len(bal)==3750 and abs(audit['balanced']['margin_residual']-8.208897208195197)<1e-9
    # Emit the causal diagnostic before evaluating/optimizing any uncertainty parameters.
    print('RAW_HCA_AUDIT '+json.dumps(audit),flush=True)
    ix={r['game_id']:r for r in completed};matched=[]
    for r in rows:
        if r['id'] in iso.QUARANTINE:continue
        g=ix.get(r['id']);assert g and (g['home_team_id'],g['away_team_id'])==(r['home_id'],r['away_id']) and g['neutral_site']==r['neutral'] and abs(float(g['y'][0])-r['actual'])<.001 and abs((dt(g['tip_utc'])-dt(r['tip'])).total_seconds())<=3600,r['id']
        matched.append(r)
    assert len(matched)==874
    for r,x,ep in cd.replay_features(completed,bm,pm,matched):
        r.update(terms(iso.ridge_neutral(spec,x),ep,r['sd'],x,r['neutral']))
        iso.assign(r,'C3',r['raw_margin']);iso.assign(r,'M',r['margin_blend'])
    dc={'holdout':deciles(hold),'matched':deciles(matched)}
    print('RAW_DECILES '+json.dumps(dc),flush=True)
    folds=scale_walk(matched,hold,st)
    anchor=iso.wf_scale(matched,[r['z'] for r in hold],[int(r['actual']>0) for r in hold],st)
    for f,a in zip(folds,anchor):f['constant']=a['scale']
    cohorts=dict(all=matched,competitive=[r for r in matched if not r['neutral'] and conf(r)<.7],market_balanced=[r for r in matched if not r['neutral'] and r['market_ph'] is not None and max(r['market_ph'],1-r['market_ph'])<=.65],remainder=[r for r in matched if r['neutral'] or conf(r)>=.7])
    assert [len(v) for v in cohorts.values()]==[874,250,216,624]
    metrics={k:{c:score(rr,c) for c in CELLS}|{'paired':{a+'-'+b:cluster_ci(rr,a,b) for a,b in [('H','C4'),('S','C4'),('M','C3'),('Mscale','C4'),('H','A'),('S','A')]}} for k,rr in cohorts.items()}
    old=json.loads(Path(args.previous).read_text());parity={k:{c:dict(current=metrics[k][c]['brier'],previous=old['metrics'][k][c]['brier'],delta=metrics[k][c]['brier']-old['metrics'][k][c]['brier']) for c in ('C3','C4')} for k in cohorts}
    print('PARITY '+json.dumps(parity),flush=True)
    assert all(abs(v['delta'])<1e-8 for d in parity.values() for v in d.values()),parity
    top=sorted([r for r in matched if conf(r)<.7 and r['market_ph'] is not None and (r['ph']>=.5)!=(r['market_ph']>=.5)],key=lambda r:-abs(r['ph']-r['market_ph']))[:20]
    result=dict(baseline_parity=parity,baseline_brier_tolerance=1e-8,status='COMPLETED_RECONSTRUCTED_NOT_PROSPECTIVE',source_changes=diff,raw_hca=audit,raw_deciles=dc,folds=folds,metrics=metrics,top20={c:sum((r[c+'_prob']>=.5)==(r['actual']>0) for r in top) for c in CELLS},limitations=['Raw C3 probability blend, M equally weighted neutral implied point margins, HCA fixed 3.0; no change to serving.','H and S independent two-parameter Brier fits; H uses existing team history games capped at 12, floor 1 to avoid divide by zero; not actual full-season sample size. S uses signed log variance ratio versus absolute raw z, never market features.','Prior 2026 holdout chronological and then only prior graded receipts as in C4. Archive reused; no new independent evidence.'])
    Path(args.out).write_text(json.dumps(result,indent=2)+'\n')
    print('RESULT '+json.dumps(result),flush=True)
    # Small row-level diagnostic for independent checking, not a live prediction feed.
    Path(args.out).with_name('diagnostic_rows.json').write_text(json.dumps([{k:r[k] for k in ['id','tip','first_seen','neutral','actual','ph','market_ph','sd','raw_margin','margin_blend','n_home','n_away','elo_neutral']+[c+'_prob' for c in CELLS]} for r in matched],separators=(',',':')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--manifest',required=True);p.add_argument('--previous',required=True);p.add_argument('--out',required=True);main(p.parse_args())
