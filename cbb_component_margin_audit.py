"""Read-only component audit against exact Phase 0 frozen cohorts."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.special import ndtri
import cbb_cell_c_isolation as iso
import cbb_crossover_cd as cd
import cbb_probability_stress as ps
import cbb_neutral_challenger as ns
from cbb_crossover_ab import score,conf,dt

CELLS=['A','C1carry','C1reset','C2','C3']
def cohorts(rr):
    return dict(all=rr,competitive=[r for r in rr if not r['neutral'] and conf(r)<.7],
        market_balanced=[r for r in rr if not r['neutral'] and r['market_ph'] is not None and max(r['market_ph'],1-r['market_ph'])<=.65],
        remainder=[r for r in rr if r['neutral'] or conf(r)>=.7])
def deciles(rr,key,order=None):
    res=[]
    for g in np.array_split(sorted(rr,key=lambda r:(r[(order or key)+'_margin'],r['id'])),10):
        y=np.array([r['actual'] for r in g]);m=np.array([r[key+'_margin'] for r in g]);p=np.array([r[key+'_prob'] for r in g])
        res.append(dict(n=len(g),projected=float(m.mean()),actual=float(y.mean()),min=float(m.min()),max=float(m.max()),residual=float((y-m).mean()),residual_sd=float(np.std(y-m,ddof=1)),home_win_rate=float(np.mean(y>0)),mean_home_probability=float(p.mean())))
    return res
def main(a):
    from cbb_game_engine_v0 import read_data,build_rows,box_data
    st=iso.read_manifest(a.manifest);folder=Path(a.data)
    hashes={p.name:iso.sha(p) for p in folder.glob('*.parquet')};changes={k:dict(previous=v,current=hashes.get(k)) for k,v in st['previous_data_hashes'].items() if v!=hashes.get(k)}
    assert not any(not k.endswith('2027.parquet') for k in changes)
    sch=read_data([folder/f'mbb_schedule_{s}.parquet' for s in range(2023,2028)])
    box=read_data([folder/f'team_box_{s}.parquet' for s in range(2023,2028)])
    pl=read_data([folder/f'player_box_{s}.parquet' for s in range(2023,2028)])
    completed,_=build_rows(sch,box,pl);bm,pm=box_data(box,pl)
    hist=[r for r in completed if int(r['season'])<=2026];spec=ns.neutral_specialist(hist)
    ix={r['game_id']:r for r in completed};rows=[]
    for r in cd.load_archive():
        if r['id'] in iso.QUARANTINE:continue
        g=ix.get(r['id']);assert g and (g['home_team_id'],g['away_team_id'])==(r['home_id'],r['away_id']) and g['neutral_site']==r['neutral'] and abs(float(g['y'][0])-r['actual'])<.001 and abs((dt(g['tip_utc'])-dt(r['tip'])).total_seconds())<=3600,r['id']
        rows.append(r)
    assert len(rows)==874
    reset=dict(iso.reset_elo(completed,rows))
    for r,x,ep in cd.replay_features(completed,bm,pm,rows):
        h=0 if r['neutral'] else iso.HCA;sd=r['sd'];rm=iso.ridge_neutral(spec,x)
        for key,m in [('C1carry',iso.as_margin(ep,sd)),('C1reset',iso.as_margin(reset[r['id']],sd)),('C2',rm),('C3',iso.blended_neutral(rm,ep,sd))]:iso.assign(r,key,m+h)
        r['elo_carry_delta']=float(400*np.log10(np.clip(ep,1e-8,1-1e-8)/(1-np.clip(ep,1e-8,1-1e-8))))
        r['elo_reset_delta']=float(400*np.log10(np.clip(reset[r['id']],1e-8,1-1e-8)/(1-np.clip(reset[r['id']],1e-8,1-1e-8))))
        r['raw_mech_neutral']=float(cd.neutral_x(x)[0])
    cs=cohorts(rows);assert [len(v) for v in cs.values()]==[874,250,216,624]
    metrics={k:{c:score(rr,c)|dict(min_margin=min(r[c+'_margin'] for r in rr),max_margin=max(r[c+'_margin'] for r in rr),mean_margin=float(np.mean([r[c+'_margin'] for r in rr]))) for c in CELLS} for k,rr in cs.items()}
    old=json.loads(Path(a.previous).read_text())
    parity={k:{c:metrics[k][c]['brier']-old['metrics'][k][c]['brier'] for c in CELLS} for k in cs}
    assert max(abs(v) for d in parity.values() for v in d.values())<1e-8,parity
    result=dict(status='AUDIT_RECONSTRUCTED_NOT_PROSPECTIVE',metrics=metrics,own_deciles={c:deciles(rows,c) for c in CELLS},shared_C3_deciles={c:deciles(rows,c,'C3') for c in CELLS},elo_delta_range={k:[min(r[k] for r in rows),max(r[k] for r in rows)] for k in ('elo_carry_delta','elo_reset_delta')},ridge_alpha=ns.NEUTRAL_ALPHA,neutral_training_games=sum(r['neutral_site'] for r in hist),ridge_training_total=len(hist),source_changes=changes,parity=parity,
      limitations=['No margin of victory update in Elo; logistic with 400-point denominator and probit inverse times fixed SD; no linear divisor.','Ridge trained only on neutral-site rows, sign-swapped; alpha 300; profiles include fixed league pseudo-games and last 12 discounted current games.','Identical historical cohort and reconstructed features, not new independent prospective trial.'])
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n');print('RESULT '+json.dumps(result),flush=True)
    Path(a.out).with_name('component_rows.json').write_text(json.dumps([{k:r[k] for k in ['id','tip','first_seen','neutral','actual','ph','market_ph','sd','elo_carry_delta','elo_reset_delta','raw_mech_neutral']+[c+s for c in CELLS for s in ('_margin','_prob')]} for r in rows],separators=(',',':')))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for arg in ['data','manifest','previous','out']:p.add_argument('--'+arg,required=True)
    main(p.parse_args())
