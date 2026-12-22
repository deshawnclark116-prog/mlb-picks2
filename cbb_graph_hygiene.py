"""Phase 0 step 1: season-specific provider D-I crosswalk and graph hygiene.
Frozen IDs, baseline alpha and sigma, no roster inputs or routing.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict,Counter
from datetime import timedelta
import numpy as np,pandas as pd
from scipy.special import ndtr
import cbb_cell_c_isolation as iso
import cbb_crossover_cd as cd
import cbb_neutral_challenger as ns
from cbb_crossover_ab import score,cluster_ci,dt
from cbb_component_margin_audit import cohorts,deciles
from cbb_game_engine_v0 import build_rows,read_data,box_data
from cbb_opponent_graph_v0 import Graph,predictions,targets_historical,err,RETENTION

LAMBDA=.5
SIGMA=12.991921593528692
YEARS=range(2023,2028)
def load(a):
    folder=Path(a.data);st=iso.read_manifest(a.manifest)
    hashes={p.name:iso.sha(p) for p in folder.glob('*.parquet')};changes={k:dict(previous=v,current=hashes.get(k)) for k,v in st['previous_data_hashes'].items() if v!=hashes.get(k)}
    assert not any(not k.endswith('2027.parquet') for k in changes),changes
    sch=read_data([folder/f'mbb_schedule_{s}.parquet' for s in YEARS])
    box=read_data([folder/f'team_box_{s}.parquet' for s in YEARS])
    pl=read_data([folder/f'player_box_{s}.parquet' for s in YEARS])
    completed,_=build_rows(sch,box,pl);bm,pm=box_data(box,pl)
    by={s:[g for g in completed if int(g['season'])==s] for s in YEARS}
    ix={r['game_id']:r for r in completed};rr=[]
    for r in cd.load_archive():
        if r['id'] in iso.QUARANTINE:continue
        g=ix.get(r['id']);assert g and (g['home_team_id'],g['away_team_id'])==(r['home_id'],r['away_id']) and g['neutral_site']==r['neutral'] and abs(float(g['y'][0])-r['actual'])<.001 and abs((dt(g['tip_utc'])-dt(r['tip'])).total_seconds())<=3600,r['id']
        rr.append(dict(r,home=g['home'],away=g['away']))
    cs=cohorts(rr);assert [len(v) for v in cs.values()]==[874,250,216,624]
    teams=sorted({t for g in completed for t in (g['home_team_id'],g['away_team_id'])}|{r[k] for r in rr for k in ('home_id','away_id')})
    membership={};audit={}
    # Published SportsDataverse team crosswalk documents the season's D-I list.
    # Unlisted means NOT in that provider's D-I list, not independently adjudicated eligibility.
    for s in YEARS:
        p=folder/f'mbb_team_crosswalk_{s}.parquet';f=pd.read_parquet(p)
        assert {'season','espn_team_id','espn_display_name'}.issubset(f.columns)
        assert set(f['season'].dropna().astype(int))=={s}
        ids=f.espn_team_id.dropna().astype(int).astype(str)
        assert 335<=len(set(ids))<=375 and len(ids)==len(set(ids)),(s,len(f),len(set(ids)))
        membership[s]=set(ids)
        audit[s]=dict(distinct_listed=len(membership[s]),sha256=iso.sha(p),listed_games=sum(g['home_team_id'] in membership[s] and g['away_team_id'] in membership[s] for g in by[s]),all_games=len(by[s]))
    clean={s:[g for g in by[s] if g['home_team_id'] in membership[s] and g['away_team_id'] in membership[s]] for s in YEARS}
    assert all(len(clean[s])>0 for s in YEARS)
    return rr,completed,bm,pm,by,clean,teams,membership,audit,changes

def graph_forecasts(by,team_ids,bm,rr,lam=LAMBDA,kind='raw',fit_class=Graph):
    graphs={s:fit_class(team_ids,by[s],bm,kind) for s in YEARS}
    p=np.zeros(2*len(team_ids));pace=None
    for s in range(2023,2027):
        gr=graphs[s];p=RETENTION*gr.fit(lam,p);pace=gr.pace_prior(len(by[s]),pace)
    return predictions(graphs[2027],lam,p,rr,pace)

def metric(rows,c):
    z=score(rows,c)
    if not z:return None
    e=np.array([r['actual']-r[c+'_margin'] for r in rows])
    return z|dict(residual_sd=float(np.std(e,ddof=1)) if len(e)>1 else None,min_margin=min(r[c+'_margin'] for r in rows),max_margin=max(r[c+'_margin'] for r in rows),margin_mse=float(np.mean(e**2)))

def main(a):
    rr,completed,bm,pm,by,clean,teams,membership,audit,changes=load(a)
    print('CROSSWALK '+json.dumps(audit),flush=True)
    old=json.loads(Path(a.previous_graph).read_text())
    full=graph_forecasts(by,teams,bm,rr);clean_pred=graph_forecasts(clean,teams,bm,rr)
    specialist=ns.neutral_specialist([r for r in completed if int(r['season'])<=2026])
    for r,x,ep in cd.replay_features(completed,bm,pm,rr):
        h=0 if r['neutral'] else iso.HCA;sd=r['sd'];rm=iso.ridge_neutral(specialist,x)
        iso.assign(r,'Elo',iso.as_margin(ep,sd)+h)
        iso.assign(r,'C3',iso.blended_neutral(rm,ep,sd)+h)
    clean_days=defaultdict(list)
    for g in clean[2027]:
        for team in (g['home_team_id'],g['away_team_id']):clean_days[team].append(dt(g['tip_utc']).date())
    for r in rr:
        cut=dt(r['first_seen']).date()-timedelta(days=1)
        for side in ('home','away'):
            t=r[side+'_id'];r[side+'_listed']=t in membership[2027];r[side+'_di_games']=sum(d<cut for d in clean_days[t])
        for key,m in [('G_raw',full[r['id']]),('G_clean',clean_pred[r['id']])]:iso.assign(r,key,m,ndtr(m/SIGMA))
    cs=cohorts(rr)
    for k,rs in cs.items():
        z=metric(rs,'G_raw')
        assert z['wins']==old['metrics'][k]['G_raw']['wins'] and abs(z['brier']-old['metrics'][k]['G_raw']['brier'])<1e-8,('raw parity',k,z['brier'],old['metrics'][k]['G_raw']['brier'])
    # Separate target coverage; never replace missing predictions with a different model.
    both=[r for r in rr if r['home_listed'] and r['away_listed']]
    cs|={'listed_all':both,'unlisted_targets':[r for r in rr if not (r['home_listed'] and r['away_listed'])],
         'listed_market':[r for r in cs['market_balanced'] if r['home_listed'] and r['away_listed']]}
    cells=['A','C3','Elo','G_raw','G_clean']
    metrics={k:{c:metric(rows,c) for c in cells} for k,rows in cs.items()}
    extreme=[]
    for r in sorted(rr,key=lambda r:abs(r['G_raw_margin']),reverse=True)[:20]:
        keys=['id','home','away','home_id','away_id','tip','neutral','actual','home_listed','away_listed','home_di_games','away_di_games','G_raw_margin','G_clean_margin','A_margin']
        extreme.append({k:r[k] for k in keys})
    sparse=[r for r in extreme if min(r['home_di_games'],r['away_di_games'])<4]
    result=dict(status='EXPLORATORY_RECONSTRUCTED_NOT_PROSPECTIVE',membership=audit,metrics=metrics,extreme_20=extreme,top20_unlisted=sum(not(r['home_listed'] and r['away_listed']) for r in extreme),top20_sparse=len(sparse),deciles={c:deciles(rr,c) for c in cells},paired={k:cluster_ci(v,'G_clean','G_raw') for k,v in cs.items() if v},source_changes=changes,limitations=['Provider season-specific D-I list, not independent school-by-school NCAA membership verification. Unlisted = excluded from graph, not automatically verified non-D-I; no exhibition inference.','Identical evaluation IDs, fixed alpha=.5 and fixed 2025–26 holdout sigma; G_clean excludes unlisted edges in every training season. Unknown targets still use graph prior (possibly zero) and are reported separately.','No changes to serving. Reused 874-game exploratory archive; no independent prospective promotion.'])
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n');print('RESULT '+json.dumps(result),flush=True)
    Path(a.out).with_name('hygiene_rows.json').write_text(json.dumps(rr,separators=(',',':'),default=float))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','manifest','previous-graph','out'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
