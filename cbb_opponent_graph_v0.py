"""Isolate opponent-adjusted raw score vs possession-normalized efficiency.
Research only. No roster or leverage inputs; no market features, calibration routing.
"""
from pathlib import Path
from collections import defaultdict
from datetime import timedelta
import argparse,json
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.special import ndtr
import cbb_cell_c_isolation as iso
import cbb_crossover_cd as cd
from cbb_crossover_ab import score,cluster_ci,dt
from cbb_component_margin_audit import cohorts,deciles
from cbb_game_engine_v0 import build_rows,read_data,box_data

PENALTIES=(.5,1.,2.,4.,8.)
RETENTION=.75
HCA=3.
AVG_PACE=68.5
BASE={'raw':105*AVG_PACE/100,'eff':105.}

class Graph:
    """Joint offensive and defensive-allowance terms; no home coefficient fit.
    Both team scores enter a single sparse linear system. Prior is fixed 75%
    of prior-season fitted terms (same for raw and normalized cells).
    """
    def __init__(self,teams,games,boxmap,kind):
        self.teams=teams;self.index={t:i for i,t in enumerate(teams)};self.n=len(teams);self.kind=kind
        self.rows=sorted(games,key=lambda g:(dt(g['tip_utc']),g['game_id']))
        self.days=np.array([dt(g['tip_utc']).date().toordinal() for g in self.rows])
        mapping=[];target=[];paces=[]
        for i,g in enumerate(self.rows):
            h,a=self.index[g['home_team_id']],self.index[g['away_team_id']]
            hb,ab=boxmap[(g['game_id'],g['home_team_id'])],boxmap[(g['game_id'],g['away_team_id'])]
            pace=(hb['poss']+ab['poss'])/2
            edge=0 if g['neutral_site'] else HCA
            mult=100/pace if kind=='eff' else 1
            mapping.extend([(h,self.n+a),(a,self.n+h)])
            target.extend([(hb['score']-edge/2)*mult-BASE[kind],(ab['score']+edge/2)*mult-BASE[kind]])
            paces.append((h,a,pace))
        self.X=sparse.csr_matrix((np.ones(4*len(self.rows)),(np.repeat(np.arange(2*len(self.rows)),2),np.array(mapping,dtype=int).ravel())),shape=(2*len(self.rows),2*self.n))
        self.y=np.array(target);self.paces=paces
        self.eye=sparse.eye(2*self.n,format='csc')
    def fit(self,lam,prior,count=None):
        c=len(self.rows) if count is None else int(count)
        X=self.X[:2*c];y=self.y[:2*c]
        return spsolve((X.T@X).tocsc()+lam*self.eye,X.T@y+lam*prior)
    def count_before(self,cut):
        return int(np.searchsorted(self.days,cut.toordinal(),side='left'))
    def pace_prior(self,count,oldpace=None):
        # Identical projected pace for both cells; fixed 3 prior pseudo-games.
        prior=np.ones(self.n)*AVG_PACE if oldpace is None else AVG_PACE+.75*(oldpace-AVG_PACE)
        tot=3*prior;num=np.full(self.n,3.)
        for h,a,p in self.paces[:count]:
            tot[h]+=p;tot[a]+=p;num[h]+=1;num[a]+=1
        return tot/num
    def predict(self,params,pace,home,away,neutral):
        h,a=self.index[home],self.index[away]
        m=params[h]+params[self.n+a]-params[a]-params[self.n+h]
        if self.kind=='eff':m*=float((pace[h]+pace[a])/2)/100
        return float(m+(0 if neutral else HCA))

def targets_historical(games):
    # Simulate a 24-hour pre-tip receipt with the same conservative day embargo
    # as the archive; prior dates only, not estimated final whistle times.
    return [dict(id=g['game_id'],home_id=g['home_team_id'],away_id=g['away_team_id'],neutral=g['neutral_site'],
                actual=float(g['y'][0]),first_seen=(dt(g['tip_utc'])-timedelta(hours=24)).isoformat()) for g in games]
def predictions(graph,lam,prior,queries,oldpace):
    group=defaultdict(list)
    for r in queries:group[dt(r['first_seen']).date()-timedelta(days=1)].append(r)
    out={}
    for cut,rr in sorted(group.items()):
        count=graph.count_before(cut)
        p=graph.fit(lam,prior,count);pace=graph.pace_prior(count,oldpace)
        for r in rr:out[r['id']]=graph.predict(p,pace,r['home_id'],r['away_id'],r['neutral'])
    assert len(out)==len(queries)
    return out
def err(queries,values):
    e=np.array([r['actual']-values[r['id']] for r in queries])
    return dict(n=len(e),mse=float(np.mean(e**2)),mae=float(np.mean(np.abs(e))),residual_sd=float(np.std(e,ddof=1)),mean_residual=float(e.mean()))
def main(a):
    folder=Path(a.data);st=iso.read_manifest(a.manifest)
    hashes={p.name:iso.sha(p) for p in folder.glob('*.parquet')};changes={k:dict(previous=v,current=hashes.get(k)) for k,v in st['previous_data_hashes'].items() if v!=hashes.get(k)}
    assert not any(not k.endswith('2027.parquet') for k in changes),changes
    sch=read_data([folder/f'mbb_schedule_{s}.parquet' for s in range(2023,2028)])
    box=read_data([folder/f'team_box_{s}.parquet' for s in range(2023,2028)])
    pl=read_data([folder/f'player_box_{s}.parquet' for s in range(2023,2028)])
    completed,_=build_rows(sch,box,pl);bm,_=box_data(box)
    by={s:[g for g in completed if int(g['season'])==s] for s in range(2023,2028)}
    ix={r['game_id']:r for r in completed};rr=[]
    for r in cd.load_archive():
        if r['id'] in iso.QUARANTINE:continue
        g=ix.get(r['id']);assert g and (g['home_team_id'],g['away_team_id'])==(r['home_id'],r['away_id']) and g['neutral_site']==r['neutral'] and abs(float(g['y'][0])-r['actual'])<.001 and abs((dt(g['tip_utc'])-dt(r['tip'])).total_seconds())<=3600,r['id']
        rr.append(r)
    cs=cohorts(rr);assert [len(v) for v in cs.values()]==[874,250,216,624]
    teams=sorted({t for g in completed for t in (g['home_team_id'],g['away_team_id'])}|{r[k] for r in rr for k in ('home_id','away_id')})
    validation=targets_historical(by[2025]);hold=targets_historical(by[2026])
    diagnostics={}
    for kind,key in [('raw','G_raw'),('eff','G_eff')]:
        graphs={s:Graph(teams,by[s],bm,kind) for s in by}
        pace23=graphs[2023].pace_prior(len(by[2023]))
        pace24=graphs[2024].pace_prior(len(by[2024]),pace23)
        pace25=graphs[2025].pace_prior(len(by[2025]),pace24)
        pace26=graphs[2026].pace_prior(len(by[2026]),pace25)
        candidates=[]
        for l in PENALTIES:
            prior24=RETENTION*graphs[2023].fit(l,np.zeros(2*len(teams)))
            prior25=RETENTION*graphs[2024].fit(l,prior24)
            v=predictions(graphs[2025],l,prior25,validation,pace24)
            candidates.append((l,err(validation,v),prior25))
        l,va,p25=min(candidates,key=lambda x:x[1]['mse'])
        p26=RETENTION*graphs[2025].fit(l,p25)
        h=predictions(graphs[2026],l,p26,hold,pace25)
        hstats=err(hold,h)
        # One fixed probability conversion based solely on 2026
        # historical prediction residuals; no 2027 outcome optimization.
        sd=hstats['residual_sd']
        p27=RETENTION*graphs[2026].fit(l,p26)
        live=predictions(graphs[2027],l,p27,rr,pace26)
        for r in rr:
            m=live[r['id']];iso.assign(r,key,m,ndtr(m/sd))
        diagnostics[key]=dict(alpha=l,validation=[dict(alpha=k,**z) for k,z,_ in candidates],holdout=hstats,sd=sd)
        print('FIT '+json.dumps({key:diagnostics[key]}),flush=True)
    cells=['A','G_raw','G_eff']
    metrics={k:{c:score(rows,c)|dict(min_margin=min(r[c+'_margin'] for r in rows),max_margin=max(r[c+'_margin'] for r in rows),margin_mse=float(np.mean([(r[c+'_margin']-r['actual'])**2 for r in rows]))) for c in cells}|{'paired':{c+'-A':cluster_ci(rows,c,'A') for c in cells[1:]}} for k,rows in cs.items()}
    result=dict(status='EXPLORATORY_RECONSTRUCTED_NOT_PROSPECTIVE',training=diagnostics,metrics=metrics,deciles={c:deciles(rr,c) for c in cells},source_changes=changes,limitations=['Same 874 IDs; prior seasons verified by hash, 2027 mutable reconstruction. No fresh validation sample.','No market inputs; 2025 point margin MSE selects one L2 pseudo-observation penalty for each graph; 2026 pregame residual SD sets fixed probit. No 2027 labels used for fitting.','Fixed 3 point HCA, same 75% offseason graph prior for both; raw scores versus possession-normalized scores times projected tempo. Both use all available eligible boxscore games, not independently verified D-I-only membership; no garbage-time discount or roster data.','Pace estimated from shared boxscore possessions with prior; overtime not separately adjusted. Results only justify more testing, not deployment.'])
    Path(a.out).write_text(json.dumps(result,indent=2)+'\n');print('RESULT '+json.dumps(result),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','manifest','out'):p.add_argument('--'+k,required=True)
    main(p.parse_args())
