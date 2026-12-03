"""Role-separated NFL forecasting experiment. Retrospective research only.
Candidates derived from prior appearances, not current-game opportunity or outcome.
"""
import argparse, collections as C, json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

ALIAS={'LAR':'LA','STL':'LA','SD':'LAC','OAK':'LV','WSH':'WAS','JAC':'JAX'}
POS={'QB':'QB','RB':'RB','FB':'RB','WR':'WR','TE':'TE'}
MARKETS={'rushing_yards':('carries',('QB','RB','WR','TE')),
 'receiving_yards':('targets',('RB','WR','TE')),
 'receptions':('targets',('RB','WR','TE')),
 'passing_yards':('attempts',('QB',))}
FLOOR={'carries':1,'targets':1,'attempts':5}
FIELDS=['carries','targets','attempts','rushing_yards','receiving_yards','receptions','passing_yards']
def tm(x):return ALIAS.get(str(x),str(x))
def finite(x):
    try:return math.isfinite(float(x))
    except (ValueError,TypeError):return False
def mean(xs):return float(np.mean(xs)) if xs else np.nan
def median(xs):return float(np.median(xs)) if xs else np.nan
def metric(a,k):return float(a[k]) if finite(a.get(k)) else np.nan
def model():
    return HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=110,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=8,learning_rate=.06,early_stopping=False,random_state=1203)
def stats(rows):
    return {'n':len(rows),'mae':float(np.mean([abs(x[0]-x[1]) for x in rows])),'bias':float(np.mean([x[0]-x[1] for x in rows]))} if rows else {'n':0}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--incumbent',required=True);ap.add_argument('--out',required=True);a=ap.parse_args()
    root=Path(a.root);years=range(2022,2027)
    raw={};coverage=C.Counter()
    for y in years:
        d=pd.read_csv(root/f'player_{y}.csv',low_memory=False,dtype={'player_id':str})
        if 'team' not in d:d['team']=d.recent_team
        d=d[d.season_type.eq('REG')].copy()
        d['team']=d.team.map(tm);d['pos']=d.position.map(POS)
        for k in FIELDS:
            if k not in d:raise ValueError(f'missing {k}')
            d[k]=pd.to_numeric(d[k],errors='coerce')
        if 'player_display_name' not in d:d['player_display_name']=d.get('player_name','')
        d=d[d.player_id.notna()&d.pos.notna()&d.team.ne('nan')]
        dup=d.duplicated(['season','week','team','player_id'],keep=False);coverage['duplicate_raw_rows']+=int(dup.sum());d=d[~dup]
        for (s,w,t),z in d.groupby(['season','week','team']):
            raw[(int(s),int(w),t)]={p['player_id']:p for p in z.to_dict('records')}
    schedule=pd.read_csv(root/'games.csv',low_memory=False)
    schedule=schedule[schedule.season.isin(years)&schedule.game_type.eq('REG')].sort_values(['season','week','gameday','game_id'])
    hist=C.defaultdict(list);latest={};team_hist=C.defaultdict(list);def_hist=C.defaultdict(list);rows=C.defaultdict(list)
    for (s,w),batch in schedule.groupby(['season','week'],sort=True):
        s,w=int(s),int(w);pending=[]
        for g in batch.to_dict('records'):
            if not(finite(g.get('home_score')) and finite(g.get('away_score'))):continue
            home,away=tm(g['home_team']),tm(g['away_team'])
            for t,o in [(home,away),(away,home)]:
                actual=raw.get((s,w,t))
                if not actual:coverage['missing_team_boxes']+=1;continue
                pending.append((t,o,actual))
                for m,(oppkey,poses) in MARKETS.items():
                    if m not in ('rushing_yards','receiving_yards'):continue
                    candidates=[]
                    for pid,last in latest.items():
                        if last['team']!=t or last['pos'] not in poses:continue
                        if not ((last['season']==s and 0<w-last['week']<=3) or (last['season']==s-1 and w<=3 and last['week']>=14)):continue
                        h=[p for p in hist[pid] if p['team']==t]
                        if len(h)<2:continue
                        opportunities=[metric(p,oppkey) for p in h[-3:]]
                        if not all(finite(x) for x in opportunities):continue
                        op=mean(opportunities)
                        if op<FLOOR[oppkey]:continue
                        candidates.append((pid,last,h,op))
                    candidates.sort(key=lambda x:(-x[3],x[0]))
                    for rank,(pid,last,h,op) in enumerate(candidates,1):
                        coverage[m+'_eligible']+=1
                        if pid not in actual:coverage[m+'_unresolved']+=1;continue
                        y=metric(actual[pid],m)
                        if not finite(y):coverage[m+'_unresolved']+=1;continue
                        # Only prior history; distinct market exposure and within-team competition.
                        feat=[float(t==home),rank,op,len(h),*[float(last['pos']==p) for p in ('QB','RB','WR','TE')]]
                        for n in [2,3,6,12]:
                            z=h[-n:]
                            for k in FIELDS:
                                v=[metric(p,k) for p in z if finite(p.get(k))]
                                feat.extend([mean(v),median(v)])
                            valid=[p for p in z if finite(p.get(oppkey)) and finite(p.get(m))]
                            exposure=sum(metric(p,oppkey) for p in valid)
                            feat.extend([sum(metric(p,m) for p in valid)/(exposure+1),exposure/max(1,len(valid)),mean([float(metric(p,oppkey)==0) for p in valid])])
                        for pool in [team_hist[(t,oppkey)],def_hist[(o,m,last['pos'])]]:
                            for n in [3,8]:feat.extend([mean(pool[-n:]),median(pool[-n:])])
                        denom=sum(x[3] for x in candidates)
                        feat.extend([op/max(denom,1),denom,rank/max(1,len(candidates))])
                        vals=[metric(p,m) for p in h[-3:] if finite(p.get(m))]
                        if not vals:continue
                        rows[m].append({'season':s,'week':w,'game':g['game_id'],'pid':pid,'team':t,'pos':last['pos'],'name':str(last['player_display_name']),'actual':y,'actual_op':metric(actual[pid],oppkey),'base':median(vals),'avg':mean(vals),'op':op,'features':feat})
        # Freeze all histories throughout week.
        for t,o,actual in pending:
            for k in ['carries','targets','attempts']:
                team_hist[(t,k)].append(sum(metric(p,k) for p in actual.values() if finite(p.get(k))))
            for m,(k,poses) in MARKETS.items():
                for pos in poses:
                    def_hist[(o,m,pos)].append(sum(metric(p,m) for p in actual.values() if p['pos']==pos and finite(p.get(m))))
            for pid,p in actual.items():
                p=dict(p);p['season']=s;p['week']=w;hist[pid].append(p);latest[pid]=p
    inc=json.loads(Path(a.incumbent).read_text())['results'];old=C.defaultdict(list)
    for p in inc:old[(p['season'],p['week'],tm(p['team']),p['market'])].append(p)
    out={'schema':'NFL_EXPOSURE_MARGINAL_DISTRIBUTION_V1','production_effect':'NONE','coverage':dict(coverage),'markets':{},'limits':['Consulted 2024-26 retrospective seasons; no promotion','Resolved prior-appearance cohort, not verified active lineup','Actual opportunity only a training outcome or explicit oracle; never a deployable inference input','Threshold scores on common fixed grid, not sportsbook lines','Yardage median resolved on five-yard grid; negative outcomes grouped below zero']}
    grid=np.arange(0,201,5)
    def classifier(monotonic=None):
        return HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=8,learning_rate=.08,early_stopping=False,random_state=1203,monotonic_cst=monotonic)
    def expanded(x,ks,exposure=None):
        z=np.repeat(x,len(ks),axis=0)
        if exposure is not None:z=np.column_stack([z,np.repeat(exposure,len(ks))])
        return np.column_stack([z,np.tile(ks,len(x))])
    def survival(model,x,exposure=None):
        return model.predict_proba(expanded(x,grid,exposure))[:,1].reshape(len(x),len(grid))
    def med(s):
        return np.maximum(0,5*(np.sum(s>=.5,axis=1)-1))
    for m,rs in rows.items():
        rs=[p for p in rs if finite(p['actual_op']) and p['actual_op']>=0]
        train=[p for p in rs if p['season']<=2023];test=[p for p in rs if p['season']>=2024]
        X=np.array([p['features'] for p in train]);Y=np.array([p['actual'] for p in train]);T=np.array([p['features'] for p in test]);Z=np.array([p['actual'] for p in test])
        cap=36 if m=='rushing_yards' else 20
        E=np.minimum(cap,np.array([p['actual_op'] for p in train],dtype=int));F=np.minimum(cap,np.array([p['actual_op'] for p in test],dtype=int))
        direct=classifier([0]*X.shape[1]+[-1]).fit(expanded(X,grid),(Y[:,None]>=grid).ravel())
        conditional=classifier([0]*(X.shape[1]+1)+[-1]).fit(expanded(X,grid,E),(Y[:,None]>=grid).ravel())
        exposure=classifier().fit(X,E)
        weights=exposure.predict_proba(T)
        pred=survival(direct,T);compound=np.zeros_like(pred)
        for j,k in enumerate(exposure.classes_):
            compound+=weights[:,j,None]*survival(conditional,T,np.full(len(T),k))
        oracle=survival(conditional,T,F)
        l1=model().fit(X,Y).predict(T)
        preds={'direct_cdf':pred,'marginal_exposure':compound,'actual_exposure_oracle':oracle}
        target=(Z[:,None]>=grid)
        def report(ii):
            ii=np.asarray(ii,dtype=int)
            if not len(ii):return {'n':0}
            r={'n':len(ii),'direct_l1_mae':float(np.mean(abs(l1[ii]-Z[ii]))),'exposure_mae':float(np.mean(abs(weights[ii]@exposure.classes_-F[ii])))}
            for key,p in preds.items():
                q=np.clip(p[ii],1e-8,1-1e-8); yy=target[ii]
                r[key]={'mae':float(np.mean(abs(med(p[ii])-Z[ii]))),'grid_brier':float(np.mean((q-yy)**2)),'grid_logloss':float(np.mean(-yy.astype(float)*np.log(q)-(1-yy.astype(float))*np.log(1-q)))}
            return r
        result={'train':len(train),'test':len(test),'years':{str(y):report([i for i,p in enumerate(test) if p['season']==y]) for y in [2024,2025,2026]},'high_prior_usage_2026':report([i for i,p in enumerate(test) if p['season']==2026 and p['op']>= (8 if m=='rushing_yards' else 5)])}
        matches=[];orig=[];keys=set()
        for i,p in enumerate(test):
            cand=old[(p['season'],p['week'],p['team'],m)]
            hits=[z for z in cand if z['player_id']==p['pid']] or [z for z in cand if str(z['player']).strip().casefold()==p['name'].strip().casefold()]
            if len(hits)!=1 or hits[0]['actual']!=p['actual']:continue
            q=hits[0];k=(q['season'],q['week'],q['team'],q['player_id'],m)
            if k in keys:raise ValueError('duplicate match')
            keys.add(k);matches.append(i);orig.append(q['median_original'])
        result['matched']=report(matches)
        if matches:result['matched']['incumbent_mae']=float(np.mean(abs(np.array(orig)-Z[matches])))
        out['markets'][m]=result
        print('EXPOSURE_MARKET '+json.dumps({'market':m,**result},allow_nan=False),flush=True)
    Path(a.out).write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
