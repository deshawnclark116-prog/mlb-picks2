"""Role-separated NFL forecasting experiment. Retrospective research only.
Candidates derived from prior appearances, not current-game opportunity or outcome.
"""
import argparse, collections as C, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'nfl_lineup_lab'))
from lineup_evidence import load_depth,before,kickoff,normalize_roles,qb_expected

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
    depth=load_depth([root/'depth_2025.csv.gz',root/'depth_2026.csv.gz'])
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
                ko=kickoff(g); snap=before(depth,t,ko-pd.Timedelta(minutes=90)) if ko is not None and s>=2025 else None
                roles=normalize_roles(snap); qb,_=qb_expected(snap)
                opponent_snap=before(depth,o,ko-pd.Timedelta(minutes=90)) if ko is not None and s>=2025 else None
                opponent_roles=normalize_roles(opponent_snap)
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
                        y=metric(actual.get(pid,{}),m)
                        if not finite(y):coverage[m+'_unresolved']+=1
                        actual_op=metric(actual.get(pid,{}),oppkey)
                        total=sum(metric(v,oppkey) for v in actual.values() if finite(v.get(oppkey)))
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
                        tf=[float(t==home)]
                        for pool in [team_hist[(t,'carries')],team_hist[(t,'targets')],team_hist[(t,'attempts')],team_hist[(o,'carries')],team_hist[(o,'targets')],team_hist[(o,'attempts')],def_hist[(o,oppkey,'ALL')]]:
                            for n in [3,8]:tf.extend([mean(pool[-n:]),median(pool[-n:])])
                        info=roles.get(pid,{}); pos=last['pos']; pos_candidates=[x for x in candidates if x[1]['pos']==pos]
                        ranks=[roles.get(x[0],{}).get('rank',np.nan) for x in pos_candidates]
                        qh=[v for v in hist[qb] if finite(v.get('attempts'))] if qb else []
                        qb_prev=[(mean([metric(z,'attempts') for z in hist[k][-3:] if finite(z.get('attempts'))]),k) for k,v in latest.items() if v['team']==t and v['pos']=='QB' and hist[k]]
                        qb_prev=[x for x in qb_prev if finite(x[0])]
                        dx=[info.get('rank',np.nan),float(pid in roles),float(qb is not None),float(qb==max(qb_prev)[1]) if qb and qb_prev else np.nan,mean([metric(z,'attempts') for z in qh[-3:]]),sum(float(finite(v) and v==1) for v in ranks),sum(float(x[0] in roles) for x in candidates),float(pid==qb),len(opponent_roles)]
                        rows[m].append({'season':s,'week':w,'game':g['game_id'],'pid':pid,'team':t,'pos':last['pos'],'name':str(last['player_display_name']),'actual':y,'actual_op':actual_op,'total':total,'team_features':tf,'depth_features':dx,'depth_available':snap is not None,'base':median(vals),'avg':mean(vals),'op':op,'features':feat})
        # Freeze all histories throughout week.
        for t,o,actual in pending:
            for k in ['carries','targets','attempts']:
                total=sum(metric(p,k) for p in actual.values() if finite(p.get(k)))
                team_hist[(t,k)].append(total)
                def_hist[(o,k,'ALL')].append(total)
            for m,(k,poses) in MARKETS.items():
                for pos in poses:
                    def_hist[(o,m,pos)].append(sum(metric(p,m) for p in actual.values() if p['pos']==pos and finite(p.get(m))))
            for pid,p in actual.items():
                p=dict(p);p['season']=s;p['week']=w;hist[pid].append(p);latest[pid]=p
    inc=json.loads(Path(a.incumbent).read_text())['results'];old=C.defaultdict(list)
    for p in inc:old[(p['season'],p['week'],tm(p['team']),p['market'])].append(p)
    out={'schema':'NFL_TEAM_BUDGET_DEPTH_LAB_V1','production_effect':'NONE','coverage':dict(coverage),'markets':{},'limits':['2025 fit, 2026 consulted retrospective test, not prospective','Depth chart before T90 is expected role, not official active status','Unresolved candidates included in budget constraint but excluded from outcome scoring; no invented zeros','Team totals from observed offensive weekly rows','Oracle inputs unavailable before kickoff','Candidate cohort based on prior appearances, excludes new players without history']}
    def reg(loss='squared_error'):
        return HistGradientBoostingRegressor(loss=loss,max_iter=100,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=8,learning_rate=.06,early_stopping=False,random_state=1203)
    for m,rs in rows.items():
        rs=[p for p in rs if p['season']>=2025 and p['depth_available']]
        valid=lambda p:finite(p['actual']) and finite(p['actual_op']) and p['actual_op']>=0 and p['total']>0
        train=[p for p in rs if p['season']==2025 and valid(p)]
        test=[p for p in rs if p['season']==2026]
        if not train or not test:raise ValueError('missing matched depth cohort')
        X=np.array([p['features'] for p in train]);T=np.array([p['features'] for p in test])
        D=np.column_stack([X,np.array([p['depth_features'] for p in train])]);U=np.column_stack([T,np.array([p['depth_features'] for p in test])])
        e=np.array([p['actual_op'] for p in train]); y=np.array([p['actual'] for p in train])
        totals=np.array([p['total'] for p in train]);z=np.array([p['actual'] for p in test]);f=np.array([p['actual_op'] for p in test]);ft=np.array([p['total'] for p in test])
        groups=C.defaultdict(list)
        for i,p in enumerate(test):groups[(p['game'],p['team'])].append(i)
        unique={}
        for p in train:unique[(p['game'],p['team'])]=p
        tt=list(unique.values())
        budget=reg('poisson').fit(np.array([p['team_features'] for p in tt]),np.array([p['total'] for p in tt]))
        bt=budget.predict(np.array([p['team_features'] for p in test]))
        direct=reg('poisson').fit(X,e).predict(T)
        dep=reg('poisson').fit(D,e).predict(U)
        share=np.clip(reg().fit(D,e/totals).predict(U),0,1)
        for inds in groups.values():
            if share[inds].sum()>1:share[inds]/=share[inds].sum()
        allocated=bt*share
        conditional=model().fit(np.column_stack([D,e]),y)
        base=model().fit(X,y).predict(T)
        depth_direct=model().fit(D,y).predict(U)
        def yards(x):return conditional.predict(np.column_stack([U,x]))
        variants={'prior_opportunity':np.array([p['op'] for p in test]),'direct_count':direct,'depth_count':dep,'team_budget_share':allocated,'actual_team_budget_oracle':ft*share,'actual_player_count_oracle':f}
        points={'direct_yards':base,'depth_direct_yards':depth_direct}
        good=np.array([i for i,p in enumerate(test) if valid(p)])
        for k,v in variants.items():
            points[k]=yards(np.nan_to_num(v,nan=0))
        def report(ii):
            ii=np.array(ii,dtype=int)
            if not len(ii):return {'n':0}
            return {'n':len(ii),'opportunity_mae':{k:float(np.mean(abs(v[ii]-f[ii]))) for k,v in variants.items()},'yardage_mae':{k:float(np.mean(abs(v[ii]-z[ii]))) for k,v in points.items()}}
        matched=[];orig=[];seen=set();exact=[]
        for i in good:
            p=test[i];cand=old[(p['season'],p['week'],p['team'],m)]
            ids=[q for q in cand if q['player_id']==p['pid']]
            hits=ids or [q for q in cand if str(q['player']).strip().casefold()==p['name'].strip().casefold()]
            if len(hits)!=1 or hits[0]['actual']!=p['actual']:continue
            q=hits[0];k=(q['season'],q['week'],q['team'],q['player_id'],m)
            if k in seen:raise ValueError('duplicate incumbent identity')
            seen.add(k);matched.append(i);orig.append(q['median_original'])
            if ids:exact.append(i)
        result={'train':len(train),'test_candidates':len(test),'resolved':len(good),'team_games':len(groups),'all':report(good),'high_prior_usage':report([i for i in good if test[i]['op']>=(8 if m=='rushing_yards' else 5)]),'matched':report(matched),'exact_id_matched':report(exact),'budget_mae':float(np.mean([abs(bt[ii[0]]-ft[ii[0]]) for ii in groups.values()]))}
        if matched:result['matched']['incumbent_mae']=float(np.mean(abs(np.array(orig)-z[matched])))
        out['markets'][m]=result
        print('BUDGET_MARKET '+json.dumps({'market':m,**result},allow_nan=False),flush=True)
    Path(a.out).write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
