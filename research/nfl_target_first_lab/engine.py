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
    identities=pd.read_csv(root/'players.csv',dtype=str,low_memory=False)
    ids=identities[['gsis_id','pfr_id']].dropna().drop_duplicates()
    ids=ids[~ids.duplicated('pfr_id',keep=False)&~ids.duplicated('gsis_id',keep=False)]
    idmap=dict(zip(ids.pfr_id,ids.gsis_id))
    snap_index=C.defaultdict(list);snap_exact={}
    for year in years:
        q=pd.read_csv(root/f'snaps_{year}.csv',low_memory=False,dtype={'pfr_player_id':str})
        q=q[q.game_type.eq('REG')].copy()
        q['pid']=q.pfr_player_id.map(idmap);q['team']=q.team.map(tm)
        q=q[q.pid.notna()]
        for c in ['offense_snaps','offense_pct']:q[c]=pd.to_numeric(q[c],errors='coerce')
        q=q[~q.duplicated(['season','week','team','pid'],keep=False)]
        for v in q.to_dict('records'):
            if not(finite(v['offense_snaps']) and finite(v['offense_pct'])):continue
            k=(int(v['season']),int(v['week']),v['team'],v['pid'])
            snap_exact[k]=v;snap_index[(v['team'],v['pid'])].append(v)
    for vv in snap_index.values():vv.sort(key=lambda x:(x['season'],x['week']))
    coverage['unique_snap_identities']=len(idmap);coverage['matched_snap_rows']=len(snap_exact)
    def past_snaps(t,pid,s,w):
        return [v for v in snap_index[(t,pid)] if (v['season'],v['week'])<(s,w)]
    def snap_features(t,pid,s,w,oppkey,h,candidates):
        old=past_snaps(t,pid,s,w); sf=[]
        if not old:return None
        for n in [1,2,4,8]:
            z=old[-n:]
            for k in ['offense_snaps','offense_pct']:
                sf.extend([mean([v[k] for v in z]),median([v[k] for v in z])])
            joined=[(v,snap_exact.get((v['season'],v['week'],t,pid))) for v in h[-n:]]
            joined=[(v,q) for v,q in joined if q is not None and q['offense_snaps']>0 and finite(v.get(oppkey))]
            sf.extend([sum(v[oppkey] for v,q in joined)/max(1,sum(q['offense_snaps'] for v,q in joined)),len(joined)])
        last=old[-1]
        sf.extend([float(last['season']==s),w-last['week'] if last['season']==s else np.nan,len(old)])
        peers=[]
        for q,r,hist,op in candidates:
            if q==pid or r['pos']!=h[-1]['pos']:continue
            zz=past_snaps(t,q,s,w)
            if zz:peers.append(mean([v['offense_pct'] for v in zz[-3:]]))
        sf.extend([len(peers),sum(peers),max(peers) if peers else 0])
        return sf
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
                        sf=snap_features(t,pid,s,w,oppkey,h,candidates)
                        acsnap=snap_exact.get((s,w,t,pid),{})
                        # Regime features use chronological opportunity and snap changes, not future labels.
                        seq=np.array([metric(v,oppkey) for v in h[-8:]],dtype=float)
                        seq=seq[np.isfinite(seq)]
                        sx=[float(seq[-1]),float(np.std(seq)),float(np.median(abs(np.diff(seq)))) if len(seq)>1 else 0.]
                        for n in [2,3,4]:
                            older=seq[:-n];recent=seq[-n:]
                            sx.extend([float(np.mean(recent)-np.mean(older)) if len(older) else np.nan,float(np.mean(recent)/(np.mean(older)+1)) if len(older) else np.nan])
                        sp=past_snaps(t,pid,s,w)
                        sv=np.array([v['offense_pct'] for v in sp[-8:]],dtype=float)
                        sx.extend([float(np.std(sv)) if len(sv) else np.nan,float(sv[-1]-np.mean(sv[:-1])) if len(sv)>1 else np.nan,float(np.mean(sv[-2:])-np.mean(sv[:-2])) if len(sv)>2 else np.nan])
                        sx.extend([float(np.mean(seq==0)),float(np.max(seq)-np.min(seq))])
                        rows[m].append({'season':s,'week':w,'game':g['game_id'],'pid':pid,'team':t,'pos':last['pos'],'name':str(last['player_display_name']),'actual':y,'actual_op':actual_op,'total':total,'team_features':tf,'depth_features':dx,'depth_available':snap is not None,'snap_features':sf,'regime_features':sx,'actual_snaps':metric(acsnap,'offense_snaps'),'past_values':[metric(v,m) for v in h[-8:] if finite(v.get(m))],'base':median(vals),'avg':mean(vals),'op':op,'features':feat})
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
    from sklearn.linear_model import LogisticRegression
    from scipy.special import logit,expit
    from sklearn.metrics import roc_auc_score
    out={'schema':'NFL_TARGET_FIRST_V1','production_effect':'NONE','coverage':dict(coverage),'markets':{},'limitations':['2026 consulted retrospective evaluation; no promotion','Candidate selection based on previous appearances, not verified active players','One common target for every model: max market floor, ceil(.55 * previous three-game mean / 5)*5','Fixed prior mean is not incumbent published mean; not a production head-to-head','Full-card metrics condition on resolved candidates; unresolved-player risk separately disclosed','Calibration trained only on 2025 weeks 13–18; no 2026 fitting','No sportsbook lines']}
    def cls(mono=None):
        return HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=8,learning_rate=.08,early_stopping=False,random_state=1203,monotonic_cst=mono)
    grid=np.arange(0,201,5)
    def expand(x):
        return np.column_stack([np.repeat(x,len(grid),axis=0),np.tile(grid,len(x))])
    def calibrate(p,y,q):
        x=logit(np.clip(p,.001,.999)).reshape(-1,1)
        lr=LogisticRegression(C=1.).fit(x,y)
        return lr.predict_proba(logit(np.clip(q,.001,.999)).reshape(-1,1))[:,1]
    for m,rs in rows.items():
        floor=30 if m=='rushing_yards' else 25
        def admissible(p):
            return p['depth_available'] and p['snap_features'] is not None and p['season']>=2025 and p['avg']>=floor and max(floor,5*math.ceil(.55*p['avg']/5))<=200
        def valid(p):return finite(p['actual'])
        cand=[p for p in rs if admissible(p)]
        for p in cand:p['target']=max(floor,5*math.ceil(.55*p['avg']/5))
        tr=[p for p in cand if p['season']==2025 and p['week']<=12 and valid(p)]
        ca=[p for p in cand if p['season']==2025 and p['week']>=13 and valid(p)]
        te=[p for p in cand if p['season']==2026]
        # Predictions include unresolved eligible identities before ranking. No outcome-based filtering.
        def mat(rr):return np.array([p['features']+p['depth_features']+p['snap_features']+p['regime_features'] for p in rr])
        def labels(rr):return np.array([p['actual']>=p['target'] for p in rr],dtype=int)
        def targets(rr):return np.array([p['target'] for p in rr])
        def tx(rr):return np.column_stack([mat(rr),targets(rr)])
        X=mat(tr);Y=np.array([p['actual'] for p in tr])
        cdf=cls([0]*X.shape[1]+[-1]).fit(expand(X),(Y[:,None]>=grid).ravel())
        direct=cls().fit(tx(tr),labels(tr))
        # Baseline uses the same target in each past game, beta(2,2) smoothing.
        def raw(rr):
            g=cdf.predict_proba(tx(rr))[:,1]
            d=direct.predict_proba(tx(rr))[:,1]
            h=np.array([(2+sum(v>=p['target'] for v in p['past_values']))/(4+len(p['past_values'])) for p in rr])
            return {'history':h,'direct_cdf':g,'target_direct':d}
        cp=raw(ca);tp=raw(te);preds=dict(tp)
        for k in tp:preds[k+'_calibrated']=calibrate(cp[k],labels(ca),tp[k])
        good=np.array([i for i,p in enumerate(te) if valid(p)],dtype=int)
        outcome=np.array([int(p['actual']>=p['target']) if valid(p) else -1 for p in te])
        def score(ii,v):
            ii=np.array(ii,dtype=int)
            if not len(ii):return {'n':0}
            q=np.clip(v[ii],1e-8,1-1e-8);y=outcome[ii]
            if np.any(y<0):raise ValueError('unresolved score')
            return {'n':len(ii),'hits':int(y.sum()),'hit_rate':float(y.mean()),'mean_p':float(q.mean()),'brier':float(np.mean((q-y)**2)),'logloss':float(np.mean(-y*np.log(q)-(1-y)*np.log(1-q))),'auc':float(roc_auc_score(y,q)) if len(set(y))==2 else None,'mean_target':float(np.mean([te[i]['target'] for i in ii]))}
        groups=C.defaultdict(list)
        for i,p in enumerate(te):groups[p['game']].append(i)
        result={'train':len(tr),'calibration':len(ca),'candidate_n':len(te),'resolved_n':len(good),'games':len(groups),'models':{}}
        for k,v in preds.items():
            selected=[]
            for gg in groups.values():
                selected.extend(sorted(gg,key=lambda i:(-v[i],te[i]['pid'],te[i]['team']))[:4])
            resolved=[i for i in selected if outcome[i]>=0]
            conf=[i for i in selected if v[i]>=.60]
            conf_res=[i for i in conf if outcome[i]>=0]
            result['models'][k]={'all':score(good,v),'top4':score(resolved,v),'top4_selected':len(selected),'top4_unresolved':len(selected)-len(resolved),'top4_60plus':score(conf_res,v),'top4_60plus_selected':len(conf),'probability_bins':{str(b):score([i for i in good if b/10<=v[i]<(b+1)/10 or (b==9 and v[i]==1)],v) for b in range(10)}}
        out['markets'][m]=result
        print('TARGET_MARKET '+json.dumps({'market':m,**result},allow_nan=False),flush=True)
    Path(a.out).write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
