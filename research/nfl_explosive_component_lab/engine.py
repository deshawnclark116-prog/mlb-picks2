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
    # Split each attributed play into a capped ordinary component and excess explosive yards.
    # Thresholds predeclared: 15 rush, 20 receiving; negative yardage retained.
    # Strict equality with official player-game yards is mandatory before component labels enter training.
    split=C.defaultdict(lambda:np.zeros(4));play_audit=C.Counter()
    for year in years:
        cols={'game_id','season_type','posteam','defteam','rusher_player_id','receiver_player_id','rush_attempt','pass_attempt','complete_pass','rushing_yards','receiving_yards','two_point_attempt','sack','play_type'}
        d=pd.read_csv(root/f'pbp_{year}.csv.gz',usecols=lambda x:x in cols,low_memory=False,dtype={'rusher_player_id':str,'receiver_player_id':str})
        if not cols.issubset(d.columns):raise ValueError('PBP missing '+str(cols-set(d.columns)))
        d=d[d.season_type.eq('REG')&d.posteam.notna()&d.play_type.ne('no_play')&d.two_point_attempt.ne(1)].copy()
        d['posteam']=d.posteam.map(tm)
        for m,idcol,flag,cut in [('rushing_yards','rusher_player_id','rush_attempt',15),('receiving_yards','receiver_player_id','pass_attempt',20)]:
            z=d[d[flag].eq(1)&d[idcol].notna()].copy()
            if m=='receiving_yards':z=z[z.sack.ne(1)]
            z[m]=pd.to_numeric(z[m],errors='coerce')
            # Incomplete attributed targets are zero receiving yards by definition.
            if m=='receiving_yards':z.loc[z.complete_pass.eq(0)&z[m].isna(),m]=0
            z=z[z[m].notna()]
            z['ordinary']=np.minimum(z[m],cut);z['excess']=np.maximum(z[m]-cut,0);z['explosive']=z[m].gt(cut)
            for (gid,t,pid),q in z.groupby(['game_id','posteam',idcol]):
                split[(str(gid),t,str(pid),m)]=np.array([q.ordinary.sum(),q.excess.sum(),q.explosive.sum(),len(q)],float)
            play_audit[m+'_'+str(year)]=len(z)
    def component(gid,t,pid,m,box):
        v=split.get((gid,t,pid,m))
        y=metric(box,m);op=metric(box,MARKETS[m][0])
        # No missing plays silently mapped to zero unless official count and yards are both explicit zero.
        if v is None and y==0 and op==0:return np.zeros(4)
        if v is None or not(finite(y) and finite(op)) or abs(v[0]+v[1]-y)>1e-8 or v[3]!=op:return None
        return v
    comp_hist=C.defaultdict(list);def_comp=C.defaultdict(list)
    def comp_profile(t,pid,o,m,pos):
        h=comp_hist[(t,pid,m)];d=def_comp[(o,m,pos)]
        f=[]
        for pool in [h,d]:
            for n in [3,8,16]:
                z=pool[-n:];v=np.sum(z,axis=0) if z else np.zeros(4)
                f.extend([len(z),v[0]/max(1,v[3]),v[1]/max(1,v[3]),v[2]/max(1,v[3]),v[1]/max(1,v[2]),v[3]/max(1,len(z))])
        return f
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
                pending.append((t,o,actual,str(g['game_id'])))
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
                        cp=component(str(g['game_id']),t,pid,m,actual.get(pid,{}))
                        cfeat=comp_profile(t,pid,o,m,pos)
                        rows[m].append({'season':s,'week':w,'game':g['game_id'],'pid':pid,'team':t,'pos':last['pos'],'name':str(last['player_display_name']),'actual':y,'component':cp,'component_features':cfeat,'actual_op':actual_op,'total':total,'team_features':tf,'depth_features':dx,'depth_available':snap is not None,'snap_features':sf,'actual_snaps':metric(acsnap,'offense_snaps'),'base':median(vals),'avg':mean(vals),'op':op,'features':feat})
        # Freeze all histories throughout week.
        for t,o,actual,gid in pending:
            for m in ['rushing_yards','receiving_yards']:
                pool=C.defaultdict(list)
                for pid,v in actual.items():
                    if v['pos'] not in MARKETS[m][1]:continue
                    cp=component(gid,t,pid,m,v)
                    if cp is None:continue
                    comp_hist[(t,pid,m)].append(cp);pool[v['pos']].append(cp)
                for pos,vals in pool.items():def_comp[(o,m,pos)].append(np.sum(vals,axis=0))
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
    for q in inc:old[(q['season'],q['week'],tm(q['team']),q['market'])].append(q)
    out={'schema':'NFL_EXPLOSIVE_YARD_COMPONENT_V1','production_effect':'NONE','play_audit':dict(play_audit),'coverage':dict(coverage),'markets':{},'limitations':['Components require exact official game yardage and opportunity count agreement; missing not zero','15/20-yard caps fixed before evaluation, negative yards retained','Earlier-week components only; defensive profile uses reconciled subset not complete team totals','Train 2022–24, evaluate already consulted 2025–26; no promotion without fresh forward evidence','Actual excess and ordinary oracles are diagnostic only','No target changes']}
    def count():return HistGradientBoostingRegressor(loss='poisson',max_iter=100,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=8,learning_rate=.06,early_stopping=False,random_state=1203)
    def meanmodel():return HistGradientBoostingRegressor(loss='squared_error',max_iter=110,max_leaf_nodes=15,min_samples_leaf=30,l2_regularization=8,learning_rate=.06,early_stopping=False,random_state=1203)
    def score(p,y):
        e=p-y
        return {'mae':float(np.mean(abs(e))),'rmse':float(np.sqrt(np.mean(e**2))),'bias':float(np.mean(e)),'within10':float(np.mean(abs(e)<=10)),'error40plus':float(np.mean(abs(e)>=40))}
    for m,rs in rows.items():
        valid=lambda p:p['snap_features'] is not None and p['component'] is not None and finite(p['actual'])
        tr=[p for p in rs if p['season']<=2024 and valid(p)];te=[p for p in rs if p['season']>=2025 and valid(p)]
        if len(tr)<500 or len(te)<300:raise ValueError('insufficient reconciled component cohort')
        def mat(rr,extra=False):return np.array([p['features']+p['snap_features']+(p['component_features'] if extra else []) for p in rr])
        X=mat(tr);T=mat(te);D=mat(tr,True);U=mat(te,True)
        Y=np.array([p['actual'] for p in tr]);Z=np.array([p['actual'] for p in te]);C1=np.array([p['component'] for p in tr]);C2=np.array([p['component'] for p in te])
        ordinary=meanmodel().fit(D,C1[:,0]).predict(U)
        excess=np.maximum(0,meanmodel().fit(D,C1[:,1]).predict(U))
        # Point prediction of median must not blindly sum component medians.
        # Fit conditional total residual on prior training data; no test-week calibration.
        pp={'base_median':model().fit(X,Y).predict(T),'direct_component_features':model().fit(D,Y).predict(U),'base_mean':meanmodel().fit(X,Y).predict(T),'direct_component_mean':meanmodel().fit(D,Y).predict(U),'separate_component_mean':ordinary+excess,'actual_excess_oracle':ordinary+C2[:,1],'actual_ordinary_oracle':C2[:,0]+excess}
        def report(ii):
            ii=np.array(ii,dtype=int)
            if not len(ii):return {'n':0}
            return {'n':len(ii),'yardage':{k:score(v[ii],Z[ii]) for k,v in pp.items()},'component_mae':{'ordinary':float(np.mean(abs(ordinary[ii]-C2[ii,0]))),'excess':float(np.mean(abs(excess[ii]-C2[ii,1])))},'explosive_game_rate':float(np.mean(C2[ii,2]>0)),'actual_excess_fraction_of_total_yards':float(C2[ii,1].sum()/max(1,Z[ii].sum()))}
        matched=[];orig=[];exact=[];orig_exact=[];keys=set()
        for i,p in enumerate(te):
            if p['season']!=2026 or not p['depth_available']:continue
            cc=old[(p['season'],p['week'],p['team'],m)]
            ex=[q for q in cc if q['player_id']==p['pid']]
            hits=ex or [q for q in cc if str(q['player']).strip().casefold()==p['name'].strip().casefold()]
            if len(hits)!=1 or hits[0]['actual']!=p['actual']:continue
            q=hits[0];key=(q['season'],q['week'],q['team'],q['player_id'],m)
            if key in keys:raise ValueError('duplicate incumbent')
            keys.add(key);matched.append(i);orig.append(q['median_original'])
            if ex:exact.append(i);orig_exact.append(q['median_original'])
        result={'train':len(tr),'2025':report([i for i,p in enumerate(te) if p['season']==2025]),'2026':report([i for i,p in enumerate(te) if p['season']==2026]),'high_usage_2026':report([i for i,p in enumerate(te) if p['season']==2026 and p['op']>=(8 if m=='rushing_yards' else 5)]),'matched':report(matched),'exact':report(exact)}
        if matched:result['matched']['incumbent']=score(np.array(orig),Z[matched])
        if exact:result['exact']['incumbent']=score(np.array(orig_exact),Z[exact])
        out['markets'][m]=result
        print('EXPLOSIVE_MARKET '+json.dumps({'market':m,**result},allow_nan=False),flush=True)
    Path(a.out).write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
