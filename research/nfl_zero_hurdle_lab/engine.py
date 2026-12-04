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
    # Reconcile weekly box counts with independent play-level attribution before recovering any missing zero.
    pbp_games={};pbp_audit=C.Counter()
    cols={'game_id','season_type','posteam','rusher_player_id','receiver_player_id','passer_player_id','rush_attempt','pass_attempt','complete_pass','rushing_yards','receiving_yards','passing_yards','qb_kneel','qb_spike','play_type','sack','two_point_attempt'}
    for year in years:
        d=pd.read_csv(root/f'pbp_{year}.csv.gz',usecols=lambda x:x in cols,low_memory=False,dtype={'rusher_player_id':str,'receiver_player_id':str,'passer_player_id':str})
        if cols-set(d.columns):raise ValueError('PBP schema mismatch '+str(cols-set(d.columns)))
        d=d[d.season_type.eq('REG')&d.posteam.notna()].copy();d['posteam']=d.posteam.map(tm)
        for k in ['rush_attempt','pass_attempt','complete_pass','rushing_yards','receiving_yards','passing_yards','qb_kneel','qb_spike','sack','two_point_attempt']:
            d[k]=pd.to_numeric(d[k],errors='coerce').fillna(0)
        for (gid,t),g in d.groupby(['game_id','posteam'],sort=False):
            # Require exact team and individual attribution for all seven tracked fields.
            # Zero recovery only for a player absent from EVERY skill attribution, with observed positive offensive snaps.
            players=C.defaultdict(lambda:np.zeros(len(FIELDS)))
            unattributed=0
            for pidcol,flag,items in [('rusher_player_id','rush_attempt',[(0,'rush_attempt'),(3,'rushing_yards')]),('receiver_player_id','pass_attempt',[(1,None),(4,'receiving_yards'),(5,'complete_pass')]),('passer_player_id','pass_attempt',[(2,'pass_attempt'),(6,'passing_yards')])]:
                z=g[g[flag].eq(1)&g.two_point_attempt.ne(1)&g.play_type.ne('no_play')]
                if flag=='pass_attempt':z=z[z.sack.ne(1)]
                if pidcol=='receiver_player_id':
                    # Throwaways/spikes legitimately have no target. Nonzero receiver output cannot be unattributed.
                    unattributed+=int((z[pidcol].isna()&((z.receiving_yards!=0)|(z.complete_pass==1))).sum())
                else:unattributed+=int(z[pidcol].isna().sum())
                for pid,v in z[z[pidcol].notna()].groupby(pidcol):
                    for j,k in items:players[str(pid)][j]+=len(v) if k is None else float(v[k].sum())
            any_ids=set()
            for c in ['rusher_player_id','receiver_player_id','passer_player_id']:any_ids.update(str(x) for x in g[c].dropna())
            pbp_games[(str(gid),t)]=(dict(players),any_ids,unattributed)
    # Augment only missing player rows, never override recorded nonzero or explicit zero.
    original_raw={k:dict(v) for k,v in raw.items()}
    recovery_by_year=C.Counter();recovery_counts=C.Counter()
    snap_by_team=C.defaultdict(list)
    for (ss,ww,tt,pid),v in snap_exact.items():snap_by_team[(ss,ww,tt)].append((pid,v))
    for g in schedule.to_dict('records'):
        if not(finite(g.get('home_score')) and finite(g.get('away_score'))):continue
        s,w=int(g['season']),int(g['week'])
        for t in [tm(g['home_team']),tm(g['away_team'])]:
            box=raw.get((s,w,t));entry=pbp_games.get((str(g['game_id']),t))
            if not box or entry is None:recovery_counts['missing_box_or_pbp']+=1;continue
            players,any_ids,unattributed=entry
            recovery_counts['team_games']+=1
            if unattributed:recovery_counts['unattributed_event']+=1;continue
            if any(not all(finite(v.get(k)) for k in FIELDS) for v in box.values()):
                recovery_counts['nonfinite_box']+=1;continue
            # Full player-level agreement is stronger than team-level agreement alone.
            # Missing nonzero PBP player or any mismatched recorded field rejects the whole team-game.
            if any(np.any(np.abs(v)>1e-8) for pid,v in players.items() if pid not in box):
                recovery_counts['unmatched_pbp_nonzero']+=1;continue
            mismatches=set()
            for pid,v in box.items():
                diff=np.array([metric(v,k) for k in FIELDS])-players.get(pid,np.zeros(len(FIELDS)))
                for j in np.flatnonzero(np.abs(diff)>1e-8):mismatches.add(FIELDS[j])
            if mismatches:
                for k in mismatches:recovery_counts['mismatch_field_'+k]+=1
                recovery_counts['player_box_disagreement']+=1;continue
            recovery_counts['fully_reconciled_team_games']+=1
            for pid,v in snap_by_team[(s,w,t)]:
                if pid in box or pid in any_ids or v['offense_snaps']<=0:continue
                pos=POS.get(str(v.get('position')))
                if pos is None:continue
                box[pid]={'player_id':pid,'player_display_name':str(v.get('player','')),'team':t,'pos':pos,'season':s,'week':w,'zero_recovered':True,**{k:0. for k in FIELDS}}
                recovery_counts['recovered_positive_snap_zero_rows']+=1;recovery_by_year[str(s)]+=1
    depth=load_depth([root/'depth_2025.csv.gz',root/'depth_2026.csv.gz'])
    hist=C.defaultdict(list);latest={};team_hist=C.defaultdict(list);def_hist=C.defaultdict(list);rows=C.defaultdict(list)
    # Run same chronology twice: raw source only versus independently reconciled zero-history augmentation.
    all_rows={}
    for arm in ['raw','reconciled']:
        if arm=='raw':selected_raw=original_raw
        else:selected_raw=raw
        hist=C.defaultdict(list);latest={};team_hist=C.defaultdict(list);def_hist=C.defaultdict(list);rows=C.defaultdict(list)
        for (s,w),batch in schedule.groupby(['season','week'],sort=True):
            s,w=int(s),int(w);pending=[]
            for g in batch.to_dict('records'):
                if not(finite(g.get('home_score')) and finite(g.get('away_score'))):continue
                home,away=tm(g['home_team']),tm(g['away_team'])
                for t,o in [(home,away),(away,home)]:
                    actual=selected_raw.get((s,w,t))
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
                            coverage[arm+'_'+m+'_eligible']+=1
                            y=metric(actual.get(pid,{}),m)
                            if not finite(y):coverage[arm+'_'+m+'_unresolved']+=1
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
                            rows[m].append({'season':s,'week':w,'game':g['game_id'],'pid':pid,'team':t,'pos':last['pos'],'name':str(last['player_display_name']),'actual':y,'recovered_label':bool(actual.get(pid,{}).get('zero_recovered')),'actual_op':actual_op,'total':total,'team_features':tf,'depth_features':dx,'depth_available':snap is not None,'snap_features':sf,'actual_snaps':metric(acsnap,'offense_snaps'),'base':median(vals),'avg':mean(vals),'op':op,'features':feat})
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
        all_rows[arm]=rows
    inc=json.loads(Path(a.incumbent).read_text())['results'];old=C.defaultdict(list)
    for q in inc:old[(q['season'],q['week'],tm(q['team']),q['market'])].append(q)
    out={'schema':'NFL_RECONCILED_HURDLE_DISTRIBUTION_V1','production_effect':'NONE','coverage':dict(coverage),'recovery':dict(recovery_counts),'markets':{},'limitations':['Verified positive-snap zero recovery; unresolved missing labels are excluded, never assumed zero','Conditional on candidate cohort with observed yardage and opportunity; no claim to identify DNP probability','Fixed integer CDF grid, monotone cumulative maximum, median interpolation; thresholds are internal estimation grid not betting targets','2022–24 fit; consulted 2025–26 evaluations; no model promotion on these results alone','All forecast features use earlier weeks; actual current opportunity appears only in labels and diagnostic oracles','No lowered targets']}
    grid=np.array([-30,-20,-15,-10,-5,-2,-1,0,1,2,3,5,*range(10,151,5),160,170,180,190,200,220,250,300],float)
    def key(p):return (p['season'],p['week'],p['team'],p['pid'])
    def clf():return HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=8,learning_rate=.07,early_stopping=False,random_state=1203)
    def count():return HistGradientBoostingRegressor(loss='poisson',max_iter=100,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=8,learning_rate=.06,early_stopping=False,random_state=1203)
    def stack(X):
        return np.column_stack([np.repeat(X,len(grid),axis=0),np.tile(grid,len(X))])
    def monotone(P):return np.maximum.accumulate(np.clip(P,0.,1.),axis=1)
    def fitcdf(X,Y,T):
        S=stack(X);labels=(np.repeat(Y,len(grid))<=np.tile(grid,len(Y))).astype(int)
        h=clf().fit(S,labels)
        P=h.predict_proba(stack(T))[:,1].reshape(len(T),len(grid))
        return monotone(P)
    def point(P):
        # Discrete threshold interpolation; retain zero mass and negative yardage.
        ans=[]
        for f in P:
            hit=np.flatnonzero(f>=.5)
            if not len(hit):ans.append(grid[-1]);continue
            j=int(hit[0])
            if j==0:ans.append(grid[0]);continue
            q=grid[j-1]+(grid[j]-grid[j-1])*(.5-f[j-1])/max(1e-10,f[j]-f[j-1])
            ans.append(float(np.ceil(q-1e-10)))
        return np.array(ans)
    def metrics(P,Y,med=None):
        v=point(P) if med is None else med
        e=v-Y
        obs=Y[:,None]<=grid
        return {'n':len(Y),'mae':float(np.mean(abs(e))),'rmse':float(np.sqrt(np.mean(e**2))),'bias':float(np.mean(e)),'error40plus':float(np.mean(abs(e)>=40)),'within10':float(np.mean(abs(e)<=10)),'cdf_brier':float(np.mean((P-obs)**2)),'grid_logloss':float(-np.mean(obs*np.log(np.clip(P,1e-7,1-1e-7))+(~obs)*np.log(np.clip(1-P,1e-7,1-1e-7))))}
    for m in ['rushing_yards','receiving_yards']:
        data={};preds={};qpred={};zero={};opred={}
        for arm,rs in all_rows.items():
            valid=lambda p:p['snap_features'] is not None and finite(p['actual']) and finite(p['actual_op']) and p['actual_op']>=0 and (p['actual_op']>0 or p['actual']==0)
            tr=[p for p in rs[m] if p['season']<=2024 and valid(p)]
            te=[p for p in rs[m] if p['season']>=2025 and valid(p)]
            X=np.array([p['features']+p['snap_features'] for p in tr]);T=np.array([p['features']+p['snap_features'] for p in te])
            Y=np.array([p['actual'] for p in tr]);E=np.array([p['actual_op'] for p in tr])
            z=(E==0).astype(int);positive=E>0
            if min(z.sum(),positive.sum())<50:raise ValueError('insufficient hurdle classes')
            p0=clf().fit(X,z).predict_proba(T)[:,1]
            P=fitcdf(X,Y,T)
            Q=fitcdf(X[positive],Y[positive],T)
            H=monotone(p0[:,None]*(grid[None,:]>=0)+(1-p0[:,None])*Q)
            O=monotone(np.where(np.array([p['actual_op']==0 for p in te])[:,None],(grid[None,:]>=0).astype(float),Q))
            ids=[key(p) for p in te]
            if len(set(ids))!=len(ids):raise ValueError('duplicate test identity')
            data[arm]={'train':len(tr),'test':len(te),'zero_train':int(z.sum()),'recovered_train':sum(p['recovered_label'] for p in tr),'rows':dict(zip(ids,te))}
            preds[arm+'_direct']=dict(zip(ids,P));preds[arm+'_hurdle']=dict(zip(ids,H));preds[arm+'_actual_zero_oracle']=dict(zip(ids,O))
            qpred[arm]=dict(zip(ids,model().fit(X,Y).predict(T)))
            zero[arm]=dict(zip(ids,p0))
            # Count model separately tests whether zero-inflated modeling improves the expected workload.
            baseline=count().fit(X,E).predict(T)
            positive_count=count().fit(X[positive],E[positive]).predict(T)
            opred[arm+'_direct']=dict(zip(ids,baseline));opred[arm+'_hurdle']=dict(zip(ids,(1-p0)*positive_count))
        shared=sorted(set(data['raw']['rows'])&set(data['reconciled']['rows']))
        for k in shared:
            if data['raw']['rows'][k]['actual']!=data['reconciled']['rows'][k]['actual']:raise ValueError('shared label mismatch')
        def report(kk):
            if not kk:return {'n':0}
            ref=data['reconciled']['rows'];Y=np.array([ref[k]['actual'] for k in kk]);E=np.array([ref[k]['actual_op'] for k in kk])
            rr={'n':len(kk),'actual_zero_rate':float(np.mean(E==0)),'distribution':{},'median_control':{},'zero_brier':{},'opportunity_mae':{}}
            for arm,v in preds.items():
                if all(k in v for k in kk):rr['distribution'][arm]=metrics(np.array([v[k] for k in kk]),Y)
            for arm,v in qpred.items():
                if all(k in v for k in kk):
                    e=np.array([v[k] for k in kk])-Y
                    rr['median_control'][arm]={'mae':float(np.mean(abs(e))),'rmse':float(np.sqrt(np.mean(e**2))),'bias':float(np.mean(e))}
            for arm,v in zero.items():
                if all(k in v for k in kk):rr['zero_brier'][arm]=float(np.mean((np.array([v[k] for k in kk])-(E==0))**2))
            for arm,v in opred.items():
                if all(k in v for k in kk):rr['opportunity_mae'][arm]=float(np.mean(abs(np.array([v[k] for k in kk])-E)))
            return rr
        matched=[];orig=[];exact=[];orig_exact=[];used=set()
        for k in shared:
            p=data['reconciled']['rows'][k]
            if p['season']!=2026 or not p['depth_available']:continue
            cc=old[(p['season'],p['week'],p['team'],m)]
            ex=[q for q in cc if q['player_id']==p['pid']]
            hits=ex or [q for q in cc if str(q['player']).strip().casefold()==p['name'].strip().casefold()]
            if len(hits)!=1 or hits[0]['actual']!=p['actual']:continue
            q=hits[0];ik=(q['season'],q['week'],q['team'],q['player_id'],m)
            if ik in used:raise ValueError('duplicate incumbent')
            used.add(ik);matched.append(k);orig.append(q['median_original'])
            if ex:exact.append(k);orig_exact.append(q['median_original'])
        result={'arms':{k:{a:b for a,b in v.items() if a!='rows'} for k,v in data.items()},'2025':report([k for k in shared if k[0]==2025]),'2026':report([k for k in shared if k[0]==2026]),'matched':report(matched),'exact':report(exact),'high_usage_2026':report([k for k in shared if k[0]==2026 and data['reconciled']['rows'][k]['op']>=(8 if m=='rushing_yards' else 5)]),'recovered_2026':report([k for k,p in data['reconciled']['rows'].items() if k[0]==2026 and p['recovered_label']])}
        for name,kk,v in [('matched',matched,orig),('exact',exact,orig_exact)]:
            if kk:
                e=np.array(v)-np.array([data['reconciled']['rows'][k]['actual'] for k in kk])
                result[name]['incumbent']={'mae':float(np.mean(abs(e))),'rmse':float(np.sqrt(np.mean(e**2))),'bias':float(np.mean(e)),'error40plus':float(np.mean(abs(e)>=40))}
        out['markets'][m]=result
        print('HURDLE_MARKET '+json.dumps({'market':m,**result},allow_nan=False),flush=True)
    Path(a.out).write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
