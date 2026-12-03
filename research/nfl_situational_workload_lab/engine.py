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
    # Distinct opportunity contexts, not simply yards gained on recorded touches.
    # Six mutually exclusive states: trailing/close/leading x early/late downs.
    play_index={};play_audit={}
    cols={'game_id','season_type','posteam','defteam','play_type','score_differential','down','rusher_player_id','receiver_player_id','rush_attempt','pass_attempt','qb_kneel','qb_spike'}
    for year in years:
        d=pd.read_csv(root/f'pbp_{year}.csv.gz',usecols=lambda x:x in cols,low_memory=False,dtype={'rusher_player_id':str,'receiver_player_id':str})
        missing=cols-set(d.columns)
        if missing:raise ValueError('PBP schema missing '+str(missing))
        d=d[d.season_type.eq('REG')&d.posteam.notna()&d.defteam.notna()].copy()
        d['posteam']=d.posteam.map(tm);d['defteam']=d.defteam.map(tm)
        for k in ['score_differential','down','rush_attempt','pass_attempt','qb_kneel','qb_spike']:
            d[k]=pd.to_numeric(d[k],errors='coerce')
        d=d[d.score_differential.notna()&d.down.isin([1,2,3,4])]
        d['state']=(np.where(d.score_differential<-7,0,np.where(d.score_differential>7,2,1))*2+(d.down>=3).astype(int))
        audit={}
        for market,flag,pidcol,exclude in [('rushing_yards','rush_attempt','rusher_player_id','qb_kneel'),('receiving_yards','pass_attempt','receiver_player_id','qb_spike')]:
            z=d[d[flag].eq(1)&d[exclude].fillna(0).ne(1)&d[pidcol].notna()].copy()
            # Only identified rushers/receivers; counts may differ from official box totals.
            audit[market]=len(z)
            for (gid,t,o),g in z.groupby(['game_id','posteam','defteam'],sort=False):
                counts=np.bincount(g.state,minlength=6).astype(float)
                by={str(pid):np.bincount(v.state,minlength=6).astype(float) for pid,v in g.groupby(pidcol)}
                play_index[(str(gid),t,market)]=(counts,by)
        play_audit[str(year)]=audit
    off_ctx=C.defaultdict(list);def_ctx=C.defaultdict(list);player_ctx=C.defaultdict(list)
    def sumctx(h,n=6):
        return np.sum(h[-n:],axis=0) if h else np.zeros(6)
    def context_features(t,o,pid,m):
        own=off_ctx[(t,m)];opp=def_ctx[(o,m)]
        n=len(own[-6:]);nn=len(opp[-6:])
        oc=sumctx(own);dc=sumctx(opp)
        pp=player_ctx[(t,pid,m)]
        # player numerator and denominator both from games with verified player snap participation
        num=sumctx([q[0] for q in pp]);den=sumctx([q[1] for q in pp])
        share=(num.sum()+.5)/(den.sum()+2.)
        sh=(num+8*share)/(den+8)
        if n and nn:forecast=.5*(oc/n+dc/nn)
        elif n:forecast=oc/n
        elif nn:forecast=dc/nn
        else:forecast=np.full(6,np.nan)
        derived=float(forecast@sh)
        return list(oc/max(n,1))+list(dc/max(nn,1))+list(sh)+list(num)+list(den)+[share,derived,n,nn,len(pp)],sh,derived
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
                        cx,shares,script_count=context_features(t,o,pid,m)
                        current=play_index.get((str(g['game_id']),t,m))
                        # These two current-game values are recorded for the oracle/audit only.
                        oracle_count=float(current[0]@shares) if current is not None else np.nan
                        pbp_actual=float(current[1].get(pid,np.zeros(6)).sum()) if current is not None else np.nan
                        rows[m].append({'season':s,'week':w,'game':g['game_id'],'pid':pid,'team':t,'pos':last['pos'],'name':str(last['player_display_name']),'actual':y,'actual_op':actual_op,'total':total,'team_features':tf,'depth_features':dx,'depth_available':snap is not None,'snap_features':sf,'context_features':cx,'script_count':script_count,'oracle_count':oracle_count,'pbp_actual':pbp_actual,'actual_snaps':metric(acsnap,'offense_snaps'),'base':median(vals),'avg':mean(vals),'op':op,'features':feat})
        # Freeze all histories throughout week.
        for t,o,actual,gid in pending:
            for m in ('rushing_yards','receiving_yards'):
                entry=play_index.get((gid,t,m))
                if entry is None:continue
                counts,by=entry;off_ctx[(t,m)].append(counts);def_ctx[(o,m)].append(counts)
                for pid,v in actual.items():
                    ss=snap_exact.get((s,w,t,pid),{})
                    if metric(ss,'offense_snaps')>0:player_ctx[(t,pid,m)].append((by.get(pid,np.zeros(6)),counts))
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
    out={'schema':'NFL_SITUATIONAL_WORKLOAD_V1','production_effect':'NONE','coverage':dict(coverage),'pbp_audit':play_audit,'markets':{},'limitations':['Historical 2026 already consulted; not an untouched prospective test','PBP opportunity counts exclude kneels/spikes and unidentified events; not official box totals','Player context shares conditional on prior verified positive snaps, not verified current availability','Current team situation counts used only for diagnostic oracle','Fit 2025 and fixed evaluation 2026; no new thresholds or target reductions','First-seen incumbent comparison, not final confirmed pregame forecasts']}
    def count():
        return HistGradientBoostingRegressor(loss='poisson',max_iter=100,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=8,learning_rate=.06,early_stopping=False,random_state=1203)
    for m,rs in rows.items():
        valid=lambda p:p['depth_available'] and p['snap_features'] is not None and finite(p['actual']) and finite(p['actual_op']) and p['actual_op']>=0 and finite(p['script_count']) and finite(p['oracle_count'])
        tr=[p for p in rs if p['season']==2025 and valid(p)]
        te=[p for p in rs if p['season']==2026 and valid(p)]
        X=np.array([p['features']+p['depth_features']+p['snap_features'] for p in tr]);T=np.array([p['features']+p['depth_features']+p['snap_features'] for p in te])
        D=np.column_stack([X,np.array([p['context_features'] for p in tr])]);U=np.column_stack([T,np.array([p['context_features'] for p in te])])
        e=np.array([p['actual_op'] for p in tr]);y=np.array([p['actual'] for p in tr]);f=np.array([p['actual_op'] for p in te]);z=np.array([p['actual'] for p in te])
        op={'control':count().fit(X,e).predict(T),'context':count().fit(D,e).predict(U),'structural_script':np.array([p['script_count'] for p in te]),'actual_script_oracle':np.array([p['oracle_count'] for p in te])}
        points={'control':model().fit(X,y).predict(T),'context':model().fit(D,y).predict(U)}
        conditional=model().fit(np.column_stack([D,e]),y)
        for k in ('context','structural_script','actual_script_oracle'):
            points[k+'_mediated']=conditional.predict(np.column_stack([U,op[k]]))
        def score(v,y):
            err=v-y
            return {'mae':float(np.mean(abs(err))),'rmse':float(np.sqrt(np.mean(err**2))),'bias':float(np.mean(err)),'within10':float(np.mean(abs(err)<=10)),'error40plus':float(np.mean(abs(err)>=40))}
        def report(ii):
            ii=np.array(ii,dtype=int)
            if not len(ii):return {'n':0}
            return {'n':len(ii),'opportunity_mae':{k:float(np.mean(abs(v[ii]-f[ii]))) for k,v in op.items()},'yardage':{k:score(v[ii],z[ii]) for k,v in points.items()}}
        matched=[];orig=[];keys=set()
        for i,p in enumerate(te):
            cc=old[(p['season'],p['week'],p['team'],m)]
            hits=[q for q in cc if q['player_id']==p['pid']] or [q for q in cc if str(q['player']).strip().casefold()==p['name'].strip().casefold()]
            if len(hits)!=1 or hits[0]['actual']!=p['actual']:continue
            q=hits[0];k=(q['season'],q['week'],q['team'],q['player_id'],m)
            if k in keys:raise ValueError('duplicate match')
            keys.add(k);matched.append(i);orig.append(q['median_original'])
        result={'train':len(tr),'test':len(te),'all':report(range(len(te))),'high_prior_usage':report([i for i,p in enumerate(te) if p['op']>=(8 if m=='rushing_yards' else 5)]),'matched':report(matched),'pbp_count_mae_vs_official':float(np.mean(abs(np.array([p['pbp_actual'] for p in te])-f)))}
        if matched:result['matched']['incumbent']=score(np.array(orig),z[matched])
        out['markets'][m]=result
        print('SITUATION_MARKET '+json.dumps({'market':m,**result},allow_nan=False),flush=True)
    Path(a.out).write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
