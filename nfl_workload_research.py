"""NFL prior-snap workload research on existing immutable numerical grades.
Exact identifier joins and explicit statistical observations only. No inference
of DNP or missing stat as zero, no new settlements, current injury data absent.
"""
import argparse,collections,datetime as dt,json,math
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import poisson
from zoneinfo import ZoneInfo
ALIASES={'LAR':'LA','JAC':'JAX','WSH':'WAS','OAK':'LV'}
def team(x):return ALIASES.get(str(x).upper(),str(x).upper())
def eid(x):
    v=str(x or '').strip()
    return v[:-2] if v.endswith('.0') and v[:-2].isdigit() else v
def utc(x):return dt.datetime.fromisoformat(str(x).replace('Z','+00:00')).astimezone(dt.timezone.utc)
def fit_score(rs):
    y=np.array([r['actual'] for r in rs]);out={};loss={}
    for k in rs[0]['pred']:
        p=np.array([r['pred'][k] for r in rs]);loss[k]=.5*abs(p-y)
        out[k]=dict(pinball=float(loss[k].mean()),mae=float(2*loss[k].mean()),strict=float(np.mean(y>p)),tie_aware=[float(np.mean(y>p)),float(np.mean(y>=p))])
    keys=np.array([r['game'] for r in rs]);unique=sorted(set(keys));rng=np.random.default_rng(2027);ix=rng.integers(len(unique),size=(2000,len(unique)));ci={}
    for k in loss:
        if k=='incumbent':continue
        d=loss[k]-loss['incumbent'];a=np.array([[sum(d[keys==g]),sum(keys==g)] for g in unique]);q=a[ix].sum(1);ci[k]=np.quantile(q[:,0]/q[:,1],[.025,.975]).tolist()
    return dict(n=len(rs),games=len(unique),scores=out,paired_pinball_delta_game_cluster_ci=ci)
def run(grade,schedule,players,snaps,stats):
    g=pd.read_csv(schedule,low_memory=False).fillna('');p=pd.read_csv(players,low_memory=False).fillna('')
    ids=collections.defaultdict(set);pfr={}
    for r in p.to_dict('records'):
        x=eid(r.get('gsis_id'))
        if not x:continue
        for pid in (x,eid(r.get('espn_id'))):
            if pid:ids[pid].add(x)
        if eid(r.get('pfr_id')):pfr[x]=eid(r['pfr_id'])
    games={};event=collections.defaultdict(list)
    for r in g.to_dict('records'):
        if r.get('game_type')!='REG':continue
        try:
            if not str(r['home_score']) or not str(r['away_score']):continue
            k=dt.datetime.fromisoformat(r['gameday']+'T'+r['gametime']).replace(tzinfo=ZoneInfo('America/New_York')).astimezone(dt.timezone.utc)
            h,a=team(r['home_team']),team(r['away_team']);gid=str(r['game_id']);s,w=int(r['season']),int(r['week'])
        except (ValueError,TypeError,KeyError):continue
        games[gid]=(k,h,a,s,w);event[s,w,h,a].append(gid);event[s,w,a,h].append(gid)
    sn=pd.concat([pd.read_csv(x,low_memory=False) for x in snaps],ignore_index=True)
    st=pd.concat([pd.read_csv(x,low_memory=False) for x in stats],ignore_index=True)
    si=collections.defaultdict(list)
    for r in sn.fillna('').to_dict('records'):
        gid=str(r.get('game_id'));pid=eid(r.get('pfr_player_id'));t=team(r.get('team'))
        if gid in games and pid:si[gid,t,pid].append(r)
    bygame=collections.defaultdict(list);source_skip=collections.Counter()
    for r in st.to_dict('records'):
        if r.get('season_type')!='REG':continue
        try:
            s,w=int(r['season']),int(r['week']);t,o=team(r['team']),team(r['opponent_team']);pid=eid(r['player_id']);pos=str(r['position'])
            gid,=event[s,w,t,o];snap,=si[gid,t,pfr[pid]]
            vals=[float(r[k]) for k in ('rushing_yards','receiving_yards','carries','targets')]
            ns=float(snap['offense_snaps']);pct=float(snap['offense_pct'])
            if not all(math.isfinite(x) for x in vals+[ns,pct]) or ns<=0 or not 0<=pct<=1:raise ValueError()
            if pos not in ('RB','WR','TE','QB','FB'):continue
        except (ValueError,TypeError,KeyError):source_skip['explicit_stat_snap_context_missing']+=1;continue
        bygame[gid].append(dict(pid=pid,t=t,o=o,pos=pos,vals=vals,snap=ns,pct=pct))
    hist=collections.defaultdict(list);defense=collections.defaultdict(list);teamvol=collections.defaultdict(list);old=[];idx=0
    train=collections.defaultdict(list);feature_keys={};seen=set()
    def feat(r,k,market,cutoff):
        h=[z for z in hist[r['pid']] if z['t']==r['t'] and z['kick']<=cutoff][-8:]
        if len(h)<3:return None
        a=np.array([z['vals']+[z['snap'],z['pct']] for z in h]);w=.85**np.arange(len(a)-1,-1,-1);avg=w@a/w.sum()
        si=0 if market=='rushing_yards' else 1;wi=2+si
        rest=min(21,(k-h[-1]['kick']).days)
        opp=[v for day,v in defense[r['o']] if day<=cutoff][-8:];tv=[v for day,v in teamvol[r['t']] if day<=cutoff][-8:]
        if len(opp)<3 or len(tv)<3:return None
        ov=np.mean(opp,axis=0);vol=np.mean(tv,axis=0)
        base=[np.median(a[:,si]),avg[si],float(np.std(a[:,si])),len(a),float(h[-1]['pos']=='RB'),float(h[-1]['pos']=='WR'),float(h[-1]['pos']=='TE'),float(h[-1]['pos']=='QB')]
        work=base+[avg[wi],avg[4],avg[5],avg[wi]/max(avg[4],1),avg[si]/max(avg[wi],.5),
                   float(np.mean(a[-3:,wi])),float(np.mean(a[-3:,5])),vol[wi],avg[wi]/max(vol[wi],1),ov[si]/max(ov[wi],1),rest]
        return base,work
    for gid in sorted(bygame,key=lambda q:games[q][0]):
        k,h,a,s,w=games[gid];cutoff=k-dt.timedelta(hours=48)
        while idx<len(old) and old[idx][0]<=cutoff:
            oldk,rr=old[idx];idx+=1
            grouped=collections.defaultdict(list)
            for z in rr:hist[z['pid']].append({**z,'kick':oldk});grouped[z['t']].append(z)
            for t,zz in grouped.items():
                v=np.sum([z['vals'] for z in zz],axis=0);teamvol[t].append((oldk,v));defense[zz[0]['o']].append((oldk,v))
        rr=bygame[gid];seen=set()
        for r in rr:
            key=(gid,r['pid'],r['t'])
            if key in seen:raise ValueError('duplicate stat player game')
            seen.add(key)
            for j,m in enumerate(('rushing_yards','receiving_yards')):
                x=feat(r,k,m,cutoff)
                if x is None:continue
                feature_keys[(gid,r['pid'],r['t'],m)]=(k,x,r['vals'][j])
                train[m].append((k,*x,r['vals'][j],r['vals'][j+2]))
        old.append((k,rr))
    # Populate remaining historical rows, then reconstruct each target's own
    # receipt-time cutoff below; no current-game participation feature.
    while idx<len(old):
        oldk,rr=old[idx];idx+=1
        grouped=collections.defaultdict(list)
        for z in rr:hist[z['pid']].append({**z,'kick':oldk});grouped[z['t']].append(z)
        for t,zz in grouped.items():
            v=np.sum([z['vals'] for z in zz],axis=0)
            teamvol[t].append((oldk,v));defense[zz[0]['o']].append((oldk,v))
    orig=json.loads(Path(grade).read_text())['results'];targets=collections.defaultdict(list);ex=collections.Counter()
    for r in orig:
        m=r['market']
        if m not in train:continue
        try:
            pid,=ids[eid(r['player_id'])];t,o=team(r['team']),team(r['opponent']);gid,=event[r['season'],r['week'],t,o]
            k,_,act=feature_keys[(gid,pid,t,m)]
        except (KeyError,ValueError,TypeError):ex['missing_exact_workload_context']+=1;continue
        if utc(r['first_seen_at_utc'])>=k or utc(r['kickoff_utc'])!=k:ex['schedule_or_time_conflict']+=1;continue
        # Workload features were cut at kickoff-48h; if first receipt precedes
        # that time, it could use information unavailable at capture.
        capture=utc(r['first_seen_at_utc'])
        cutoff=min(k-dt.timedelta(hours=48),capture-dt.timedelta(hours=48))
        x=feat(dict(pid=pid,t=t,o=o),k,m,cutoff)
        if x is None:ex['missing_capture_time_history']+=1;continue
        if abs(float(r['actual'])-act)>1e-6:ex['outcome_disagrees']+=1;continue
        targets[m].append((capture,gid,x,act,float(r['median_original']),pid,t))
    out={};role_counts=collections.Counter();fallback=collections.Counter()
    def role(x):
        if x[4]:return 'RB'
        if x[7]:return 'QB'
        if x[5]:return 'WR'
        return 'OTHER'
    def roles_fit(tt):
        result={}
        for label in ('RB','QB','WR','OTHER'):
            rs=[r for r in tt if role(r[1])==label]
            if len(rs)<100:continue
            X=np.array([r[2] for r in rs]);yards=np.array([r[3] for r in rs]);opp=np.array([r[4] for r in rs]);ok=opp>0
            if ok.sum()<60:continue
            direct=HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=100,max_leaf_nodes=10,min_samples_leaf=30,l2_regularization=20,random_state=11).fit(X,yards)
            count=make_pipeline(StandardScaler(),PoissonRegressor(alpha=1.,max_iter=300)).fit(X,opp)
            rate=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(X[ok],np.clip(yards[ok]/opp[ok],-4,20),ridge__sample_weight=np.sqrt(opp[ok]))
            # Empirical rate residual spread is diagnostic, not calibrated tail.
            resid=np.clip(yards[ok]/opp[ok],-4,20)-rate.predict(X[ok])
            result[label]=(direct,count,rate,np.quantile(resid,np.linspace(.05,.95,19)))
        return result
    for m,rs in targets.items():
        blocks=collections.defaultdict(list)
        for r in rs:blocks[(r[0].date()-dt.timedelta(days=r[0].weekday()))].append(r)
        result=[]
        for w,rr in sorted(blocks.items()):
            cutoff=dt.datetime.combine(w,dt.time.min,tzinfo=dt.timezone.utc)-dt.timedelta(hours=48)
            # The initial all-role training pool was dominated by non-rushers
            # and non-receivers. Fit the workload head on historically relevant
            # roles, based solely on prior opportunities, retaining every
            # evaluation key and never conditioning on current actual touches.
            tt=[r for r in train[m] if r[0]<=cutoff and r[2][8]>=.5]
            if len(tt)<500:ex['train_short']+=len(rr);continue
            fitted=[]
            for j in (1,2):
                f=HistGradientBoostingRegressor(loss='quantile',quantile=.5,max_iter=100,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=15,random_state=11)
                f.fit([r[j] for r in tt],[r[3] for r in tt]);fitted.append(f)
            role_models=roles_fit(tt) if m=='rushing_yards' else {}
            for k,gid,x,y,p,pid,t in rr:
                a,b=[max(0.,float(model.predict([x[j]])[0])) for j,model in enumerate(fitted)]
                pred=dict(incumbent=p,trailing_median=x[0][0],learned_yards=a,workload=b,workload_blend50=.5*p+.5*b)
                if m=='rushing_yards':
                    label=role(x[0]);role_counts[label]+=1
                    if label in role_models:
                        direct,count,rate,resid=role_models[label]
                        direct_y=max(0.,float(direct.predict([x[1]])[0]))
                        mu=float(np.clip(count.predict([x[1]])[0],.01,45))
                        ypc=float(np.clip(rate.predict([x[1]])[0],-2,12))
                        counts=poisson.ppf(np.linspace(.025,.975,39),mu)
                        med=max(0.,float(np.median(counts[:,None]*np.clip(ypc+resid[None,:],-4,20))))
                    else:
                        fallback[label]+=1;direct_y=b;med=b
                    pred.update(role_direct=direct_y,two_stage_role=med,two_stage_blend50=.5*p+.5*med)
                result.append(dict(game=gid,actual=y,pred=pred,pid=pid,team=t,role=role(x[0]),prior_opportunity=x[1][8],prior_snaps=x[1][9],prior_snap_share=x[1][10],prior_efficiency=x[1][12],prior_opponent_efficiency=x[1][17],rest=x[1][18]))
        if result:
            out[m]=fit_score(result)
            # Descriptive residual discovery on all matched rows, not selected
            # misses alone. No inferred current lineup, pressure or coverage.
            # Estimate error direction with a game-clustered paired bootstrap.
            abs_err=np.array([abs(r['pred']['incumbent']-r['actual']) for r in result])
            q1,q3=np.quantile(abs_err,[.25,.75]);tail_cut=float(q3+1.5*(q3-q1))
            strata=collections.defaultdict(list)
            for r in result:
                bins={'role':r['role'],'prior_opportunity':'<2' if r['prior_opportunity']<2 else '2-5' if r['prior_opportunity']<5 else '5-10' if r['prior_opportunity']<10 else '10+',
                       'prior_snap_share':'<.30' if r['prior_snap_share']<.30 else '.30-.65' if r['prior_snap_share']<.65 else '.65+',
                       'rest':'short' if r['rest']<6 else 'normal' if r['rest']<=8 else 'extended'}
                for name,val in bins.items():strata[name,val].append(r)
            audit={}
            for (name,val),ss in strata.items():
                err=np.array([r['pred']['incumbent']-r['actual'] for r in ss]);d=np.array([r['game'] for r in ss]);games=sorted(set(d));ci=None
                if len(ss)>=30 and len(games)>=5:
                    z=np.array([[sum(err[d==g]),sum(d==g)] for g in games]);boot=z[np.random.default_rng(17).integers(len(games),size=(2000,len(games)))].sum(1)
                    ci=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist()
                audit.setdefault(name,{})[val]=dict(n=len(ss),games=len(games),players=len({r['pid'] for r in ss}),teams=len({r['team'] for r in ss}),
                    signed_error=float(err.mean()),median_residual=float(np.median(err)),pinball=float(.5*np.abs(err).mean()),extreme_misses=int((np.abs(err)>tail_cut).sum()),mean_signed_residual_game_ci=ci)
            out[m]['diagnostic_miss_clusters']=dict(absolute_error_tail_cut=tail_cut,strata=audit,not_calibration_test=True)
    return dict(original_graded=len(orig),markets=out,exclusions=dict(ex),source_exclusions=dict(source_skip),historical_feature_rows={k:len(v) for k,v in train.items()},
                training_prior_opportunity_floor=.5,rushing_role_counts=dict(role_counts),rushing_role_model_fallback=dict(fallback),role_two_stage_independent_count_rate_proxy=True,no_missing_stat_zero_imputation=True,offensive_snaps_prior_history_only=True,verified_current_injury_or_route_data=False,promotion_eligible=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('grade','schedule','players','out'):p.add_argument('--'+k,required=True)
    for k in ('snaps','stats'):p.add_argument('--'+k,required=True,action='append')
    a=p.parse_args();r=run(a.grade,a.schedule,a.players,a.snaps,a.stats);Path(a.out).write_text(json.dumps(r,indent=2));print('NFL_WORKLOAD',json.dumps(r,sort_keys=True))
