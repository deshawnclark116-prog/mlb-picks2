"""Reconstruct causal opponent-aware Four Factors mean-margin models. No R4
variance alteration; 25/50% mean-only blends on matched immutable R4 receipts.
No verified availability yet, no future roster inference or production writes."""
import argparse,collections,datetime as dt,json,math
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import ndtr,ndtri
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def truth(x):return str(x).lower() in ('true','1','1.0')
def profile(h,t,co):
    rr=[v for d,v in h[t] if co-d<=dt.timedelta(days=90) and d<=co][-12:]
    if len(rr)<4:return None
    a=np.array(rr);w=.90**np.arange(len(a)-1,-1,-1)
    return w@a/w.sum()
def score(rs):
    y=np.array([r['y'] for r in rs]);out={};losses={}
    for k in rs[0]['p']:
        p=np.clip([r['p'][k] for r in rs],1e-6,1-1e-6);m=np.array([r['m'][k] for r in rs])
        losses[k]=-y*np.log(p)-(1-y)*np.log1p(-p)
        out[k]=dict(ll=float(np.mean(losses[k])),brier=float(np.mean((p-y)**2)),margin_MAE=float(np.mean(abs(m-np.array([r['actual'] for r in rs])))))
    dates=np.array([r['day'] for r in rs]);u=sorted(set(dates));ci={}
    control=next(iter(losses))
    if len(u)>=5:
        b=np.random.default_rng(9).integers(len(u),size=(2000,len(u)))
        for k in losses:
            if k==control:continue
            v=losses[k]-losses[control];z=np.array([[v[dates==d].sum(),sum(dates==d)] for d in u]);q=z[b].sum(1)
            ci[k]=np.quantile(q[:,0]/q[:,1],[.025,.975]).tolist()
    return dict(n=len(rs),dates=len(u),scores=out,control=control,paired_ll_delta_date_ci=ci)
def bands(rs,control):
    out={}
    for name,lo,hi in [('50_65',.5,.65),('65_80',.65,.8),('80_plus',.8,1.000001)]:
        part=[r for r in rs if lo<=max(r['p'][control],1-r['p'][control])<hi]
        out[name]=score(part) if part else None
    assert sum(v['n'] for v in out.values() if v)==len(rs)
    return out
def efficiency_update(offs,defs,h,a,home,away,neutral):
    # Prior-only schedule-adjusted per-possession strength, split offense and
    # defense. Coordinates shrink through season resets and low learning rate.
    ha=0.035 if not neutral else 0.
    for t,o,v,venue in [(h,a,home[0],ha),(a,h,away[0],-ha)]:
        e=float(np.clip(v-(1.03+offs[t]-defs[o]+venue),-.35,.35))
        offs[t]+=.08*e;defs[o]-=.08*e
def matchup_features(hh,aa,h,a,co,tip,hist,offs,defs,ff):
    def rest(t):
        days=[d for d,_ in hist[t] if d<=co]
        return min(14,(tip-max(days)).days) if days else 7
    # Symmetric centered offensive/defensive factor interactions. A high
    # turnover attack against a high-pressure defense differs from aggregate
    # averages, even with the same margin rating.
    centers=np.array([.49,.19,.30,.32])
    home=(hh[1:5]-centers)*(aa[7:11]-centers)
    away=(aa[1:5]-centers)*(hh[7:11]-centers)
    e=(offs[h]-defs[a])-(offs[a]-defs[h])
    return ff+[100*e,100*(offs[h]-offs[a]),100*(defs[h]-defs[a]),
               *list(home-away),float(rest(h)-rest(a))]
def run(receipts,schedules,boxes,players):
    s=pd.concat([pd.read_parquet(v) for v in schedules],ignore_index=True).drop_duplicates('game_id',keep='last')
    s['tip']=pd.to_datetime(s['game_date_time'],utc=True,errors='coerce')
    games={str(r['game_id']):r for r in s.to_dict('records') if pd.notna(r['tip']) and truth(r.get('status_type_completed'))}
    b=pd.concat([pd.read_parquet(v) for v in boxes],ignore_index=True).drop_duplicates(['game_id','team_id'],keep='last')
    p=pd.concat([pd.read_parquet(v) for v in players],ignore_index=True)
    roster=collections.defaultdict(dict)
    for gid,tid,pid,m in p[['game_id','team_id','athlete_id','minutes']].itertuples(index=False,name=None):
        try:
            if float(m)>0:roster[str(gid),str(tid)][str(pid)]=float(m)
        except (ValueError,TypeError):pass
    bs={(str(r['game_id']),str(r['team_id'])):r for r in b.to_dict('records')}
    def factors(r,o):
        try:
            fga,fgm,three,fta,to,orb,drb,pts=[float(r[k]) for k in ('field_goals_attempted','field_goals_made','three_point_field_goals_made','free_throws_attempted','total_turnovers','offensive_rebounds','defensive_rebounds','team_score')]
            od=float(o['defensive_rebounds']);pace=fga-orb+to+.475*fta
            if fga<=0 or not 35<=pace<=140 or orb+od<=0:return None
            return np.array([pts/pace,(fgm+.5*three)/fga,to/pace,orb/(orb+od),fta/fga,pace])
        except (KeyError,ValueError,TypeError):return None
    hist=collections.defaultdict(list);last_roster={};training=[];test={};ex=collections.Counter()
    ratings=collections.defaultdict(float);offs=collections.defaultdict(float);defs=collections.defaultdict(float);delayed=[];idx=0;season=None
    for gid,g in sorted(games.items(),key=lambda kv:kv[1]['tip']):
        d=g['tip'].date();co=d-dt.timedelta(days=2);h,a=str(g['home_id']),str(g['away_id']);neu=truth(g.get('neutral_site',False))
        while idx<len(delayed) and delayed[idx][0]<=co:
            ud,hh,aa,y,nn,home,away=delayed[idx];idx+=1;ss=ud.year+int(ud.month>=7)
            if season!=ss:ratings.clear();offs.clear();defs.clear();season=ss
            e=np.clip(y-(ratings[hh]-ratings[aa]+(0 if nn else 3)),-30,30)
            ratings[hh]+=.10*e;ratings[aa]-=.10*e
            efficiency_update(offs,defs,hh,aa,home,away,nn)
        try:y=float(g['home_score'])-float(g['away_score'])
        except (TypeError,ValueError):continue
        if not math.isfinite(y) or y==0:continue
        hr,ar=bs.get((gid,h)),bs.get((gid,a))
        if hr is None or ar is None:ex['missing_box']+=1;continue
        f,o=factors(hr,ar),factors(ar,hr)
        if f is None or o is None:ex['invalid_box']+=1;continue
        hh,aa=profile(hist,h,co),profile(hist,a,co)
        base=ratings[h]-ratings[a]+(0 if neu else 3)
        if hh is not None and aa is not None and season==d.year+int(d.month>=7):
            # Per-team offense/defense matchup differentials and pace/continuity.
            # Prior actual minutes continuity is not a pre-tip availability report.
            mu=[base,float(neu),float(hh[0]-aa[0])]
            ff=mu+list(hh[:5]-aa[:5])+list(aa[6:11]-hh[6:11])+[float((hh[5]+aa[5])/2),float(hh[12]-aa[12]),float(hh[13]-aa[13])]
            mf=matchup_features(hh,aa,h,a,co,d,hist,offs,defs,ff)
            training.append((d,gid,mu,ff,y,mf))
            test[gid]=(d,h,a,mu,ff,y,neu)
        for t,x,z in ((h,f,o),(a,o,f)):
            rr=roster[gid,t];prev=last_roster.get(t,{})
            continuity=sum(v for pid,v in rr.items() if pid in prev)/max(1,sum(rr.values()))
            # Rest proxy from last available completed team box.
            rest=min(14,(d-hist[t][-1][0]).days) if hist[t] else 7
            hist[t].append((d,np.r_[x,z,continuity,rest]));last_roster[t]=rr
        delayed.append((d,h,a,y,neu,f,o))
    # Existing R4 receipts all share one capture day in the prior audit. Build
    # receipt-time features rather than reusing game-date features if dates differ.
    matched=[];cache={};rating_cache={};skip=collections.Counter()
    for file in sorted(Path(receipts).glob('*.json')):
        rec=json.loads(file.read_text());g=rec['game'];gid=str(g['game_id']);v=test.get(gid)
        if v is None:skip['missing_features']+=1;continue
        d,h,a,mu,ff,y,neu=v;stamp=pd.Timestamp(rec['captured_utc']);tip=pd.Timestamp(g['tip_utc'])
        if stamp>=tip or stamp>=games[gid]['tip'] or h!=str(g['home_team_id']) or a!=str(g['away_team_id']):skip['identity_time']+=1;continue
        co=stamp.date()-dt.timedelta(days=2)
        # Recompute each feature at the archived receipt cutoff. No game-day
        # feature reuse if the receipt predates tip by multiple days.
        if co not in rating_cache:
            rr=collections.defaultdict(float);ro=collections.defaultdict(float);rd=collections.defaultdict(float);ss=None
            for ud,uh,ua,uy,un,home,away in delayed:
                if ud>co:break
                s0=ud.year+int(ud.month>=7)
                if ss!=s0:rr.clear();ro.clear();rd.clear();ss=s0
                err=np.clip(uy-(rr[uh]-rr[ua]+(0 if un else 3)),-30,30)
                rr[uh]+=.10*err;rr[ua]-=.10*err
                efficiency_update(ro,rd,uh,ua,home,away,un)
            rating_cache[co]=(rr,ss,ro,rd)
        rr,ss,ro,rd=rating_cache[co];hh,aa=profile(hist,h,co),profile(hist,a,co)
        if hh is None or aa is None or ss!=d.year+int(d.month>=7):
            skip['missing_capture_time_features']+=1;continue
        base=rr[h]-rr[a]+(0 if neu else 3)
        mu=[base,float(neu),float(hh[0]-aa[0])]
        ff=mu+list(hh[:5]-aa[:5])+list(aa[6:11]-hh[6:11])+[float((hh[5]+aa[5])/2),float(hh[12]-aa[12]),float(hh[13]-aa[13])]
        mf=matchup_features(hh,aa,h,a,co,d,hist,ro,rd,ff)
        try:p0=float(g['models']['graph_margin']['p_home_win']);m0=float(g['score_models']['graph_margin']['home_margin'])
        except (ValueError,TypeError,KeyError):skip['snapshot_fields']+=1;continue
        if not 0<p0<1 or not math.isfinite(m0):skip['invalid_probability']+=1;continue
        z=ndtri(p0)
        if abs(z)<.02 or m0*z<=0:skip['unidentified_r4_scale']+=1;continue
        scale=m0/z
        if not 5<=scale<=30:skip['outlying_r4_scale']+=1;continue
        if co not in cache:
            tr=[r for r in training if r[0]<=co]
            if len(tr)<500:skip['insufficient_train']+=1;continue
            fit1=make_pipeline(StandardScaler(),Ridge(alpha=200)).fit([r[2] for r in tr],[r[4] for r in tr])
            fit2=make_pipeline(StandardScaler(),Ridge(alpha=200)).fit([r[3] for r in tr],[r[4] for r in tr])
            fit3=make_pipeline(StandardScaler(),Ridge(alpha=300)).fit([r[5] for r in tr],[r[4] for r in tr])
            cache[co]=(fit1,fit2,fit3,len(tr))
        a1,a2,a3,n=cache[co];m1=float(a1.predict([mu])[0]);m2=float(a2.predict([ff])[0]);m3=float(a3.predict([mf])[0])
        ms={'R4':m0,'reconstructed_goal_margin':m1,'four_factors':m2,'R4_mean_blend25':.75*m0+.25*m2,'R4_mean_blend50':.5*m0+.5*m2,'opponent_matchup':m3,'R4_matchup_blend25':.75*m0+.25*m3,'R4_matchup_blend50':.5*m0+.5*m3}
        ps={k:float(ndtr(v/scale)) for k,v in ms.items()};ps['R4']=p0
        matched.append(dict(day=d.isoformat(),y=int(y>0),actual=y,p=ps,m=ms,conf=truth(games[gid].get('conference_competition')),train=n))
    # A broad unseen chronological baseline vs Four Factors on all December games.
    broad=[];byweek=collections.defaultdict(list)
    for r in training:
        if dt.date(2026,12,1)<=r[0]<dt.date(2027,1,1):byweek[r[0]-dt.timedelta(days=r[0].weekday())].append(r)
    for w,rr in sorted(byweek.items()):
        tr=[r for r in training if r[0]<=w-dt.timedelta(days=2)]
        if len(tr)<500:continue
        fm=[]
        for j in (2,3,5):
            model=make_pipeline(StandardScaler(),Ridge(alpha=300 if j==5 else 200)).fit([r[j] for r in tr],[r[4] for r in tr])
            pred=model.predict([r[j] for r in rr]);sd=max(5.,float(np.std(np.asarray([r[4] for r in tr])-model.predict([r[j] for r in tr]))));fm.append((pred,sd))
        for i,r in enumerate(rr):
            mm={k:float(fm[j][0][i]) for j,k in enumerate(('baseline','four_factors','opponent_matchup'))}
            pp={k:float(ndtr(mm[k]/fm[j][1])) for j,k in enumerate(mm)}
            broad.append(dict(day=r[0].isoformat(),y=int(r[4]>0),actual=r[4],p=pp,m=mm))
    comp=[r for r in matched if .5<=max(r['p']['R4'],1-r['p']['R4'])<=.8]
    return dict(historical_training=len(training),broad_reconstructed=score(broad) if broad else None,broad_bands=bands(broad,'baseline'),matched_R4=score(matched) if matched else None,R4_bands=bands(matched,'R4'),
                competitive_R4=score(comp) if comp else None,conference_competitive=score([r for r in comp if r['conf']]) if any(r['conf'] for r in comp) else None,
                exclusions=dict(skip),source_exclusions=dict(ex),schedule_adjusted_offense_defense=True,matchup_interactions=True,availability_not_verified=True,continuity_proxy_only=True,scale_match='R4 implied probit scale, fail closed if unidentified',promotion_eligible=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--receipts',required=True);p.add_argument('--out',required=True)
    for k in ('schedule','boxes','players'):p.add_argument('--'+k,action='append',required=True)
    a=p.parse_args();r=run(a.receipts,a.schedule,a.boxes,a.players);Path(a.out).write_text(json.dumps(r,indent=2));print('CBB_MARGIN_FACTORS',json.dumps(r,sort_keys=True))

