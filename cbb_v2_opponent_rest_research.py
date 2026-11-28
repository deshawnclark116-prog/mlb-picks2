"""CBB V2 independent opponent-adjusted efficiency/rest challenger.
Research only. The incumbent remains unchanged. Historical cohorts already
inspected; no production promotion from this experiment.
"""
import argparse
import json
from collections import defaultdict, deque
from datetime import date
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from cbb_game_engine_v0 import read_data, build_rows, box_data, fitted, causal_residual_features, assemble_hybrid
from cbb_neutral_challenger import neutral_swap, symmetric_predict, combined_with_elo
from cbb_probability_stress import elo_predict_all

VERSION = "CBB_V2_OPPONENT_REST_SHADOW"
# State: offense above 105, defense points conceded above 105, effective games,
# season, last day, recent days, recent adjusted margin residuals.
def features(rows, boxes):
    states = {}
    by_day = defaultdict(list)
    for r in rows:
        by_day[r["tip_utc"][:10]].append(r)
    out = {}
    for day, games in sorted(by_day.items()):
        today = date.fromisoformat(day).toordinal()
        def state(t, season):
            if t not in states:
                states[t] = [0.,0.,0.,season,None,deque(maxlen=8),deque(maxlen=8)]
            s = states[t]
            if s[3] != season:
                gap = max(1, season-s[3])
                s[:5] = [s[0]*.45**gap,s[1]*.45**gap,0.,season,None]
                s[5].clear(); s[6].clear()
            return s
        def team(s):
            rest = min(21,today-s[4]) if s[4] is not None else 21
            return [s[0],s[1],s[2],rest,
                    sum(0 < today-d <= 3 for d in s[5]),
                    sum(0 < today-d <= 7 for d in s[5]),
                    float(np.std(s[6])) if len(s[6])>=3 else 12.,
                    float(np.mean(s[6])) if s[6] else 0.]
        pending = defaultdict(list)
        for r in games:
            h,a = state(r["home_team_id"],r["season"]),state(r["away_team_id"],r["season"])
            hh,aa = team(h),team(a)
            out[r["game_id"]] = np.r_[r["x"],hh,aa]
            if "y" not in r:
                continue
            gid=r["game_id"]
            hb=boxes.get((gid,r["home_team_id"]))
            ab=boxes.get((gid,r["away_team_id"]))
            if hb is None or ab is None:
                continue
            poss=(hb["poss"]+ab["poss"])/2
            if not np.isfinite(poss) or poss<=0: continue
            margin,total=r["y"]
            # Adjust home advantage in efficiency units, split equally.
            adv=0. if r["neutral_site"] else 1.75*100/poss
            obs_h=(total+margin)*50/poss-105.-adv
            obs_a=(total-margin)*50/poss-105.+adv
            eh=obs_h-h[0]-a[1]
            ea=obs_a-a[0]-h[1]
            residual=(eh-ea)*poss/100.
            pending[r["home_team_id"]].append((eh,ea,residual,r["season"]))
            pending[r["away_team_id"]].append((ea,eh,-residual,r["season"]))
        # Day-batched updates; no same-day outcome can inform another forecast.
        for t, changes in pending.items():
            s=state(t,changes[0][3])
            for eoff,edef,res,_ in changes:
                k=.20/(1.+.035*s[2])
                s[0]+=k*np.clip(eoff,-35,35)
                s[1]+=k*np.clip(edef,-35,35)
                s[2]+=1
                s[4]=today
                s[5].append(today); s[6].append(res)
    return out

def roster_features(rows, playerstats, base):
    """Only past observed appearances; no current-game lineup or transfer leakage."""
    history=defaultdict(lambda:deque(maxlen=5))
    career=defaultdict(lambda:[0.,0.,None,None])
    prev_team=defaultdict(lambda:defaultdict(float))
    by_day=defaultdict(list)
    for r in rows: by_day[r["tip_utc"][:10]].append(r)
    out={}
    def snapshot(t,season):
        recent=[p for sy,p in history[t] if sy==season]
        minutes=defaultdict(float)
        for p in recent:
            for pid,v in p.items(): minutes[pid]+=v[0]
        total=sum(minutes.values())
        prior=prev_team.get((t,season-1),{})
        if not total:
            return [0.,0.,0.,0.,0.,0.,0.,float(bool(prior))]
        rates=0.; experience=0.; return_share=0.; transfer_share=0.; known=0.
        for pid,mins in minutes.items():
            w=mins/total
            c=career[pid]
            rates+=w*(c[1]+30.)/(c[0]+100.)
            experience+=w*np.log1p(c[0])
            if pid in prior: return_share+=w
            if any(pid in prev_team.get((other,season-1),{}) for other in (c[3],) if other is not None and other!=t):
                transfer_share+=w
            if c[0]>=100: known+=w
        prev_total=sum(prior.values())
        continuity=sum(v for pid,v in prior.items() if pid in minutes)/prev_total if prev_total else 0.
        return [rates,experience,return_share,transfer_share,known,continuity,
                float(len(recent)),float(bool(prior))]
    for day,games in sorted(by_day.items()):
        updates=[]
        for r in games:
            h,a=r["home_team_id"],r["away_team_id"]
            season=r["season"]; gid=r["game_id"]
            x=base[gid]
            out[gid]=np.r_[x[:22],x[22:30],snapshot(h,season),x[30:38],snapshot(a,season)]
            if "y" in r:
                for t in (h,a):
                    p=playerstats.get((gid,t),{})
                    if p: updates.append((t,season,p))
        for t,season,p in updates:
            history[t].append((season,p))
            for pid,v in p.items():
                c=career[pid]
                if c[2] is not None and c[2]!=season: c[3]=c[4] if len(c)>4 else None
                if len(c)==4: c.append(t)
                c[0]+=v[0]; c[1]+=v[1]; c[2]=season; c[4]=t
                prev_team[(t,season)][pid]+=v[0]
    return out

def schedule_graph_features(rows, boxes, base):
    """Weekly as-of simultaneous adjusted offense/defense ratings.
    All prior opponents are connected through a sparse regression; a fixed
    ridge prior and temporal decay keep small/weakly connected samples stable.
    The team universe itself is built from previously observed games only.
    """
    by_day=defaultdict(list)
    for r in rows: by_day[r["tip_utc"][:10]].append(r)
    past=[]; ratings={}; last=None; last_season=None; out={}
    def fit_graph(today,season):
        games=[g for g in past if season-1<=g[0]<=season]
        if not games: return {}
        ids=sorted({t for g in games for t in g[2:4]})
        idx={t:i for i,t in enumerate(ids)}; n=len(ids)
        rr=[]; cc=[]; vv=[]; target=[]; counts=np.zeros(n)
        for sy,d,h,a,oh,oa in games:
            age=max(0,today-d)
            w=(2**(-age/70)) if sy==season else .18*2**(-max(0,age-200)/180)
            q=np.sqrt(w); i,j=idx[h],idx[a]; k=len(target)
            rr.extend([k,k,k+1,k+1]); cc.extend([i,n+j,j,n+i])
            vv.extend([q,q,q,q]); target.extend([oh*q,oa*q])
            counts[i]+=w; counts[j]+=w
        mat=coo_matrix((vv,(rr,cc)),shape=(len(target),2*n)).tocsr()
        coef=lsqr(mat,np.asarray(target),damp=np.sqrt(5.),atol=1e-6,btol=1e-6,iter_lim=250)[0]
        # Opponent average rating uses the same time-decayed game weights.
        sos=np.zeros(n)
        for sy,d,h,a,_,_ in games:
            age=max(0,today-d)
            w=(2**(-age/70)) if sy==season else .18*2**(-max(0,age-200)/180)
            i,j=idx[h],idx[a]
            sos[i]+=w*(coef[j]-coef[n+j]); sos[j]+=w*(coef[i]-coef[n+i])
        return {t:[coef[i],coef[n+i],counts[i],sos[i]/max(counts[i],1e-8)] for t,i in idx.items()}
    for day,games in sorted(by_day.items()):
        today=date.fromisoformat(day).toordinal(); season=games[0]["season"]
        if last is None or today-last>=7 or season!=last_season:
            ratings=fit_graph(today,season); last=today; last_season=season
        pending=[]
        for r in games:
            h,a=r["home_team_id"],r["away_team_id"]; gid=r["game_id"]; x=base[gid]
            half=(len(x)-22)//2
            out[gid]=np.r_[x[:22],x[22:22+half],ratings.get(h,[0.]*4),
                            x[22+half:],ratings.get(a,[0.]*4)]
            if "y" not in r: continue
            hb=boxes.get((gid,h)); ab=boxes.get((gid,a))
            if hb is None or ab is None: continue
            poss=(hb["poss"]+ab["poss"])/2
            if not np.isfinite(poss) or poss<=0: continue
            margin,total=r["y"]
            adv=0 if r["neutral_site"] else 1.75*100/poss
            pending.append((r["season"],today,h,a,(total+margin)*50/poss-105.-adv,
                            (total-margin)*50/poss-105.+adv))
        past.extend(pending)
    return out

def reverse(x):
    a=np.asarray(x,float)
    half=(a.shape[1]-22)//2
    assert a.shape[1]==22+2*half
    return np.concatenate([neutral_swap(a[:,:22]),a[:,22+half:],a[:,22:22+half]],axis=1)

def matrices(rows,ext):
    return np.stack([ext[r["game_id"]] for r in rows])
def targets(rows):
    return np.stack([r["y"] for r in rows])
def mask(rows):
    return np.array([r["neutral_site"] for r in rows],bool)
def challenger(train,ext):
    x,y=matrices(train,ext),targets(train)
    m=mask(train)
    flip=y[m].copy(); flip[:,0]*=-1
    x=np.concatenate([x,reverse(x[m])]); y=np.concatenate([y,flip])
    return MultiOutputRegressor(HistGradientBoostingRegressor(
        max_iter=180,max_leaf_nodes=15,min_samples_leaf=80,
        l2_regularization=15.,random_state=71)).fit(x,y)
def predict(model,rows,ext):
    x=matrices(rows,ext); p=model.predict(x); m=mask(rows)
    if m.any():
        rev=model.predict(reverse(x[m]))
        p[m,0]=(p[m,0]-rev[:,0])/2
        p[m,1]=(p[m,1]+rev[:,1])/2
    return p

def scales(rows,pred):
    e=pred-targets(rows)
    pooled=np.maximum(np.std(e,axis=0,ddof=1),[7.,9.])
    out={}
    for neutral in (False,True):
        q=e[mask(rows)==neutral]
        # Fixed 150-game shrinkage, fit exclusively in 2025.
        var=(np.sum(q*q,axis=0)+150*pooled**2)/(len(q)+150)
        out[neutral]=np.maximum(np.sqrt(var),[7.,9.])
    return out
def probabilities(rows,pred,scale):
    return ndtr(pred[:,0]/np.array([scale[bool(r["neutral_site"])][0] for r in rows]))
def report(rows,pred,p):
    y=targets(rows); win=y[:,0]>0; good=(p>=.5)==win
    conf=np.maximum(p,1-p); neutral=mask(rows)
    n=len(rows); comp=np.abs(pred[:,0])<=10
    cohorts={"all":np.ones(n,bool),"neutral":neutral,"home_away":~neutral,
             "competitive_projected_margin_le10":comp,
             "both_5plus_prior_games":np.array([min(r["home_prior_games"],r["away_prior_games"])>=5 for r in rows]),
             "early_november":np.array([r["tip_utc"][5:7]=="11" for r in rows]),
             "neutral_november":neutral & np.array([r["tip_utc"][5:7]=="11" for r in rows])}
    for low,high in ((.6,.7),(.7,.8),(.8,.9),(.9,1.00001)):
        cohorts[f"confidence_{low:.1f}_{high:.1f}"]=(conf>=low)&(conf<high)
    cohorts["60plus"]=conf>=.6
    cohorts["neutral_60plus"]=neutral&(conf>=.6)
    def stats(m):
        return {"n":int(m.sum()),"wins":int(good[m].sum()),"accuracy":float(good[m].mean()),
                "mean_confidence":float(conf[m].mean()),"brier":float(np.mean((p[m]-win[m])**2)),
                "margin_mae":float(abs(pred[m,0]-y[m,0]).mean()),
                "total_mae":float(abs(pred[m,1]-y[m,1]).mean())}
    return {k:stats(m) for k,m in cohorts.items() if m.any()}

def direct_model(train, ext, elo):
    x=np.column_stack([matrices(train,ext),[elo[str(r["game_id"])] for r in train]])
    y=targets(train)[:,0]>0
    m=mask(train)
    rev=np.column_stack([reverse(x[m,:-1]),1-x[m,-1]])
    return HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,
        min_samples_leaf=100,l2_regularization=20.,random_state=31).fit(
        np.concatenate([x,rev]),np.concatenate([y,~y[m]]))

def direct_predict(model, rows, ext, elo):
    x=np.column_stack([matrices(rows,ext),[elo[str(r["game_id"])] for r in rows]])
    p=model.predict_proba(x)[:,1]; m=mask(rows)
    if m.any():
        rev=np.column_stack([reverse(x[m,:-1]),1-x[m,-1]])
        p[m]=(p[m]+1-model.predict_proba(rev)[:,1])/2
    return p

def fixed_comparison(rows, reference, probabilities):
    truth=targets(rows)[:,0]>0
    neutral=mask(rows)
    refp=probabilities["incumbent"]
    refconf=np.maximum(refp,1-refp)
    masks={"all":np.ones(len(rows),bool),"neutral":neutral,
           "incumbent_competitive":np.abs(reference[:,0])<=10,
           "incumbent_60plus":refconf>=.6,
           "incumbent_neutral_60plus":neutral&(refconf>=.6),
           "incumbent_60_to_80":(refconf>=.6)&(refconf<.8)}
    out={}
    for key,m in masks.items():
        if not m.any(): continue
        out[key]={}
        for name,p in probabilities.items():
            conf=np.maximum(p,1-p)
            good=(p>=.5)==truth
            out[key][name]={"n":int(m.sum()),"wins":int(good[m].sum()),
                "accuracy":float(good[m].mean()),"mean_confidence":float(conf[m].mean()),
                "brier":float(np.mean((p[m]-truth[m])**2))}
    out["equal_coverage"]={}
    for name,p in probabilities.items():
        conf=np.maximum(p,1-p)
        good=(p>=.5)==truth
        out["equal_coverage"][name]={}
        for key,eligible in (("all",masks["all"]),("neutral",neutral),("competitive",masks["incumbent_competitive"])):
            k=int((eligible&(refconf>=.6)).sum())
            if not k: continue
            idx=np.flatnonzero(eligible)
            idx=idx[np.argsort(-conf[idx],kind="stable")[:k]]
            out["equal_coverage"][name][key]={"n":k,"wins":int(good[idx].sum()),
                "accuracy":float(good[idx].mean()),"mean_confidence":float(conf[idx].mean())}
    return out

def run(rows,boxes,playerstats):
    assert len({r["game_id"] for r in rows})==len(rows)
    train=[r for r in rows if r["season"] in (2023,2024)]
    val=[r for r in rows if r["season"]==2025]
    test=[r for r in rows if r["season"]==2026]
    current=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(len(train),len(val),len(test),len(current))>=200
    assert max(r["tip_utc"] for r in train)<min(r["tip_utc"] for r in val)
    assert max(r["tip_utc"] for r in val)<min(r["tip_utc"] for r in test)
    assert max(r["tip_utc"] for r in test)<min(r["tip_utc"] for r in current)
    # Frozen incumbent recipe, not a weaker original model.
    def raw(rs): return np.stack([r["x"] for r in rs])
    alpha=min((10,100,1000),key=lambda a:float(abs(fitted(train,a).predict(raw(val))-targets(val)).mean(axis=0).sum()))
    ext0=causal_residual_features(rows,[])
    ext=features(rows,boxes)
    roster=roster_features(rows,playerstats,ext)
    graph=schedule_graph_features(rows,boxes,roster)
    elo=elo_predict_all(rows)
    def old_margin(): return MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=10.,random_state=17))
    def old_total(): return make_pipeline(StandardScaler(),Ridge(alpha=float(alpha)))
    def oldx(rs): return matrices(rs,ext0)
    def sd(p): return np.maximum(np.std(p-targets(val),axis=0,ddof=1),[7.,9.])
    bs=sd(fitted(train,alpha).predict(raw(val)))
    ms=sd(old_margin().fit(oldx(train),targets(train)).predict(oldx(val)))
    ts=sd(old_total().fit(oldx(train),targets(train)).predict(oldx(val)))
    vmodel=challenger(train,ext)
    cs=scales(val,predict(vmodel,val,ext))
    result={"version":VERSION,"promotion_allowed":False,"note":"2025 development, 2026 previously examined, 2027 reconstructed pre-Nov27. No prospective evidence or sportsbook lines.",
            "candidate_scales":{str(k):v.tolist() for k,v in cs.items()},"cohorts":{}}
    for name,fit,ev in (("development_2025",train,val),("historical_2026",train+val,test),("reconstructed_2027_pre_nov27",train+val+test,current)):
        base=fitted(fit,alpha); original=base.predict(raw(ev)); m=mask(ev)
        if m.any():
            original[m]=combined_with_elo(symmetric_predict(base,raw(ev)[m]),
                np.array([elo[str(r["game_id"])] for r in ev if r["neutral_site"]]),float(bs[0]))
        inc,isc=assemble_hybrid(original,bs,old_margin().fit(oldx(fit),targets(fit)).predict(oldx(ev)),ms,
                 old_total().fit(oldx(fit),targets(fit)).predict(oldx(ev)),ts,m)
        ip=ndtr(inc[:,0]/isc[:,0])
        cand=predict(challenger(fit,ext),ev,ext)
        cp=probabilities(ev,cand,cs)
        a,b=report(ev,inc,ip),report(ev,cand,cp)
        # Paired all-game and neutral Brier; compare coverage separately.
        truth=targets(ev)[:,0]>0
        delta=(cp-truth)**2-(ip-truth)**2
        dp=direct_predict(direct_model(fit,ext,elo),ev,ext,elo)
        blend=(cp+dp)/2
        rp=direct_predict(direct_model(fit,roster,elo),ev,roster,elo)
        rb=(cp+rp)/2
        gp=direct_predict(direct_model(fit,graph,elo),ev,graph,elo)
        graph_margin=predict(challenger(fit,graph),ev,graph)
        if name=='development_2025': gs=scales(ev,graph_margin)
        gmp=probabilities(ev,graph_margin,gs)
        gb=(gp+gmp)/2
        fixed=fixed_comparison(ev,inc,{"incumbent":ip,"v2_margin":cp,"direct":dp,"equal_blend":blend,"roster_direct":rp,"roster_blend":rb,"graph_direct":gp,"graph_margin":gmp,"graph_blend":gb})
        result["cohorts"][name]={"incumbent":a,"challenger":b,"direct":report(ev,cand,dp),
            "equal_blend":report(ev,cand,blend),"roster_direct":report(ev,cand,rp),
            "roster_blend":report(ev,cand,rb),"graph_direct":report(ev,graph_margin,gp),
            "graph_margin":report(ev,graph_margin,gmp),"graph_blend":report(ev,graph_margin,gb),"fixed_comparison":fixed,
            "paired_brier_delta":float(delta.mean()),
            "paired_neutral_brier_delta":float(delta[m].mean()) if m.any() else None}
        print(name,json.dumps({"fixed_comparison":fixed},sort_keys=True),flush=True)
    return result

def self_test():
    def row(i,day,score):
        return {"game_id":str(i),"tip_utc":day+"T12:00:00+00:00","season":2027,
                "home_team_id":"a","away_team_id":"b","neutral_site":True,
                "x":np.r_[0.,140.,1.,70.,np.arange(18.)],"y":np.array(score,float)}
    rows=[row(1,"2026-11-01",[20,140]),row(2,"2026-11-01",[-10,140]),row(3,"2026-11-02",[2,140])]
    box={(r["game_id"],t):{"poss":70.} for r in rows for t in ("a","b")}
    x=features(rows,box)
    assert np.array_equal(x["1"],x["2"])
    assert x["3"][24]==2 and x["3"][25]==1
    changed=[dict(r) for r in rows]; changed[2]["y"]=np.array([60,180])
    assert all(np.array_equal(v,features(changed,box)[k]) for k,v in x.items())
    a=np.stack(list(x.values()))
    assert np.allclose(reverse(reverse(a)),a)
    p={("1","a"):{"p":(30.,10.,"P")},("2","a"):{"q":(20.,7.,"Q")},("3","a"):{"z":(40.,30.,"Z")}}
    rx=roster_features(rows,p,x)
    assert np.array_equal(rx["1"],rx["2"])
    assert rx["1"][30]==0 and rx["3"][30]>0
    p[("3","a")]["z"]=(1.,0.,"Z")
    assert all(np.array_equal(v,roster_features(rows,p,x)[k]) for k,v in rx.items())
    assert np.allclose(reverse(reverse(np.stack(list(rx.values())))),np.stack(list(rx.values())))
    future=dict(rows[2],game_id="4",tip_utc="2026-11-09T12:00:00+00:00")
    gr=schedule_graph_features(rows+[future],dict(box,**{}),dict(rx,**{"4":rx["3"]}))
    assert np.array_equal(gr["1"],gr["2"])
    assert gr["4"][40]>0
    altered=[dict(r) for r in rows]+[dict(future,y=np.array([100.,200.]))]
    gr2=schedule_graph_features(altered,box,dict(rx,**{"4":rx["3"]}))
    assert all(np.array_equal(v,gr2[k]) for k,v in gr.items())
    assert np.allclose(reverse(reverse(np.stack(list(gr.values())))),np.stack(list(gr.values())))
    print("PASS: same-day isolation, future-outcome invariance, neutral swap involution",flush=True)

def main():
    p=argparse.ArgumentParser()
    for name in ("team-box","player-box","schedule"):
        p.add_argument("--"+name,action="append")
    p.add_argument("--out"); p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    self_test()
    if a.self_test: return
    if not all((a.team_box,a.player_box,a.schedule,a.out)): p.error("all source paths and --out required")
    schedule=read_data(a.schedule); teams=read_data(a.team_box); players=read_data(a.player_box)
    rows,_=build_rows(schedule,teams,players)
    boxes,playerstats=box_data(teams,players)
    result=run(rows,boxes,playerstats)
    Path(a.out).write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
if __name__=="__main__": main()
