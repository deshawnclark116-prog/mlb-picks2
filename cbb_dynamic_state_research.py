"""Independent dynamic team strength model. Approximate Gaussian filtering of
offense, defense and pace with day-batched updates and uncertainty features.
Cross-team covariance is not retained; posterior SD is not a calibrated
predictive interval. All historical cohorts have already been inspected.
"""
import argparse,json
from collections import defaultdict
from datetime import date
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,mask,targets,reverse,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison
def scores(rows,p):
    y=targets(rows)[:,0]>0
    return {"n":len(rows),"accuracy":float(np.mean((p>=.5)==y)),
            "brier":float(np.mean((p-y)**2)),"logloss":float(-np.mean(y*np.log(np.clip(p,1e-8,1))+(~y)*np.log(np.clip(1-p,1e-8,1))))}

def day_ci(rows,p,q,subset):
    y=targets(rows)[:,0]>0
    delta=(p-y)**2-(q-y)**2
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        if subset[i]:groups[r["tip_utc"][:10]].append(float(delta[i]))
    if not groups:return None
    ds=np.array([sum(g) for g in groups.values()]);ns=np.array([len(g) for g in groups.values()])
    rng=np.random.default_rng(519);ix=rng.integers(0,len(ds),size=(1000,len(ds)))
    vals=ds[ix].sum(axis=1)/ns[ix].sum(axis=1)
    return [float(np.mean(delta[subset])),*map(float,np.quantile(vals,[.025,.975]))]



# Fixed, research-only hyperparameters; no test-set optimization.
INIT=np.array([144.,144.,36.])
OBS=np.array([196.,196.,36.])
DAILY=np.array([.65,.65,.18])
CARRY=np.array([.60,.60,.70])
def state_features(rows,boxes,base):
    days=defaultdict(list)
    for r in rows:days[r["tip_utc"][:10]].append(r)
    states={};out={};raw={}
    def prior(t,sy,day):
        if t not in states:return np.zeros(3),INIT.copy(),0
        mean,var,season,last,n=states[t]
        if season!=sy:
            gap=max(1,sy-season)
            carry=CARRY**gap
            return mean*carry,var*carry**2+INIT*(1-carry**2),0
        return mean.copy(),np.minimum(INIT,var+DAILY*max(0,day-last)),n
    for day,group in sorted(days.items()):
        today=date.fromisoformat(day).toordinal()
        snapshots={};evidence=defaultdict(list)
        for r in group:
            h,a,sy=r["home_team_id"],r["away_team_id"],r["season"]
            for t in (h,a):
                if t not in snapshots:snapshots[t]=prior(t,sy,today)
            hm,hv,hn=snapshots[h];am,av,an=snapshots[a]
            gid=r["game_id"];x=base[gid];half=(len(x)-22)//2
            def vec(m,v,n):return np.r_[m,np.sqrt(v),m[0]-m[1],np.sqrt(v[0]+v[1]),n]
            out[gid]=np.r_[x[:22],x[22:22+half],vec(hm,hv,hn),x[22+half:],vec(am,av,an)]
            pace=float(np.clip(70+hm[2]+am[2],50,95))
            adv=0. if r["neutral_site"] else 3.5
            margin=(hm[0]+am[1]-am[0]-hm[1])*pace/100+adv
            total=(210+hm[0]+am[1]+am[0]+hm[1])*pace/100
            var=(hv[:2].sum()+av[:2].sum()+2*OBS[0])*(pace/100)**2
            raw[gid]=[margin,total,float(np.sqrt(var))]
            if "y" not in r:continue
            hb,ab=boxes.get((gid,h)),boxes.get((gid,a))
            if hb is None or ab is None:continue
            poss=(hb["poss"]+ab["poss"])/2
            if not np.isfinite(poss) or not 35<=poss<=140:continue
            # Overtime is not explicitly available in this feature pipeline.
            # Pace values above 95 are clipped rather than treated as skill.
            margin,total=r["y"];loc=adv*50/poss
            oh=(total+margin)*50/poss-105-loc
            oa=(total-margin)*50/poss-105+loc
            p=float(np.clip(poss,50,95))-70
            # Approximate marginalized opponent uncertainty as measurement noise.
            for t,m,v,opp,ov,obs in ((h,hm,hv,am,av,np.array([oh,oa,p])),
                                      (a,am,av,hm,hv,np.array([oa,oh,p]))):
                opp=opp[[1,0,2]];ov=ov[[1,0,2]]
                z=obs-opp
                noise=OBS+ov
                z=m+np.clip(z-m,-3*np.sqrt(v+noise),3*np.sqrt(v+noise))
                evidence[t].append((z,noise,sy))
        for t,ev in evidence.items():
            m,v,n=snapshots[t];prec=1/v;moment=m/v
            for z,noise,sy in ev:
                prec=prec+1/noise;moment=moment+z/noise
            newv=1/prec;newm=newv*moment
            states[t]=(newm,newv,ev[0][2],today,n+len(ev))
    return out,raw

def run(rows,boxes,players):
    tr=[r for r in rows if r["season"] in (2023,2024)]
    va=[r for r in rows if r["season"]==2025]
    te=[r for r in rows if r["season"]==2026]
    cu=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(tr,va,te,cu)))>=200
    assert max(r["tip_utc"] for r in tr)<min(r["tip_utc"] for r in va)
    assert max(r["tip_utc"] for r in va)<min(r["tip_utc"] for r in te)
    assert max(r["tip_utc"] for r in te)<min(r["tip_utc"] for r in cu)
    ext=features(rows,boxes);roster=roster_features(rows,players,ext);graph=schedule_graph_features(rows,boxes,roster)
    state,raw=state_features(rows,boxes,roster);combined,_=state_features(rows,boxes,graph)
    elo=elo_predict_all(rows)
    configs={"graph":graph,"state":state,"graph_state":combined}
    sd={k:scales(va,predict(challenger(tr,v),va,v)) for k,v in configs.items()}
    out={"promotion_allowed":False,"note":"Historical cohorts inspected. Approximate independent team Gaussian state; SD not calibrated.","cohorts":{}}
    for name,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        ps={};ms={}
        for k,v in configs.items():
            m=predict(challenger(fit,v),ev,v);p=direct_predict(direct_model(fit,v,elo),ev,v,elo)
            ps[k+"_direct"]=p;ps[k+"_blend"]=(p+probabilities(ev,m,sd[k]))/2;ms[k]=m
        q=np.array([raw[r["game_id"]] for r in ev])
        ps["state_mechanical"]=ndtr(q[:,0]/q[:,2]);ms["state_mechanical"]=q[:,:2]
        ps["incumbent"]=ps["graph_blend"]
        res={"scores":{k:scores(ev,p) for k,p in ps.items()},"fixed":fixed_comparison(ev,ms["graph"],ps),
             "score_mae":{k:np.mean(abs(m-targets(ev)),axis=0).tolist() for k,m in ms.items()},
             "paired_brier_ci":{k:day_ci(ev,ps[k],ps["graph_blend"],z) for k in ("state_blend","graph_state_blend") for z in [np.ones(len(ev),bool)]}}
        out["cohorts"][name]=res
        print("DYNAMIC_STATE_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
    return out

def self_test():
    rows=[{"game_id":str(i),"tip_utc":f"2026-11-{d:02d}T12:00:00+00:00","season":2027,"home_team_id":"1","away_team_id":"2","neutral_site":True,"y":np.array([12.,150.])} for i,d in enumerate((1,1,2))]
    b={(r["game_id"],t):{"poss":70.} for r in rows for t in ("1","2")}
    base={r["game_id"]:np.r_[0.,140.,1.,70.,np.zeros(18)] for r in rows}
    a,p=state_features(rows,b,base)
    assert np.array_equal(a["0"],a["1"]) and p["2"][0]>0
    assert a["2"][25]<a["0"][25]
    rows[-1]["y"]=np.array([-80.,200.])
    q,_=state_features(rows,b,base)
    assert all(np.array_equal(a[k],q[k]) for k in a)
    x=np.stack(list(a.values()));assert np.isfinite(x).all() and np.allclose(reverse(reverse(x)),x)
    print("PASS dynamic state update, uncertainty reduction, same-day isolation, future score invariance, symmetry",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box)
    rows,_=build_rows(read_data(a.schedule),t,pl);b,ps=box_data(t,pl)
    r=run(rows,b,ps);Path(a.out).write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
