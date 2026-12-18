"""Retrospective role/replacement diagnostic, not a forecast.
Learn whether prior player role production relative to remaining rotation and
opponent style carries incremental signal. Current-game membership is oracle-only.
"""
import argparse,json,math
from collections import defaultdict
from datetime import date,timedelta
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from cbb_human_novelty_audit import ident
from cbb_competitive_research import load,metrics,dt
from cbb_rotation_shock_research import valid_box,core_features

STAT_KEYS=("points","assists","rebounds","turnovers","three_point_field_goals_attempted")
SCALE=np.array([20.,6.,12.,5.,8.])
def role_profile(hist):
    if len(hist)<6 or not all(valid_box(b) for b in hist[:6]): return None
    players=set().union(*(set(b) for b in hist[:6])); d=6
    totals=np.zeros(5); mins=0.
    for b in hist[:6]:
        for v in b.values():totals+=np.asarray(v[1:]);mins+=v[0]
    team_rate=totals/mins
    rates={};recent={};older={}
    for p in players:
        arr=np.array([b.get(p,(0,0,0,0,0,0)) for b in hist[:6]],float)
        # Shrink uncertain player rates to team rate with 40 prior pseudo-minutes.
        rates[p]=(arr[:,1:].sum(axis=0)+40*team_rate)/(arr[:,0].sum()+40)
        recent[p]=arr[:3,0].mean();older[p]=arr[3:,0].mean()
    denom=sum(recent.values());base=sum((recent[p]*rates[p] for p in players),np.zeros(5))*200/denom
    return rates,recent,older,base/SCALE

def correction(hist,active):
    prof=role_profile(hist)
    if prof is None:return None
    rates,recent,older,base=prof
    # Established absence shock and established return only. Do not use actual
    # points/minutes for target game, only participation identity.
    missing=[p for p in rates if p not in active and all(b.get(p,(0,))[0]>=20 for b in hist[:3])]
    returning=[p for p in rates if p in active and older[p]>=20 and sum(b.get(p,(0,))[0]==0 for b in hist[:3])>=2]
    weights={p:v for p,v in recent.items() if p not in missing and v>0}
    for p in returning:weights[p]=older[p]
    if not weights:return None
    denom=sum(weights.values())
    adjusted=sum((m*rates[p] for p,m in weights.items()),np.zeros(5))*200/denom/SCALE
    return base,adjusted-base,bool(missing or returning)

def load_data(root,y):
    import pandas as pd
    from cbb_rotation_shock_research import load_season
    schedule=root/f"mbb_schedule_{y}.parquet";player=root/f"player_box_{y}.parquet"
    games,_=load_season(schedule,player)
    p=pd.read_parquet(player)
    candidates={"points":["points"],"assists":["assists"],"rebounds":["rebounds","total_rebounds"],"turnovers":["turnovers","total_turnovers"],"three_point_field_goals_attempted":["three_point_field_goals_attempted","three_pointers_attempted"]}
    cols=[]
    for k,names in candidates.items():
        col=next((n for n in names if n in p.columns),None)
        if col is None:raise ValueError(f"Missing {k}: actual columns {list(p.columns)}")
        cols.append(col)
    boxes=defaultdict(dict)
    for gid,tid,pid,m,*stats in p[["game_id","team_id","athlete_id","minutes"]+cols].itertuples(index=False,name=None):
        try:v=np.array([m,*stats],float)
        except (ValueError,TypeError):continue
        if not np.isfinite(v).all() or not 0<v[0]<=60 or (v[1:]<0).any():continue
        boxes[(ident(gid),ident(tid))][ident(pid)]=tuple(v)
    return games,boxes,cols

def build(games,boxes,receipts):
    byday=defaultdict(list);req=defaultdict(list);gm={g["id"]:g for g in games}
    for g in games:byday[(g["season"],g["day"])].append(g)
    for r in receipts:
        if r["g"] and r["id"] in gm:
            g=gm[r["id"]];req[(g["season"],dt(r["seen"]).date())].append((r,g))
    rows=[];rr=[];last=None;hist={};rating={};pending=[]
    for season,day in sorted(set(byday)|set(req)):
        if season!=last:hist=defaultdict(list);rating=defaultdict(float,{k:v*.5 for k,v in rating.items()});pending=[];last=season
        for d,group in pending[:]:
            if d>=day-timedelta(days=1):continue
            updates=defaultdict(float)
            for g in group:
                h,a=g["h"],g["a"];err=np.clip(g["margin"]-(rating[h]-rating[a]+(0 if g["neutral"] else 3)),-30,30);updates[h]+=.12*err;updates[a]-=.12*err
                for t in (h,a):hist[t].append(boxes.get((g["id"],t),{}))
            for t,v in updates.items():rating[t]+=v
            pending.remove((d,group))
        def make(g):
            h,a=g["h"],g["a"];bh=boxes.get((g["id"],h),{});ba=boxes.get((g["id"],a),{})
            if not valid_box(bh) or not valid_box(ba):return None
            ph=list(reversed(hist[h][-6:]));pa=list(reversed(hist[a][-6:]))
            x=correction(ph,set(bh));z=correction(pa,set(ba))
            if x is None or z is None:return None
            hb,hd,hs=x;ab,ad,as_=z
            # Baseline role profile differential and sum; opponent-dependent shock
            # interactions centered using natural scale, no result-driven tuning.
            baseline=np.r_[rating[h]-rating[a],float(not g["neutral"]),hb-ab,hb+ab]
            shock=np.r_[hd-ad,hd*(ab-1)-ad*(hb-1)]
            return dict(id=g["id"],season=season,day=str(day),y=int(g["margin"]>0),base=baseline.tolist(),shock=shock.tolist(),changed=hs or as_)
        for r,g in req.get((season,day),[]):
            if (g["h"],g["a"])!=(r["h"],r["a"]) or g["margin"]!=r["g"][1]-r["g"][2]:continue
            v=make(g)
            if v:rr.append(dict(v,p=r["p"]))
        group=byday.get((season,day),[])
        for g in group:
            if season==2027 and day>=date(2026,12,18):continue
            v=make(g)
            if v:rows.append(v)
        if group:pending.append((day,group))
    return rows,rr

def evaluate(rows,rr):
    first=[r for r in rows if r["season"]==2024];cal=[r for r in rows if r["season"]==2025]
    training=first+cal
    def arr(rows,k):return np.array([r[k] for r in rows])
    def fit(rows):return LogisticRegression(C=.1,max_iter=1000).fit(arr(rows,"base"),arr(rows,"y"))
    # Fit 2024 model and learn independent 2025 residual oracle coefficient.
    mdl=fit(first);p=mdl.predict_proba(arr(cal,"base"))[:,1];z=logit(np.clip(p,1e-6,1-1e-6));X=arr(cal,"shock");y=arr(cal,"y")
    def obj(w):
        q=z+X@w
        return np.logaddexp(0,q).sum()-y@q+30*np.sum(w*w),X.T@(expit(q)-y)+60*w
    op=minimize(obj,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B")
    if not op.success:raise RuntimeError(op.message)
    def score(rows,p):
        p=np.asarray(p);q=np.where((p>.2)&(p<.8),expit(logit(np.clip(p,1e-6,1-1e-6))+arr(rows,"shock")@op.x),p)
        y=arr(rows,"y");comp=(p>.2)&(p<.8);shock=arr(rows,"changed").astype(bool)
        return {name:dict(baseline=metrics(p[mask],y[mask]),role_oracle=metrics(q[mask],y[mask]),winner_flips=int(((p[mask]>=.5)!=(q[mask]>=.5)).sum())) for name,mask in (("all",np.ones(len(p),bool)),("competitive",comp),("competitive_shock",comp&shock)) if mask.any()}
    final=fit(training)
    out=dict(scope="retrospective participation-shock diagnostic; current game membership only, not known before tip; previous box publication times unavailable",train=len(training),residual_train=len(cal),coefficients=op.x.tolist(),historical={})
    for season in (2026,2027):
        x=[r for r in rows if r["season"]==season]
        if x:out["historical"][str(season)]=score(x,final.predict_proba(arr(x,"base"))[:,1])
    if rr:out["exact_t24_oracle"]=score(rr,arr(rr,"p"))
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    gs=[];bs={};schema={}
    for y in (2024,2025,2026,2027):
        g,b,c=load_data(a.data,y);gs+=g;bs.update(b);schema[y]=c
    rows,rr=build(gs,bs,load(a.archive));out=evaluate(rows,rr);out["schema"]=schema
    a.out.write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))
