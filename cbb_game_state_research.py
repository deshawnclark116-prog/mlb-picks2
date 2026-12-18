"""Pregame-only game-state challenger from prior completed play-by-play.
Historical score states are verified against final scores. No target-game plays
are used for features. The prior UTC day is excluded conservatively.
"""
import argparse,json,math
from collections import defaultdict
from datetime import date,timedelta
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from cbb_human_novelty_audit import ident
from cbb_competitive_research import load,metrics,dt

def state_from_events(events,final_h,final_a):
    # events (period, seconds remaining, home score, away score).
    # Max at identical clocks handles multiple free throws without assuming row order.
    rows={}
    for p,t,h,a in events:
        if p<1 or t<0 or t>(1200 if p<=2 else 300) or h<0 or a<0:continue
        old=rows.get((p,t),(0,0));rows[(p,t)]=(max(h,old[0]),max(a,old[1]))
    x=sorted([(p,t,h,a) for (p,t),(h,a) in rows.items()],key=lambda v:(v[0],-v[1]))
    if len(x)<60 or x[-1][2:]!=(final_h,final_a):return None
    if any(h<pr[2] or a<pr[3] for pr,(_,_,h,a) in zip(x,x[1:])):return None
    byp={p:[v for v in x if v[0]==p] for p in (1,2)}
    # Require credible full regulation coverage, not merely final score.
    if any(not byp[p] or byp[p][0][1]<1080 or byp[p][-1][1]>45 for p in (1,2)):return None
    def mark(p,t):
        v=[v for v in byp[p] if v[1]>=t]
        if not v or v[-1][1]-t>90:return None
        return v[-1][2]-v[-1][3]
    half=byp[1][-1][2]-byp[1][-1][3]
    reg=byp[2][-1][2]-byp[2][-1][3]
    m10=mark(1,600);m5=mark(2,300);s10=mark(2,600)
    if None in (m10,m5,s10):return None
    return dict(first10=m10,half=half,second10=s10-half,late=reg-m5,at5=m5,reg=reg,half_home=byp[1][-1][2],half_away=byp[1][-1][3])

def load_season(root,y):
    import pandas as pd,pyarrow.parquet as pq
    s=pd.read_parquet(root/f"mbb_schedule_{y}.parquet")
    path=root/f"play_by_play_{y}.parquet"
    cols=set(pq.ParquetFile(path).schema_arrow.names)
    required={"game_id","period_number","clock_display_value","home_score","away_score"}
    if not required<=cols:raise ValueError(f"PBP schema mismatch {required-cols}")
    p=pd.read_parquet(path,columns=sorted(required))
    p=p.dropna(subset=list(required))
    # ESPN clock may be M:SS or SS.s during last minute.
    clock=p["clock_display_value"].astype(str).str.strip()
    split=clock.str.split(":",n=1,expand=True)
    if split.shape[1]==1:sec=pd.to_numeric(split[0],errors="coerce")
    else:sec=pd.to_numeric(split[0],errors="coerce")*np.where(split[1].notna(),60,1)+pd.to_numeric(split[1],errors="coerce").fillna(0)
    p=p.assign(secs=sec).dropna(subset=["secs"])
    # Only schedule-confirmed games with valid final score may become history.
    gmap={}
    for g in s.drop_duplicates("game_id",keep="last").to_dict("records"):
        t=pd.to_datetime(g["game_date_time"],utc=True,errors="coerce")
        if pd.isna(t) or str(g["status_type_completed"]).lower() not in {"true","1","1.0"}:continue
        try:h,a=int(g["home_score"]),int(g["away_score"])
        except (ValueError,TypeError,OverflowError):continue
        if h==a or min(h,a)<0:continue
        gid=ident(g["game_id"]);gmap[gid]=dict(id=gid,season=int(g["season"]),day=t.date(),h=ident(g["home_id"]),a=ident(g["away_id"]),hs=h,as_=a,margin=h-a,neutral=str(g.get("neutral_site")).lower() in {"true","1","1.0"})
    for gid,frame in p.groupby("game_id",sort=False):
        gid=ident(gid);g=gmap.get(gid)
        if g is None:continue
        state=state_from_events([(int(a),float(b),int(c),int(d)) for a,b,c,d in frame[["period_number","secs","home_score","away_score"]].itertuples(index=False,name=None)],g["hs"],g["as_"])
        if state:g["state"]=state
    return list(gmap.values())

def situation(history):
    # Missing state histories do not imply zero margin or weak team.
    hh=[r for r in history[-16:] if r.get("state") is not None]
    if len(hh)<5:return None
    def shrink(vals,prior=5):return sum(vals)/(len(vals)+prior)
    # Residual split uses opponent/court-adjusted expected game margin from
    # BEFORE that historical game, then measures how segment deviated.
    early=shrink([v["state"]["first10"]-.25*v["expected"] for v in hh])
    first=shrink([v["state"]["half"]-.5*v["expected"] for v in hh])
    second=shrink([v["state"]["reg"]-v["state"]["half"]-.5*v["expected"] for v in hh])
    # Conditional game-state response avoids confusing always-leading teams with comebacks.
    behind=[v for v in hh if v["state"]["half"]<=-5]
    ahead=[v for v in hh if v["state"]["half"]>=5]
    close=[v for v in hh if abs(v["state"]["at5"])<=6]
    recover=shrink([v["state"]["reg"]-v["state"]["half"]-.5*v["expected"] for v in behind])
    protect=shrink([v["state"]["reg"]-v["state"]["half"]-.5*v["expected"] for v in ahead])
    late=shrink([v["state"]["late"]-.125*v["expected"] for v in close])
    # Conditional profiles have explicit evidence counts, not positive or negative assumptions.
    return np.array([early,first,second,recover,protect,late])/10,np.array([len(behind),len(ahead),len(close)])/16

def build(games,receipts=()):
    byday=defaultdict(list);req=defaultdict(list);gm={g["id"]:g for g in games}
    for g in games:byday[(g["season"],g["day"])].append(g)
    for r in receipts:
        if r["g"] and r["id"] in gm:
            g=gm[r["id"]];req[(g["season"],dt(r["seen"]).date())].append((r,g))
    rows=[];rr=[];last=None;hist={};elo={};pending=[];obs={}
    for season,day in sorted(set(byday)|set(req)):
        if season!=last:hist=defaultdict(list);elo=defaultdict(float,{k:v*.5 for k,v in elo.items()});pending=[];obs={};last=season
        for d,group in pending[:]:
            if d>=day-timedelta(days=1):continue
            updates=defaultdict(float)
            for g in group:
                h,a=g["h"],g["a"];err=np.clip(g["margin"]-(elo[h]-elo[a]+(0 if g["neutral"] else 3)),-30,30)
                updates[h]+=.12*err;updates[a]-=.12*err
                for t in (h,a):hist[t].append(obs[(g["id"],t)])
            for t,x in updates.items():elo[t]+=x
            pending.remove((d,group))
        def make(g):
            h,a=g["h"],g["a"];hs,aa=situation(hist[h]),situation(hist[a])
            if hs is None or aa is None:return None
            hm=np.mean([v["residual"] for v in hist[h][-6:]]) if hist[h] else 0.
            am=np.mean([v["residual"] for v in hist[a][-6:]]) if hist[a] else 0.
            hv,hc=hs;av,ac=aa
            # Baseline includes form/strength. State profile has comparative and
            # sample count features: no current score or opponent style from target.
            return dict(id=g["id"],season=season,day=str(day),y=int(g["margin"]>0),
                base=[(elo[h]-elo[a])/10,float(not g["neutral"]),(hm-am)/10],
                segment=(hv[:3]-av[:3]).tolist(),conditional=np.r_[hv[3:]-av[3:],hc-ac,hc+ac].tolist())
        for r,g in req.get((season,day),[]):
            if (g["h"],g["a"])!=(r["h"],r["a"]) or (g["hs"],g["as_"])!=(r["g"][1],r["g"][2]):continue
            v=make(g)
            if v:rr.append(dict(v,p=r["p"]))
        group=byday.get((season,day),[])
        for g in group:
            h,a=g["h"],g["a"];expect=elo[h]-elo[a]+(0 if g["neutral"] else 3)
            s=g.get("state")
            for side,t,sign in (("h",h,1),("a",a,-1)):
                state={k:sign*s[k] for k in ("first10","half","second10","late","at5","reg")} if s is not None else None
                obs[(g["id"],t)]=dict(expected=sign*expect,residual=float(np.clip(sign*(g["margin"]-expect),-35,35)),state=state)
            v=make(g)
            if v and not (season==2027 and day>=date(2026,12,18)):rows.append(v)
        if group:pending.append((day,group))
    return rows,rr

def evaluate(rows,rr):
    first=[r for r in rows if r["season"]==2024];cal=[r for r in rows if r["season"]==2025]
    if min(len(first),len(cal))<500:raise ValueError("Insufficient history")
    def x(rs):return np.array([r["base"] for r in rs])
    def z(rs,k):return np.array([(r["segment"] if k in ("segment","both") else [])+(r["conditional"] if k in ("conditional","both") else []) for r in rs])
    def fit(rs):return LogisticRegression(C=.1,max_iter=1000).fit(x(rs),[r["y"] for r in rs])
    p=fit(first).predict_proba(x(cal))[:,1];off=logit(np.clip(p,1e-6,1-1e-6));y=np.array([r["y"] for r in cal])
    weights={}
    for k in ("segment","conditional","both"):
        X=z(cal,k)
        def obj(w):
            q=off+X@w
            return np.logaddexp(0,q).sum()-y@q+25*np.sum(w*w),X.T@(expit(q)-y)+50*w
        op=minimize(obj,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B")
        if not op.success:raise RuntimeError(op.message)
        weights[k]=op.x
    def score(rs,p):
        p=np.asarray(p);y=np.array([r["y"] for r in rs]);c=(p>.2)&(p<.8)
        preds={"baseline":p}
        for k,w in weights.items():preds[k]=np.where(c,expit(logit(np.clip(p,1e-6,1-1e-6))+z(rs,k)@w),p)
        return {name:{k:dict(**metrics(v[m],y[m]),winner_flips=int(((p[m]>=.5)!=(v[m]>=.5)).sum())) for k,v in preds.items()} for name,m in (("all",np.ones(len(rs),bool)),("competitive",c)) if m.any()}
    mdl=fit(first+cal)
    out=dict(scope="prior-only PBP situation proxy, not measured coaching causation; prior UTC day omitted; reused archive exploratory",train=len(first)+len(cal),residual_train=len(cal),weights={k:v.tolist() for k,v in weights.items()},historical={})
    for season in (2026,2027):
        rs=[r for r in rows if r["season"]==season]
        if rs:out["historical"][str(season)]=score(rs,mdl.predict_proba(x(rs))[:,1])
    if rr:out["exact_t24"]=score(rr,[r["p"] for r in rr])
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--halves",type=Path);a=p.parse_args()
    games=[];coverage={}
    for y in (2024,2025,2026,2027):
        g=load_season(a.data,y);games+=g;coverage[y]=dict(completed=len(g),validated_states=sum("state" in v for v in g))
    rs=load(a.archive);rows,rr=build(games,rs);out=evaluate(rows,rr);out["coverage"]=coverage;out["t24_graded"]=sum(r["g"] is not None for r in rs)
    a.out.write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))
    if a.halves:
        # Only prior completed halves for High Point, not target game's result.
        cutoff=date(2026,12,17);target=next((r for r in rs if r["id"]=="401920419"),None)
        if target:
            t=target["a"];g=[g for g in games if g["season"]==2027 and g["day"]<cutoff and t in (g["h"],g["a"])]
            g=sorted(g,key=lambda x:(x["day"],x["id"]),reverse=True)[:3]
            a.halves.write_text(json.dumps([dict(game_id=v["id"],day=str(v["day"]),half_margin=(v["state"]["half"]*(1 if v["h"]==t else -1)) if "state" in v else None) for v in g],indent=2)+"\n")
