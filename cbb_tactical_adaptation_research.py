"""Pregame-only opponent-style response research, no odds. Prior game observations
are computed at their own pregame cutoff. Entire prior UTC day omitted because
historical final publication times are unavailable. No current-game statistics used.
"""
import argparse,json,math
from collections import defaultdict
from datetime import date,timedelta,datetime,timezone
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from cbb_competitive_research import load,dt,metrics
from cbb_human_novelty_audit import ident

# pace, three attempt rate, turnover rate, OREB%, FT rate, opponent 3 attempt rate,
# opponent turnover rate, opponent OREB%, opponent FT rate.
CENTER=np.array([70,.37,.18,.29,.32,.37,.18,.29,.32])
SCALE=np.array([7,.10,.045,.08,.12,.10,.045,.08,.12])
def observe(b,o):
    pace=(b["poss"]+o["poss"])/2
    return np.array([pace,b["tpa"]/b["fga"],b["to"]/pace,b["or"]/max(1,b["or"]+o["dr"]),b["fta"]/b["fga"],
        o["tpa"]/o["fga"],o["to"]/pace,o["or"]/max(1,o["or"]+b["dr"]),o["fta"]/o["fga"]])
def profile(history):
    if not history:return CENTER.copy()
    rows=history[-12:];w=.87**np.arange(len(rows)-1,-1,-1)
    return (4*CENTER+sum((v["style"]*x for v,x in zip(rows,w)),np.zeros(9)))/(4+w.sum())
def response(history,opponent):
    """Similar-opponent performance relative to same team's overall residual.
    Distances use earlier opponent profile, not opponent statistics observed in target game."""
    rows=history[-16:]
    if len(rows)<5:return np.zeros(7)
    d=np.array([np.mean(((r["opp_style"]-opponent)/SCALE)**2) for r in rows])
    rec=.90**np.arange(len(rows)-1,-1,-1)
    sim=np.exp(-.5*d)*rec
    res=np.array([r["residual"] for r in rows])
    mean=np.average(res,weights=rec)
    style=float(np.sum(sim*(res-mean))/(4+sim.sum()))
    # Split response dimensions: ball control/pressure, inside-outside shot selection,
    # boards and free throws are fixed groups, not selected on holdout.
    parts=[]
    for ix in ([2,6],[1,5],[3,7],[4,8]):
        dist=np.array([np.mean(((r["opp_style"][ix]-opponent[ix])/SCALE[ix])**2) for r in rows])
        w=np.exp(-.5*dist)*rec
        parts.append(float(np.sum(w*(res-mean))/(4+w.sum())))
    recent=res[-3:].mean();older=res[:-3].mean()
    # Recent adjustment trajectory, shrunk for short history.
    trajectory=(recent-older)*len(rows)/(len(rows)+6)
    # Response after adversity measures observable subsequent corrections, not motivation.
    pairs=[res[j] for j in range(1,len(res)) if res[j-1]<-8]
    rebound=(np.mean(pairs)-mean)*len(pairs)/(len(pairs)+4) if pairs else 0.
    return np.array([style,*parts,trajectory,rebound])/10

def load_data(root,y):
    import pandas as pd
    s=pd.read_parquet(root/f"mbb_schedule_{y}.parquet")
    p=pd.read_parquet(root/f"team_box_{y}.parquet")
    fields={"score":"team_score","fga":"field_goals_attempted","fgm":"field_goals_made","tpa":"three_point_field_goals_attempted","fta":"free_throws_attempted","or":"offensive_rebounds","dr":"defensive_rebounds","to":"total_turnovers"}
    if not set(fields.values())<=set(p.columns):raise ValueError(f"Team box schema: {list(p.columns)}")
    boxes={}
    for row in p[["game_id","team_id",*fields.values()]].itertuples(index=False,name=None):
        gid,tid,*vals=row
        try:b={k:float(v) for k,v in zip(fields,vals)}
        except (TypeError,ValueError):continue
        if not all(math.isfinite(v) and v>=0 for v in b.values()) or not 20<=b["fga"]<=120 or b["fgm"]>b["fga"] or b["tpa"]>b["fga"]:continue
        b["poss"]=b["fga"]-b["or"]+b["to"]+.475*b["fta"]
        if not 35<=b["poss"]<=140:continue
        boxes[(ident(gid),ident(tid))]=b
    games=[]
    for r in s.drop_duplicates("game_id",keep="last").to_dict("records"):
        t=pd.to_datetime(r["game_date_time"],utc=True,errors="coerce")
        if pd.isna(t) or str(r["status_type_completed"]).lower() not in {"true","1","1.0"}:continue
        try:h,a=float(r["home_score"]),float(r["away_score"])
        except (TypeError,ValueError):continue
        gid,home,away=ident(r["game_id"]),ident(r["home_id"]),ident(r["away_id"])
        bh,ba=boxes.get((gid,home)),boxes.get((gid,away))
        if not bh or not ba or not math.isfinite(h+a) or h==a or h!=bh["score"] or a!=ba["score"]:continue
        games.append(dict(id=gid,day=t.date(),season=int(r["season"]),h=home,a=away,margin=h-a,
            neutral=str(r.get("neutral_site")).lower() in {"true","1","1.0"},h_style=observe(bh,ba),a_style=observe(ba,bh)))
    return games

def build(games,receipts=(),prospective_at=None):
    byday=defaultdict(list);req=defaultdict(list);gm={g["id"]:g for g in games}
    for g in games:byday[(g["season"],g["day"])].append(g)
    for r in receipts:
        if r["g"] and r["id"] in gm:
            g=gm[r["id"]];req[(g["season"],dt(r["seen"]).date())].append((r,g))
        elif prospective_at is not None and not r["g"] and dt(r["seen"])<=prospective_at<dt(r["tip"]) and r["id"] not in gm:
            # Synthetic fixture contains only immutable pregame fields; no result required.
            g=dict(id=r["id"],season=2027,h=r["h"],a=r["a"],neutral=r["neutral"],margin=None)
            req[(2027,dt(r["seen"]).date())].append((r,g))
    rows=[];rr=[];last=None;hist={};elo={};pending=[];pending_obs={}
    for season,day in sorted(set(byday)|set(req)):
        if season!=last:
            hist=defaultdict(list);elo=defaultdict(float,{k:v*.5 for k,v in elo.items()});pending=[];pending_obs={};last=season
        # Apply prior observations (frozen at earlier pregame cutoff) only when eligible.
        for d,group in pending[:]:
            if d>=day-timedelta(days=1):continue
            updates=defaultdict(float)
            for g in group:
                h,a=g["h"],g["a"];err=np.clip(g["margin"]-(elo[h]-elo[a]+(0 if g["neutral"] else 3)),-30,30)
                updates[h]+=.12*err;updates[a]-=.12*err
                for t in (h,a):hist[t].append(pending_obs[(g["id"],t)])
            for t,x in updates.items():elo[t]+=x
            pending.remove((d,group))
        def make(g):
            h,a=g["h"],g["a"];hp,ap=profile(hist[h]),profile(hist[a])
            hv,av=response(hist[h],ap),response(hist[a],hp)
            hm=np.mean([x["residual"] for x in hist[h][-6:]]) if hist[h] else 0.
            am=np.mean([x["residual"] for x in hist[a][-6:]]) if hist[a] else 0.
            base=np.r_[(elo[h]-elo[a])/10,float(not g["neutral"]),(hp-ap)/SCALE,(hp+ap-2*CENTER)/SCALE,(hm-am)/10]
            # Separate contextual response and general adaptation to avoid double count.
            return dict(id=g["id"],season=season,day=str(day),y=None if g["margin"] is None else int(g["margin"]>0),base=base.tolist(),style=(hv[:5]-av[:5]).tolist(),
                adaptation=(hv[5:]-av[5:]).tolist(),covered=len(hist[h])>=5 and len(hist[a])>=5)
        for r,g in req.get((season,day),[]):
            if (g["h"],g["a"])!=(r["h"],r["a"]) or (r["g"] and g["margin"]!=r["g"][1]-r["g"][2]):continue
            v=make(g)
            if v["covered"]:rr.append(dict(v,p=r["p"],sha=r["sha"],tip=r["tip"],seen=r["seen"]))
        group=byday.get((season,day),[])
        for g in group:
            h,a=g["h"],g["a"];hp,ap=profile(hist[h]),profile(hist[a])
            er=g["margin"]-(elo[h]-elo[a]+(0 if g["neutral"] else 3))
            pending_obs[(g["id"],h)]=dict(style=g["h_style"],opp_style=ap,residual=float(np.clip(er,-35,35)))
            pending_obs[(g["id"],a)]=dict(style=g["a_style"],opp_style=hp,residual=float(np.clip(-er,-35,35)))
            v=make(g)
            if v["covered"] and not (season==2027 and day>=date(2026,12,18)):rows.append(v)
        if group:pending.append((day,group))
    return rows,rr

def evaluate(rows,rr):
    first=[r for r in rows if r["season"]==2024];cal=[r for r in rows if r["season"]==2025]
    if min(len(first),len(cal))<500:raise ValueError("Insufficient history")
    def x(rows,mode):return np.array([r["base"]+(r["style"] if mode in {"style","both"} else [])+(r["adaptation"] if mode in {"adaptation","both"} else []) for r in rows])
    def z(rows,mode):return np.array([(r["style"] if mode in {"style","both"} else [])+(r["adaptation"] if mode in {"adaptation","both"} else []) for r in rows])
    def fit(rs,mode):return LogisticRegression(C=.1,max_iter=1000).fit(x(rs,mode),[r["y"] for r in rs])
    prior=fit(first,"base");p=prior.predict_proba(x(cal,"base"))[:,1];offset=logit(np.clip(p,1e-6,1-1e-6));yy=np.array([r["y"] for r in cal])
    modes=("style","adaptation","both");weights={}
    for mode in modes:
        X=z(cal,mode)
        def obj(w):
            s=offset+X@w
            return np.logaddexp(0,s).sum()-yy@s+20*np.sum(w*w),X.T@(expit(s)-yy)+40*w
        op=minimize(obj,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B")
        if not op.success:raise RuntimeError(op.message)
        weights[mode]=op.x
    base=fit(first+cal,"base")
    def score(rs,p):
        y=np.array([r["y"] for r in rs]);p=np.asarray(p);c=(p>.2)&(p<.8)
        preds={"baseline":p}
        for k,w in weights.items():preds[k]=np.where(c,expit(logit(np.clip(p,1e-6,1-1e-6))+z(rs,k)@w),p)
        return {label:{k:dict(**metrics(v[mask],y[mask]),winner_flips=int(((p[mask]>=.5)!=(v[mask]>=.5)).sum())) for k,v in preds.items()} for label,mask in (("all",np.ones(len(rs),bool)),("competitive",c)) if mask.any()}
    result=dict(scope="pregame-only historical style proxies; not direct observed coaching decisions; chronological prior UTC day excluded; repeated T24 archive exploratory",train=len(first)+len(cal),residual_train=len(cal),weights={k:v.tolist() for k,v in weights.items()},historical={})
    for season in (2026,2027):
        rs=[r for r in rows if r["season"]==season]
        if rs:result["historical"][str(season)]=score(rs,base.predict_proba(x(rs,"base"))[:,1])
    graded=[r for r in rr if r["y"] is not None]
    if graded:result["exact_t24"]=score(graded,[r["p"] for r in graded])
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--shadow",type=Path);a=p.parse_args()
    games=[]
    for y in (2024,2025,2026,2027):games+=load_data(a.data,y)
    receipts=load(a.archive);start=datetime.now(timezone.utc)
    rows,rr=build(games,receipts,prospective_at=start if a.shadow else None);out=evaluate(rows,rr);out["t24_graded"]=sum(r["g"] is not None for r in receipts)
    if a.shadow:
        at=datetime.now(timezone.utc);w=np.array(out["weights"]["adaptation"]);shadow=[]
        for r in rr:
            if r["y"] is not None or not at<dt(r["tip"]):continue
            p=r["p"];q=float(expit(logit(np.clip(p,1e-6,1-1e-6))+np.array(r["adaptation"])@w)) if .2<p<.8 else p
            shadow.append(dict(game_id=r["id"],receipt_sha=r["sha"],baseline_observed=r["seen"],tip=r["tip"],observed_at=at.isoformat(),
                champion=p,challenger=q,features=r["adaptation"],is_competitive=.2<p<.8))
        a.shadow.write_text(json.dumps(dict(scope="prospective shadow only, no production change",observed_at=at.isoformat(),weights=w.tolist(),games=shadow),indent=2)+"\n")
        print("SHADOW_SUMMARY",json.dumps(dict(games=len(shadow),competitive=sum(r["is_competitive"] for r in shadow),winner_changes=sum((r["champion"]>=.5)!=(r["challenger"]>=.5) for r in shadow))))
    a.out.write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))
