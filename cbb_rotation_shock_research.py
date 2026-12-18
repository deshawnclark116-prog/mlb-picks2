"""Historical oracle experiment: how much could VERIFIED pregame player changes help?
Current-game participation is postgame data, not a pregame forecast. Oracle rows are
never publishable predictions. Chronological held-out seasons and exact T24 audit.
"""
import argparse,json,math
from collections import defaultdict,deque
from datetime import date,timedelta
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from cbb_human_novelty_audit import ident
from cbb_competitive_research import load,metrics,dt

def valid_box(b):
    return 180<=sum(v[0] for v in b.values())<=255
def core_features(hist,active=None):
    """hist: most recent first, prior complete boxes only. Core = >=20 min
    in each recent 3 games; return = absent >=2 recent, prior 3 mean >=20.
    No use of current minutes/points other than oracle membership."""
    if len(hist)<6 or not all(valid_box(b) for b in hist[:6]):return None
    recent=hist[:3];older=hist[3:6]
    allids=set().union(*(b.keys() for b in hist[:6]))
    risk=0.;vol=0.;lost=0.;lost_pts=0.;returned=0.
    for p in allids:
        rm=[b.get(p,(0,0))[0] for b in recent]
        om=[b.get(p,(0,0))[0] for b in older]
        avg=sum(rm)/3; prior=sum(om)/3
        # Prior-only change measures available in genuine pregame use.
        vol+=abs(avg-prior)/200
        if prior>=20 and 0 in rm and avg>0:risk+=prior/200
        if active is None:continue
        if min(rm)>=20 and p not in active:
            lost+=avg/200
            lost_pts+=sum(b.get(p,(0,0))[1] for b in recent)/3
        if prior>=20 and sum(m==0 for m in rm)>=2 and p in active:
            returned+=prior/200
    return np.array([risk,vol,lost,lost_pts/20,returned],float)

def load_season(schedule,player):
    import pandas as pd
    s=pd.read_parquet(schedule);p=pd.read_parquet(player)
    required={"game_id","team_id","athlete_id","minutes","points"}
    if not required<=set(p.columns):raise ValueError("Player schema changed")
    boxes=defaultdict(dict)
    for gid,tid,pid,m,pts in p[["game_id","team_id","athlete_id","minutes","points"]].itertuples(index=False,name=None):
        try:m=float(m);pts=float(pts)
        except (ValueError,TypeError):continue
        if math.isfinite(m) and math.isfinite(pts) and 0<m<=60 and 0<=pts<=100:boxes[(ident(gid),ident(tid))][ident(pid)]=(m,pts)
    games=[]
    for g in s.drop_duplicates("game_id",keep="last").to_dict("records"):
        t=pd.to_datetime(g["game_date_time"],utc=True,errors="coerce")
        if pd.isna(t) or str(g["status_type_completed"]).lower() not in {"true","1","1.0"}:continue
        try:h,a=float(g["home_score"]),float(g["away_score"])
        except (ValueError,TypeError):continue
        if not math.isfinite(h+a) or h==a or min(h,a)<0:continue
        games.append(dict(id=ident(g["game_id"]),day=t.date(),h=ident(g["home_id"]),a=ident(g["away_id"]),margin=h-a,
            neutral=str(g.get("neutral_site")).lower() in {"true","1","1.0"},season=int(g["season"])))
    return games,boxes

def build(games,boxes,receipts=()):
    # Entire previous UTC day excluded to account for publication uncertainty.
    # Each day's games update only after all features for that day's games.
    hist=defaultdict(list);elo=defaultdict(float);pending=defaultdict(list)
    rows=[];receipt_rows=[];byday=defaultdict(list);rq=defaultdict(list)
    gidmap={g["id"]:g for g in games}
    for g in games:byday[(g["season"],g["day"])].append(g)
    for r in receipts:
        if r["g"] and r["id"] in gidmap:
            g=gidmap[r["id"]];rq[(g["season"],dt(r["seen"]).date())].append((r,g))
    # ratings reset partially between seasons, ensuring no forward data.
    lastseason=None;prev=[]
    for season,day in sorted(set(byday)|set(rq)):
        if season!=lastseason:
            hist=defaultdict(list);elo=defaultdict(float,{k:v*.5 for k,v in elo.items()});prev=[];lastseason=season
        for d,group in prev[:]:
            if d>=day-timedelta(days=1):continue
            updates=defaultdict(float)
            for g in group:
                h,a=g["h"],g["a"];edge=0 if g["neutral"] else 3.0
                err=np.clip(g["margin"]-(elo[h]-elo[a]+edge),-30,30)
                updates[h]+=.12*err;updates[a]-=.12*err
                for t in (h,a):hist[t].append(boxes.get((g["id"],t),{}))
            for t,v in updates.items():elo[t]+=v
            prev.remove((d,group))
        def make(g):
            h,a=g["h"],g["a"]; hb=boxes.get((g["id"],h),{});ab=boxes.get((g["id"],a),{})
            if not valid_box(hb) or not valid_box(ab):return None
            hh=list(reversed(hist[h][-6:]));ah=list(reversed(hist[a][-6:]))
            f=core_features(hh,set(hb));v=core_features(ah,set(ab))
            if f is None or v is None:return None
            return dict(id=g["id"],season=season,day=str(day),y=int(g["margin"]>0),margin=g["margin"],base=[elo[h]-elo[a],float(not g["neutral"])],
                prior=(f[:2]-v[:2]).tolist(),oracle=(f[2:]-v[2:]).tolist(),shock=bool(np.any(f[2:]) or np.any(v[2:])),
                lost_home=float(f[2]),lost_away=float(v[2]),return_home=float(f[4]),return_away=float(v[4]))
        for r,g in rq.get((season,day),[]):
            if (g["h"],g["a"])!=(r["h"],r["a"]) or g["margin"]!=r["g"][1]-r["g"][2]:continue
            q=make(g)
            if q:receipt_rows.append(dict(q,p=r["p"],sha=r["sha"]))
        group=byday.get((season,day),[])
        for g in group:
            if season==2027 and day>=date(2026,12,18):continue
            q=make(g)
            if q:rows.append(q)
        if group:prev.append((day,group))
    return rows,receipt_rows

def train_eval(rows,receipts):
    from scipy.optimize import minimize
    train=[r for r in rows if r["season"] in (2024,2025)]
    if len(train)<500:raise ValueError("Insufficient historical training data")
    def x(rr,mode):
        return np.array([r["base"]+(r["prior"] if mode!="base" else [])+(r["oracle"] if mode=="oracle" else []) for r in rr])
    y=np.array([r["y"] for r in train])
    models={k:LogisticRegression(C=.1,max_iter=1000).fit(x(train,k),y) for k in ("base","prior","oracle")}
    # Separate residual logit coefficient for oracle availability. Fit on 2025 only
    # with base+prior fitted on 2024, not in-sample residuals.
    first=[r for r in train if r["season"]==2024];cal=[r for r in train if r["season"]==2025]
    base=LogisticRegression(C=.1,max_iter=1000).fit(x(first,"prior"),[r["y"] for r in first])
    p=base.predict_proba(x(cal,"prior"))[:,1];z=logit(np.clip(p,1e-6,1-1e-6))
    X=np.array([r["oracle"] for r in cal]); yy=np.array([r["y"] for r in cal])
    def objective(w):
        q=z+X@w
        return np.logaddexp(0,q).sum()-yy@q+20*np.sum(w*w),X.T@(expit(q)-yy)+40*w
    opt=minimize(objective,np.zeros(3),jac=True,method="L-BFGS-B")
    if not opt.success:raise RuntimeError(opt.message)
    def report(rr,preds):
        yy=np.array([r["y"] for r in rr]);p0=np.asarray(list(preds.values())[0])
        groups={"all":np.ones(len(rr),bool),"competitive":(p0>.2)&(p0<.8),"shock_games":np.array([r["shock"] for r in rr]),
                "competitive_shock":((p0>.2)&(p0<.8)&np.array([r["shock"] for r in rr]))}
        return {key:{k:metrics(np.array(p)[m],yy[m]) for k,p in preds.items()} for key,m in groups.items() if m.any()}
    out=dict(scope="ORACLE diagnostic only: actual player participation is postgame; could not be used as pregame prediction. Prior-only model independently scored. Retrospective boxes not timestamp verified.",
             train=len(train),oracle_residual_training=len(cal),oracle_residual_coefficients=opt.x.tolist(),historical={})
    for season in (2026,2027):
        rr=[r for r in rows if r["season"]==season]
        if not rr:continue
        preds={k:m.predict_proba(x(rr,k))[:,1] for k,m in models.items()}
        out["historical"][str(season)]=report(rr,preds)
    if receipts:
        p=np.array([r["p"] for r in receipts]);z=logit(np.clip(p,1e-6,1-1e-6))
        q=np.where((p>.2)&(p<.8),expit(z+np.array([r["oracle"] for r in receipts])@opt.x),p)
        out["exact_t24_oracle"]=report(receipts,{"champion":p,"oracle_adjusted":q})
        out["exact_t24_winner_flips"]=int(np.sum((p>=.5)!=(q>=.5)))
        # Entire high-confidence set preserved exactly.
        assert np.array_equal(p[(p<=.2)|(p>=.8)],q[(p<=.2)|(p>=.8)])
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    gs=[];bs={}
    for y in (2024,2025,2026,2027):
        g,b=load_season(a.data/f"mbb_schedule_{y}.parquet",a.data/f"player_box_{y}.parquet");gs+=g;bs.update(b)
    r=load(a.archive);rows,rr=build(gs,bs,r);out=train_eval(rows,rr);out["t24_graded"]=sum(x["g"] is not None for x in r)
    a.out.write_text(json.dumps(out,indent=2)+"\n");print(json.dumps(out,indent=2))
