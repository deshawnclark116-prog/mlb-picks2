"""Diagnose pregame shooting forecasts, not train game-winner challengers.
Archive matched to exact score and participants; target/prior UTC day excluded
from reconstructed profiles. Actual box-score shot mix is outcome only.
"""
import argparse,json,math
from collections import defaultdict,Counter
from datetime import timedelta
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from cbb_failure_autopsy import read_boxes
from cbb_competitive_research import load,dt
from cbb_human_novelty_audit import ident

# Attempts 2, makes 2, attempts 3, makes 3. Fixed neutral pseudo-counts.
PRIOR=np.array([37.,18.5,23.,7.82])
def counts(b):return np.array([b["fga"]-b["tpa"],b["fgm"]-b["tpm"],b["tpa"],b["tpm"]])
def rates(x):
    a,b,c,d=x
    return np.array([b/a if a else .5,d/c if c else .34,c/(a+c) if a+c else .38])
def efg(x):
    p,q,m=x
    return (1-m)*p+1.5*m*q
def split(a,b):
    x,y,m=a;u,v,n=b
    return np.array([(1-(m+n)/2)*(x-u),1.5*(m+n)/2*(y-v),(m-n)*(1.5*(y+v)/2-(x+u)/2)])
def profile(rows):
    # rows chronological (own attempts/makes, allowed attempts/makes, season)
    old=[r for r in rows if not r[2]][-20:];cur=[r for r in rows if r[2]][-12:]
    w=[3/len(old)]*len(old) if old else []
    w+=list(.88**np.arange(len(cur)-1,-1,-1))
    return [rates(5*PRIOR+sum((v[i]*z for v,z in zip(old+cur,w)),np.zeros(4))) for i in (0,1)]
def expected(home,away,neutral):
    ho,hd=home;ao,ad=away
    # Feature-level component predictions (each later calibrated on 2024-25).
    # The original signed proxy subtracts opponent allowance, rather than adding it.
    return dict(offense=np.array([efg(ho)-efg(ao)]),
        subtract_proxy=np.array([efg(ho)-efg(ad)-efg(ao)+efg(hd)]),
        aggregate=np.array([efg(ho)-efg(ao),efg(ad)-efg(hd)]),
        split=np.r_[ho-ao,ad-hd,(ho-ao)*(ho+ao), (ad-hd)*(ad+hd)],
        raw_split=np.array([efg(np.clip(ho+ad-rates(PRIOR),.05,.95))-efg(np.clip(ao+hd-rates(PRIOR),.05,.95))]),
        court=np.array([float(not neutral)]))
def read_games(root,season):
    import pandas as pd
    b=read_boxes(root/f"team_box_{season}.parquet")
    s=pd.read_parquet(root/f"mbb_schedule_{season}.parquet")
    out=[]
    for r in s.drop_duplicates("game_id",keep="last").to_dict("records"):
        t=pd.to_datetime(r["game_date_time"],utc=True,errors="coerce")
        if pd.isna(t) or str(r["status_type_completed"]).lower() not in {"true","1","1.0"}:continue
        gid,h,a=ident(r["game_id"]),ident(r["home_id"]),ident(r["away_id"])
        hb,ab=b.get((gid,h)),b.get((gid,a))
        if not hb or not ab or (hb["score"],ab["score"])!=(r["home_score"],r["away_score"]) or hb["score"]==ab["score"]:continue
        out.append(dict(id=gid,h=h,a=a,day=t.date(),season=season,neutral=str(r.get("neutral_site")).lower() in {"true","1","1.0"},hs=hb["score"],as_=ab["score"],hc=counts(hb),ac=counts(ab)))
    return out
def build(games,receipts=()):
    groups=defaultdict(list);req=defaultdict(list);byid={g["id"]:g for g in games}
    for g in games:groups[g["season"],g["day"]].append(g)
    for r in receipts:
        g=byid.get(r["id"])
        if not g or not r["g"] or (g["h"],g["a"],g["hs"],g["as_"])!=(r["h"],r["a"],r["g"][1],r["g"][2]):continue
        req[g["season"],dt(r["seen"]).date()].append((g,r))
    hist=defaultdict(list);pending=[];rows=[];exact=[]
    for season,day in sorted(set(groups)|set(req)):
        def make(g):
            h,a=g["h"],g["a"]
            def prof(t):
                return profile([(x,y,ss==season) for x,y,ss in hist[t] if ss in (season-1,season)])
            if min(sum(ss==season for _,_,ss in hist[t]) for t in (h,a))<5:return None
            # Target rates are outcomes and never used by expected().
            hr,ar=rates(g["hc"]),rates(g["ac"])
            return dict(id=g["id"],season=season,features=expected(prof(h),prof(a),g["neutral"]),actual=efg(hr)-efg(ar),
                actual_parts=split(hr,ar),actual_rates=hr-ar,margin=g["hs"]-g["as_"])
        for d,group in pending[:]:
            if d>=day-timedelta(days=1):continue
            for g in group:
                hist[g["h"]].append((g["hc"],g["ac"],g["season"]))
                hist[g["a"]].append((g["ac"],g["hc"],g["season"]))
            pending.remove((d,group))
        for g,r in req.get((season,day),[]):
            v=make(g)
            if v is not None:exact.append(dict(v,p=r["p"],forecast_margin=r["m"],archive_proxy=(r["hs"][2]-r["as"][2])/100,sha=r["sha"]))
        for g in groups.get((season,day),[]):
            v=make(g)
            if v is not None:rows.append(v)
        pending.append((day,groups.get((season,day),[])))
    return rows,exact
def evaluate(rows,exact):
    train=[r for r in rows if r["season"]<=2025]
    keys=("offense","subtract_proxy","aggregate","split","raw_split")
    def matrix(rs,k):return np.stack([np.r_[100*r["features"][k],r["features"]["court"]] for r in rs])
    models={k:Ridge(alpha=100).fit(matrix(train,k),[100*r["actual"] for r in train]) for k in keys}
    def report(rs):
        if not rs:return {}
        y=np.array([r["actual"]*100 for r in rs]);p={k:models[k].predict(matrix(rs,k)) for k in keys}
        p["raw_subtract_sign"]=np.array([100*r["features"]["subtract_proxy"][0] for r in rs])
        if "archive_proxy" in rs[0]:p["archived_proxy"]=np.array([100*r["archive_proxy"] for r in rs])
        def stats(q):return dict(n=len(y),mae=float(np.mean(abs(q-y))),rmse=float(np.sqrt(np.mean((q-y)**2))),direction_n=int((y!=0).sum()),direction_correct=int(((q>0)==(y>0))[y!=0].sum()),correlation=float(np.corrcoef(q,y)[0,1]))
        return {k:stats(q) for k,q in p.items()}
    comp=[r for r in exact if max(r["p"],1-r["p"])<.8]
    def loss_parts(rs):
        z=[r for r in rs if (1 if r["p"]>=.5 else -1)*r["margin"]<0]
        parts=np.array([(1 if r["p"]>=.5 else -1)*r["actual_parts"] for r in z])
        return dict(n=len(z),mean_efg_pp=(100*parts.mean(axis=0)).tolist(),largest_negative=dict(Counter(("two_point_accuracy","three_point_accuracy","shot_mix")[i] for i in np.argmin(parts,axis=1))),favorite_lost_efg=int((parts.sum(axis=1)<0).sum()))
    return dict(scope="retrospective component audit; no game-winning predictions or production change; box-score shooting not shot quality",training=len(train),
        coefficients={k:models[k].coef_.tolist() for k in keys},historical={str(y):report([r for r in rows if r["season"]==y]) for y in (2026,2027)},
        exact_all=report(exact),exact_competitive=report(comp),loss_parts=loss_parts(comp),blowout_loss_parts=loss_parts([r for r in comp if abs(r["margin"])>=10]))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    games=[];coverage={}
    for y in (2024,2025,2026,2027):
        z=read_games(a.data,y);games+=z;coverage[y]=len(z)
    rows,exact=build(games,load(a.archive));d=evaluate(rows,exact);d["coverage"]=coverage;a.out.write_text(json.dumps(d,indent=2)+"\n")
