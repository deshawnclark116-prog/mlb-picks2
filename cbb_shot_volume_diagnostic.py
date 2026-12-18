"""Prior-only shot opportunity audit. No odds, winner model, or production changes.
Estimate 3PA directly and as pace * FGA/poss * three-point share. Outcome-only
oracle factors are explicitly separate. Historical source timing conservative.
"""
import argparse,json,math
from pathlib import Path
from collections import defaultdict
from datetime import timedelta
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from cbb_failure_autopsy import read_boxes
from cbb_competitive_research import load,dt
from cbb_human_novelty_audit import ident

CENTER=np.array([70.,.85,.38,.34,.18,.14,.28])
SCALE=np.array([7.,.10,.10,.08,.06,.06,.12])
def possession(b):return b["fga"]-b["or"]+b["to"]+.475*b["fta"]
def observation(b,o):
    p=(possession(b)+possession(o))/2
    return np.array([p,b["fga"]/p,b["tpa"]/b["fga"],b["tpm"]/b["tpa"] if b["tpa"] else .34,b["to"]/p,b["or"]/p,b["fta"]/p])
def profile(hist):
    h=hist[-12:];w=.88**np.arange(len(h)-1,-1,-1)
    return [(4*CENTER+sum((x[k]*z for x,z in zip(h,w)),np.zeros(7)))/(4+w.sum()) for k in ("own","allow")]
def response(hist,opp):
    # Observe past rate changes against prior-known opponent styles. Center
    # residual response against all past games; shrink small similar sets.
    h=hist[-16:]
    if len(h)<5:return np.zeros(3)
    a=np.array([x["opp"] for x in h])
    dist=np.mean(((a-opp)/SCALE)**2,axis=1)
    w=.90**np.arange(len(h)-1,-1,-1);v=np.exp(-.5*dist)*w
    res=np.array([r["own"][:3]-r["pre"][:3] for r in h])
    return np.sum(v[:,None]*(res-np.average(res,axis=0,weights=w)),axis=0)/(4+sum(v))
def features(own,opp,court):
    o,d=profile(own);q,e=profile(opp);pace=(o[0]+q[0])/2
    # All these features describe historical observations, not target outcome.
    vec=np.r_[o,e,q,d,court]
    # additive offense and opponent-allowed model, plus tempo interaction.
    return dict(recent3=float(np.mean([r["raw_3pa"] for r in own[-3:]])),recent10=float(np.mean([r["raw_3pa"] for r in own[-10:]])),
        offense=np.r_[o,court],matchup=vec,factor=np.r_[pace,o[1:],e[1:],court],adapt=np.r_[vec,response(own,e)],
        pct=np.r_[o[3],e[3],court],factor_raw=float(pace*o[1]*o[2]),pace_raw=pace)
def read_games(root,season):
    import pandas as pd
    b=read_boxes(root/f"team_box_{season}.parquet");s=pd.read_parquet(root/f"mbb_schedule_{season}.parquet");out=[]
    for r in s.drop_duplicates("game_id",keep="last").to_dict("records"):
        t=pd.to_datetime(r["game_date_time"],utc=True,errors="coerce")
        if pd.isna(t) or str(r["status_type_completed"]).lower() not in {"true","1","1.0"}:continue
        gid,h,a=ident(r["game_id"]),ident(r["home_id"]),ident(r["away_id"]);hb,ab=b.get((gid,h)),b.get((gid,a))
        if not hb or not ab or (hb["score"],ab["score"])!=(r["home_score"],r["away_score"]) or hb["score"]==ab["score"]:continue
        if not all(35<=possession(x)<=140 for x in (hb,ab)):continue
        out.append(dict(id=gid,h=h,a=a,day=t.date(),season=season,neutral=str(r.get("neutral_site")).lower() in {"true","1","1.0"},hs=hb["score"],as_=ab["score"],hb=hb,ab=ab))
    return out
def build(games,receipts=()):
    byid={g["id"]:g for g in games};groups=defaultdict(list);req=defaultdict(list)
    for g in games:groups[g["season"],g["day"]].append(g)
    for r in receipts:
        g=byid.get(r["id"])
        if g and r["g"] and (g["h"],g["a"],g["hs"],g["as_"])==(r["h"],r["a"],r["g"][1],r["g"][2]):req[g["season"],dt(r["seen"]).date()].append((g,r))
    rows=[];exact=[];hist=defaultdict(list);pending=[];last=None
    for season,day in sorted(set(groups)|set(req)):
        if last!=season:hist=defaultdict(list);pending=[];last=season
        for d,group in pending[:]:
            if d>=day-timedelta(days=1):continue
            for t,x in group:hist[t].append(x)
            pending.remove((d,group))
        def make(g):
            h,a=g["h"],g["a"]
            if min(len(hist[h]),len(hist[a]))<5:return None
            f=[features(hist[h],hist[a],0 if g["neutral"] else 1),features(hist[a],hist[h],0 if g["neutral"] else -1)]
            for v,b,o in zip(f,(g["hb"],g["ab"]),(g["ab"],g["hb"])):
                v.update(target=observation(b,o),actual_3pa=b["tpa"],actual_3pm=b["tpm"],actual_fga=b["fga"])
            return dict(id=g["id"],season=season,margin=g["hs"]-g["as_"],sides=f)
        for g,r in req.get((season,day),[]):
            v=make(g)
            if v:exact.append(dict(v,p=r["p"],archive_pace=r["pace"],sha=r["sha"]))
        update=[]
        for g in groups.get((season,day),[]):
            v=make(g)
            if v:rows.append(v)
            h,a=g["h"],g["a"];hb,ab=g["hb"],g["ab"]
            for t,u,b,o in ((h,a,hb,ab),(a,h,ab,hb)):
                p=profile(hist[t])[0];q=profile(hist[u])[1]
                update.append((t,dict(own=observation(b,o),allow=observation(o,b),pre=p,opp=q,raw_3pa=b["tpa"])))
        pending.append((day,update))
    return rows,exact
def evaluate(rows,exact):
    train=[s for g in rows if g["season"]<=2025 for s in g["sides"]]
    def x(ss,k):return np.stack([s[k] for s in ss])
    def fit(k,y):return make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(x(train,k),y)
    target=np.array([s["actual_3pa"] for s in train]);parts=np.stack([s["target"][:3] for s in train])
    direct={k:fit(k,target) for k in ("offense","matchup","adapt")}
    factor={k:fit("factor" if k=="factor" else "adapt",parts) for k in ("factor","factor_adapt")}
    pct_train=[s for s in train if s["actual_3pa"]>0]
    pct=make_pipeline(StandardScaler(),Ridge(alpha=100)).fit(x(pct_train,"pct"),[s["actual_3pm"]/s["actual_3pa"] for s in pct_train],ridge__sample_weight=[s["actual_3pa"] for s in pct_train])
    def bounded(v):return np.clip(v,[45,.50,.10],[110,1.20,.75])
    def report(rs):
        if not rs:return {}
        ss=[s for g in rs for s in g["sides"]];a=np.array([s["actual_3pa"] for s in ss]);m=np.array([s["actual_3pm"] for s in ss]);y=np.stack([s["target"][:3] for s in ss]);q=np.clip(pct.predict(x(ss,"pct")),.05,.95)
        def stat(v):
            v=np.clip(v,0,60)
            return dict(attempt_mae=float(np.mean(abs(v-a))),attempt_rmse=float(np.sqrt(np.mean((v-a)**2))),attempt_bias=float(np.mean(v-a)),made_mae=float(np.mean(abs(v*q-m))),made_gap_mae=float(np.mean(abs((v*q)[::2]-(v*q)[1::2]-(m[::2]-m[1::2])))))
        pred={k:np.array([s[k] for s in ss]) for k in ("recent3","recent10","factor_raw")}
        pred.update({k:z.predict(x(ss,k)) for k,z in direct.items()})
        fac={k:bounded(z.predict(x(ss,"factor" if k=="factor" else "adapt"))) for k,z in factor.items()}
        pred.update({k:np.prod(v,axis=1) for k,v in fac.items()})
        out={k:stat(v) for k,v in pred.items()}
        # Hindsight diagnostic: replace one estimated factor at a time. This is
        # not a publishable prediction and is not used to fit any model.
        f=fac["factor"];out["factor_component_mae"]=np.mean(abs(f-y),axis=0).tolist()
        for i,k in enumerate(("pace","field_goal_opportunity_rate","three_point_share")):
            z=f.copy();z[:,i]=y[:,i];out["oracle_"+k]=stat(np.prod(z,axis=1))
        out["oracle_realized_3pa"]=stat(a);out["games"]=len(rs)
        if "archive_pace" in rs[0]:out["archived_pace_mae"]=float(np.mean(abs(np.repeat([g["archive_pace"] for g in rs],2)-y[:,0])))
        return out
    comp=[g for g in exact if max(g["p"],1-g["p"])<.8]
    return dict(scope="component only; no game winner forecasts; realized-factor oracles hindsight only; approximate possessions not play-by-play possessions",train_sides=len(train),historical={str(y):report([g for g in rows if g["season"]==y]) for y in (2026,2027)},exact_all=report(exact),exact_competitive=report(comp),exact_competitive_losses=report([g for g in comp if (g["p"]>=.5)!=(g["margin"]>0)]))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    games=[];coverage={}
    for y in (2024,2025,2026,2027):
        g=read_games(a.data,y);games+=g;coverage[y]=len(g)
    rows,exact=build(games,load(a.archive));out=evaluate(rows,exact);out["coverage"]=coverage;a.out.write_text(json.dumps(out,indent=2)+"\n")
