"""Paired research reconstruction of original margin architecture.
Same HGB model, same data, two explicitly defined shooting feature repairs.
Transfer paired delta to immutable T24 baseline only for covered nonneutral
competitive games. Not a claim that reconstructed model is live champion.
"""
import argparse,json
from collections import defaultdict,deque
from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr,ndtri
from sklearn.ensemble import HistGradientBoostingRegressor
from cbb_competitive_research import load,dt
from cbb_human_novelty_audit import ident
from cbb_game_engine_v0 import box_data,game_observation,profile,vector,LEAGUE_PRIOR
from cbb_shot_volume_diagnostic import read_games,build as volume_build

def corrected_vector(x,h,a):
    v=x.copy()
    # offense and weak defense both increase expected shooting efficiency.
    # Keep feature dimension, scale and all unrelated original inputs.
    v[8]=h["efg"]+a["efg_allowed"]-2*LEAGUE_PRIOR["efg"]
    v[9]=a["efg"]+h["efg_allowed"]-2*LEAGUE_PRIOR["efg"]
    return v

def read_original_boxes(root,season):
    team=pd.read_parquet(root/f"team_box_{season}.parquet");players=pd.read_parquet(root/f"player_box_{season}.parquet")
    for f in (team,players):
        for col in ("game_id","team_id"):
            f[col]=f[col].map(ident)
    # Preserve athlete identity across games, as the existing profile does.
    players["athlete_id"]=players["athlete_id"].map(ident)
    return box_data(team,players)

def snapshots(games,boxes,players,receipts):
    byid={g["id"]:g for g in games};groups=defaultdict(list);req=defaultdict(list)
    for g in games:
        h,a=boxes.get((g["id"],g["h"])),boxes.get((g["id"],g["a"]))
        if h and a and (h["score"],a["score"])==(g["hs"],g["as_"]):groups[g["season"],g["day"]].append(g)
    for r in receipts:
        g=byid.get(r["id"])
        if g and r["g"] and (g["h"],g["a"],g["hs"],g["as_"])==(r["h"],r["a"],r["g"][1],r["g"][2]):
            h,a=boxes.get((g["id"],g["h"])),boxes.get((g["id"],g["a"]))
            if h and a and (h["score"],a["score"])==(g["hs"],g["as_"]):req[g["season"],dt(r["seen"]).date()].append((g,r))
    hist=defaultdict(list);state=defaultdict(lambda:deque(maxlen=12));pending=[];historical={};exact={}
    def make(g):
        h,a=profile(hist,g["h"],g["season"]),profile(hist,g["a"],g["season"])
        x,naive=vector(h,a,g["neutral"]);v=corrected_vector(x,h,a)
        def residual(t):
            z=[q[1:] for q in state[t] if q[0]==g["season"]]
            if not z:return np.zeros(6)
            z=np.array(z);w=.88**np.arange(len(z)-1,-1,-1)
            return np.r_[(w@z)/(4+w.sum()),len(z),np.std(z[:,0]) if len(z)>1 else 0.]
        res=np.r_[residual(g["h"]),residual(g["a"])]
        return np.r_[x,res],np.r_[v,res],naive
    for season,day in sorted(set(groups)|set(req)):
        for d,updates in pending[:]:
            if d>=day-timedelta(days=1):continue
            for g,naive in updates:
                h,a=g["h"],g["a"];hb,ab=boxes[(g["id"],h)],boxes[(g["id"],a)]
                for t,b,o in ((h,hb,ab),(a,ab,hb)):
                    hist[t].append(dict(season=g["season"],stats=game_observation(b,o),players=players.get((g["id"],t),{})))
                margin,total=g["hs"]-g["as_"],g["hs"]+g["as_"];em,et=naive
                hr=((total+margin)-(et+em))/2;ar=((total-margin)-(et-em))/2
                state[h].append((g["season"],hr,ar,margin-em,total-et));state[a].append((g["season"],ar,hr,em-margin,total-et))
            pending.remove((d,updates))
        for g,r in req.get((season,day),[]):
            b,c,_=make(g);exact[g["id"]]=(b,c)
        update=[]
        for g in groups.get((season,day),[]):
            b,c,n=make(g);historical[g["id"]]=(b,c);update.append((g,n))
        pending.append((day,update))
    return historical,exact

def combine(vol,snap,byid):
    rows=[]
    for v in vol:
        if v["id"] not in snap:continue
        g=byid[v["id"]];b,c=snap[v["id"]]
        # Factor features are untrained, prior-only shot-opportunity inputs.
        # Add separate home and away offense/defense shot share and volume,
        # rather than consuming a same-game target or trained component output.
        h,a=v["sides"];extra=np.r_[h["factor"],a["factor"],h["recent10"],a["recent10"]]
        rows.append(dict(id=v["id"],season=v["season"],margin=v["margin"],neutral=g["neutral"],base=b,sign=c,volume=np.r_[c,extra]))
    return rows

KEYS=("base","sign","volume")
def model():
    return HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=10.,random_state=17)
def matrix(rs,k):return np.stack([r[k] for r in rs])
def fit(rows):
    y=[r["margin"] for r in rows]
    return {k:model().fit(matrix(rows,k),y) for k in KEYS}
def compare(p,q,y,m,orig_margin,new_margin):
    orig=(p>=.5)==y;new=(q>=.5)==y
    return dict(n=int(m.sum()),original_wins=int(orig[m].sum()),corrected_wins=int(new[m].sum()),fixed_misses=int((~orig&m&new).sum()),broken_wins=int((orig&m&~new).sum()),
        flips=int((((p>=.5)!=(q>=.5))&m).sum()),original_brier=float(np.mean((p[m]-y[m])**2)),corrected_brier=float(np.mean((q[m]-y[m])**2)),
        mean_abs_margin_change=float(np.mean(abs(new_margin[m]-orig_margin[m]))))
def report(p,q,y,orig_margin,new_margin):
    confidence=np.maximum(p,1-p);m=np.ones(len(p),bool)
    groups={"all":m,"competitive":confidence<.8,"80plus":confidence>=.8,"50_60":confidence<.6,"60_70":(confidence>=.6)&(confidence<.7),"70_80":(confidence>=.7)&(confidence<.8)}
    return {k:compare(p,q,y,v,orig_margin,new_margin) for k,v in groups.items() if v.any()}
def transfer(p,m,sd,delta,eligible):
    # Exact archived p is preserved if no action; only competitive authorized
    # cohort gets bounded margin difference. Existing high confidence protected.
    p=np.asarray(p,float);m=np.asarray(m,float);q=p.copy();new=m.copy()
    mask=eligible&(np.maximum(p,1-p)<.8)
    new[mask]+=np.clip(delta[mask],-6,6)
    q[mask]=ndtr(ndtri(p[mask])+np.clip(delta[mask],-6,6)/sd[mask])
    return q,new
def evaluate(rows,exact,receipts):
    train=[r for r in rows if r["season"]<=2025 and not r["neutral"]]
    models=fit(train)
    # Same frozen normal scale for reconstructed historical comparisons;
    # exact archive uses original recorded scale and probability.
    out=dict(scope="historical same-architecture feature repair; exact T24 transfer is bounded paired delta, not full production refit; reused holdouts exploratory",train=len(train),historical={})
    for season in (2026,2027):
        rs=[r for r in rows if r["season"]==season and not r["neutral"]]
        z={k:models[k].predict(matrix(rs,k)) for k in KEYS};y=np.array([r["margin"]>0 for r in rs]);p=ndtr(z["base"]/13.034)
        out["historical"][str(season)]={}
        for k in KEYS[1:]:
            q,m=transfer(p,z["base"],np.full(len(p),13.034),z[k]-z["base"],np.ones(len(p),bool))
            out["historical"][str(season)][k]=report(p,q,y,z["base"],m)
            out["historical"][str(season)][k]["unrestricted_reconstruction"]=report(p,ndtr(z[k]/13.034),y,z["base"],z[k])
    matched={r["id"]:r for r in exact if not r["neutral"]}
    rr=[r for r in receipts if r["g"]];p=np.array([r["p"] for r in rr]);m=np.array([r["m"] for r in rr]);sd=np.array([r["sd"] for r in rr]);y=np.array([r["g"][1]>r["g"][2] for r in rr]);elig=np.array([r["id"] in matched for r in rr])
    ix=np.flatnonzero(elig);rs=[matched[rr[i]["id"]] for i in ix];z={k:models[k].predict(matrix(rs,k)) for k in KEYS};out["exact_archive"]={}
    out["coverage"]=dict(graded=len(rr),matched_non_neutral=len(rs),eligible_competitive=int((elig&(np.maximum(p,1-p)<.8)).sum()),matched_all=len(exact))
    for k in KEYS[1:]:
        d=np.zeros(len(rr));d[ix]=z[k]-z["base"];q,new=transfer(p,m,sd,d,elig)
        out["exact_archive"][k]=report(p,q,y,m,new)
        out["exact_archive"][k]["covered_only"]=report(p[elig],q[elig],y[elig],m[elig],new[elig])
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    games=[];boxes={};players={}
    for y in (2024,2025,2026,2027):
        games+=read_games(a.data,y);b,pb=read_original_boxes(a.data,y);boxes.update(b);players.update(pb)
    rr=load(a.archive);historical,exact=snapshots(games,boxes,players,rr);v,ve=volume_build(games,rr);byid={g["id"]:g for g in games}
    rows=combine(v,historical,byid);er=combine(ve,exact,byid);out=evaluate(rows,er,rr);a.out.write_text(json.dumps(out,indent=2)+"\n")
