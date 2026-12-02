#!/usr/bin/env python3
"""Independent opponent-adjusted CBB moneyline lab. Research only, no odds.
2025 development, 2026 previously inspected, 2027 reconstructed diagnostics.
No retrospective cohort is prospective proof. Never writes production files.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from cbb_game_engine_v0 import (read_data, box_data, build_rows, fitted, as_matrix,
    causal_residual_features, phi)
from cbb_neutral_challenger import symmetric_predict, combined_with_elo
from cbb_probability_stress import elo_predict_all

# Frozen before reading any evaluation output.
FEATURE_NAMES = ("venue", "attack_diff", "defense_diff", "rating_margin_diff",
                 "pace_diff", "raw_net_diff", "sample_diff", "attack_sum",
                 "defense_sum", "pace_sum", "min_samples", "max_samples",
                 "abs_rating_diff", "rating_diff_x_pace", "rating_diff_x_samples")
SIGNED = np.array([-1]*7+[1]*6+[-1]*2)
DEFAULT = np.array([0.,0.,0.,68.5,0.,0.])
def strength_features(rows, boxes):
    """Simultaneous offensive/defensive residual updates on raw possessions.
    State = opponent-adjusted offense, defense, margin rating, pace, raw net, n.
    Snapshot all games on a UTC date before ingesting any result on that date.
    """
    state, features = {}, {}
    buckets=defaultdict(list)
    for r in rows:
        buckets[(r["season"],r["tip_utc"][:10])].append(r)
    season=None
    for (year,day),group in sorted(buckets.items()):
        if year!=season:
            for t in state:
                state[t][:3]*=.50
                state[t][3]=68.5+(state[t][3]-68.5)*.50
                state[t][4]*=.50
                state[t][5]=0.
            season=year
        updates=defaultdict(lambda:np.zeros(6))
        counts=defaultdict(int)
        for r in group:
            h,a=r["home_team_id"],r["away_team_id"]
            H,A=state.get(h,DEFAULT),state.get(a,DEFAULT)
            v=0. if r["neutral_site"] else 1.
            d=H-A
            samples=min(H[5],A[5])
            f=np.array([v,*d[:5],d[5],H[0]+A[0],H[1]+A[1],
                H[3]+A[3],samples,max(H[5],A[5]),abs(d[2]),
                d[2]*(H[3]+A[3])/137.,d[2]*np.log1p(samples)])
            if len(f)!=len(FEATURE_NAMES): raise AssertionError("feature count")
            features[r["game_id"]]=f
            if "y" not in r: continue
            hb,ab=boxes[(r["game_id"],h)],boxes[(r["game_id"],a)]
            pos=(hb["poss"]+ab["poss"])/2
            hs,aws=100*hb["score"]/pos,100*ab["score"]/pos
            eh=np.clip(hs-(105+H[0]-A[1]+2.5*v),-40,40)
            ea=np.clip(aws-(105+A[0]-H[1]-2.5*v),-40,40)
            m=np.clip((hs-aws)-(H[2]-A[2]+5*v),-50,50)
            updates[h]+=np.array([.10*eh,-.10*ea,.08*m,.12*(pos-H[3]),.15*(hs-aws-H[4]),1.])
            updates[a]+=np.array([.10*ea,-.10*eh,-.08*m,.12*(pos-A[3]),.15*(aws-hs-A[4]),1.])
            counts[h]+=1;counts[a]+=1
        for t,u in updates.items():
            state[t]=state.get(t,DEFAULT).copy()+u/max(1,counts[t])
    return features

def symfit(factory,x,y):
    return factory().fit(np.concatenate([x,x*SIGNED]),np.r_[y,1-y])
def symprob(m,x):
    return (m.predict_proba(x)[:,1]+1-m.predict_proba(x*SIGNED)[:,1])/2
def logistic():
    return make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=1000))
def tree():
    return HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=10.,random_state=17)
def margin_factory():
    return MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=10.,random_state=17))
def xy(rows,features):
    return np.stack([features[r["game_id"]] for r in rows]),np.array([int(r["y"][0]>0) for r in rows])
def metrics(p,y):
    p=np.asarray(p); y=np.asarray(y); safe=np.clip(p,1e-6,1-1e-6)
    return {"n":len(y),"accuracy":float(np.mean((p>=.5)==y)),
        "brier":float(np.mean((p-y)**2)),
        "logloss":float(np.mean(-y*np.log(safe)-(1-y)*np.log(1-safe))),
        "mean_confidence":float(np.mean(np.maximum(p,1-p)))}
def compare(rows,y,p,base):
    day=defaultdict(list)
    for r,d in zip(rows,(p-y)**2-(base-y)**2):day[r["tip_utc"][:10]].append(float(d))
    sums=np.array([sum(v) for v in day.values()]); ns=np.array([len(v) for v in day.values()])
    rng=np.random.default_rng(20261202)
    ix=rng.integers(0,len(ns),size=(1500,len(ns)))
    ci=np.quantile(sums[ix].sum(1)/ns[ix].sum(1),[.025,.975]).tolist()
    neutral=np.array([r["neutral_site"] for r in rows],dtype=bool)
    masks={"all":np.ones(len(y),bool),"neutral":neutral,"nonneutral":~neutral,
           "early_season":np.array([min(r["home_prior_games"],r["away_prior_games"])<5 for r in rows]),
           "champion_road_pick":(~neutral)&(base<.5)}
    masks.update({f"champion_confidence_{k}":(np.maximum(base,1-base)>=k/100)&
        (np.maximum(base,1-base)<(k+10)/100 if k<90 else True) for k in [50,60,70,80,90]})
    return {"slices":{k:{"candidate":metrics(p[m],y[m]),"champion":metrics(base[m],y[m])}
        for k,m in masks.items() if m.any()},"brier_delta_day_block_ci95":ci,"days":len(day)}

def self_test():
    def row(g,day,h,a,neutral=False,y=None):
        r={"game_id":g,"season":2025,"tip_utc":day+"T12:00:00+00:00","home_team_id":h,"away_team_id":a,"neutral_site":neutral}
        if y is not None:r["y"]=np.array(y)
        return r
    r1=row("1","2025-01-01","a","b",True,[20,140])
    r2=row("2","2025-01-01","a","c",True)
    r3=row("3","2025-01-02","a","c",True)
    r4=row("4","2025-01-02","c","a",True)
    b={("1","a"):{"poss":70,"score":80},("1","b"):{"poss":70,"score":60}}
    f=strength_features([r1,r2,r3,r4],b)
    assert np.array_equal(f["1"],f["2"]), "same-day leakage"
    assert np.allclose(f["3"]*SIGNED,f["4"]), "team symmetry"
    assert f["3"][1]>0 and f["3"][2]>0 and f["3"][3]>0
    assert np.allclose(f["2"],strength_features([r2],{})["2"])
    print("PASS: same-day leakage, neutral symmetry, rating update direction, future-result exclusion")

def main():
    ap=argparse.ArgumentParser()
    for k in ["team-box","player-box","schedule"]:ap.add_argument("--"+k,action="append",default=[])
    ap.add_argument("--out",default="cbb_strength_lab_report.json")
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args();self_test()
    if a.self_test:return
    team,schedule,players=read_data(a.team_box),read_data(a.schedule),read_data(a.player_box)
    rows,_=build_rows(schedule,team,players)
    boxes,_=box_data(team)
    f=strength_features(rows,boxes)
    ext=causal_residual_features(rows,[])
    elo=elo_predict_all(rows)
    cohorts={yr:[r for r in rows if r["season"]==yr] for yr in range(2023,2028)}
    train=cohorts[2023]+cohorts[2024]; val=cohorts[2025]
    assert min(len(train),len(val),len(cohorts[2026]),len(cohorts[2027]))>=200
    vx,vy=as_matrix(val)
    alpha=min((10,100,1000),key=lambda a:float(np.abs(fitted(train,a).predict(vx)-vy).mean(axis=0).sum()))
    ridge=fitted(train,alpha)
    base_sd=np.maximum(np.std(ridge.predict(vx)-vy,axis=0,ddof=1),[7.,9.])
    def ex(rows):return np.stack([ext[r["game_id"]] for r in rows])
    def targets(rows):return np.stack([r["y"] for r in rows])
    margin_sd=max(7.,float(np.std(margin_factory().fit(ex(train),targets(train)).predict(ex(val))[:,0]-vy[:,0],ddof=1)))
    out={"status":"RECONSTRUCTED_RESEARCH_ONLY","promotion_allowed":False,
         "features":FEATURE_NAMES,"cohort_counts":{k:len(v) for k,v in cohorts.items()},
         "candidate_definitions":["adjusted_strength_logistic","adjusted_strength_tree"],
         "selection_rule":"lowest 2025 Brier; no selection on 2026 or 2027",
         "caveat":"2026 previously inspected, 2027 reconstructed; not frozen pretip results",
         "cohorts":{}}
    for year in [2025,2026,2027]:
        tr=[r for r in rows if 2023<=r["season"]<year]
        te=cohorts[year];x,y=xy(tr,f);tx,ty=xy(te,f)
        m=margin_factory().fit(ex(tr),targets(tr)).predict(ex(te))[:,0]
        bp=np.array([phi(round(float(z),1)/margin_sd) for z in m])
        neutral=np.array([r["neutral_site"] for r in te],dtype=bool)
        if neutral.any():
            rr=fitted(tr,alpha);nrows=[r for r in te if r["neutral_site"]]
            zz=symmetric_predict(rr,np.stack([r["x"] for r in nrows]))
            zz=combined_with_elo(zz,np.array([elo[r["game_id"]] for r in nrows]),float(base_sd[0]))
            bp[neutral]=[phi(float(z)/base_sd[0]) for z in zz[:,0]]
        bp=np.round(bp,4)
        ps={"adjusted_strength_logistic":symprob(symfit(logistic,x,y),tx),
            "adjusted_strength_tree":symprob(symfit(tree,x,y),tx),
            "fixed_elo":np.array([elo[r["game_id"]] for r in te])}
        out["cohorts"][str(year)]={k:compare(te,ty,p,bp) for k,p in ps.items()}
        print("YEAR",year,"CHAMPION",json.dumps(metrics(bp,ty)),flush=True)
        for k,p in ps.items():print("CANDIDATE",year,k,json.dumps(metrics(p,ty)),flush=True)
    val_results=out["cohorts"]["2025"]
    chosen=min(out["candidate_definitions"],key=lambda k:val_results[k]["slices"]["all"]["candidate"]["brier"])
    out["development_selected"]=chosen
    # No automatic promotion even if all retrospective tests pass.
    out["diagnostic_gate"]={str(y):out["cohorts"][str(y)][chosen]["brier_delta_day_block_ci95"][1]<0 for y in [2026,2027]}
    Path(a.out).write_text(json.dumps(out,indent=2))
    print("FINAL_RESEARCH_REPORT",json.dumps({"selected":chosen,"gates":out["diagnostic_gate"],"promotion_allowed":False}),flush=True)
if __name__=="__main__":main()
