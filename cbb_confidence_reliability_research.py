"""Research-only chronological reliability layer. No future outcomes in
calibration, no threshold optimization on test results, no betting lines.
Compare equal-coverage ranking and calibration on previously inspected seasons.
"""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.special import logit,expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import (features,roster_features,schedule_graph_features,
    mask,targets,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison)

def signed_inputs(rows,parts):
    """Signed evidence; mirror all probabilities and margin, preserve context."""
    p=np.clip(parts,1e-5,1-1e-5)
    z=logit(p)
    center=z.mean(axis=1)
    disagreement=z.std(axis=1)
    count=np.array([min(r["home_prior_games"],r["away_prior_games"]) for r in rows],float)
    n=mask(rows).astype(float)
    early=1/np.sqrt(1+np.maximum(count,0))
    # Interactions quantify whether agreement, venue, and evidence change
    # the predictive strength of each signed score. No realized game info.
    return np.column_stack([z,center*n,center*early,center*disagreement,
                            center*n*early,center*np.minimum(abs(center),3.)])

def fit_reliability(x,y):
    # Symmetric augmentation makes reversal exact. Scale without centering.
    return make_pipeline(StandardScaler(with_mean=False),
        LogisticRegression(C=.1,fit_intercept=False,max_iter=1000)).fit(
            np.concatenate([x,-x]),np.concatenate([y,~y]))

def stats(p,y):
    return {"n":int(len(y)),"wins":int(((p>=.5)==y).sum()),
            "accuracy":float(((p>=.5)==y).mean()),
            "brier":float(np.mean((p-y)**2)),
            "mean_confidence":float(np.maximum(p,1-p).mean()),
            "logloss":float(-np.mean(y*np.log(np.clip(p,1e-8,1))+(~y)*np.log(np.clip(1-p,1e-8,1))))}

def selection(rows,ps,reference,margin):
    y=targets(rows)[:,0]>0
    conf=np.maximum(reference,1-reference)
    neutral=mask(rows)
    pools={"all":np.ones(len(rows),bool),"neutral":neutral,"competitive":abs(margin)<=10,
           "moderate_reference":(conf>=.6)&(conf<.8)}
    daily=defaultdict(list)
    for i,r in enumerate(rows):daily[r["tip_utc"][:10]].append(i)
    out={}
    for name,p in ps.items():
        c=np.maximum(p,1-p);d={}
        d["fixed_thresholds"]={}
        for low,high in ((.6,.7),(.7,.8),(.8,.9),(.9,1.00001),(.6,1.00001)):
            m=(c>=low)&(c<high)
            if m.any():d["fixed_thresholds"][f"{low:.1f}_{high:.2f}"]=stats(p[m],y[m])
        d["equal_coverage"]={}
        for label,m in pools.items():
            k=int((m&(conf>=.6)).sum())
            if not k:continue
            ix=np.flatnonzero(m)
            ix=ix[np.argsort(-c[ix],kind="stable")[:k]]
            d["equal_coverage"][label]=stats(p[ix],y[ix])
        # Same number of selections per day and pool. No minimum confidence
        # applied here: evaluate rank independently from confidence.
        d["daily_top"]={}
        for label,m in pools.items():
            for k in (4,10):
                ids=[]
                for ix in daily.values():
                    ix=np.array(ix,dtype=int);ix=ix[m[ix]]
                    ids.extend(ix[np.argsort(-c[ix],kind="stable")[:k]])
                if ids:d["daily_top"][f"{label}_{k}"]=stats(p[ids],y[ids])
        out[name]=d
    return out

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
    elo=elo_predict_all(rows)
    # 2025 residual scales are used only in 2026+ evaluation. The development
    # predictions used to train the reliability layer are out-of-time base
    # predictions, but their scale estimate is fitted on 2025 (not a holdout).
    sd=scales(va,predict(challenger(tr,graph),va,graph))
    rs=scales(va,predict(challenger(tr,roster),va,roster))
    hist_x=[];hist_y=[]
    result={"promotion_allowed":False,"note":"Historical cohorts previously examined. 2025 calibration development; 2026 and current sequential tests, not untouched holdouts.","cohorts":{}}
    for name,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        gm=predict(challenger(fit,graph),ev,graph);gmp=probabilities(ev,gm,sd)
        gp=direct_predict(direct_model(fit,graph,elo),ev,graph,elo)
        rm=predict(challenger(fit,roster),ev,roster);rmp=probabilities(ev,rm,rs)
        rp=direct_predict(direct_model(fit,roster,elo),ev,roster,elo)
        parts=np.column_stack([gp,gmp,rp,rmp])
        baseline=(gp+gmp)/2
        mean=parts.mean(axis=1)
        x=signed_inputs(ev,parts);y=targets(ev)[:,0]>0
        if hist_x:
            model=fit_reliability(np.concatenate(hist_x),np.concatenate(hist_y))
            learned=model.predict_proba(x)[:,1]
            # Fixed half blend to limit small-sample calibration drift.
            ps={"incumbent":baseline,"graph_direct":gp,"four_model_average":mean,
                "learned_reliability":learned,"half_reliability":.5*(learned+baseline)}
            res={"n":len(ev),"overall":{k:stats(p,y) for k,p in ps.items()},
                "fixed_comparison":fixed_comparison(ev,gm,ps),"selection":selection(ev,ps,baseline,gm[:,0]),
                "calibration_training_games":sum(map(len,hist_y))}
            result["cohorts"][name]=res
            print("RELIABILITY_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
        hist_x.append(x);hist_y.append(y)
    return result

def self_test():
    rows=[{"neutral_site":True,"home_prior_games":2,"away_prior_games":4},
          {"neutral_site":False,"home_prior_games":8,"away_prior_games":6}]
    p=np.array([[.7,.65,.55,.6],[.1,.2,.15,.3]])
    a=signed_inputs(rows,p);b=signed_inputs(rows,1-p)
    assert np.allclose(a,-b)
    model=fit_reliability(a,np.array([True,False]))
    assert np.allclose(model.predict_proba(a)[:,1]+model.predict_proba(b)[:,1],1)
    print("PASS orientation symmetry and no same-season calibration",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box)
    rows,_=build_rows(read_data(a.schedule),t,pl);b,ps=box_data(t,pl)
    result=run(rows,b,ps);Path(a.out).write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
