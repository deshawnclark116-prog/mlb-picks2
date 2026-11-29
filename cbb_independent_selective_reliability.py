"""Selective reliability audit of the independent simulator.
Predict correctness, NOT the game winner, using frozen pregame information.
Evaluate fixed counts, fixed confidence bands, and prior-only threshold policy.
This is not an accuracy improvement if it only changes which games are selected.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
from cbb_independent_error_audit import load,NAMES

def arrays(rows):
    a=[r["base"] for r in rows]
    p=np.array([[r["models"][k]["p_home"] for k in NAMES] for r in rows])
    m=np.array([[r["models"][k]["margin"] for k in NAMES] for r in rows])
    total=np.array([[r["models"][k]["total"] for k in NAMES] for r in rows])
    side=np.where(p[:,0]>=.5,1.,-1.)
    conf=np.maximum(p[:,0],1-p[:,0]);y=np.array([r["actual_margin"]>0 for r in a])
    correct=(p[:,0]>=.5)==y
    neutral=np.array([r["neutral_site"] for r in a],bool)
    games=np.array([r["prior_games"] for r in a])
    cov=np.array([r["known_player_share"] for r in a])
    pop=np.array([abs(r.get("home_population",3)-r.get("away_population",3)) for r in a])
    sd=np.array([r.get("margin_sd",15.) for r in a])
    # Symmetric under home-away reversal; retain disagreement about the
    # independently selected winner, not the actual winning team's identity.
    aligned=.5+side[:,None]*(p-.5);margin=side[:,None]*m
    x=np.column_stack([logit(np.clip(conf,.50001,.999)),aligned[:,1:],margin,
        np.ptp(p,axis=1),np.std(p,axis=1),np.min(aligned,axis=1),
        np.mean(aligned<.5,axis=1),np.ptp(m,axis=1),np.std(total,axis=1),
        total[:,0],sd,games,cov,pop,neutral,abs(m[:,0])<=10])
    return x,correct,conf,neutral,games,pop,m[:,0]
def fit(rows):
    x,y,conf,*_=arrays(rows)
    linear=LogisticRegression(C=.03,max_iter=1000).fit(x,y)
    tree=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=10,min_samples_leaf=180,
          l2_regularization=20.,learning_rate=.05,random_state=31).fit(x,y)
    return linear,tree
def predictions(rows,models):
    x,y,c,*_=arrays(rows)
    return {"raw":c,"linear":models[0].predict_proba(x)[:,1],"nonlinear":models[1].predict_proba(x)[:,1]}
def stats(q,y,idx):
    if not len(idx):return None
    return {"n":int(len(idx)),"wins":int(y[idx].sum()),"accuracy":float(y[idx].mean()),"mean_confidence":float(q[idx].mean()),
            "brier":float(np.mean((q[idx]-y[idx])**2))}
def day_ci(rows,y,base,other):
    a=np.zeros(len(y));b=np.zeros(len(y));a[base]=1;b[other]=1
    d=defaultdict(lambda:[0.,0.,0.,0.])
    for r,u,v,hit in zip(rows,a,b,y):
        x=d[r["base"]["tip_utc"][:10]]
        x[0]+=u*hit;x[1]+=u;x[2]+=v*hit;x[3]+=v
    z=np.array(list(d.values()));ix=np.random.default_rng(71).integers(0,len(z),(2000,len(z)))
    sums=z[ix].sum(axis=1);ok=(sums[:,1]>0)&(sums[:,3]>0);sums=sums[ok]
    if not len(sums):return None
    delta=sums[:,2]/sums[:,3]-sums[:,0]/sums[:,1]
    return [float(y[other].mean()-y[base].mean()),*map(float,np.quantile(delta,[.025,.975]))]
def evaluate(rows,models):
    x,y,conf,neutral,games,pop,margin=arrays(rows);q=predictions(rows,models)
    # Declare comparable fixed cohorts and same selection counts in advance.
    groups={"all":np.ones(len(y),bool),"neutral":neutral,"close":abs(margin)<=10,
            "moderate":(conf>=.6)&(conf<.8),"neutral_moderate":neutral&(conf>=.6)&(conf<.8),
            "established":games>=5,"same_population":pop==0}
    out={}
    for k,mask in groups.items():
        ix=np.flatnonzero(mask)
        if len(ix)<20:continue
        fixed={n:stats(v,y,ix) for n,v in q.items()}
        rank={n:ix[np.argsort(-v[ix],kind="stable")] for n,v in q.items()}
        coverage={}
        for frac in (.25,.5,.75,1.):
            n=max(1,int(len(ix)*frac));base=rank["raw"][:n]
            coverage[str(frac)]={name:{**stats(q[name],y,order[:n]),
                "paired_delta_ci":day_ci(rows,y,base,order[:n])} for name,order in rank.items()}
        # Fixed score threshold is NOT same-count comparison; report coverage.
        thresholds={name:{str(t):stats(v,y,ix[v[ix]>=t]) for t in (.6,.7,.8,.9)} for name,v in q.items()}
        out[k]={"fixed":fixed,"equal_coverage":coverage,"thresholds":thresholds}
    return out
def run(rows):
    prior=[];out={}
    for sy in (2025,2026,2027):
        r=[q for q in rows if q["base"]["season"]==sy];assert len(r)>=200
        if prior:
            assert max(q["base"]["tip_utc"] for q in prior)<min(q["base"]["tip_utc"] for q in r)
            models=fit(prior);res=evaluate(r,models)
            out[str(sy)]={"training_games":len(prior),"cohorts":res}
            brief={k:{"fixed":v["fixed"],"half":v["equal_coverage"]["0.5"],"quarter":v["equal_coverage"]["0.25"]} for k,v in res.items()}
            print("SELECTIVE_RELIABILITY",sy,json.dumps(brief,sort_keys=True),flush=True)
        prior.extend(r)
    return out
def self_test():
    base={"game_id":"1","actual_margin":5,"actual_total":140,"neutral_site":True,"prior_games":4,"known_player_share":.7,"home_population":3,"away_population":2,"margin_sd":12.}
    pred={k:{"p_home":.65+i*.02,"margin":5+i,"total":140+i} for i,k in enumerate(NAMES)}
    a={"base":base,"models":pred}
    b={"base":dict(base,actual_margin=-5,home_population=2,away_population=3),"models":{k:dict(v,p_home=1-v["p_home"],margin=-v["margin"]) for k,v in pred.items()}}
    x,y,*_=arrays([a,b]);assert np.allclose(x[0],x[1]) and y.all()
    print("PASS reliability inputs invariant to team reversal",flush=True)
def main():
    p=argparse.ArgumentParser()
    for k in NAMES:p.add_argument("--"+k.replace("_","-"))
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    rows,coverage=load([getattr(a,k) for k in NAMES])
    Path(a.out).write_text(json.dumps({"promotion_allowed":False,"coverage":coverage,"cohorts":run(rows),
          "note":"Retrospective evaluation of selection, not a change in winner accuracy. Prior seasons only for fitting; no betting prices."},sort_keys=True,allow_nan=False)+"\n")
if __name__=="__main__":main()
