"""Matched independent model diagnostics and strictly prior-season routing.
Never use old model predictions. Distinguish oracle opportunity from
achievable accuracy. Routing uses only frozen independent forecast values,
and is an optional research experiment, not the core independent model.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.special import logit,expit
from sklearn.linear_model import LogisticRegression

NAMES=("v3","joint","nonlinear","score_team","score_player")
def load(paths):
    maps={}
    for k,p in zip(NAMES,paths):
        rows=json.loads(Path(p).read_text())["forecasts"]
        maps[k]={r["game_id"]:r for r in rows}
        assert len(maps[k])==len(rows)
    ids=set.intersection(*(set(m) for m in maps.values()))
    out=[]
    for g in ids:
        a=maps["v3"][g];v={k:m[g] for k,m in maps.items()}
        for r in v.values():
            assert all(r[key]==a[key] for key in ("season","home_team_id","away_team_id","tip_utc","actual_margin","actual_total"))
        out.append({"base":a,"models":v})
    return sorted(out,key=lambda r:(r["base"]["tip_utc"],r["base"]["game_id"])),{k:len(v) for k,v in maps.items()}
def arrays(rows):
    p=np.array([[r["models"][k]["p_home"] for k in NAMES] for r in rows])
    m=np.array([[r["models"][k]["margin"] for k in NAMES] for r in rows])
    a=[r["base"] for r in rows];y=np.array([r["actual_margin"]>0 for r in a])
    neutral=np.array([r["neutral_site"] for r in a])
    games=np.array([r["prior_games"] for r in a])
    pop=np.array([abs(r.get("home_population",3)-r.get("away_population",3)) for r in a])
    cov=np.array([r["known_player_share"] for r in a])
    l=logit(np.clip(p,.001,.999))
    # Directionally symmetric: no intercept; all signed predictors change
    # signs when teams swap; matchup qualifiers remain invariant.
    x=np.column_stack([l[:,0],l[:,1:]-l[:,[0]],(m[:,1:]-m[:,[0]])/10,
        l*(neutral[:,None]),l*(games[:,None]<5),l*(pop[:,None]>0),l*(abs(m[:,[0]])<=10),l*(1-cov[:,None])])
    return p,m,y,neutral,games,pop,cov,x
def metrics(p,y):
    return {"n":len(y),"wins":int(((p>=.5)==y).sum()),"accuracy":float(((p>=.5)==y).mean()),"brier":float(((p-y)**2).mean()),"mean_confidence":float(np.maximum(p,1-p).mean())}
def audit(rows,pred=None):
    p,m,y,neutral,games,pop,cov,x=arrays(rows);correct=(p>=.5)==y[:,None];wrong=~correct[:,0];conf=np.maximum(p[:,0],1-p[:,0])
    groups={"all":np.ones(len(y),bool),"neutral":neutral,"home_away":~neutral,"early":games<5,"established":games>=5,
        "population_gap":pop>0,"same_population":pop==0,"competitive":abs(m[:,0])<=10,"60plus":conf>=.6,"60to80":(conf>=.6)&(conf<.8),"80plus":conf>=.8}
    out={}
    for k,z in groups.items():
        if not z.any():continue
        w=wrong&z;rescue=w&correct.any(axis=1)
        stat={"n":int(z.sum()),"v3_wrong":int(w.sum()),"all_models_wrong":int((z&~correct.any(axis=1)).sum()),"rescuable_in_hindsight":int(rescue.sum()),"disagreement":int((z&((p>=.5).any(axis=1)&(p<.5).any(axis=1))).sum()),
              "models":{name:{**metrics(p[z,i],y[z]),"rescues":int((w&correct[:,i]).sum()),"breaks":int((z&~wrong&~correct[:,i]).sum())} for i,name in enumerate(NAMES)}}
        if pred is not None:stat["router"]=metrics(pred[z],y[z])
        out[k]=stat
    return out
def run(rows):
    prior=[];out={}
    for sy in (2025,2026,2027):
        r=[q for q in rows if q["base"]["season"]==sy];assert len(r)>=200
        p,m,y,n,g,pop,cov,x=arrays(r);router=None
        if prior:
            assert max(q["base"]["tip_utc"] for q in prior)<min(q["base"]["tip_utc"] for q in r)
            *_,xp=arrays(prior);yp=arrays(prior)[2]
            clf=LogisticRegression(C=.05,fit_intercept=False,max_iter=1000)
            clf.fit(np.vstack([xp,-xp]),np.r_[yp,~yp])
            router=clf.predict_proba(x)[:,1]
            # Preserve unanimous selections; assess routing only where an
            # independent architecture supplies a different direction.
            agree=(p>=.5).all(axis=1)|(p<.5).all(axis=1)
            router=np.where(agree,p[:,0],router)
        res={"prior_training_games":len(prior),"cohorts":audit(r,router)}
        out[str(sy)]=res;print("INDEPENDENT_ERROR_AUDIT",sy,json.dumps(res,sort_keys=True),flush=True)
        prior.extend(r)
    return out
def main():
    p=argparse.ArgumentParser()
    for k in NAMES:p.add_argument("--"+k.replace("_","-"),required=True)
    p.add_argument("--out",required=True);a=p.parse_args()
    rows,coverage=load([getattr(a,k) for k in NAMES])
    Path(a.out).write_text(json.dumps({"promotion_allowed":False,"coverage":coverage,"cohorts":run(rows),"note":"Previously inspected historical seasons; oracle results are not achievable predictions."},sort_keys=True,allow_nan=False)+"\n")
if __name__=="__main__":main()
