"""Exact 2x2 estimator/features retrospective ablation. Same rows, fixed cutoff.
No market inputs. Historical timestamps not verified, never prospective."""
import argparse,json,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from nfl_upset_research_v1 import build, BASE, EXTRA, metrics, make_pipeline, SimpleImputer, StandardScaler, LogisticRegression, HistGradientBoostingClassifier
from sklearn.metrics import log_loss

def loss(y,p):
    p=np.clip(p,1e-12,1-1e-12)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))

def bootstrap(y,pa,pb,groups,seed=741,n=3000):
    # Negative delta favors B. Sample whole clusters with replacement.
    frame=pd.DataFrame({"cluster":groups,"log":loss(y,pb)-loss(y,pa),"brier":(y-pb)**2-(y-pa)**2})
    g=frame.groupby("cluster").agg({"log":"sum","brier":"sum"}); cnt=frame.groupby("cluster").size().to_numpy()
    rng=np.random.default_rng(seed);idx=rng.integers(0,len(g),size=(n,len(g)))
    result={}
    for k in ("log","brier"):
        d=g[k].to_numpy()[idx].sum(1)/cnt[idx].sum(1)
        result[k]={"delta_B_minus_A":float(frame[k].mean()),"CI95":[float(v) for v in np.quantile(d,[.025,.975])]}
    result["clusters"]=len(g)
    return result

def run(games,stats):
    d=build(games,stats);d=d[d.margin.notna() & (d.margin!=0)].copy()
    train=d[d.season<=2023]; y=(train.margin>0).astype(int)
    def log():return make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(C=.3,max_iter=1000))
    def tree():return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,min_samples_leaf=70,l2_regularization=5,learning_rate=.05,random_state=7)
    models={"season_logistic":(BASE,log()),"rolling_logistic":(BASE+EXTRA,log()),"season_tree":(BASE,tree()),"rolling_tree":(BASE+EXTRA,tree())}
    for c,m in models.values():m.fit(train[c],y)
    windows={"2024":d[d.season==2024],"2025":d[d.season==2025],"2026_w01_14":d[(d.season==2026)&(d.week<=14)]}
    windows["pooled"]=pd.concat(list(windows.values()),ignore_index=True)
    out={"training_n":len(train),"protocol":"fixed fit 2016–2023; prior date only, no odds input; inspected retrospective 2024–26; ties/early no-history games excluded", "windows":{}}
    for name,sub in windows.items():
        p={k:m.predict_proba(sub[c])[:,1] for k,(c,m) in models.items()}
        actual=(sub.margin>0).astype(int).to_numpy()
        groups=(sub.season.astype(str)+"-"+sub.week.astype(str)).to_numpy()
        m={k:metrics(sub,v) for k,v in p.items()}
        comparisons={}
        for a,b in [("season_logistic","rolling_logistic"),("season_tree","rolling_tree"),("season_logistic","season_tree"),("rolling_logistic","rolling_tree"),("season_logistic","rolling_tree")]:
            comparisons[a+"__"+b]={"week_cluster":bootstrap(actual,p[a],p[b],groups),
                                   "game_cluster_sensitivity":bootstrap(actual,p[a],p[b],sub.game_id.to_numpy())}
        out["windows"][name]={"metrics":m,"comparisons":comparisons}
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument("--games",required=True);p.add_argument("--team",nargs="+",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    result=run(pd.read_csv(a.games,low_memory=False),pd.concat([pd.read_csv(x,low_memory=False) for x in a.team],ignore_index=True))
    result["input_hashes"]={str(Path(x).name):hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in [a.games]+a.team}
    Path(a.out).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
