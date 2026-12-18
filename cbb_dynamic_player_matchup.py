"""Research-only opponent-adjusted offense/defense rotation score model.

At each immutable pregame receipt use only already graded games; estimate separate
attack and prevention rating residuals for teams and expected rotation exposures.
Prices are used ONLY to evaluate a fixed cohort after all forecasts exist.
Prior rotation exposures are NOT confirmed lineups or individual defensive metrics.
"""
import argparse,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,eye
from scipy.sparse.linalg import lsqr
from scipy.special import ndtr
from cbb_competitive_research import load,dt,day,actual
from cbb_market_price_probe import implied,stats

MODELS=("mechanical","dynamic_team","dynamic_rotation","dynamic_matchup")
def side_vectors(r,home,kind):
    own,opp=(r["hs"],r["as"]) if home else (r["as"],r["hs"])
    t,u=(r["h"],r["a"]) if home else (r["a"],r["h"])
    # Opponent defensive allowance comes from the receipt itself.
    # Average two noisy estimates; scale by shared projected pace.
    pace=float(r["pace"] or 68.5)
    court=(1 if home else -1)*1.5 if not r["neutral"] else 0
    base=(float(own[0] or 105)+float(own[1] or 105))/2*pace/100+court
    x={"team_attack:"+t:1.,"team_allow:"+u:1.}
    if kind in ("dynamic_rotation","dynamic_matchup"):
        for prefix,side in (("attack:",own),("allow:",opp)):
            for p in side[8]:
                key=prefix+str(p[0]).removesuffix(".0")
                x[key]=x.get(key,0)+3*float(p[2] or 0)
    if kind=="dynamic_matchup":
        # Pool matchup-specific residual slopes across all teams; do not infer
        # athlete matchups or defensive assignments without tracking data.
        vals=[(own[2] or 0)/3,(own[3] or 0)/3,(own[4] or 0)/3,(own[5] or 0)/.08,
            (own[7] or 0)/15,(opp[7] or 0)/15,(pace-68.5)/8,
            (own[6] or 0)/10,(opp[6] or 0)/10,
            sum(float(p[2] or 0)**2 for p in own[8])*10,
            sum(float(p[2] or 0)**2 for p in opp[8])*10]
        x.update({"style:"+str(i):float(np.clip(v,-3,3)) for i,v in enumerate(vals)})
    return base,x

def fit_predict(train,evalrows,seen,kind):
    X=[];y=[];weights=[]
    for r in train:
        age=max(0,(seen-dt(r["tip"])).total_seconds()/86400)
        w=math.sqrt(2**(-age/14))
        for home in (True,False):
            b,x=side_vectors(r,home,kind)
            X.append(x); y.append((r["g"][1 if home else 2]-b)*w);weights.append(w)
    ix={k:i for i,k in enumerate(sorted({k for x in X for k in x}))}
    rr=[];cc=[];vv=[]
    for i,x in enumerate(X):
        for k,v in x.items():
            rr.append(i);cc.append(ix[k]);vv.append(v*weights[i])
    design=coo_matrix((vv,(rr,cc)),shape=(len(X),len(ix))).tocsr()
    # Fixed strong zero-centred regularization, more shrinkage on noisy player
    # allocations and styles than team effects. No hyperparameter sweep.
    from scipy.sparse import diags,vstack
    penalties=[9 if k.startswith("team_") else 32 if k.startswith("style:") else 20 for k in ix]
    coef=lsqr(vstack([design,diags(np.sqrt(penalties))]),np.r_[y,np.zeros(len(ix))],atol=1e-7,btol=1e-7)[0] if ix else np.zeros(0)
    out={}
    for r in evalrows:
        scores=[]
        for home in (True,False):
            b,x=side_vectors(r,home,kind)
            scores.append(b+sum(v*coef[ix[k]] for k,v in x.items() if k in ix))
        out[r["id"]]=scores[0]-scores[1]
    return out

def forecast(rows):
    groups=defaultdict(list)
    for r in rows:groups[dt(r["seen"])].append(r)
    graded=[r for r in rows if r["g"]]
    out={}
    for seen,batch in sorted(groups.items()):
        train=[r for r in graded if dt(r["g"][0])<seen]
        z={k:fit_predict(train,batch,seen,k) for k in MODELS[1:]} if train else {}
        for r in batch:
            mid=r["id"];mech=side_vectors(r,True,"mechanical")[0]-side_vectors(r,False,"mechanical")[0]
            p={"champion":r["p"],"mechanical":float(ndtr(mech/13.034))}
            for k in MODELS[1:]:
                p[k]=float(ndtr(z.get(k,{}).get(mid,mech)/13.034))
            out[mid]=dict(n_train=len(train),probabilities=p)
    return out

def compare(rs,forecast,quotes,phase):
    groups={}
    for r in rs:
        q=quotes.get(r["id"],{}).get(phase)
        if not q or not all(-300<=x<=300 for x in (q["home"],q["away"])):continue
        orig=max(r["p"],1-r["p"])
        groups.setdefault("all_price_cohort",[]).append(r)
        if orig<.7:groups.setdefault("original_50_69",[]).append(r)
        if orig<.8:groups.setdefault("original_under80",[]).append(r)
    out={}
    for group,ev in groups.items():
        truth={r["id"]:actual(r)>0 for r in ev}
        rec={"n":len(ev),"market_favorite_wins":sum((implied(quotes[r["id"]][phase]["home"])>=implied(quotes[r["id"]][phase]["away"]))==truth[r["id"]] for r in ev),"models":{}}
        for k in ("champion",)+MODELS+("protected_rotation","protected_matchup"):
            v=[];fixed=broken=0;changed=[]
            for r in ev:
                q=quotes[r["id"]][phase];z=forecast[r["id"]]["probabilities"];p=z[k] if k in z else z["dynamic_"+k.removeprefix("protected_")] if max(r["p"],1-r["p"])<.8 else r["p"]
                home=p>=.5;win=home==truth[r["id"]];orig=(r["p"]>=.5)==truth[r["id"]]
                fixed+=win and not orig;broken+=orig and not win
                if win!=orig:changed.append(dict(id=r["id"],home=r["home"],away=r["away"],original_p=r["p"],candidate_p=p,actual_margin=actual(r),fixed=win))
                odds=q["home" if home else "away"];other=q["away" if home else "home"]
                v.append(dict(win=win,p=max(p,1-p),odds=odds,fair=implied(odds)/(implied(odds)+implied(other))))
            rec["models"][k]=dict(stats(v),fixed=fixed,broken=broken,changed=changed if group=="all_price_cohort" and phase=="close" else [])
        out[group]=rec
    return out

def run(rows,quotes):
    pred=forecast(rows)
    price={q["id"]:(q.get("price") or {}).get("phases",{}) for q in quotes}
    out={"scope":"Exploratory prequential archive; no odds inputs; scores and grading timestamps only; archive already inspected; no independent validation","receipts":len(rows),"predictions":pred,"stages":{}}
    for name,start,end in (("validation","2026-12-08","2026-12-13"),("holdout","2026-12-13","2026-12-18"),("all_after_warmup","2026-12-02","2026-12-18")):
        ev=[r for r in rows if r["g"] and start<=day(r)<end]
        out["stages"][name]={p:compare(ev,pred,price,p) for p in ("open","close")}
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--quotes",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(run(load(a.archive),json.loads(a.quotes.read_text())),indent=2)+"\n")
