"""Opponent-adjusted margin graph with time-valid team-strength priors.
Research only. Pre-tip immutable T24 receipt features, final grades strictly
before receipt. Odds used only in evaluation, not in forecasts.
"""
import argparse,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from scipy.special import ndtr
from cbb_competitive_research import load,dt,day,actual
from cbb_market_price_probe import implied,stats

def net(r,home):
    x,y=(r["hs"],r["as"]) if home else (r["as"],r["hs"])
    # side[1] is the opponent's allowance; use opposite side for own allowance.
    return float(x[0])-float(y[1])

def ratings(history,prior,seen,robust=False,learn_venue=False):
    keys=sorted(set(prior)|{r[k] for r in history for k in ("h","a")})
    ix={k:i for i,k in enumerate(keys)}; N=len(keys);rr=[];cc=[];vv=[];y=[]
    # Per-100-possession scale, 3.5 point home edge at typical pace.
    court_prior=3.5
    for i,r in enumerate(history):
        pace=float(r["pace"] or 68.5);w=math.sqrt(2**(-max(0,(seen-dt(r["tip"])).total_seconds()/86400)/21))
        rr += [i,i];cc += [ix[r["h"]],ix[r["a"]]];vv += [w*pace/100,-w*pace/100]
        court=0. if r["neutral"] else 1.
        m=float(actual(r))
        if robust:m=float(np.clip(m,-30,30))
        if learn_venue and court:rr.append(i);cc.append(N);vv.append(w)
        y.append(w*(m if learn_venue else m-court*court_prior))
    p=np.array([prior.get(t,(0.,0))[0] for t in keys]+([court_prior] if learn_venue else []))
    # Shrink team strength toward latest pregame efficiency prior. The
    # equivalent of 3 games, expressed in points-per-100 units.
    reg=np.array([1.5]*N+([25.] if learn_venue else []))
    X=coo_matrix((vv,(rr,cc)),shape=(len(history),len(p))).tocsr()
    coef=spsolve(X.T@X+diags(reg),X.T@np.asarray(y)+reg*p)
    return {t:float(coef[i]) for t,i in ix.items()},float(coef[-1]) if learn_venue else court_prior

def forecast(rows):
    batches=defaultdict(list)
    for r in rows:batches[dt(r["seen"])].append(r)
    out={};prior={}
    for seen,rs in sorted(batches.items()):
        # All receipts with identical timestamp are simultaneous observations;
        # no future grades or later snapshots are available.
        curr=defaultdict(list)
        for r in rs:
            curr[r["h"]].append(net(r,True));curr[r["a"]].append(net(r,False))
        for t,v in curr.items():prior[t]=(float(np.mean(v)),seen.isoformat())
        hist=[r for r in rows if r["g"] and dt(r["g"][0])<seen]
        a,c=ratings(hist,prior,seen);b,d=ratings(hist,prior,seen,True,True)
        for r in rs:
            h,v=r["h"],r["a"];pace=float(r["pace"] or 68.5)/100;court=0 if r["neutral"] else 1
            base=(net(r,True)-net(r,False))*pace+3.5*court
            adj=(a[h]-a[v])*pace+c*court
            rob=(b[h]-b[v])*pace+d*court
            out[r["id"]]=dict(n_train=len(hist),venue=d,raw_margin=base,adjusted_margin=adj,robust_margin=rob,
               champion=r["p"],raw=float(ndtr(base/13.034)),schedule_adjusted=float(ndtr(adj/13.034)),robust_schedule=float(ndtr(rob/13.034)))
    return out

def audit(rows,quotes,pred):
    byid={q["id"]:(q.get("price") or {}).get("phases",{}) for q in quotes}
    report={}
    for stage,start,end in [("validation","2026-12-08","2026-12-13"),("holdout","2026-12-13","2026-12-18"),("all_after_warmup","2026-12-02","2026-12-18")]:
        report[stage]={}
        for phase in ("open","close"):
            ev=[r for r in rows if r["g"] and start<=day(r)<end and (q:=byid.get(r["id"],{}).get(phase)) and all(-300<=q[k]<=300 for k in ("home","away"))]
            groups={"all":ev,"50_69":[r for r in ev if max(r["p"],1-r["p"])<.7],"nonneutral":[r for r in ev if not r["neutral"]]}
            rs={}
            for label,g in groups.items():
                if not g:continue
                z={"n":len(g),"market_favorite_wins":sum((implied(byid[r["id"]][phase]["home"])>=implied(byid[r["id"]][phase]["away"]))==(actual(r)>0) for r in g),"models":{}}
                for model in ("champion","raw","schedule_adjusted","robust_schedule"):
                    v=[];fix=break_=0;home_picks=0
                    for r in g:
                        p=pred[r["id"]][model];h=p>=.5;home_picks+=h;t=actual(r)>0;won=h==t;old=(r["p"]>=.5)==t
                        fix+=won and not old;break_+=old and not won
                        q=byid[r["id"]][phase];od=q["home" if h else "away"];oo=q["away" if h else "home"]
                        v.append(dict(p=max(p,1-p),win=won,odds=od,fair=implied(od)/(implied(od)+implied(oo))))
                    z["models"][model]=dict(stats(v),fixed=fix,broken=break_,home_picks=home_picks)
                rs[label]=z
            report[stage][phase]=rs
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--quotes",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--forecasts",type=Path,required=True);a=p.parse_args()
    rows=load(a.archive);pred=forecast(rows);report=audit(rows,json.loads(a.quotes.read_text()),pred)
    a.out.write_text(json.dumps(dict(scope="exploratory historical prequential, no odds inputs or independent unseen holdout",stages=report),indent=2)+"\n")
    a.forecasts.write_text(json.dumps(pred,separators=(',',':'))+"\n")
