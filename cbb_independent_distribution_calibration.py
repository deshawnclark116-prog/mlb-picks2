"""Chronological calibration of independent simulator output only.
No legacy model predictions, ratings, Elo or sportsbook prices enter the
correction. Explicitly compare probability calibration versus changing scores.
Historical cohorts are inspected, not prospective promotion evidence.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from scipy.stats import t as student
from scipy.stats import norm

def arrays(rs):
    m=np.array([r["margin"] for r in rs]);sd=np.maximum(1.,np.array([r["margin_sd"] for r in rs]))
    p=np.array([r["p_home"] for r in rs]);total=np.array([r["total"] for r in rs])
    y=np.array([r["actual_margin"] for r in rs]);yt=np.array([r["actual_total"] for r in rs])
    neutral=np.array([r["neutral_site"] for r in rs],bool)
    gap=np.array([r.get("home_population",3)-r.get("away_population",3) for r in rs])/3
    cov=np.array([r.get("known_player_share",0.) for r in rs]);games=np.array([r.get("prior_games",0) for r in rs])
    # Signed predictors reverse under team swap, scale predictors do not.
    x=np.column_stack([m,(~neutral).astype(float),gap,m*(games<5),m*(1-cov)])
    z=np.column_stack([np.ones(len(rs)),neutral,abs(gap),games<5,1-cov])
    return p,m,sd,total,y,yt,x,z

def fit(rs):
    p,m,sd,total,y,yt,x,z=arrays(rs);truth=y>0
    # Probability slope only; does not change the winner.
    logits=logit(np.clip(p,.00025,.99975))
    def obj(a):
        q=logits*np.exp(a[0])
        return np.mean(np.logaddexp(0,q)-truth*q)+.002*a[0]**2
    temp=minimize(obj,[0.],method="L-BFGS-B",bounds=[(-2,2)])
    assert temp.success
    # Robust conditional location/scale learned from earlier model errors.
    # Score mean slope stays positive for the core model.
    def unpack(b):
        mean=x@b[:5]
        scale=np.maximum(3.,sd*np.exp(np.clip(z@b[5:10],-1.5,1.5)))
        return mean,scale,2+np.exp(b[10])
    def loss(b):
        mean,scale,df=unpack(b)
        nll=-np.mean(student.logpdf((y-mean)/scale,df)-np.log(scale))
        penalty=.005*np.sum((b[:5]-[1,0,0,0,0])**2)+.02*np.sum(b[5:10]**2)
        return nll+penalty
    b0=np.r_[1.,0.,0.,0.,0.,np.zeros(5),np.log(8.)]
    bounds=[(.15,5.),(-12,12),(-35,35),(-2,3),(-2,3)]+[(-1.5,1.5)]*5+[(0,4)]
    opt=minimize(loss,b0,method="L-BFGS-B",bounds=bounds,options={"maxiter":300})
    assert opt.success and np.isfinite(opt.x).all(),opt.message
    # Total calibration separate: fixed ridge, prior to evaluation.
    tx=np.column_stack([np.ones(len(rs)),total-140,abs(x[:,2]),z[:,3],z[:,4]])
    prior=np.array([140.,1.,0.,0.,0.])
    penalty=np.diag([20.,200.,100.,100.,100.])
    beta=np.linalg.solve(tx.T@tx+penalty,tx.T@yt+penalty@prior)
    return float(temp.x[0]),opt.x,beta

def apply(rs,params):
    p,m,sd,total,y,yt,x,z=arrays(rs);a,b,beta=params
    prob=expit(logit(np.clip(p,.00025,.99975))*np.exp(a))
    mean=x@b[:5];scale=np.maximum(3.,sd*np.exp(np.clip(z@b[5:10],-1.5,1.5)));df=2+np.exp(b[10])
    q=student.cdf(mean/scale,df)
    tx=np.column_stack([np.ones(len(rs)),total-140,abs(x[:,2]),z[:,3],z[:,4]])
    tp=tx@beta
    return {"raw":(p,m,total),"slope":(prob,m,total),"distribution":(q,mean,tp)},(scale,df)
def measure(p,m,t,y,yt,subset):
    if not subset.any():return None
    good=(p>=.5)==(y>0);conf=np.maximum(p,1-p)
    return {"n":int(subset.sum()),"wins":int(good[subset].sum()),"accuracy":float(good[subset].mean()),"brier":float(((p-(y>0))**2)[subset].mean()),"margin_mae":float(abs(m-y)[subset].mean()),"total_mae":float(abs(t-yt)[subset].mean()),"mean_confidence":float(conf[subset].mean())}
def bootstrap(rs,p,q,y):
    delta=(p-(y>0))**2-(q-(y>0))**2;days=defaultdict(list)
    for r,d in zip(rs,delta):days[r["tip_utc"][:10]].append(d)
    s=np.array([sum(v) for v in days.values()]);n=np.array([len(v) for v in days.values()])
    ix=np.random.default_rng(54).integers(0,len(s),(1000,len(s)))
    return [float(delta.mean()),*map(float,np.quantile(s[ix].sum(axis=1)/n[ix].sum(axis=1),[.025,.975]))]
def run(rows):
    prior=[];out={"promotion_allowed":False,"cohorts":{},"note":"Only prior-season independent simulations train the calibration. Historical cohorts were previously inspected."}
    for sy in (2025,2026,2027):
        rs=[r for r in rows if r["season"]==sy];assert len(rs)>=200
        p,m,sd,t,y,yt,x,z=arrays(rs);rawconf=np.maximum(p,1-p)
        groups={"all":np.ones(len(rs),bool),"raw60plus":rawconf>=.6,"raw60to80":(rawconf>=.6)&(rawconf<.8),"neutral":z[:,1]>0,"competitive":abs(m)<=10,"population_gap":z[:,2]>0}
        # Residual diagnostics are descriptive; no current outcomes fit current predictions.
        report={"diagnostics":{k:{"n":int(v.sum()),"actual_margin_sd":float(np.std(y[v])),"simulated_margin_sd_mean":float(sd[v].mean()),"actual_residual_rmse":float(np.sqrt(np.mean((m[v]-y[v])**2))),"raw_margin_bias":float(np.mean((m-y)[v]))} for k,v in groups.items() if v.any()},"training_n":len(prior)}
        if prior:
            assert max(r["tip_utc"] for r in prior)<min(r["tip_utc"] for r in rs)
            params=fit(prior);pred,(scale,df)=apply(rs,params)
            report["parameters"]={"temperature_multiplier":float(np.exp(params[0])),"margin_coefficients":params[1].tolist(),"total_coefficients":params[2].tolist(),"df":float(df)}
            report["scores"]={k:{j:measure(*v,y,yt,sub) for j,sub in groups.items()} for k,v in pred.items()}
            n=int((rawconf>=.6).sum())
            report["equal_coverage"]={k:measure(*v,y,yt,np.isin(np.arange(len(rs)),np.argsort(-np.maximum(v[0],1-v[0]),kind="stable")[:n])) for k,v in pred.items()}
            report["brier_ci"]={k:bootstrap(rs,v[0],p,y) for k,v in pred.items() if k!="raw"}
            report["interval80_coverage"]={"raw_normal_approx":float(np.mean(abs(y-m)<=norm.ppf(.9)*sd)),"calibrated_student":float(np.mean(abs(y-pred["distribution"][1])<=student.ppf(.9,df)*scale))}
        else:report["scores"]={"raw":{k:measure(p,m,t,y,yt,v) for k,v in groups.items()}}
        out["cohorts"][str(sy)]=report;print("DISTRIBUTION_CALIBRATION",sy,json.dumps(report,sort_keys=True),flush=True)
        prior.extend(rs)
    return out
def self_test():
    rs=[{"margin":7.,"margin_sd":12.,"p_home":.7,"total":145.,"actual_margin":5.,"actual_total":140.,"neutral_site":True,"home_population":3,"away_population":1,"known_player_share":.7,"prior_games":4}]
    rr=[dict(rs[0],margin=-7.,p_home=.3,actual_margin=-5.,home_population=1,away_population=3)]
    a=arrays(rs);b=arrays(rr);assert np.allclose(a[-2],-b[-2]) and np.array_equal(a[-1],b[-1])
    print("PASS neutral swap symmetry for location/scale features",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--input");p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    obj=json.loads(Path(a.input).read_text());rows=obj["forecasts"]
    assert len({r["game_id"] for r in rows})==len(rows)
    Path(a.out).write_text(json.dumps(run(rows),sort_keys=True,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
