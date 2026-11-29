"""Joint game-level event uncertainty, independent of legacy predictions.
Learn ONLY from past out-of-season event residuals. Approximate sampling
noise subtraction; not a fully identified latent covariance model.
"""
import argparse,hashlib,json
from collections import defaultdict,Counter
from datetime import date
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from cbb_independent_player_simulator import Engine,read,parse_team,parse_players,events,counts,simulate,simulate_side,summarize,N
from cbb_independent_population_priors import fit,forecast,group
from cbb_independent_event_likelihood import player_offset

SWAP=np.r_[np.arange(7,14),np.arange(7),14]
def observation(r,f):
    """Observed event proportions, compared with their pregame logits.
    A prediction-centered pseudocount prevents infinite residuals; delta
    method estimates observation noise, separate from game-level shocks.
    """
    logs=np.r_[f[0],f[1]]
    ns,ds=zip(*(counts(v) for v in r["box"]))
    n=np.concatenate(ns);d=np.concatenate(ds)
    p=expit(logs);rel=d/(d+8.)
    est=np.clip((n+8*p)/(d+8),.005,.995)
    residual=np.clip((logit(est)-logs)/np.maximum(rel,.10),-2.5,2.5)
    noise=1/np.maximum(d*p*(1-p),.5)
    # Sparse events have little weight in moment estimates.
    weight=np.clip(d/20,0,1)
    return np.r_[residual,(r["pace"]-f[4])/5],np.r_[noise,0.],np.r_[weight,1.]
def moments(observations):
    r,noise,w=map(np.stack,zip(*observations))
    r=np.vstack([r,r[:,SWAP]]);noise=np.vstack([noise,noise[:,SWAP]]);w=np.vstack([w,w[:,SWAP]])
    mu=(w*r).sum(axis=0)/np.maximum(w.sum(axis=0),1.)
    centered=r-mu
    # Pairwise reliability weighting. Retain raw residual covariance for QA.
    a=centered*np.sqrt(w)
    cov=a.T@a/np.maximum(np.sqrt(w).T@np.sqrt(w),1.)
    noisemean=(w*noise).sum(axis=0)/np.maximum(w.sum(axis=0),1.)
    diag=np.diag(cov).copy()
    raw=cov-np.diag(noisemean)
    # PSD projection is necessary after approximate noise subtraction.
    # Shrink toward conservative independent fluctuations.
    prior=np.diag(np.r_[np.full(14,.19**2),.9**2])
    raw=.75*raw+.25*prior
    eig,v=np.linalg.eigh((raw+raw.T)/2)
    latent=(v*np.maximum(eig,.015**2))@v.T
    maxsd=np.r_[np.full(14,.60),2.]
    scale=np.minimum(1,maxsd/np.sqrt(np.diag(latent)))
    latent=scale[:,None]*latent*scale[None,:]
    latent=(latent+latent[np.ix_(SWAP,SWAP)])/2
    # Signed home-specific bias is NOT learned from mirrored observations.
    mu=(mu+mu[SWAP])/2
    mu=np.clip(mu,-.30,.30)
    return mu,latent,{"prior_games":len(observations),"observed_sd":np.sqrt(np.maximum(diag,0)).tolist(),
        "noise_sd":np.sqrt(noisemean).tolist(),"latent_sd":np.sqrt(np.diag(latent)).tolist(),
        "eigenvalues_before_projection":eig.tolist(),"mean_residual":mu.tolist()}
def joint_sim(r,f,mu,cov,mean_adjust):
    # Canonical team ordering ensures neutral-side reversal even at finite N.
    rev=r["h"]>r["a"]
    z=np.r_[f[0],f[1],0.]
    if rev:z=z[SWAP]
    seed=int.from_bytes(hashlib.sha256((r["id"]+":joint_v1").encode()).digest()[:8],"little")
    rng=np.random.default_rng(seed)
    shock=rng.multivariate_normal(mu if mean_adjust else np.zeros(15),cov,size=N)
    z=z+shock
    poss=np.clip(np.rint(f[4]+5*z[:,14]),40,105).astype(int)
    hp=simulate_side(rng,poss,z[:,:7],np.zeros(7))
    ap=simulate_side(rng,poss,z[:,7:14],np.zeros(7))
    if rev:hp,ap=ap,hp
    m=hp-ap
    return {"p_home":float(np.mean(m>0)+.5*np.mean(m==0)),"margin":float(m.mean()),"total":float((hp+ap).mean()),
            "margin_sd":float(m.std()),"tie":float(np.mean(m==0)),"known_player_share":f[5],"prior_games":f[6]}
def pack(r,p):
    return {"game_id":r["id"],"season":r["season"],"tip_utc":r["tip"],"home_team_id":r["h"],"away_team_id":r["a"],"neutral_site":r["neutral"],
            "actual_margin":r["score"][0]-r["score"][1],"actual_total":sum(r["score"]),**p}
def run(rs):
    days=defaultdict(list)
    for r in rs:days[r["tip"][:10]].append(r)
    engine=Engine();past=[];participation=Counter();observations=[];season_obs=[];last=None;lastsy=None
    out={"raw":[],"joint":[],"joint_mean":[]};qa={}
    active_season=None;cal=None
    for day,rows in sorted(days.items()):
        today=date.fromisoformat(day).toordinal();sy=rows[0]["season"]
        assert all(r["season"]==sy for r in rows)
        ev=sy>=2025 and (sy<2027 or day<"2026-11-27")
        if sy!=active_season:
            observations.extend(season_obs);season_obs=[];active_season=sy
            cal=moments(observations) if len(observations)>=1000 else None
            if cal is not None:
                qa[str(sy)]=cal[2];print("JOINT_COVARIANCE",sy,json.dumps(cal[2],sort_keys=True),flush=True)
        if ev and (last is None or today-last>=7 or sy!=lastsy):
            params=fit(past,sy,today);assert params is not None;last=today;lastsy=sy
        lp=engine.league()
        for r in rows:
            h,a=r["h"],r["a"];gh=group(participation[sy-1,h]);ga=group(participation[sy-1,a]);sign=0 if r["neutral"] else 1
            if ev:
                f=forecast(engine,r,today,params,gh,ga)
                raw=simulate(r,f)
                out["raw"].append(pack(r,raw))
                for key,adj in (("joint",False),("joint_mean",True)):
                    p=joint_sim(r,f,*cal[:2],adj) if cal is not None else raw
                    out[key].append(pack(r,p))
                season_obs.append(observation(r,f))
            for t,o,g,og,b,v in ((h,a,gh,ga,r["box"][0],sign),(a,h,ga,gh,r["box"][1],-sign)):
                n,d=counts(b);off,_,_=player_offset(engine,t,sy,today,lp)
                past.append((sy,today,t,o,g,og,n,d,v,off))
        for r in rows:
            participation[sy,r["h"]]+=1;participation[sy,r["a"]]+=1
        engine.update_day(rows,today)
    return out,qa
def comparison(out):
    for sy in (2025,2026,2027):
        raw=[r for r in out["raw"] if r["season"]==sy]
        p=np.array([r["p_home"] for r in raw]);y=np.array([r["actual_margin"]>0 for r in raw]);n=int((np.maximum(p,1-p)>=.6).sum())
        rows={}
        for key,records in out.items():
            q=[r for r in records if r["season"]==sy]
            assert [r["game_id"] for r in q]==[r["game_id"] for r in raw]
            pp=np.array([r["p_home"] for r in q]);conf=np.maximum(pp,1-pp);ix=np.argsort(-conf,kind="stable")[:n]
            rows[key]={"scores":summarize(q),"equal_count":{"n":n,"wins":int(((pp[ix]>=.5)==y[ix]).sum())},
                "winner_flips":int(((pp>=.5)!=(p>=.5)).sum())}
        print("JOINT_EVENT_RESULT",sy,json.dumps(rows,sort_keys=True),flush=True)
def self_test():
    rng=np.random.default_rng(1);obs=[(rng.normal(0,.4,15),np.full(15,.02),np.ones(15)) for _ in range(100)]
    mu,cov,_=moments(obs);assert np.linalg.eigvalsh(cov).min()>-1e-8 and np.allclose(cov,cov[np.ix_(SWAP,SWAP)])
    r={"id":"1","h":"1","a":"2","neutral":True}
    f=(np.full(7,-.5),np.full(7,-1.),np.zeros(7),np.zeros(7),69.,.5,4)
    q=joint_sim(r,f,mu,cov,True)
    rr=dict(r,h="2",a="1");qq=joint_sim(rr,(f[1],f[0],f[3],f[2],*f[4:]),mu,cov,True)
    assert abs(q["p_home"]+qq["p_home"]-1)<1e-12 and q["total"]==qq["total"]
    print("PASS positive covariance, team reversal and score simulation conservation",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=parse_team(read(a.team_box));pl=parse_players(read(a.player_box));rs,source=events(read(a.schedule),t,pl)
    out,qa=run(rs);comparison(out)
    for k,rows in out.items():
        path=Path(a.out).with_name(Path(a.out).stem+"_"+k+".json")
        path.write_text(json.dumps({"architecture":"independent_joint_"+k,"promotion_allowed":False,"source":source,"covariance_qa":qa,"forecasts":rows},allow_nan=False)+"\n")
if __name__=="__main__":main()
