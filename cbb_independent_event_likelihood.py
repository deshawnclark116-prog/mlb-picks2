"""Independent event-likelihood simulator v2.
Estimate offensive and opposing defensive event log odds simultaneously,
from raw success/exposure counts. No fitted score or winner targets. Two
predeclared variants: team event likelihood, and player-informed event likelihood.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict,Counter
from datetime import date
import numpy as np
from scipy.special import expit,logit
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from cbb_independent_player_simulator import (Engine,PRIOR,DEN,HOME,N,counts,prob,
    read,parse_team,parse_players,events,simulate,summarize)

HALF_LIFE=100.
PREVIOUS_WEIGHT=.40
REFIT_DAYS=7
# Prior strength on logit coefficients, fixed before inspecting v2 outcomes.
OFF_RIDGE=24.
DEF_RIDGE=38.
ROSTER_WEIGHT=.65

def player_offset(engine,t,sy,day,lp):
    p,c,g=engine.roster(t,sy,day,lp)
    off=ROSTER_WEIGHT*c*(logit(p)-logit(lp))
    off[-1]=0.
    return off,c,g

def fit_likelihood(past,sy,day,with_players):
    active=[v for v in past if sy-1<=v[0]<=sy and v[1]<day]
    if not active:return {},np.zeros(7),None
    ids=sorted({x for v in active for x in v[2:4]});idx={t:i for i,t in enumerate(ids)}
    k=len(ids);n=len(active)
    rr=np.repeat(np.arange(n),3)
    cc=np.array([[0,1+idx[v[2]],1+k+idx[v[3]]] for v in active]).ravel()
    X=coo_matrix((np.ones(n*3),(rr,cc)),shape=(n,1+2*k)).tocsr()
    # Season discount and chronological recency; one exposure per event count.
    w=np.array([2**(-(day-v[1])/HALF_LIFE)*(1. if v[0]==sy else PREVIOUS_WEIGHT) for v in active])
    num=np.stack([v[4] for v in active]);den=np.stack([v[5] for v in active])
    venue=np.stack([v[6] for v in active]);player=np.stack([v[7] for v in active]) if with_players else np.zeros_like(venue)
    # Intercept anchored to raw global rates, with a small ridge. Offense/
    # defense are centered implicitly through separate zero-mean priors.
    mu=logit(prob((w[:,None]*num).sum(axis=0),(w[:,None]*den).sum(axis=0),PRIOR,DEN*10))
    pen=np.r_[5.,np.full(k,OFF_RIDGE),np.full(k,DEF_RIDGE)]
    P=diags(pen)
    coef=np.zeros((1+2*k,7));info=np.zeros((1+2*k,7))
    for j in range(7):
        y=num[:,j];d=den[:,j];offset=mu[j]+venue[:,j]+player[:,j]
        b=np.zeros(1+2*k)
        for _ in range(12):
            eta=np.clip(X@b+offset,-8,8);p=expit(eta)
            h=w*d*p*(1-p)
            grad=X.T@(w*(y-d*p))-pen*b
            H=(X.T@diags(h)@X+P).tocsc()
            step=spsolve(H,grad)
            if not np.isfinite(step).all():raise ValueError("nonfinite IRLS step")
            b+=np.clip(step,-1.,1.)
            if np.max(abs(step))<1e-5:break
        coef[:,j]=b
        info[:,j]=np.asarray(X.T@h).ravel()
    params={t:(coef[1+i],coef[1+k+i],info[1+i],info[1+k+i]) for t,i in idx.items()}
    return params,mu+coef[0],{"records":n,"teams":k,"mean_intercept":mu.tolist()}

def forecast(engine,r,day,fit,with_players):
    params,base,meta=fit
    lp=engine.league()
    if meta is None:base=logit(lp)
    h,a,sy=r["h"],r["a"],r["season"]
    def param(t):
        return params.get(t,(np.zeros(7),np.zeros(7),np.zeros(7),np.zeros(7)))
    ho,hd,hoi,hdi=param(h);ao,ad,aoi,adi=param(a)
    hp,hc,hg=player_offset(engine,h,sy,day,lp);ap,ac,ag=player_offset(engine,a,sy,day,lp)
    if not with_players:hp*=0;ap*=0
    venue=np.zeros(7) if r["neutral"] else HOME
    # Sampling uncertainty shrinks with event-level information. Independent
    # game-to-game performance variation remains as a separate prior.
    hs=np.sqrt(.19**2+1/(hoi+OFF_RIDGE)+1/(adi+DEF_RIDGE))
    ass=np.sqrt(.19**2+1/(aoi+OFF_RIDGE)+1/(hdi+DEF_RIDGE))
    hlog=np.clip(base+ho+ad+hp+venue,-4,4)
    alog=np.clip(base+ao+hd+ap-venue,-4,4)
    _,_,hpace,_=engine.state(h,sy,day);_,_,apace,_=engine.state(a,sy,day)
    pace=np.clip((hpace+apace)/2,55,90)
    return hlog,alog,hs,ass,pace,min(hc,ac),min(hg,ag)

def run(rs):
    days=defaultdict(list)
    for r in rs:days[r["tip"][:10]].append(r)
    engine=Engine();past=[];fits={};last=None;last_sy=None
    out={"joint_team":[],"joint_player":[]};fit_count=0
    for day,group in sorted(days.items()):
        today=date.fromisoformat(day).toordinal();sy=group[0]["season"]
        evaluation=sy>=2025 and (sy<2027 or day<"2026-11-27")
        if evaluation and (last is None or today-last>=REFIT_DAYS or sy!=last_sy):
            fits={k:fit_likelihood(past,sy,today,flag) for k,flag in (("joint_team",False),("joint_player",True))}
            last=today;last_sy=sy;fit_count+=1
        if evaluation:
            for r in group:
                for key,flag in (("joint_team",False),("joint_player",True)):
                    p=simulate(r,forecast(engine,r,today,fits[key],flag))
                    out[key].append({"game_id":r["id"],"season":r["season"],"tip_utc":r["tip"],
                        "home_team_id":r["h"],"away_team_id":r["a"],"neutral_site":r["neutral"],
                        "actual_margin":r["score"][0]-r["score"][1],"actual_total":sum(r["score"]),**p})
        # Capture player offsets BEFORE updating same-day player history.
        lp=engine.league()
        for r in group:
            h,a,sy=r["h"],r["a"],r["season"]
            venue=np.zeros(7) if r["neutral"] else HOME
            for t,o,v,vg in ((h,a,r["box"][0],venue),(a,h,r["box"][1],-venue)):
                nn,dd=counts(v)
                if (nn<0).any() or (nn>dd+1e-7).any():raise ValueError("invalid event counts")
                off,_,_=player_offset(engine,t,sy,today,lp)
                past.append((sy,today,t,o,nn,dd,vg.copy(),off))
        engine.update_day(group,today)
    return out,fit_count

def self_test():
    # Two teams play a neutral sequence, with one consistently making shots.
    v=np.array([35,22,20,8,18,14,10,9,24],float)
    u=np.array([35,14,20,5,18,12,14,7,25],float)
    past=[]
    for d in range(1,25):
        for t,o,z in (("1","2",v),("2","1",u)):
            n,den=counts(z);past.append((2026,d,t,o,n,den,np.zeros(7),np.zeros(7)))
    fit=fit_likelihood(past,2026,25,False)
    e=Engine();r={"id":"1","h":"1","a":"2","season":2026,"neutral":True}
    f=forecast(e,r,25,fit,False)
    assert f[0][3]>f[1][3] and f[0][4]>f[1][4]
    q=simulate(r,f,1024);rr=dict(r,h="2",a="1");qq=simulate(rr,forecast(e,rr,25,fit,False),1024)
    assert abs(q["p_home"]+qq["p_home"]-1)<1e-12
    # Same-day/future rows cannot change the fitted coefficients.
    later=[(2026,25,"1","2",*counts(u),np.zeros(7),np.zeros(7))]
    other=fit_likelihood(past+later,2026,25,False)
    assert np.array_equal(fit[1],other[1])
    print("PASS independent likelihood fit, stronger shooter direction, neutral symmetry and future-row exclusion",flush=True)

def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    teams=parse_team(read(a.team_box));players=parse_players(read(a.player_box));rs,audit=events(read(a.schedule),teams,players)
    print("EVENT_LIKELIHOOD_SOURCE",json.dumps(audit,sort_keys=True),flush=True)
    variants,n=run(rs)
    print("EVENT_LIKELIHOOD_REFITS",n,flush=True)
    for key,rows in variants.items():
        for sy in (2025,2026,2027):
            q=[r for r in rows if r["season"]==sy]
            print("EVENT_LIKELIHOOD_RESULT",key,sy,json.dumps(summarize(q),sort_keys=True),flush=True)
        path=Path(a.out).with_name(Path(a.out).stem+"_"+key+".json")
        path.write_text(json.dumps({"architecture":"independent_event_likelihood_v2_"+key,"promotion_allowed":False,"source":audit,"simulations_per_game":N,"forecasts":rows},allow_nan=False)+"\n")
if __name__=="__main__":main()
