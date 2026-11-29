"""Independent hierarchical event simulator with schedule-participation priors.
No Elo, legacy feature vectors, margins or winner targets used to estimate
basketball event probabilities. Population classes are inferred from PREVIOUS
season observed participation, not asserted NCAA division or current roster.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict,Counter
from datetime import date
import numpy as np
from scipy.special import expit,logit
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from cbb_independent_player_simulator import Engine,PRIOR,DEN,HOME,N,counts,prob,read,parse_team,parse_players,events,simulate,summarize
from cbb_independent_event_likelihood import player_offset

GROUPS=4
def group(n):
    return 0 if n==0 else 1 if n<5 else 2 if n<20 else 3
def fit(past,sy,day):
    rows=[r for r in past if sy-1<=r[0]<=sy and r[1]<day]
    if not rows:return None
    ids=sorted({t for r in rows for t in r[2:4]});ix={t:i for i,t in enumerate(ids)};k=len(ids)
    # intercept, population offense/defense, team deviation offense/defense,
    # signed venue. Population effects share information even for sparse teams.
    n=len(rows);size=1+2*GROUPS+2*k+1
    rr=[];cc=[];vv=[]
    for i,r in enumerate(rows):
        h,a=r[2:4];gh,ga=r[4:6];venue=r[8]
        rr.extend([i]*6);cc.extend([0,1+gh,1+GROUPS+ga,1+2*GROUPS+ix[h],1+2*GROUPS+k+ix[a],size-1]);vv.extend([1,1,1,1,1,venue])
    X=coo_matrix((vv,(rr,cc)),shape=(n,size)).tocsr()
    w=np.array([2**(-(day-r[1])/100.)*(1. if r[0]==sy else .4) for r in rows])
    num=np.stack([r[6] for r in rows]);den=np.stack([r[7] for r in rows]);roster=np.stack([r[9] for r in rows])
    mu=logit(prob((w[:,None]*num).sum(axis=0),(w[:,None]*den).sum(axis=0),PRIOR,DEN*10))
    # Explicit shrinkage hierarchy: broad population prior first, then
    # team-specific departure. Venue is estimated from events, not score.
    penalty=np.r_[5.,np.full(2*GROUPS,12.),np.full(k,24.),np.full(k,38.),40.]
    P=diags(penalty);b=np.zeros((size,7));info=np.zeros((size,7))
    for j in range(7):
        off=mu[j]+roster[:,j]+np.array([r[8] for r in rows])*HOME[j]
        y=num[:,j];d=den[:,j];z=np.zeros(size)
        for it in range(20):
            p=expit(np.clip(X@z+off,-8,8));h=w*d*p*(1-p)
            grad=X.T@(w*(y-d*p))-penalty*z
            step=spsolve((X.T@diags(h)@X+P).tocsc(),grad)
            if not np.isfinite(step).all():raise ValueError("nonfinite event fit")
            z+=np.clip(step,-1,1)
            if max(abs(step))<1e-5:break
        b[:,j]=z;info[:,j]=np.asarray(X.T@h).ravel()
    return (mu+b[0],b[1:1+GROUPS],b[1+GROUPS:1+2*GROUPS],b[-1]+HOME,
        {t:(b[1+2*GROUPS+i],b[1+2*GROUPS+k+i],info[1+2*GROUPS+i],info[1+2*GROUPS+k+i]) for t,i in ix.items()})

def forecast(engine,r,day,params,gh,ga):
    base,go,gd,venue,teams=params;lp=engine.league();h,a,sy=r["h"],r["a"],r["season"]
    def t(k):return teams.get(k,tuple(np.zeros(7) for _ in range(4)))
    ho,hd,hoi,hdi=t(h);ao,ad,aoi,adi=t(a)
    hp,hc,hg=player_offset(engine,h,sy,day,lp);ap,ac,ag=player_offset(engine,a,sy,day,lp)
    v=np.zeros(7) if r["neutral"] else venue
    hlog=np.clip(base+go[gh]+gd[ga]+ho+ad+hp+v,-4,4)
    alog=np.clip(base+go[ga]+gd[gh]+ao+hd+ap-v,-4,4)
    hs=np.sqrt(.19**2+1/(hoi+24)+1/(adi+38))
    ass=np.sqrt(.19**2+1/(aoi+24)+1/(hdi+38))
    _,_,hpace,_=engine.state(h,sy,day);_,_,apace,_=engine.state(a,sy,day)
    return hlog,alog,hs,ass,np.clip((hpace+apace)/2,55,90),min(hc,ac),min(hg,ag)
def run(rs):
    days=defaultdict(list)
    for r in rs:days[r["tip"][:10]].append(r)
    engine=Engine();past=[];participation=Counter();params=None;last=None;lastsy=None;out=[];audit=Counter()
    for d,rows in sorted(days.items()):
        day=date.fromisoformat(d).toordinal();sy=rows[0]["season"]
        assert all(r["season"]==sy for r in rows)
        ev=sy>=2025 and (sy<2027 or d<"2026-11-27")
        if ev and (last is None or day-last>=7 or sy!=lastsy):
            params=fit(past,sy,day);assert params is not None;last=day;lastsy=sy;audit["refits"]+=1
        lp=engine.league()
        for r in rows:
            h,a=r["h"],r["a"];gh=group(participation[sy-1,h]);ga=group(participation[sy-1,a])
            if ev:
                p=simulate(r,forecast(engine,r,day,params,gh,ga))
                out.append({"game_id":r["id"],"season":sy,"tip_utc":r["tip"],"home_team_id":h,"away_team_id":a,
                    "neutral_site":r["neutral"],"actual_margin":r["score"][0]-r["score"][1],"actual_total":sum(r["score"]),
                    "home_population":gh,"away_population":ga,**p})
                audit["forecast_games"]+=1;audit["asymmetric_population_games"]+=int(gh!=ga)
            sign=0 if r["neutral"] else 1
            for t,o,g,og,b,v in ((h,a,gh,ga,r["box"][0],sign),(a,h,ga,gh,r["box"][1],-sign)):
                n,den=counts(b);assert np.all(n<=den+1e-7)
                off,_,_=player_offset(engine,t,sy,day,lp)
                past.append((sy,day,t,o,g,og,n,den,v,off))
        # Never count same-day or future games into previous participation.
        for r in rows:
            participation[sy,r["h"]]+=1;participation[sy,r["a"]]+=1
        engine.update_day(rows,day)
    return out,dict(audit)
def self_test():
    assert [group(x) for x in (0,1,4,5,19,20)]==[0,1,1,2,2,3]
    a=np.array([35,23,24,10,18,13,10,8,25],float);b=np.array([35,12,20,4,16,9,17,5,20],float)
    past=[]
    for d in range(1,24):
        for t,o,g,og,v in (("1","2",3,1,a),("2","1",1,3,b)):
            past.append((2026,d,t,o,g,og,*counts(v),0,np.zeros(7)))
    f=fit(past,2026,24);later=past+[(2026,24,"1","2",3,1,*counts(b),0,np.zeros(7))]
    q=fit(later,2026,24);assert np.array_equal(f[0],q[0])
    e=Engine();r={"id":"1","h":"1","a":"2","season":2026,"neutral":True}
    z=forecast(e,r,24,f,3,1);assert z[0][3]>z[1][3]
    x=simulate(r,z,1024);rr=dict(r,h="2",a="1");xx=simulate(rr,forecast(e,rr,24,f,1,3),1024)
    assert abs(x["p_home"]+xx["p_home"]-1)<1e-12
    print("PASS chronological population prior, count likelihood, neutral symmetry",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=parse_team(read(a.team_box));pl=parse_players(read(a.player_box));rs,source=events(read(a.schedule),t,pl)
    rows,audit=run(rs);print("POPULATION_COVERAGE",json.dumps(audit,sort_keys=True),flush=True)
    for sy in (2025,2026,2027):
        q=[r for r in rows if r["season"]==sy]
        stats={"all":summarize(q),"by_population":{}}
        for label,subset in (("both_established",[r for r in q if r["home_population"]==r["away_population"]==3]),("different",[r for r in q if r["home_population"]!=r["away_population"]]),("unknown",[r for r in q if min(r["home_population"],r["away_population"])==0])):
            if subset:stats["by_population"][label]=summarize(subset)
        print("POPULATION_RESULT",sy,json.dumps(stats,sort_keys=True),flush=True)
    Path(a.out).write_text(json.dumps({"architecture":"independent_hierarchical_population_v3","promotion_allowed":False,"source":source,"coverage":audit,"simulations_per_game":N,"forecasts":rows},allow_nan=False)+"\n")
if __name__=="__main__":main()
