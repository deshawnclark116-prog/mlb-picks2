"""Independent nonlinear event matchup engine. Predict raw basketball
event outcomes, never margin or winner labels. Past-only event features,
player rotation priors, opposing defensive tendencies and exposure weighting.
Legacy prediction engine is NOT imported. Separate benchmark after output."""
import argparse,json
from collections import defaultdict,deque,Counter
from datetime import date
from pathlib import Path
import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from cbb_independent_player_simulator import Engine,read,parse_team,parse_players,events,counts,prob,simulate,summarize,N,PRIOR,DEN
from cbb_independent_population_priors import group

def build(rs):
    days=defaultdict(list);engine=Engine();past=defaultdict(lambda:deque(maxlen=40));participation=Counter()
    for r in rs:days[r["tip"][:10]].append(r)
    samples=[]
    def profile(t,sy,day,lp):
        v=list(past[t]);pieces=[]
        for limit in (5,15,40):
            use=[q for q in v if q[0]>=sy-1][-limit:]
            w=np.array([2**(-(day-q[1])/75.)*(1 if q[0]==sy else .35) for q in use])
            for role in (0,1):
                if use:
                    n=np.stack([q[2][role][0] for q in use]);d=np.stack([q[2][role][1] for q in use])
                    rate=prob(w@n,w@d,lp,DEN)
                    raw=np.stack([q[3][role] for q in use])
                    residual=np.average(raw,axis=0,weights=w) if w.sum()>0 else np.zeros(7)
                    var=np.average((raw-residual)**2,axis=0,weights=w) if w.sum()>0 else np.zeros(7)
                else:rate=lp;residual=np.zeros(7);var=np.zeros(7)
                pieces.extend([logit(rate)-logit(lp),residual,np.sqrt(var)])
            pieces.append(np.array([w.sum(),sum(q[0]==sy for q in use)]))
        return np.concatenate(pieces)
    for day,rows in sorted(days.items()):
        today=date.fromisoformat(day).toordinal();sy=rows[0]["season"];lp=engine.league()
        cache={}
        def team(t):
            if t not in cache:
                st=engine.state(t,sy,today);rot,cov,g=engine.roster(t,sy,today,lp)
                prev=participation[sy-1,t];cur=participation[sy,t]
                cache[t]=(np.r_[profile(t,sy,today,lp),st[0].ravel()/(st[1].ravel()+4),np.log1p(st[1].ravel()),
                    logit(rot)-logit(lp),cov,g,st[2],st[3],np.log1p(prev),np.log1p(cur),group(prev)],st)
            return cache[t]
        for r in rows:
            h,a=r["h"],r["a"];hp,hs=team(h);ap,ass=team(a);venue=0 if r["neutral"] else 1
            hn,hd=counts(r["box"][0]);an,ad=counts(r["box"][1])
            assert np.all(hn<=hd+1e-7) and np.all(an<=ad+1e-7)
            xx=[]
            for t,o,p,q,sign,n,d in ((h,a,hp,ap,venue,hn,hd),(a,h,ap,hp,-venue,an,ad)):
                # Interactions are learned only from event labels; no target
                # margin, score, betting odds, legacy features or predictions.
                x=np.r_[p,q,sign,logit(lp)]
                xx.append({"x":x,"n":n,"d":d})
            samples.append({"game":r,"sides":xx})
        # Construct residual against opponent pregame defense/offense only.
        # Update after EVERY forecast on the date, never before.
        for r in rows:
            h,a=r["h"],r["a"];_,hs=team(h);_,ass=team(a)
            hn,hd=counts(r["box"][0]);an,ad=counts(r["box"][1])
            hobs=logit(prob(hn,hd,lp,DEN*.4))-logit(lp)
            aobs=logit(prob(an,ad,lp,DEN*.4))-logit(lp)
            ho=hobs-ass[0][1]/(ass[1][1]+4);ao=aobs-hs[0][1]/(hs[1][1]+4)
            hdef=aobs-ass[0][0]/(ass[1][0]+4);adef=hobs-hs[0][0]/(hs[1][0]+4)
            past[h].append((sy,today,((hn,hd),(an,ad)),(ho,hdef)))
            past[a].append((sy,today,((an,ad),(hn,hd)),(ao,adef)))
            participation[sy,h]+=1;participation[sy,a]+=1
        engine.update_day(rows,today)
    return samples

def fit(samples):
    sides=[s for r in samples for s in r["sides"]]
    x=np.stack([s["x"] for s in sides]);n=np.stack([s["n"] for s in sides]);d=np.stack([s["d"] for s in sides])
    models=[]
    for j in range(7):
        # Fractional counts (FT trip proxy) are valid exposure weights.
        # Normalize weight scale, preserving exact success/failure ratios.
        w=np.r_[n[:,j],d[:,j]-n[:,j]]
        keep=w>1e-8;w=w[keep];w/=w.mean()
        y=np.r_[np.ones(len(x)),np.zeros(len(x))][keep]
        m=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,min_samples_leaf=100,l2_regularization=15.,learning_rate=.07,random_state=27)
        m.fit(np.vstack([x,x])[keep],y,sample_weight=w);models.append(m)
    pace_x=np.stack([np.r_[(r["sides"][0]["x"]+r["sides"][1]["x"])/2,
                      abs(r["sides"][0]["x"]-r["sides"][1]["x"])] for r in samples])
    pace_y=np.array([r["game"]["pace"] for r in samples])
    pm=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=12,min_samples_leaf=100,l2_regularization=15.,learning_rate=.07,random_state=27).fit(pace_x,pace_y)
    return models,pm
def forecast(samples,models):
    mods,pm=models
    x=np.stack([s["x"] for r in samples for s in r["sides"]])
    p=np.column_stack([m.predict_proba(x)[:,1] for m in mods]).reshape(len(samples),2,7)
    p=np.clip(p,.015,.985)
    px=np.stack([np.r_[(r["sides"][0]["x"]+r["sides"][1]["x"])/2,abs(r["sides"][0]["x"]-r["sides"][1]["x"])] for r in samples])
    pace=np.clip(pm.predict(px),55,90)
    out=[]
    for i,q in enumerate(samples):
        r=q["game"];f=(logit(p[i,0]),logit(p[i,1]),np.full(7,.19),np.full(7,.19),pace[i],0.,0)
        sim=simulate(r,f)
        out.append({"game_id":r["id"],"season":r["season"],"tip_utc":r["tip"],"home_team_id":r["h"],"away_team_id":r["a"],"neutral_site":r["neutral"],"actual_margin":r["score"][0]-r["score"][1],"actual_total":sum(r["score"]),**sim})
    n=np.stack([s["n"] for q in samples for s in q["sides"]]);d=np.stack([s["d"] for q in samples for s in q["sides"]])
    q=p.reshape(-1,7)
    ll=-(n*np.log(q)+(d-n)*np.log1p(-q)).sum(axis=0)/d.sum(axis=0)
    return out,{"event_logloss_per_exposure":ll.tolist(),"pace_mae":float(abs(pace-np.array([r["game"]["pace"] for r in samples])).mean())}
def run(samples):
    out=[];report={}
    for sy in (2025,2026,2027):
        train=[r for r in samples if r["game"]["season"]<sy]
        ev=[r for r in samples if r["game"]["season"]==sy and (sy!=2027 or r["game"]["tip"]<"2026-11-27")]
        assert len(train)>1000 and len(ev)>200
        assert max(q["game"]["tip"] for q in train)<min(q["game"]["tip"] for q in ev)
        pred,audit=forecast(ev,fit(train));out.extend(pred)
        report[str(sy)]={"train":len(train),"scores":summarize(pred),"event_quality":audit}
        print("NONLINEAR_EVENT_RESULT",sy,json.dumps(report[str(sy)],sort_keys=True),flush=True)
    return out,report
def self_test():
    def game(i,day):
        b=np.array([35,18,22,8,18,13,12,9,24],float)
        return {"id":str(i),"h":"1","a":"2","season":2027,"tip":f"2026-11-{day:02d}T12:00:00+00:00","neutral":True,"box":[b,b.copy()],"score":[73,73],"pace":69.,"players":[{},{}]}
    r=[game(1,1),game(2,1),game(3,2)]
    a=build(r)
    assert np.array_equal(a[0]["sides"][0]["x"],a[1]["sides"][0]["x"])
    assert not np.array_equal(a[0]["sides"][0]["x"],a[2]["sides"][0]["x"])
    r[2]["box"][0][1]+=5;b=build(r)
    assert all(np.array_equal(q["sides"][0]["x"],z["sides"][0]["x"]) for q,z in zip(a,b))
    print("PASS same-day isolation and future event label invariance",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=parse_team(read(a.team_box));pl=parse_players(read(a.player_box));rs,source=events(read(a.schedule),t,pl)
    samples=build(rs);rows,report=run(samples)
    Path(a.out).write_text(json.dumps({"architecture":"independent_nonlinear_event_matchups","promotion_allowed":False,"source":source,"metrics":report,"forecasts":rows},allow_nan=False)+"\n")
if __name__=="__main__":main()
