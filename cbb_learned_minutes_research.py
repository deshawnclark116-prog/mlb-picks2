"""Learn actual regulation-equivalent player minutes from earlier appearances.
Two-part expected minutes: probability of appearing * minutes conditional on
appearing. No future participation in candidate universe. All tests use the same
team-games and a fixed 200-minute budget. Research only.
"""
import argparse,json
from collections import defaultdict,deque
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_player_availability_research import allocate,UNKNOWN

def make_samples(rows,players):
    history=defaultdict(lambda:deque(maxlen=20))
    career=defaultdict(lambda:[0.,0.,0.])
    days=defaultdict(list);games=[]
    for r in rows:days[r["tip_utc"][:10]].append(r)
    for day,rs in sorted(days.items()):
        pending=[]
        for r in rs:
            season=r["season"];gid=r["game_id"]
            for label,t in (("home",r["home_team_id"]),("away",r["away_team_id"])):
                hist=list(history[t])
                cur=[p for sy,p in hist if sy==season][-8:]
                old=[p for sy,p in hist if sy==season-1][-8:]
                actual=players.get((gid,t),{})
                raw=sum(v[0] for v in actual.values())
                if cur and len(cur)>=3 and raw>=150:
                    actual_m={pid:200*v[0]/raw for pid,v in actual.items()}
                    pids=sorted({pid for p in cur for pid in p})
                    weights=np.array([.78**i for i in range(len(cur)-1,-1,-1)])
                    x=[];base={};y=[]
                    for pid in pids:
                        m=np.array([p.get(pid,(0.,0.))[0] for p in cur])
                        active=m>0
                        avg=float(weights@m/weights.sum())
                        c=career[pid];old_m=[p.get(pid,(0.,0.))[0] for p in old]
                        recent=list(m[-3:]);recent=[0.]*(3-len(recent))+recent
                        last_seen=next((i for i,v in enumerate(reversed(m)) if v>0),len(m))
                        xx=[avg,float(weights@active/weights.sum()),float(np.mean(m)),float(np.std(m)),
                            float(np.mean(m[active])) if active.any() else 0.,float(np.max(m)),
                            *recent,last_seen,len(cur),len(pids),
                            float(np.mean(old_m)) if old_m else 0.,float(bool(old_m)),
                            np.log1p(c[0]),(c[1]+32)/(c[0]+100),np.log1p(c[2]),
                            float(r["neutral_site"]),float(label=="home" and not r["neutral_site"])]
                        x.append(xx);base[pid]=avg;y.append(actual_m.get(pid,0.))
                    # Team unknown-minute target covers true debutants only.
                    unknown=max(0.,200.-sum(y))
                    games.append({"game_id":gid,"team":t,"season":season,"tip":r["tip_utc"],
                                  "x":np.asarray(x),"ids":pids,"base":base,"y":np.asarray(y),
                                  "actual":actual_m,"unknown":unknown,"n_prior":len(cur)})
                if "y" in r and actual and raw>=150:
                    pending.append((t,season,actual))
        for t,season,p in pending:
            history[t].append((season,p))
            for pid,v in p.items():
                career[pid][0]+=v[0];career[pid][1]+=v[1];career[pid][2]+=1
    return games

def fit_model(games):
    x=np.concatenate([g["x"] for g in games]);y=np.concatenate([g["y"] for g in games])
    common=dict(max_iter=100,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=10.,random_state=42)
    appearance=HistGradientBoostingClassifier(**common).fit(x,y>0)
    conditional=HistGradientBoostingRegressor(**common).fit(x[y>0],y[y>0])
    # Unknown players: their minutes cannot be assigned to known IDs.
    # Empirical prior by number of earlier team games; only training seasons.
    prior={i:float(np.mean([g["unknown"] for g in games if g["n_prior"]==i]))
           for i in range(3,9) if any(g["n_prior"]==i for g in games)}
    return appearance,conditional,prior

def budget(w,unknown):
    # allocate reserves unknown minutes explicitly and caps player minutes.
    unknown=float(np.clip(unknown,0.,200.))
    w={k:float(v) for k,v in w.items() if v>0}
    rem=200.-unknown;out={}
    while w and rem>1e-8:
        total=sum(w.values());cap=[k for k,v in w.items() if rem*v/total>=40]
        if not cap:
            out.update({k:rem*v/total for k,v in w.items()});rem=0.;break
        for k in cap:out[k]=40.;rem-=40.;del w[k]
    out[UNKNOWN]=unknown+max(0.,rem)
    assert abs(sum(out.values())-200)<1e-5
    return out

def compare(games,models):
    a,c,prior=models
    x=np.concatenate([g["x"] for g in games])
    p=a.predict_proba(x)[:,1];m=np.clip(c.predict(x),0,40)
    cursor=0;res=defaultdict(list)
    for g in games:
        n=len(g["ids"]);prob=p[cursor:cursor+n];cond=m[cursor:cursor+n];cursor+=n
        w=dict(zip(g["ids"],prob*cond));u=prior.get(g["n_prior"],0.)
        pred={"baseline":allocate(g["base"]),"learned":budget(w,u),
              "learned_no_reserve":allocate(w),"half_blend":budget({k:.5*w[k]+.5*g["base"][k] for k in w},u/2)}
        truth={k:v for k,v in g["actual"].items() if k in g["ids"]}
        truth[UNKNOWN]=g["unknown"]
        top=set(sorted(g["actual"],key=g["actual"].get,reverse=True)[:5])
        for name,pm in pred.items():
            keys=set(truth)|set(pm)
            err=sum(abs(truth.get(k,0)-pm.get(k,0)) for k in keys)
            # Unknown is a pool, never a fictitious individual.
            top_p=set(sorted((k for k in pm if k!=UNKNOWN),key=pm.get,reverse=True)[:5])
            # Separate errors on unknown players from ability to identify named players.
            named=sum(abs(g["actual"].get(k,0)-pm.get(k,0)) for k in set(g["actual"])|set(g["ids"]))
            res[name].append((err,len(top&top_p),named,abs(pm.get(UNKNOWN,0)-g["unknown"]),g["tip"][:10]))
    out={}
    for k,v in res.items():
        ar=np.array([r[:4] for r in v],float)
        out[k]={"n":len(v),"total_minutes_l1":float(ar[:,0].mean()),"top5_overlap":float(ar[:,1].mean()/5),
                "named_minutes_l1":float(ar[:,2].mean()),"unknown_minutes_mae":float(ar[:,3].mean())}
        if k!="baseline":
            delta=ar[:,0]-np.array([r[0] for r in res["baseline"]])
            by=defaultdict(list)
            for r,d in zip(v,delta):by[r[-1]].append(d)
            sums=np.array([sum(z) for z in by.values()]);counts=np.array([len(z) for z in by.values()])
            rng=np.random.default_rng(42);ix=rng.integers(0,len(sums),size=(1000,len(sums)))
            boot=sums[ix].sum(axis=1)/counts[ix].sum(axis=1)
            out[k]["delta_day_bootstrap95"]=[float(delta.mean()),*map(float,np.quantile(boot,[.025,.975]))]
    return out

def self_test():
    assert budget({},0)[UNKNOWN]==200
    b=budget({"a":100,"b":5},10);assert b["a"]==40 and b["b"]==40 and b[UNKNOWN]==120
    assert abs(sum(budget({str(i):1 for i in range(10)},20).values())-200)<1e-8
    rows=[];players={}
    for i in range(5):
        gid=str(i);rows.append({"game_id":gid,"tip_utc":f"2026-11-{i+1:02d}T12:00:00+00:00",
            "season":2027,"home_team_id":"h","away_team_id":"a","neutral_site":False,"y":np.array([5,145])})
        players[(gid,"h")]={str(j):(25.,10.,"P") for j in range(8)}
    g=make_samples(rows,players)
    assert len(g)==2
    players[("4","h")]["new"]=(20.,5.,"New")
    h=make_samples(rows,players)
    assert np.array_equal(g[-1]["x"],h[-1]["x"]) and "new" not in h[-1]["ids"] and h[-1]["unknown"]>0
    print("PASS learned-minute data isolation, debut exclusion, 200 minute budget",flush=True)

def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    s=read_data(a.schedule);t=read_data(a.team_box);pl=read_data(a.player_box)
    rows,_=build_rows(s,t,pl);_,ps=box_data(t,pl);g=make_samples(rows,ps)
    result={"promotion_allowed":False,"note":"Historical minute inference only; no verified injury history; same team-games in every comparison.","cohorts":{}}
    for season in (2025,2026,2027):
        fit=[r for r in g if r["season"]<season]
        test=[r for r in g if r["season"]==season and (season<2027 or r["tip"]<"2026-11-27")]
        assert max(r["tip"] for r in fit)<min(r["tip"] for r in test)
        res=compare(test,fit_model(fit))
        result["cohorts"][str(season)]=res
        print("MINUTE_RESULT",season,json.dumps(res,sort_keys=True),flush=True)
    Path(a.out).write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
