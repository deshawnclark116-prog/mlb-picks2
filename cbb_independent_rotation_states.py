"""Independent rotation-state estimator: survival of a role, minutes if
active, and unseen-player reserve. Train on earlier seasons only.
No score, winner, sportsbook, confirmed lineup or old model features.
"""
import argparse,json
from collections import defaultdict,deque
from pathlib import Path
from datetime import date
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
from cbb_independent_player_simulator import read,parse_team,parse_players,events

def allocation(raw,unknown):
    ids=sorted(raw);v=np.array([max(0.,raw[p]) for p in ids])
    target=200-np.clip(unknown,0,200)
    if not len(v) or v.sum()<=0:return {}
    target=min(target,40*int((v>0).sum()))
    lo=0.;hi=max(1.,target/max(v.min(),1e-6))
    for _ in range(50):
        mid=(lo+hi)/2
        if np.minimum(40,v*mid).sum()<target:lo=mid
        else:hi=mid
    return {p:float(m) for p,m in zip(ids,np.minimum(40,v*(lo+hi)/2)) if m>0}

def feature_rows(rs):
    hist=defaultdict(lambda:deque(maxlen=8));career=defaultdict(lambda:deque(maxlen=16))
    days=defaultdict(list);out=[]
    for r in rs:days[r["tip"][:10]].append(r)
    for day,group in sorted(days.items()):
        today=date.fromisoformat(day).toordinal();pending=[]
        for r in group:
            sy=r["season"]
            for t,ps in zip((r["h"],r["a"]),r["players"]):
                old=[(d,m) for s,d,m in hist[t] if s==sy]
                ids=sorted({p for _,m in old for p in m})
                actual={}
                if ps:
                    total=sum(m for m,v in ps.values())
                    if total>=185:actual={p:m*200/total for p,(m,v) in ps.items()}
                w=.78**np.arange(len(old)-1,-1,-1)
                feats=[];raw=[];y=[]
                for p in ids:
                    a=np.array([m.get(p,0.) for _,m in old])
                    active=a>0;pos=a[active]
                    streak=next((i for i,v in enumerate(a[::-1]) if v>0),len(a))
                    c=[(s,d,tt,m) for s,d,tt,m in career[p] if s>=sy-1]
                    prev=[m for s,d,tt,m in c if s==sy-1]
                    lastteam=c[-1][2] if c else t
                    feats.append([len(a),a[-1],a[-3:].mean(),a.mean(),w@a/w.sum(),active.mean(),
                        pos.mean() if len(pos) else 0.,a.std(),streak,a[-1]-a.mean(),
                        today-old[-1][0],today-c[-1][1] if c else 365,
                        len(prev),np.mean(prev) if prev else 0.,float(lastteam!=t),
                        float(r["neutral"]),len(ids),float(np.mean(a[-3:]>0))])
                    raw.append(float(w@a/w.sum()));y.append(actual.get(p,0.))
                known=set(ids);unknown=sum(m for p,m in actual.items() if p not in known)
                out.append({"game":r["id"],"team":t,"season":sy,"day":day,"ids":ids,
                    "x":np.asarray(feats,float).reshape(-1,18),"baseline":dict(zip(ids,raw)),
                    "actual":actual,"y":np.array(y),"unknown":unknown,"n_history":len(old)})
                if actual:pending.append((t,sy,actual))
        for t,sy,actual in pending:
            hist[t].append((sy,today,actual))
            for p,m in actual.items():career[p].append((sy,today,t,m))
    return out

def fit(rows):
    rows=[r for r in rows if r["actual"]]
    valid=[r for r in rows if len(r["ids"])]
    x=np.concatenate([r["x"] for r in valid]);y=np.concatenate([r["y"] for r in valid])
    # Hurdle: absence probability and conditional active-player workload.
    clf=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=12.,random_state=19).fit(x,y>0)
    reg=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=12.,random_state=19).fit(x[y>0],y[y>0])
    groups=defaultdict(list)
    for r in rows:groups[min(8,r["n_history"])].append(r["unknown"])
    reserve={k:(sum(v)+20*(200 if k==0 else 10))/(len(v)+20) for k,v in groups.items()}
    return clf,reg,reserve

def forecast(row,model):
    clf,reg,reserve=model
    if not row["ids"]:return {}
    x=row["x"];p=clf.predict_proba(x)[:,1];m=np.clip(reg.predict(x),0,40)
    raw=dict(zip(row["ids"],p*m))
    return allocation(raw,reserve.get(min(8,row["n_history"]),10.))

def metrics(row,raw):
    a=row["actual"];ids=set(row["ids"]);p=raw
    predicted_unknown=200-sum(p.values());actual_unknown=row["unknown"]
    # An unknown identity is scored as one explicit reserve bucket, NOT
    # silently counted as a correctly identified player.
    l1=sum(abs(a.get(k,0)-p.get(k,0)) for k in ids)+abs(actual_unknown-predicted_unknown)
    named=sum(abs(a.get(k,0)-p.get(k,0)) for k in set(a)|ids)
    top=set(sorted(a,key=a.get,reverse=True)[:5]);pt=set(sorted(p,key=p.get,reverse=True)[:5])
    return np.array([l1,named,abs(actual_unknown-predicted_unknown),len(top&pt)/max(1,len(top))])
def run(rows):
    prior=[];predictions={};report={}
    for sy in (2023,2024,2025,2026,2027):
        r=[q for q in rows if q["season"]==sy]
        if sy==2027:r=[q for q in r if q["day"]<"2026-11-27"]
        if sy>=2025:
            assert max(q["day"] for q in prior)<min(q["day"] for q in r)
            model=fit(prior);m=[];byday=defaultdict(list)
            for q in r:
                baseline=q["baseline"];new=forecast(q,model)
                predictions[q["game"],q["team"]]=new
                if q["actual"] and q["n_history"]>=3:
                    a=metrics(q,baseline);b=metrics(q,new);m.append(np.stack([a,b]));byday[q["day"]].append(float(b[0]-a[0]))
            m=np.stack(m);s=np.array([sum(v) for v in byday.values()]);n=np.array([len(v) for v in byday.values()])
            ix=np.random.default_rng(51).integers(0,len(n),(1000,len(n)))
            res={"team_games":len(m),"prior_training_sides":len(prior),"baseline":m[:,0].mean(axis=0).tolist(),
                 "learned":m[:,1].mean(axis=0).tolist(),"delta_l1_ci":[float((m[:,1,0]-m[:,0,0]).mean()),*map(float,np.quantile(s[ix].sum(axis=1)/n[ix].sum(axis=1),[.025,.975]))],
                 "metrics":["pooled_minute_L1","named_minute_L1","unknown_reserve_L1","top5_overlap"]}
            report[str(sy)]=res;print("ROTATION_STATES_RESULT",sy,json.dumps(res,sort_keys=True),flush=True)
        prior.extend(r)
    return predictions,report
def self_test():
    a=allocation({"1":100,"2":30,"3":30,"4":30,"5":30,"6":30},15)
    assert abs(sum(a.values())-185)<1e-6 and max(a.values())<=40
    assert not allocation({},200)
    print("PASS rotation cap, reserve and conservation",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=parse_team(read(a.team_box));pl=parse_players(read(a.player_box));rs,source=events(read(a.schedule),t,pl)
    rows=feature_rows(rs);pred,report=run(rows)
    result={"promotion_allowed":False,"source":source,"metrics":report,
      "forecasts":[{"game_id":g,"team_id":t,"minutes":m} for (g,t),m in pred.items()],
      "note":"No verified current player availability; unseen players are an anonymous reserve."}
    Path(a.out).write_text(json.dumps(result,allow_nan=False)+"\n")
if __name__=="__main__":main()
