#!/usr/bin/env python3
"""Independent lineup-graph winner model, no sportsbook or champion inputs.
Historical roster estimates use prior-day minutes ONLY. Fits weekly on earlier game days.
Model uses team/athlete identities and exposure, allowing talent to follow transfers.
Boxscore-based prior rotations are not verified lineups. Research only.
"""
import argparse
from collections import defaultdict, deque
from datetime import timedelta
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import lsqr
from scipy.special import ndtr
from cbb_game_engine_v0 import box_data, read_data, boolean, num

def rotation(history):
    # Expected exposure: weighted average of all available minutes in the last 5 games.
    total=defaultdict(float)
    for j, game in enumerate(reversed(history)):
        for player, mins in game.items(): total[player]+=mins*.8**j
    denom=sum(total.values())
    return {p:x/denom for p,x in total.items()} if denom else {}

def build(schedule, team, player):
    boxes, players=box_data(team,player)
    schedule=schedule.copy()
    schedule["tip"]=pd.to_datetime(schedule["game_date_time"],utc=True,errors="coerce")
    schedule=schedule.dropna(subset=["tip","home_id","away_id","game_id"]).sort_values("tip").drop_duplicates("game_id",keep="last")
    schedule["day"]=schedule["tip"].dt.date
    hist=defaultdict(lambda:deque(maxlen=5));rows=[]
    for day, games in schedule.groupby("day",sort=True):
        updates=[]
        for g in games.to_dict("records"):
            if not boolean(g.get("status_type_completed")): continue
            h,a,gid=str(g["home_id"]),str(g["away_id"]),str(g["game_id"])
            if h==a:continue
            hb,ab=boxes.get((gid,h)),boxes.get((gid,a))
            hs,as_=num(g.get("home_score")),num(g.get("away_score"))
            if hb is None or ab is None or hs is None or as_ is None or hs==as_ or abs(hs-hb["score"])>.01 or abs(as_-ab["score"])>.01:continue
            season=int(g["season"])
            hp,ap=rotation(hist[(season,h)]),rotation(hist[(season,a)])
            rows.append(dict(day=day,season=season,id=gid,h=h,a=a,neutral=boolean(g.get("neutral_site")),margin=hs-as_,hp=hp,ap=ap))
            for t in (h,a):
                m={p:float(v[0]) for p,v in players.get((gid,t),{}).items() if float(v[0])>0}
                # Exclude badly incomplete rotations from minute history, not from game evaluation.
                if 180<=sum(m.values())<=255:updates.append(((season,t),m))
        for key,m in updates:hist[key].append(m)
    return sorted(rows,key=lambda r:(r["day"],r["id"]))

def inputs(rows, kind, index=None):
    # Training keyspace only; unknown future players shrink to zero, never outcome-derived.
    if index is None:
        keys={"court"}
        if kind!="players":keys.update("t:"+r[t] for r in rows for t in ("h","a"))
        if kind!="teams":keys.update("p:"+p for r in rows for t in ("hp","ap") for p in r[t])
        index={k:i for i,k in enumerate(sorted(keys))}
    rr=[];cc=[];vv=[]
    for i,r in enumerate(rows):
        d=defaultdict(float)
        d["court"]=float(not r["neutral"])
        if kind!="players":
            d["t:"+r["h"]]+=1;d["t:"+r["a"]]-=1
        if kind!="teams":
            for p,w in r["hp"].items():d["p:"+p]+=5*w
            for p,w in r["ap"].items():d["p:"+p]-=5*w
        for k,v in d.items():
            if k in index and v:rr.append(i);cc.append(index[k]);vv.append(v)
    return coo_matrix((vv,(rr,cc)),shape=(len(rows),len(index))).tocsr(),index

def fit(train, kind, cutoff):
    X,ix=inputs(train,kind)
    age=np.array([(cutoff-r["day"]).days for r in train])
    w=np.sqrt(2**(-age/120.))
    # Strong regularization: team/athlete estimates with sparse exposure shrink toward zero.
    pen=np.array([.25 if k=="court" else 6. if k.startswith("t:") else 12. for k in ix])
    from scipy.sparse import vstack
    A=vstack([X.multiply(w[:,None]),diags(np.sqrt(pen))],format="csr")
    y=np.r_[np.array([r["margin"] for r in train])*w,np.zeros(len(ix))]
    co=lsqr(A,y,atol=1e-5,btol=1e-5,iter_lim=150)[0]
    return co,ix

def evaluate(rows):
    kinds=("teams","players","teams_players"); predictions=[]
    weeks=defaultdict(list)
    for r in rows:
        if r["season"]<2025:continue
        weeks[r["day"]-timedelta(days=r["day"].weekday())].append(r)
    for week, test in sorted(weeks.items()):
        train=[r for r in rows if 0<(week-r["day"]).days<=730]
        if len(train)<1000:continue
        result={k:[] for k in kinds}
        for k in kinds:
            coef,ix=fit(train,k,week); X,_=inputs(test,k,ix);result[k]=X@coef
        for i,r in enumerate(test):
            predictions.append(dict(id=r["id"],season=r["season"],day=str(r["day"]),actual=r["margin"],rotation_coverage=bool(r["hp"] and r["ap"]),**{k:float(result[k][i]) for k in kinds}))
    # Choose no new thresholds from holdouts. Fixed 13-point noise for probability comparison;
    # score errors and direction do not depend on it.
    def metrics(rs,k):
        y=np.array([r["actual"] for r in rs]);m=np.array([r[k] for r in rs]);p=ndtr(m/13.)
        return dict(n=len(y),wins=int(((m>=0)==(y>0)).sum()),accuracy=float(((m>=0)==(y>0)).mean()),mae=float(np.mean(abs(m-y))),brier=float(np.mean((p-(y>0))**2)))
    summary={}
    for year in sorted({r["season"] for r in predictions}):
        rr=[r for r in predictions if r["season"]==year]
        # Same denominator for every contender. Define close via team-only benchmark, not outcome.
        groups={"all":rr,"team_baseline_close":[r for r in rr if abs(r["teams"])<10.94],"rotation_covered":[r for r in rr if r["rotation_coverage"]]}
        summary[str(year)]={group:{k:metrics(rs,k) for k in kinds} for group,rs in groups.items() if rs}
    return summary,predictions

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("schedule","team-box","player-box"):p.add_argument("--"+key,action="append",required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    rows=build(read_data(a.schedule),read_data(a.team_box),read_data(a.player_box))
    if len(rows)<5000:raise ValueError("Insufficient real historical sample")
    summary,preds=evaluate(rows)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"player_graph_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    with (a.out/"player_graph_predictions.jsonl").open("w") as f:
        for r in preds:f.write(json.dumps(r)+"\n")
    print(json.dumps(summary,indent=2))
