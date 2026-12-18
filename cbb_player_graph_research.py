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

def build(schedule, team, player, receipts=()):
    boxes, players=box_data(team,player)
    schedule=schedule.copy()
    schedule["tip"]=pd.to_datetime(schedule["game_date_time"],utc=True,errors="coerce")
    schedule=schedule.dropna(subset=["tip","home_id","away_id","game_id"]).sort_values("tip").drop_duplicates("game_id",keep="last")
    schedule["day"]=schedule["tip"].dt.date
    hist=defaultdict(lambda:deque(maxlen=5));rows=[]
    # Conservative receipt cutoff: omit the entire immediately preceding UTC tip-day
    # as historical records do not carry verified final-publication timestamps.
    from cbb_competitive_research import dt
    requests=defaultdict(list)
    for r in receipts: requests[dt(r["seen"]).date()-timedelta(days=1)].append(r)
    byday={day:g for day,g in schedule.groupby("day",sort=True)}
    snapshots=[]
    for day in sorted(set(byday)|set(requests)):
        for r in requests[day]:
            h,a=r["h"],r["a"]
            snapshots.append(dict(id=r["id"],day=day,season=2027,h=h,a=a,neutral=r["neutral"],
                hp=rotation(hist[(2027,h)]),ap=rotation(hist[(2027,a)])))
        games=byday.get(day)
        if games is None:continue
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
    return sorted(rows,key=lambda r:(r["day"],r["id"])),snapshots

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

def exact_receipt_comparison(rows, snapshots, receipts, historical):
    """Reconstruct a conservative match before original receipt cutoff, not game tip.
    Historical probabilities trained from seasons 2025/26 only, fit before 2027.
    Never changes original receipts; historical source was downloaded retrospectively.
    """
    from sklearn.linear_model import LogisticRegression
    from cbb_competitive_research import competitive, actual, metrics, day as receipt_day
    kinds=("teams","players","teams_players")
    prior=[r for r in historical if r["season"] in (2025,2026)]
    calibration={k:LogisticRegression(C=1000.,fit_intercept=False).fit(
        np.array([[r[k]] for r in prior]), np.array([r["actual"]>0 for r in prior])) for k in kinds}
    week_groups=defaultdict(list)
    for r in snapshots:week_groups[r["day"]-timedelta(days=r["day"].weekday())].append(r)
    joined={r["id"]:r for r in receipts}; source={r["id"]:r for r in rows}; out=[]
    for week,group in sorted(week_groups.items()):
        train=[r for r in rows if 0<(week-r["day"]).days<=730]
        pred={}
        for k in kinds:
            co,ix=fit(train,k,week);X,_=inputs(group,k,ix)
            pred[k]=calibration[k].predict_proba((X@co).reshape(-1,1))[:,1]
        for i,r in enumerate(group):
            o=joined[r["id"]];s=source.get(r["id"])
            if o["g"] is None or s is None:continue
            if s["margin"]!=actual(o) or (s["h"],s["a"])!=(o["h"],o["a"]):continue
            p=o["p"];q=float(pred["teams_players"][i])
            # Pre-specified conservative combination, not tuned on current archive.
            # Preserve every champion >=80% game in the candidate model.
            combo=.75*p+.25*q if competitive(o) else p
            out.append(dict(id=r["id"],day=receipt_day(o),actual=actual(o),champion=p,
                teams=float(pred["teams"][i]),players=float(pred["players"][i]),teams_players=q,
                blend_75_25=combo,rotation_covered=bool(r["hp"] and r["ap"])))
    result=dict(matched=len(out),archive_grades=sum(r["g"] is not None for r in receipts),
                probability_training_seasons=[2025,2026],receipt_final_availability_buffer_days=1,calibration_coefficients={k:float(v.coef_[0,0]) for k,v in calibration.items()})
    for group,rr in {
        "all":out,
        "champion_competitive":[r for r in out if max(r["champion"],1-r["champion"])<.8],
        "validation_competitive":[r for r in out if max(r["champion"],1-r["champion"])<.8 and "2026-12-08"<=r["day"]<"2026-12-13"],
        "holdout_competitive":[r for r in out if max(r["champion"],1-r["champion"])<.8 and "2026-12-13"<=r["day"]<"2026-12-18"],
    }.items():
        y=[r["actual"]>0 for r in rr]
        result[group]={k:metrics([r[k] for r in rr],y) for k in ("champion",*kinds,"blend_75_25")} if rr else {}
    return result,out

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
    p.add_argument("--out",type=Path,required=True);p.add_argument("--archive",type=Path);a=p.parse_args()
    from cbb_competitive_research import load
    receipts=load(a.archive) if a.archive else []
    rows,snapshots=build(read_data(a.schedule),read_data(a.team_box),read_data(a.player_box),receipts)
    if len(rows)<5000:raise ValueError("Insufficient real historical sample")
    summary,preds=evaluate(rows)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"player_graph_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    with (a.out/"player_graph_predictions.jsonl").open("w") as f:
        for r in preds:f.write(json.dumps(r)+"\n")
    print(json.dumps(summary,indent=2))
    if receipts:
        comparison,matched=exact_receipt_comparison(rows,snapshots,receipts,preds)
        (a.out/"exact_receipt_comparison.json").write_text(json.dumps(comparison,indent=2)+"\n")
        with (a.out/"exact_receipt_predictions.jsonl").open("w") as f:
            for r in matched:f.write(json.dumps(r)+"\n")
        print("EXACT_RECEIPT_COMPARISON "+json.dumps(comparison))
