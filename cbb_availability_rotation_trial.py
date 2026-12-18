#!/usr/bin/env python3
"""Retrospective Big East player graph availability intervention.
Fixed rules, same game and coefficients, only expected player minutes change.
Archived reports lack source publication timestamps; no prospective claim.
"""
import argparse,json
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from sklearn.linear_model import LogisticRegression
from cbb_game_engine_v0 import read_data
from cbb_player_graph_research import build,fit,inputs,evaluate
from cbb_competitive_research import metrics

def adjust(rotation, reports):
    # Out gets zero expected exposure; questionable gets a fixed half exposure.
    # Redistribution to the previously observed rotation is conditional, not confirmed.
    if not rotation:return rotation
    adjusted={p:w*(0. if reports.get(p)=="Out" else .5 if reports.get(p)=="Questionable" else 1.) for p,w in rotation.items()}
    denom=sum(adjusted.values())
    # No replacement roster inferred if every previously observed player is unavailable.
    return {p:w/denom for p,w in adjusted.items() if w>0} if denom>0 else rotation

def trial(rows,mapped,historical):
    by_game=defaultdict(lambda:defaultdict(dict))
    for r in mapped:
        t=by_game[r["game_id"]][r["team_id"]]; p=r["player_id"];s=r["status"]
        if p in t and t[p]!=s:raise ValueError("Conflicting report status")
        t[p]=s
    # Probability calibration estimated only on prior 2024-25 historical predictions.
    prior=[p for p in historical if p["season"]==2025]
    cal=LogisticRegression(C=1000.,fit_intercept=False).fit(
        [[p["teams_players"]] for p in prior],[p["actual"]>0 for p in prior])
    weeks=defaultdict(list)
    for r in rows:
        if r["id"] in by_game:
            weeks[r["day"]-timedelta(days=r["day"].weekday())].append(r)
    result=[]
    for week,rr in sorted(weeks.items()):
        train=[r for r in rows if 0<(week-r["day"]).days<=730]
        coef,ix=fit(train,"teams_players",week)
        X,_=inputs(rr,"teams_players",ix);baseline=X@coef
        adjusted=[]
        for r in rr:
            team=by_game[r["id"]];adjusted.append(dict(r,hp=adjust(r["hp"],team.get(r["h"],{})),ap=adjust(r["ap"],team.get(r["a"],{}))))
        A,_=inputs(adjusted,"teams_players",ix);new=A@coef
        p=cal.predict_proba(baseline.reshape(-1,1))[:,1];q=cal.predict_proba(new.reshape(-1,1))[:,1]
        for i,r in enumerate(rr):
            result.append(dict(id=r["id"],actual=r["margin"],baseline=float(p[i]),adjusted=float(q[i]),old_margin=float(baseline[i]),new_margin=float(new[i]),
                rotation_changed=bool(abs(baseline[i]-new[i])>1e-9)))
    summary=dict(mapped_report_games=len(by_game),verified_game_rows=len(result),calibration_season=2025,
        limitation="Archive publication timestamp unavailable. Source statuses mapped before checking actual player participation. Conditional retrospective experiment only.")
    for name,rr in {"all":result,"changed":[r for r in result if r["rotation_changed"]],
        "close_baseline":[r for r in result if max(r["baseline"],1-r["baseline"])<.8],
        "close_changed":[r for r in result if r["rotation_changed"] and max(r["baseline"],1-r["baseline"])<.8]}.items():
        if not rr:continue
        y=[r["actual"]>0 for r in rr]
        summary[name]={k:metrics([r[k] for r in rr],y) for k in ("baseline","adjusted")}
        summary[name]["winner_flips"]=sum((r["baseline"]>=.5)!=(r["adjusted"]>=.5) for r in rr)
    return summary,result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("schedule","team-box","player-box"):p.add_argument("--"+k,action="append",required=True)
    p.add_argument("--mapped",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    rows,_=build(read_data(a.schedule),read_data(a.team_box),read_data(a.player_box))
    hist=[r for r in rows if r["season"]<=2025]
    _,pred=evaluate(hist)
    s,r=trial(rows,json.loads(a.mapped.read_text()),pred)
    a.out.write_text(json.dumps(s,indent=2)+"\n")
    print("AVAILABILITY_ROTATION_TRIAL "+json.dumps(s))
