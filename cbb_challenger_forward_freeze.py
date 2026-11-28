"""Freeze prospective, research-only forecasts from the fixed candidate family.
No results for upcoming games enter training or feature updates.
No betting lines or invented confirmed rosters. Archive the exact UTC timestamp.
"""
import argparse
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.special import ndtr
from cbb_game_engine_v0 import read_data, build_rows, box_data, fitted, causal_residual_features, assemble_hybrid
from cbb_neutral_challenger import symmetric_predict, combined_with_elo
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import (features, roster_features, schedule_graph_features,
    matrices, targets, mask, challenger, predict, scales, probabilities, direct_model, direct_predict)
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def future_elo(completed, upcoming):
    """One independent Elo snapshot per UTC day, with no same-day outcomes."""
    byday=defaultdict(list)
    for r in upcoming: byday[r["tip_utc"][:10]].append(r)
    out=elo_predict_all(completed)
    for day, group in sorted(byday.items()):
        history=[r for r in completed if r["tip_utc"][:10]<day]
        # Placeholder targets only affect the discarded state after this day.
        probe=[dict(r,y=np.array([0.,0.])) for r in group]
        p=elo_predict_all(history+probe)
        out.update({str(r["game_id"]):p[str(r["game_id"])] for r in group})
    return out

def freeze(schedule,teams,players,asof):
    completed,upcoming=build_rows(schedule,teams,players,asof=asof)
    upcoming=[r for r in upcoming if r["season"]==2027 and asof<datetime.fromisoformat(r["tip_utc"])<=asof+timedelta(hours=36)]
    if not upcoming: raise ValueError("NO_UPCOMING_GAMES")
    boxes,playerstats=box_data(teams,players)
    train=[r for r in completed if r["season"] in (2023,2024)]
    val=[r for r in completed if r["season"]==2025]
    fit=[r for r in completed if r["season"] in (2023,2024,2025,2026)]
    assert min(len(train),len(val),len(fit))>=200
    allrows=completed+upcoming
    ext=features(allrows,boxes)
    roster=roster_features(allrows,playerstats,ext)
    graph=schedule_graph_features(allrows,boxes,roster)
    elo=future_elo(completed,upcoming)
    raw=lambda rs:np.stack([r["x"] for r in rs])
    alpha=min((10,100,1000),key=lambda a:float(abs(fitted(train,a).predict(raw(val))-targets(val)).mean(axis=0).sum()))
    ext0=causal_residual_features(completed,upcoming)
    oldx=lambda rs:matrices(rs,ext0)
    def old_margin(): return MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=10.,random_state=17))
    def old_total(): return make_pipeline(StandardScaler(),Ridge(alpha=float(alpha)))
    def sd(p):return np.maximum(np.std(p-targets(val),axis=0,ddof=1),[7.,9.])
    bs=sd(fitted(train,alpha).predict(raw(val)))
    ms=sd(old_margin().fit(oldx(train),targets(train)).predict(oldx(val)))
    ts=sd(old_total().fit(oldx(train),targets(train)).predict(oldx(val)))
    base=fitted(fit,alpha); original=base.predict(raw(upcoming)); neutral=mask(upcoming)
    if neutral.any():
        original[neutral]=combined_with_elo(symmetric_predict(base,raw(upcoming)[neutral]),
            np.array([elo[str(r["game_id"])] for r in upcoming if r["neutral_site"]]),float(bs[0]))
    inc,isc=assemble_hybrid(original,bs,old_margin().fit(oldx(fit),targets(fit)).predict(oldx(upcoming)),ms,
          old_total().fit(oldx(fit),targets(fit)).predict(oldx(upcoming)),ts,neutral)
    # Incumbent production rounds margins to tenths on home/away.
    inc[~neutral,0]=np.round(inc[~neutral,0],1)
    ip=ndtr(inc[:,0]/isc[:,0])
    cs=scales(val,predict(challenger(train,ext),val,ext))
    cand=predict(challenger(fit,ext),upcoming,ext)
    cp=probabilities(upcoming,cand,cs)
    dp=direct_predict(direct_model(fit,ext,elo),upcoming,ext,elo)
    rp=direct_predict(direct_model(fit,roster,elo),upcoming,roster,elo)
    gp=direct_predict(direct_model(fit,graph,elo),upcoming,graph,elo)
    gs=scales(val,predict(challenger(train,graph),val,graph))
    gm=predict(challenger(fit,graph),upcoming,graph)
    gmp=probabilities(upcoming,gm,gs)
    ps={"incumbent_reconstruction":ip,"v2_margin":cp,"direct":dp,"equal_blend":(cp+dp)/2,
        "roster_direct":rp,"roster_blend":(cp+rp)/2,"graph_direct":gp,"graph_margin":gmp,"graph_blend":(gp+gmp)/2}
    captured=datetime.now(timezone.utc)
    result=[]
    for i,r in enumerate(upcoming):
        tip=datetime.fromisoformat(r["tip_utc"])
        if tip<=captured: continue
        row={k:r[k] for k in ("game_id","tip_utc","home_team_id","away_team_id","home","away","neutral_site")}
        row["models"]={}
        for name,p in ps.items():
            z=float(p[i]); assert np.isfinite(z) and 0<=z<=1
            row["models"][name]={"p_home_win":round(z,8),"p_away_win":round(1-z,8)}
        row["score_models"]={name:{"home_margin":round(float(pred[i,0]),4),"total":round(float(pred[i,1]),4)}
            for name,pred in (("incumbent_reconstruction",inc),("v2_margin",cand),("graph_margin",gm))}
        result.append(row)
    if not result: raise ValueError("ALL_TIPS_PASSED_DURING_FIT")
    return {"schema":"cbb_challenger_pretip_v1","captured_utc":captured.isoformat(),
        "data_asof_utc":asof.isoformat(),"research_only":True,"promotion_allowed":False,
        "incumbent_is_reconstruction_compare_with_official_receipt":True,
        "training_seasons":[2023,2024,2025,2026],"confirmed_lineups":False,"games":result}

def main():
    p=argparse.ArgumentParser()
    for name in ("team-box","player-box","schedule"):p.add_argument("--"+name,action="append",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    asof=datetime.now(timezone.utc)
    out=freeze(read_data(a.schedule),read_data(a.team_box),read_data(a.player_box),asof)
    Path(a.out).write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print("FROZEN_RESEARCH_GAMES",len(out["games"]),"CAPTURED",out["captured_utc"],flush=True)
if __name__=="__main__":main()
