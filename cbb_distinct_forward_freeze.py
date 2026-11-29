"""Freeze distinct research score architectures before tip, no sportsbook
conditioning or production changes. All training seasons end before 2027.
"""
import argparse,json
from pathlib import Path
from datetime import datetime,timedelta,timezone
import numpy as np
from scipy.special import ndtr
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_challenger_forward_freeze import future_elo
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,challenger,predict,scales,probabilities,direct_model,direct_predict
from cbb_dynamic_state_research import state_features
from cbb_roster_adjusted_priors_research import adaptive
from cbb_possession_decomposition_research import fit_components,components,combine

def freeze(schedule,teams,players,asof):
    completed,upcoming=build_rows(schedule,teams,players,asof=asof)
    upcoming=[r for r in upcoming if r["season"]==2027 and asof<datetime.fromisoformat(r["tip_utc"])<=asof+timedelta(hours=36)]
    if not upcoming:return []
    boxes,ps=box_data(teams,players)
    tr=[r for r in completed if r["season"] in (2023,2024)]
    va=[r for r in completed if r["season"]==2025]
    fit=[r for r in completed if r["season"] in (2023,2024,2025,2026)]
    assert min(map(len,(tr,va,fit)))>=200
    assert max(r["tip_utc"] for r in fit)<min(r["tip_utc"] for r in upcoming)
    allrows=completed+upcoming
    ext=features(allrows,boxes);roster=roster_features(allrows,ps,ext)
    graph=schedule_graph_features(allrows,boxes,roster)
    dynamic,_=state_features(allrows,boxes,graph)
    adapt,_=adaptive(allrows,boxes,ps,graph)
    elo=future_elo(completed,upcoming)
    preds={};probs={}
    for name,featureset in (("graph",graph),("dynamic",dynamic),("adaptive",adapt)):
        sd=scales(va,predict(challenger(tr,featureset),va,featureset))
        m=predict(challenger(fit,featureset),upcoming,featureset)
        q=direct_predict(direct_model(fit,featureset,elo),upcoming,featureset,elo)
        preds[name+"_blend"]=m
        probs[name+"_blend"]=(q+probabilities(upcoming,m,sd))/2
    def eligible(rs):
        return [r for r in rs if all(boxes[(r["game_id"],t)]["score"]>=2*boxes[(r["game_id"],t)]["fgm"]+boxes[(r["game_id"],t)]["three"] for t in (r["home_team_id"],r["away_team_id"]))]
    cs=scales(va,combine(components(fit_components(eligible(tr),dynamic,boxes),va,dynamic)))
    cm=combine(components(fit_components(eligible(fit),dynamic,boxes),upcoming,dynamic))
    cp=probabilities(upcoming,cm,cs)
    probs["component_half_blend"]=(cp+probs["graph_blend"])/2
    preds["component_half_blend"]=(cm+preds["graph_blend"])/2
    # Equal weighting declared in source before future outcomes.
    probs["fixed_equal_ensemble"]=np.mean(list(probs.values()),axis=0)
    preds["fixed_equal_ensemble"]=np.mean(list(preds.values()),axis=0)
    capture=datetime.now(timezone.utc)
    result=[]
    for i,r in enumerate(upcoming):
        if datetime.fromisoformat(r["tip_utc"])<=capture:continue
        row={k:r[k] for k in ("game_id","tip_utc","home_team_id","away_team_id","home","away","neutral_site")}
        row["models"]={}
        row["score_models"]={}
        for k,v in probs.items():
            z=float(v[i]);assert np.isfinite(z) and 0<=z<=1
            row["models"][k]={"p_home_win":round(z,8),"p_away_win":round(1-z,8)}
            m,t=map(float,preds[k][i]);assert np.isfinite(m+t) and t>abs(m)
            row["score_models"][k]={"home_margin":round(m,4),"total":round(t,4)}
        result.append(row)
    return result,capture

def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append",required=True)
    p.add_argument("--out",required=True);a=p.parse_args()
    asof=datetime.now(timezone.utc)
    res=freeze(read_data(a.schedule),read_data(a.team_box),read_data(a.player_box),asof)
    games,capture=res if res else ([],datetime.now(timezone.utc))
    data={"schema":"cbb_challenger_pretip_v1","research_only":True,"promotion_allowed":False,
          "captured_utc":capture.isoformat(),"data_asof_utc":asof.isoformat(),"games":games,
          "training_seasons":[2023,2024,2025,2026],"confirmed_lineups":False}
    Path(a.out).write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("DISTINCT_FORWARD_FROZEN",len(games),capture.isoformat(),flush=True)
if __name__=="__main__":main()
