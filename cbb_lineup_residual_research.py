"""Two-era lineup research: train team baseline on older data, learn lineup
correction only from out-of-time residuals in seasons with actual lineup data.
Never use realized future minutes or treat missing lineup coverage as zero skill.
"""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,targets,mask,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison
from cbb_player_availability_research import rotations
from cbb_lineup_impact_research import load_stints,lineup_features
from cbb_style_matchup_research import scores,day_ci

def design(rows,ext):
    margin=[];total=[];coverage=[]
    for r in rows:
        x=ext[r["game_id"]];half=(len(x)-22)//2
        h=x[22+half-8:22+half];a=x[-8:]
        # Three signal channels: estimated offense, defense, net.
        # Both teams need at least half their projected minutes on players
        # with >=100 weighted observed minutes in historical validated stints.
        valid=bool(h[4]>=.5 and a[4]>=.5)
        w=min(h[4],a[4]) if valid else 0.
        margin.append((h[:3]-a[:3])*w)
        total.append((h[:2]+a[:2])*w)
        coverage.append(valid)
    return np.array(margin),np.array(total),np.array(coverage,bool)

def correction_fit(rows,pred,ext):
    m,t,c=design(rows,ext)
    if c.sum()<100:return None
    residual=targets(rows)-pred
    # Zero intercept keeps correction identically zero without coverage.
    return (Ridge(alpha=100.,fit_intercept=False).fit(m[c],residual[c,0]),
            Ridge(alpha=100.,fit_intercept=False).fit(t[c],residual[c,1]))

def correct(rows,pred,ext,models):
    m,t,c=design(rows,ext)
    if models is None:return pred.copy(),c
    delta=np.column_stack([models[0].predict(m),models[1].predict(t)])
    # Research constraint: no unsupported extrapolation on poorly identified
    # player estimates. Predeclared correction caps in score points.
    delta=np.clip(delta,[-6.,-8.],[6.,8.]);delta[~c]=0
    return pred+delta,c

def run(rows,boxes,players,stints,source_stats):
    tr=[r for r in rows if r["season"] in (2023,2024)]
    va=[r for r in rows if r["season"]==2025]
    te=[r for r in rows if r["season"]==2026]
    cu=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(tr,va,te,cu)))>=200
    assert max(r["tip_utc"] for r in tr)<min(r["tip_utc"] for r in va)
    assert max(r["tip_utc"] for r in va)<min(r["tip_utc"] for r in te)
    assert max(r["tip_utc"] for r in te)<min(r["tip_utc"] for r in cu)
    ext=features(rows,boxes);roster=roster_features(rows,players,ext);graph=schedule_graph_features(rows,boxes,roster)
    _,detail,_=rotations(rows,players,graph)
    lu=lineup_features(rows,stints,graph,detail)
    elo=elo_predict_all(rows)
    # Each residual target is produced by a baseline trained strictly before
    # its season. Older records are used only for the team model.
    vpred=predict(challenger(tr,graph),va,graph)
    sd=scales(va,vpred)
    result={"promotion_allowed":False,"source_stats":source_stats,
       "note":"Inspected historical seasons. Out-of-time team residuals; actual injury availability not verified.","cohorts":{}}
    history=list(va);histpred=vpred.copy()
    for name,fit,ev in (("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        base=predict(challenger(fit,graph),ev,graph)
        dp=direct_predict(direct_model(fit,graph,elo),ev,graph,elo)
        model=correction_fit(history,histpred,lu)
        adj,c=correct(ev,base,lu,model)
        p=(dp+probabilities(ev,base,sd))/2
        q=(dp+probabilities(ev,adj,sd))/2
        neutral=mask(ev)
        res={"state":"TESTED" if model is not None else "BLOCKED_INSUFFICIENT_COVERAGE",
             "correction_training_games":int(design(history,lu)[2].sum()),
             "eval_covered_games":int(c.sum()),"eval_games":len(ev),
             "scores":{"baseline":scores(ev,p),"lineup_residual":scores(ev,q)},
             "score_mae":{"baseline":np.mean(abs(base-targets(ev)),axis=0).tolist(),
                          "lineup_residual":np.mean(abs(adj-targets(ev)),axis=0).tolist()},
             "paired_brier_ci":{k:day_ci(ev,q,p,m) for k,m in (
               ("all",np.ones(len(ev),bool)),("covered",c),("neutral",neutral),("competitive",np.abs(base[:,0])<=10))},
             "fixed":fixed_comparison(ev,base,{"incumbent":p,"lineup_residual":q})}
        result["cohorts"][name]=res
        print("LINEUP_RESIDUAL_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
        history+=ev;histpred=np.concatenate([histpred,base])
    return result

def self_test():
    r={"game_id":"g","neutral_site":True}
    h=np.array([2.,3.,-1.,4.,.8,0.,0.,1.])
    a=np.array([1.,2.,-1.,4.,.9,0.,0.,1.])
    x=np.r_[np.zeros(22),h,a]
    m,t,c=design([r],{"g":x})
    mm,tt,cc=design([r],{"g":np.r_[np.zeros(22),a,h]})
    assert c[0] and cc[0] and np.allclose(m,-mm) and np.allclose(t,tt)
    h[4]=.1
    m,t,c=design([r],{"g":np.r_[np.zeros(22),h,a]})
    assert not c[0] and np.all(m==0) and np.all(t==0)
    print("PASS missing coverage, neutral symmetry, zero correction without evidence",flush=True)

def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule","lineups"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box)
    rows,_=build_rows(read_data(a.schedule),t,pl);b,ps=box_data(t,pl)
    st,stats=load_stints(a.lineups);r=run(rows,b,ps,st,stats)
    Path(a.out).write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
