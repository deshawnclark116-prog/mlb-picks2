"""Independent component score engine and descriptive error decomposition.
Predict pace and scoring efficiency separately from pregame features.
Actual game components used only for training targets or retrospective diagnostics.
"""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,mask,targets,reverse,matrices,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison
from cbb_dynamic_state_research import state_features,scores,day_ci

def labels(rows,boxes):
    out=[]
    for r in rows:
        g=r["game_id"];h=boxes[(g,r["home_team_id"])];a=boxes[(g,r["away_team_id"])]
        pace=(h["poss"]+a["poss"])/2
        # Points from field goals and free throws, exactly reconciling score.
        def side(b):
            field=2*b["fgm"]+b["three"];free=b["score"]-field
            if free<0:raise ValueError("invalid points components")
            return [100*field/pace,100*free/pace]
        out.append([pace,*side(h),*side(a)])
    return np.array(out)
def flip_y(y):return y[:,[0,3,4,1,2]]
def fit_components(rows,ext,boxes):
    x=matrices(rows,ext);y=labels(rows,boxes);n=mask(rows)
    return MultiOutputRegressor(HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=15.,random_state=71)).fit(
        np.concatenate([x,reverse(x[n])]),np.concatenate([y,flip_y(y[n])]))
def components(model,rows,ext):
    x=matrices(rows,ext);p=model.predict(x);n=mask(rows)
    if n.any():p[n]=(p[n]+flip_y(model.predict(reverse(x[n]))))/2
    p[:,0]=np.clip(p[:,0],45,115);p[:,1:]=np.maximum(p[:,1:],0)
    return p
def combine(p):
    home=p[:,0]*(p[:,1]+p[:,2])/100;away=p[:,0]*(p[:,3]+p[:,4])/100
    return np.column_stack([home-away,home+away])
def audit(rows,p,actual,reference_prob):
    y=targets(rows);assert np.allclose(combine(actual),y)
    q=combine(p)
    pace=(p[:,0]-actual[:,0])
    # Exact additive error split: average pace * efficiency delta and
    # average efficiency * pace delta. No causal claims or hindsight inputs.
    pe=np.column_stack([p[:,1]+p[:,2]-p[:,3]-p[:,4],p[:,1:].sum(axis=1)])
    ae=np.column_stack([actual[:,1]+actual[:,2]-actual[:,3]-actual[:,4],actual[:,1:].sum(axis=1)])
    pace_error=pace[:,None]*(pe+ae)/200
    efficiency_error=(p[:,0]+actual[:,0])[:,None]*(pe-ae)/200
    assert np.allclose(q-y,pace_error+efficiency_error)
    conf=np.maximum(reference_prob,1-reference_prob)
    good=(reference_prob>=.5)==(y[:,0]>0)
    # Failure localization, not new selection rules.
    groups={"all":np.ones(len(rows),bool),"reference_60plus_loss":(conf>=.6)&~good,
            "reference_60plus_win":(conf>=.6)&good,"neutral_60plus_loss":mask(rows)&(conf>=.6)&~good,
            "reference_60_to_80":(conf>=.6)&(conf<.8)}
    out={}
    for k,m in groups.items():
        if not m.any():continue
        out[k]={"n":int(m.sum()),"pace_mae":float(abs(pace[m]).mean()),
            "pace_error_abs":abs(pace_error[m]).mean(axis=0).tolist(),
            "efficiency_error_abs":abs(efficiency_error[m]).mean(axis=0).tolist(),
            "score_component_mae":abs(p[m]-actual[m]).mean(axis=0).tolist(),
            "margin_efficiency_dominant":float(np.mean(abs(efficiency_error[m,0])>abs(pace_error[m,0])))}
    return out
def run(rows,boxes,players):
    # Source inconsistencies excluded from ALL arms on the same basis.
    eligible=[]
    for r in rows:
        g=r["game_id"]
        if all(boxes[(g,t)]["score"]>=2*boxes[(g,t)]["fgm"]+boxes[(g,t)]["three"] for t in (r["home_team_id"],r["away_team_id"])):eligible.append(r)
    print("COMPONENT_QA",json.dumps({"games":len(rows),"eligible":len(eligible)}),flush=True)
    tr=[r for r in eligible if r["season"] in (2023,2024)]
    va=[r for r in eligible if r["season"]==2025]
    te=[r for r in eligible if r["season"]==2026]
    cu=[r for r in eligible if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(tr,va,te,cu)))>=200
    assert max(r["tip_utc"] for r in tr)<min(r["tip_utc"] for r in va)
    assert max(r["tip_utc"] for r in va)<min(r["tip_utc"] for r in te)
    assert max(r["tip_utc"] for r in te)<min(r["tip_utc"] for r in cu)
    ext=features(rows,boxes);roster=roster_features(rows,players,ext);graph=schedule_graph_features(rows,boxes,roster)
    dyn,_=state_features(rows,boxes,graph);elo=elo_predict_all(rows)
    base_sd=scales(va,predict(challenger(tr,graph),va,graph))
    component_sd=scales(va,combine(components(fit_components(tr,dyn,boxes),va,dyn)))
    out={"promotion_allowed":False,"note":"Prior-inspected cohorts; decomposition is retrospective, no actual pace used as forecast input.","cohorts":{}}
    for name,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        gm=predict(challenger(fit,graph),ev,graph);gp=direct_predict(direct_model(fit,graph,elo),ev,graph,elo)
        gb=(gp+probabilities(ev,gm,base_sd))/2
        c=components(fit_components(fit,dyn,boxes),ev,dyn);cm=combine(c);cp=probabilities(ev,cm,component_sd)
        p={"incumbent":gb,"component":cp,"component_direct_blend":(cp+gp)/2,"component_half_blend":(cp+gb)/2}
        y=targets(ev)
        res={"scores":{k:scores(ev,q) for k,q in p.items()},"fixed":fixed_comparison(ev,gm,p),
            "score_mae":{"graph":abs(gm-y).mean(axis=0).tolist(),"component":abs(cm-y).mean(axis=0).tolist()},
            "failure_decomposition":audit(ev,c,labels(ev,boxes),gb),
            "paired_brier_ci":{k:day_ci(ev,q,gb,np.ones(len(ev),bool)) for k,q in p.items() if k!="incumbent"}}
        out["cohorts"][name]=res
        print("COMPONENT_RESULT",name,json.dumps({"scores":res["scores"],"mae":res["score_mae"],"failure_decomposition":res["failure_decomposition"],"equal_coverage":res["fixed"]["equal_coverage"],"paired_brier_ci":res["paired_brier_ci"]},sort_keys=True),flush=True)
    return out
def self_test():
    p=np.array([[70.,90.,15.,80.,20.]])
    q=combine(p);assert np.allclose(q,[[3.5,143.5]])
    assert np.allclose(combine(flip_y(p)),q*np.array([-1.,1.]))
    print("PASS exact score reconciliation and neutral symmetry",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box)
    rows,_=build_rows(read_data(a.schedule),t,pl);b,ps=box_data(t,pl)
    r=run(rows,b,ps);Path(a.out).write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
