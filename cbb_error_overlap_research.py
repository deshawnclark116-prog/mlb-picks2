"""Chronological error overlap audit and conservative disagreement routing.
Quantifies the unattainable hindsight oracle separately; never uses it as a
forecast. Router is trained only on earlier out-of-season forecasts.
"""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.special import logit
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,mask,targets,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison
from cbb_dynamic_state_research import state_features,scores,day_ci
from cbb_roster_adjusted_priors_research import adaptive
from cbb_possession_decomposition_research import fit_components,components,combine
from cbb_common_opponent_contrast_research import build as local_features

NAMES=("graph","dynamic","adaptive","component","local")
def audit(p,y,m):
    p=p[m];y=y[m]
    if not len(y):return None
    good=(p>=.5)==y[:,None]
    any_correct=good.any(axis=1);all_correct=good.all(axis=1)
    disagreements=(p>=.5).any(axis=1)&~(p>=.5).all(axis=1)
    graph_wrong=~good[:,0]
    overlap={}
    for j,k in enumerate(NAMES):
        overlap[k]={"wins":int(good[:,j].sum()),"rescues_graph":int((graph_wrong&good[:,j]).sum()),
            "breaks_graph":int((~graph_wrong&~good[:,j]).sum()),
            "wrong_together":int((graph_wrong&~good[:,j]).sum())}
    return {"n":len(y),"unanimous_correct":int(all_correct.sum()),"unanimous_wrong":int((~any_correct).sum()),
        "disagreement":int(disagreements.sum()),"graph_wrong":int(graph_wrong.sum()),
        "rescuable_graph_wrong":int((graph_wrong&any_correct).sum()),"oracle_wins_not_achievable":int(any_correct.sum()),
        "model_overlap":overlap}
def router_x(p,rows,margin):
    # Signed log odds and signed deviations; venue and evidence enter only
    # as interactions, so flipping both sides reverses the prediction.
    z=logit(np.clip(p,1e-5,1-1e-5))
    d=z[:,1:]-z[:,:1]
    n=mask(rows).astype(float)
    early=np.array([min(r["home_prior_games"],r["away_prior_games"])<5 for r in rows],float)
    comp=(abs(margin)<=10).astype(float)
    return np.column_stack([z[:,0],d,d*n[:,None],d*early[:,None],d*comp[:,None]])
def routed(p,x,train):
    if not train:return p[:,0].copy()
    xx=np.concatenate([t[0] for t in train]);yy=np.concatenate([t[1] for t in train])
    # Fixed regularization, no cohort tuning. Fit mirror-augmented
    # past forecasts only. A no-disagreement game cannot change winner.
    model=LogisticRegression(C=.15,fit_intercept=False,max_iter=500)
    model.fit(np.vstack([xx,-xx]),np.r_[yy,~yy])
    q=model.predict_proba(x)[:,1]
    disagree=(p>=.5).any(axis=1)&~(p>=.5).all(axis=1)
    return np.where(disagree,q,p[:,0])
def run(rows,boxes,players):
    tr=[r for r in rows if r["season"] in (2023,2024)]
    va=[r for r in rows if r["season"]==2025]
    te=[r for r in rows if r["season"]==2026]
    cu=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(tr,va,te,cu)))>=200
    assert max(r["tip_utc"] for r in tr)<min(r["tip_utc"] for r in va)
    assert max(r["tip_utc"] for r in va)<min(r["tip_utc"] for r in te)
    assert max(r["tip_utc"] for r in te)<min(r["tip_utc"] for r in cu)
    ext=features(rows,boxes);roster=roster_features(rows,players,ext);graph=schedule_graph_features(rows,boxes,roster)
    dyn,_=state_features(rows,boxes,graph);ad,_=adaptive(rows,boxes,players,graph)
    local,cov=local_features(rows,boxes,graph);elo=elo_predict_all(rows)
    configs={"graph":graph,"dynamic":dyn,"adaptive":ad,"local":local}
    sd={k:scales(va,predict(challenger(tr,v),va,v)) for k,v in configs.items()}
    def eligible(rs):
        return [r for r in rs if all(boxes[(r["game_id"],t)]["score"]>=2*boxes[(r["game_id"],t)]["fgm"]+boxes[(r["game_id"],t)]["three"] for t in (r["home_team_id"],r["away_team_id"]))]
    cs=scales(va,combine(components(fit_components(eligible(tr),dyn,boxes),va,dyn)))
    out={"promotion_allowed":False,"note":"Previously inspected historical cohorts; router fit only on earlier forecast cohorts. Oracle is descriptive and not attainable.","cohorts":{}}
    train=[]
    for label,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        ps={};ms={}
        for k,v in configs.items():
            m=predict(challenger(fit,v),ev,v);q=direct_predict(direct_model(fit,v,elo),ev,v,elo)
            ms[k]=m;ps[k]=(q+probabilities(ev,m,sd[k]))/2
        cm=combine(components(fit_components(eligible(fit),dyn,boxes),ev,dyn));cp=probabilities(ev,cm,cs)
        ps["component"]=(cp+ps["graph"])/2
        p=np.column_stack([ps[k] for k in NAMES]);y=targets(ev)[:,0]>0
        x=router_x(p,ev,ms["graph"][:,0])
        q=routed(p,x,train)
        pred={"incumbent":p[:,0],"equal":p.mean(axis=1),"router":q}
        conf=np.maximum(p[:,0],1-p[:,0])
        cohorts={"all":np.ones(len(ev),bool),"competitive":abs(ms["graph"][:,0])<=10,"neutral":mask(ev),"graph60plus":conf>=.6,"graph60to80":(conf>=.6)&(conf<.8)}
        res={"router_prior_forecasts":sum(len(t[1]) for t in train),"overlap":{k:audit(p,y,m) for k,m in cohorts.items()},
             "scores":{k:scores(ev,v) for k,v in pred.items()},"fixed":fixed_comparison(ev,ms["graph"],pred),
             "ci":{k:{j:day_ci(ev,v,p[:,0],m) for j,m in cohorts.items()} for k,v in pred.items() if k!="incumbent"}}
        out["cohorts"][label]=res;print("ERROR_OVERLAP_RESULT",label,json.dumps(res,sort_keys=True),flush=True)
        train.append((x,y))
    return out
def self_test():
    p=np.array([[.7,.8,.9,.6,.7],[.7,.8,.3,.6,.7],[.2,.3,.4,.1,.2]])
    y=np.array([True,False,True]);a=audit(p,y,np.ones(3,bool))
    assert a["unanimous_correct"]==1 and a["unanimous_wrong"]==1 and a["rescuable_graph_wrong"]==1
    rows=[{"neutral_site":True,"home_prior_games":2,"away_prior_games":4}]*3
    x=router_x(p,rows,np.ones(3));assert np.allclose(x,-router_x(1-p,rows,-np.ones(3)))
    q=routed(p,x,[(x,y)]);assert q[0]==p[0,0] and q[2]==p[2,0]
    print("PASS shared-error accounting, no oracle selection, symmetric chronological routing",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box);rows,_=build_rows(read_data(a.schedule),t,pl)
    b,ps=box_data(t,pl);r=run(rows,b,ps);Path(a.out).write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
