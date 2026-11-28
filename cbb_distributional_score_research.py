"""Learn a coherent score distribution from threshold outcomes, not normal
errors around a point forecast. Research only; historical cohorts inspected.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingClassifier
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,matrices,reverse,mask,targets,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison

MARGIN=np.array([-40.5,-30.5,-20.5,-12.5,-6.5,0.,6.5,12.5,20.5,30.5,40.5])
TOTAL=np.array([90.5,105.5,115.5,125.5,135.5,145.5,155.5,165.5,175.5,190.5,210.5])
def inputs(rows,ext,elo):
    return np.column_stack([matrices(rows,ext),[elo[str(r["game_id"])] for r in rows]])
def flip(x):
    return np.column_stack([reverse(x[:,:-1]),1-x[:,-1]])
def expanded(x,cuts):
    n=len(x)
    return np.column_stack([np.repeat(x,len(cuts),axis=0),np.tile(cuts,n)])
def fit_distribution(rows,ext,elo,cuts,kind):
    x=inputs(rows,ext,elo);y=targets(rows)[:,kind];m=mask(rows)
    x=np.concatenate([x,flip(x[m])])
    y=np.concatenate([y,-y[m] if kind==0 else y[m]])
    z=expanded(x,cuts)
    label=(y[:,None]>cuts).ravel()
    # Monotonic in threshold, so probabilities represent one survival curve.
    constraints=np.zeros(z.shape[1],int);constraints[-1]=-1
    return HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=23,min_samples_leaf=200,
        l2_regularization=20.,monotonic_cst=constraints,random_state=31).fit(z,label)
def survival(model,rows,ext,elo,cuts,kind):
    x=inputs(rows,ext,elo);n=len(x);m=mask(rows)
    p=model.predict_proba(expanded(x,cuts))[:,1].reshape(n,-1)
    if m.any():
        q=model.predict_proba(expanded(flip(x[m]),cuts))[:,1].reshape(m.sum(),-1)
        if kind==0:q=1-q[:,::-1]
        p[m]=(p[m]+q)/2
    assert np.all(np.diff(p,axis=1)<=1e-8)
    return p
def median(p,cuts):
    # Fixed outer endpoints are only interpolation boundaries; no claimed
    # tail calibration outside the fitted threshold range.
    lo=cuts[0]-(cuts[1]-cuts[0]);hi=cuts[-1]+(cuts[-1]-cuts[-2])
    xx=np.r_[lo,cuts,hi]
    return np.array([np.interp(.5,np.r_[0.,1-r,1.],xx) for r in p])
def score(p,y):
    return {"n":len(y),"wins":int(((p>=.5)==y).sum()),"accuracy":float(np.mean((p>=.5)==y)),
            "brier":float(np.mean((p-y)**2)),"mean_confidence":float(np.maximum(p,1-p).mean())}
def dist_score(p,y,cuts):
    q=y[:,None]>cuts
    return {"threshold_brier":float(np.mean((p-q)**2)),
            "median_mae":float(np.mean(abs(median(p,cuts)-y))),
            "thresholds":{str(t):float(np.mean((p[:,i]-q[:,i])**2)) for i,t in enumerate(cuts)}}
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
    elo=elo_predict_all(rows)
    sd=scales(va,predict(challenger(tr,graph),va,graph))
    out={"promotion_allowed":False,"note":"Inspected historical cohorts. Threshold probabilities are not bets against actual market lines. No joint distribution assumed.","cohorts":{}}
    for name,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        gm=predict(challenger(fit,graph),ev,graph);gp=direct_predict(direct_model(fit,graph,elo),ev,graph,elo)
        gs=probabilities(ev,gm,sd);gb=(gs+gp)/2
        mp=survival(fit_distribution(fit,graph,elo,MARGIN,0),ev,graph,elo,MARGIN,0)
        tp=survival(fit_distribution(fit,graph,elo,TOTAL,1),ev,graph,elo,TOTAL,1)
        q=mp[:,len(MARGIN)//2];blend=(q+gp)/2
        y=targets(ev);truth=y[:,0]>0
        sigma=np.array([sd[bool(r["neutral_site"])] for r in ev])
        mn=ndtr((gm[:,0,None]-MARGIN)/sigma[:,0,None]);tn=ndtr((gm[:,1,None]-TOTAL)/sigma[:,1,None])
        ps={"incumbent":gb,"graph_direct":gp,"ordinal":q,"ordinal_direct_blend":blend}
        res={"scores":{k:score(p,truth) for k,p in ps.items()},
             "fixed":fixed_comparison(ev,gm,ps),
             "margin_distribution":{"normal":dist_score(mn,y[:,0],MARGIN),"ordinal":dist_score(mp,y[:,0],MARGIN)},
             "total_distribution":{"normal":dist_score(tn,y[:,1],TOTAL),"ordinal":dist_score(tp,y[:,1],TOTAL)}}
        out["cohorts"][name]=res
        print("DISTRIBUTION_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
    return out
def self_test():
    assert np.allclose(MARGIN,-MARGIN[::-1])
    x=np.arange(46.).reshape(2,23)
    assert np.array_equal(expanded(x,np.array([-1.,1.]))[:,:-1],np.repeat(x,2,axis=0))
    assert abs(median(np.array([[.9,.5,.1]]),np.array([-5.,0.,5.]))[0])<1e-8
    print("PASS threshold ordering, margin symmetry and median interpolation",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box)
    rows,_=build_rows(read_data(a.schedule),t,pl);b,ps=box_data(t,pl)
    result=run(rows,b,ps);Path(a.out).write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
