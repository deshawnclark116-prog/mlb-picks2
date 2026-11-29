"""Competitive-game specialization using only pregame rating gaps.
No selection on actual final margin. No model promotion from inspected seasons.
"""
import argparse,json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,mask,targets,reverse,matrices,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison
from cbb_dynamic_state_research import state_features,scores,day_ci
from cbb_roster_adjusted_priors_research import adaptive

def weights(p,neutral,kind):
    # Pregame Elo only; an upset or close final cannot determine its weight.
    gap=abs(np.asarray(p)-.5)
    competitive=.15+.85*np.exp(-(gap/.18)**2)
    return competitive if kind=="competitive" else competitive*(.25+.75*np.asarray(neutral,float))

def specialist(train,ext,elo,kind):
    ep=np.array([elo[str(r["game_id"])] for r in train])
    x=np.column_stack([matrices(train,ext),ep]);y=targets(train)[:,0]>0;m=mask(train)
    w=weights(ep,m,kind);rev=np.column_stack([reverse(x[m,:-1]),1-x[m,-1]])
    return HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,min_samples_leaf=100,
        l2_regularization=20.,random_state=31).fit(
        np.concatenate([x,rev]),np.concatenate([y,~y[m]]),sample_weight=np.r_[w,w[m]])

def gate(p,neutral,kind):
    # Smooth fixed routing rather than selecting the strongest branch after results.
    c=np.exp(-((np.asarray(p)-.5)/.18)**2)
    return c if kind=="competitive" else c*np.asarray(neutral,float)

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
    elo=elo_predict_all(rows)
    configs={"graph":graph,"dynamic":dyn,"adaptive":ad}
    sd={k:scales(va,predict(challenger(tr,v),va,v)) for k,v in configs.items()}
    out={"promotion_allowed":False,"note":"Inspected historical cohorts. Fixed soft weights and routing based exclusively on pregame Elo and venue.","cohorts":{}}
    for name,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        p={};ms={};direct={}
        for k,v in configs.items():
            m=predict(challenger(fit,v),ev,v);q=direct_predict(direct_model(fit,v,elo),ev,v,elo)
            ms[k]=m;direct[k]=q;p[k+"_blend"]=(q+probabilities(ev,m,sd[k]))/2
        ep=np.array([elo[str(r["game_id"])] for r in ev]);n=mask(ev)
        p["incumbent"]=p["graph_blend"]
        for k,v in configs.items():
            for kind in ("competitive","neutral"):
                q=direct_predict(specialist(fit,v,elo,kind),ev,v,elo)
                w=gate(ep,n,kind)
                # Preserve normal expert outside specialty; independent score head unchanged.
                p[k+"_"+kind+"_routed"]=p[k+"_blend"]+.5*w*(q-direct[k])
        y=targets(ev)[:,0]>0
        competitive=np.abs(ms["graph"][:,0])<=10
        fixed=fixed_comparison(ev,ms["graph"],p)
        res={"scores":{k:scores(ev,q) for k,q in p.items()},
             "fixed":fixed,
             "paired_brier_ci":{k:{label:day_ci(ev,q,p["graph_blend"],m) for label,m in
                (("all",np.ones(len(ev),bool)),("competitive",competitive),("neutral",n))}
                for k,q in p.items() if k!="incumbent"},
             "training_weight_mean":{k:float(weights([elo[str(r["game_id"])] for r in fit],mask(fit),k).mean()) for k in ("competitive","neutral")}}
        out["cohorts"][name]=res
        print("COMPETITIVE_RESULT",name,json.dumps({"scores":res["scores"],"equal_coverage":fixed["equal_coverage"],"moderate":fixed["incumbent_60_to_80"],"paired_brier_ci":res["paired_brier_ci"]},sort_keys=True),flush=True)
    return out
def self_test():
    p=np.array([.1,.3,.5,.7,.9]);n=np.array([False,True,True,True,False])
    for k in ("competitive","neutral"):
        assert np.allclose(weights(p,n,k),weights(1-p,n,k))
        assert np.allclose(gate(p,n,k),gate(1-p,n,k))
        assert weights(p,n,k)[2]>weights(p,n,k)[0]
    assert gate(p,n,"neutral")[0]==0.
    print("PASS symmetric pregame-only specialization weights and routing",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box)
    rows,_=build_rows(read_data(a.schedule),t,pl);b,ps=box_data(t,pl)
    r=run(rows,b,ps);Path(a.out).write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
