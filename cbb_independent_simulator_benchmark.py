"""Read-only evaluation harness. The legacy model is imported here ONLY,
after independent predictions have been written. Never feeds them back."""
import argparse,json
from pathlib import Path
import numpy as np
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison,targets,mask
from cbb_dynamic_state_research import scores,day_ci
from cbb_independent_player_simulator import ident
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append",required=True)
    p.add_argument("--independent",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    recorded=json.loads(Path(a.independent).read_text())
    lookup={r["game_id"]:r for r in recorded["forecasts"]}
    assert len(lookup)==len(recorded["forecasts"])
    t=read_data(a.team_box);pl=read_data(a.player_box);rows,_=build_rows(read_data(a.schedule),t,pl);b,ps=box_data(t,pl)
    tr=[r for r in rows if r["season"] in (2023,2024)]
    va=[r for r in rows if r["season"]==2025]
    te=[r for r in rows if r["season"]==2026]
    cu=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    ext=features(rows,b);roster=roster_features(rows,ps,ext);graph=schedule_graph_features(rows,b,roster);elo=elo_predict_all(rows)
    sd=scales(va,predict(challenger(tr,graph),va,graph))
    out={"promotion_allowed":False,"note":"Historical cohorts previously examined. Legacy engine is a separate evaluator, not an input to independent forecasts.","cohorts":{}}
    for label,fit,all_ev in (("2025",tr,va),("2026",tr+va,te),("2027_pre_nov27",tr+va+te,cu)):
        ev=[];q=[]
        for r in all_ev:
            x=lookup.get(ident(r["game_id"]))
            if x is None:continue
            assert (x["home_team_id"],x["away_team_id"])==(ident(r["home_team_id"]),ident(r["away_team_id"]))
            assert np.array_equal([x["actual_margin"],x["actual_total"]],r["y"])
            ev.append(r);q.append(x)
        assert len(ev)>=200
        gm=predict(challenger(fit,graph),ev,graph);gp=direct_predict(direct_model(fit,graph,elo),ev,graph,elo);gb=(gp+probabilities(ev,gm,sd))/2
        ip=np.array([x["p_home"] for x in q]);im=np.array([[x["margin"],x["total"]] for x in q]);y=targets(ev)
        pred={"incumbent":gb,"independent":ip}
        conf=np.maximum(gb,1-gb);high=conf>=.6;wrong=((gb>=.5)!=(y[:,0]>0))&high;good=(ip>=.5)==(y[:,0]>0)
        res={"matched":len(ev),"legacy_eligible":len(all_ev),"independent_total":sum(x["season"]==ev[0]["season"] for x in lookup.values()),
             "scores":{k:scores(ev,v) for k,v in pred.items()},
             "mae":{"legacy":abs(gm-y).mean(axis=0).tolist(),"independent":abs(im-y).mean(axis=0).tolist()},
             "equal_coverage":fixed_comparison(ev,gm,pred)["equal_coverage"],
             "legacy_60plus":{"n":int(high.sum()),"legacy_wrong":int(wrong.sum()),"independent_rescues":int((wrong&good).sum()),"independent_breaks":int((high&~wrong&~good).sum())},
             "ci":{k:day_ci(ev,ip,gb,m) for k,m in (("all",np.ones(len(ev),bool)),("neutral",mask(ev)),("competitive",abs(gm[:,0])<=10),("legacy60plus",high))}}
        out["cohorts"][label]=res;print("INDEPENDENT_PAIRED",label,json.dumps(res,sort_keys=True),flush=True)
    Path(a.out).write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
