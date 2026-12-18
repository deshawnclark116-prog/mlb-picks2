"""Research-only maturity-aware combination, immutable T24 archive.
No prices enter prediction. Fixed rules, explored after prior archive results.
"""
import json,argparse,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.special import ndtr,ndtri
from cbb_competitive_research import load,dt,day,actual
from cbb_market_price_probe import implied,stats
def qclip(p):return min(1-1e-6,max(1e-6,float(p)))
def candidates(r,s,d,exposure):
    p=r["p"];g=s["schedule_adjusted"];z=d["dynamic_rotation"]
    mature=min(r["hs"][6],r["as"][6])>=5
    n=min(exposure)
    eligible=mature and max(p,1-p)<.8 and not r["neutral"]
    weight=n/(n+3)
    # Do not replace strong baseline, and do not use a schedule adjustment
    # if no prior graph evidence for either team. Transfer the marginal
    # schedule correction rather than reintroduce the raw team model.
    delta=s["adjusted_margin"]-s["raw_margin"]
    transferred=float(ndtr(ndtri(qclip(p))+weight*delta/r["sd"])) if eligible else p
    # An independently constructed score/rotation model must concur in
    # direction before the graph can override the original winner.
    agree=(g>=.5)==(z>=.5)
    return dict(champion=p,schedule=g,rotation=z,
        mature_schedule=g if eligible else p,
        graph_weighted=(1-weight)*p+weight*g if eligible else p,
        marginal_schedule=transferred,
        mature_consensus=(g+z)/2 if eligible and n>=2 and agree else p)
def forecast(rows,schedule,rotation):
    groups=defaultdict(list);out={}
    for r in rows:groups[dt(r["seen"])].append(r)
    for seen,batch in sorted(groups.items()):
        effective=defaultdict(float);counts=defaultdict(int)
        for r in rows:
            if not r["g"] or dt(r["g"][0])>=seen:continue
            w=2**(-max(0,(seen-dt(r["tip"])).total_seconds()/86400)/21)
            for t in ("h","a"):effective[r[t]]+=w;counts[r[t]]+=1
        for r in batch:
            i=r["id"];e=[effective[r["h"]],effective[r["a"]]]
            out[i]=dict(exposure=e,graph_n=[counts[r["h"]],counts[r["a"]]],season_n=[r["hs"][6],r["as"][6]],probabilities=candidates(r,schedule[i],rotation[i]["probabilities"],e))
    return out
def audit(rows,quotes,forecasts):
    byid={q["id"]:(q.get("price") or {}).get("phases",{}) for q in quotes}
    out={}
    for stage,start,end in [("validation","2026-12-08","2026-12-13"),("holdout","2026-12-13","2026-12-18"),("all_after_warmup","2026-12-02","2026-12-18")]:
        out[stage]={}
        for phase in ("open","close"):
            ev=[r for r in rows if r["g"] and start<=day(r)<end and (q:=byid.get(r["id"],{}).get(phase)) and all(-300<=q[k]<=300 for k in ("home","away"))]
            groups={"all":ev,"50_69":[r for r in ev if max(r["p"],1-r["p"])<.7],
              "mature":[r for r in ev if min(r["hs"][6],r["as"][6])>=5 and not r["neutral"]],
              "graph_2plus":[r for r in ev if min(forecasts[r["id"]]["exposure"])>=2]}
            res={}
            for label,g in groups.items():
                if not g:continue
                z={"n":len(g),"market_favorite_wins":sum((implied(byid[r["id"]][phase]["home"])>=implied(byid[r["id"]][phase]["away"]))==(actual(r)>0) for r in g),"models":{}}
                for model in forecasts[g[0]["id"]]["probabilities"]:
                    v=[];fix=broken=0;hp=0
                    for r in g:
                        p=forecasts[r["id"]]["probabilities"][model];h=p>=.5;hp+=h;y=actual(r)>0;w=h==y;o=(r["p"]>=.5)==y;fix+=w and not o;broken+=o and not w
                        q=byid[r["id"]][phase];od=q["home" if h else "away"];oo=q["away" if h else "home"]
                        v.append(dict(win=w,p=max(p,1-p),odds=od,fair=implied(od)/(implied(od)+implied(oo))))
                    z["models"][model]=dict(stats(v),fixed=fix,broken=broken,home_picks=hp)
                res[label]=z
            out[stage][phase]=res
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--quotes",type=Path,required=True);p.add_argument("--schedule",type=Path,required=True);p.add_argument("--rotation",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--forecasts",type=Path,required=True);a=p.parse_args()
    rows=load(a.archive);f=forecast(rows,json.loads(a.schedule.read_text()),json.loads(a.rotation.read_text())["predictions"])
    d=dict(scope="Exploratory maturity and graph-exposure gates; prior archive inspected; not independent prospective proof",stages=audit(rows,json.loads(a.quotes.read_text()),f))
    a.out.write_text(json.dumps(d,separators=(',',':'))+"\n");a.forecasts.write_text(json.dumps(f,separators=(',',':'))+"\n")
