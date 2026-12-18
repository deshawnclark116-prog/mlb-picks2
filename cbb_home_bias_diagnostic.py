"""Post-discovery exploratory audit of designated-home skew.
Use only past already graded nonneutral games with original confidence <80%.
No price in candidate inputs; same fixed market cohorts for comparison.
"""
import argparse,json
from pathlib import Path
from math import sqrt
from collections import defaultdict
import numpy as np
from scipy.special import ndtr,ndtri
from cbb_competitive_research import load,dt,day,actual

def predict(rows):
    gs=defaultdict(list)
    for r in rows:gs[dt(r["seen"])].append(r)
    out={}
    for seen,batch in sorted(gs.items()):
        past=[r for r in rows if r["g"] and dt(r["g"][0])<seen and not r["neutral"] and max(r["p"],1-r["p"])<.8]
        w=np.array([2**(-max(0,(seen-dt(r["tip"])).total_seconds()/86400)/14) for r in past])
        residual=np.array([actual(r)-r["m"] for r in past])
        b=float(w@residual/(30+w.sum()))
        for r in batch:
            p=r["p"];q=p if r["neutral"] or max(p,1-p)>=.8 else float(ndtr(ndtri(np.clip(p,1e-6,1-1e-6))+b/r["sd"]))
            out[r["id"]]=dict(p=q,margin_bias=b,training_n=len(past))
    return out

def audit(rows,quotes,rotation):
    bias=predict(rows);results={}
    byid={q["id"]:(q.get("price") or {}).get("phases",{}) for q in quotes}
    for stage,start,end in [("validation","2026-12-08","2026-12-13"),("holdout","2026-12-13","2026-12-18"),("all_after_warmup","2026-12-02","2026-12-18")]:
        results[stage]={}
        for phase in ["open","close"]:
            z=[r for r in rows if r["g"] and start<=day(r)<end and (q:=byid.get(r["id"],{}).get(phase)) and all(-300<=q[k]<=300 for k in ("home","away"))]
            for label,g in [("all",z),("nonneutral",[r for r in z if not r["neutral"]]),("neutral",[r for r in z if r["neutral"]])]:
                if not g:continue
                y=np.array([actual(r)>0 for r in g]);p=np.array([r["p"] for r in g]);q=np.array([bias[r["id"]]["p"] for r in g]);rot=np.array([rotation[r["id"]]["probabilities"]["dynamic_rotation"] for r in g])
                # Direction gate explicitly post-hoc, not a validated candidate.
                away=np.where((p>=.5)&(rot<.5)&np.array([not r["neutral"] for r in g]),rot,p)
                rec=dict(n=len(g),actual_home_wins=int(y.sum()),models={})
                for k,a in [("champion",p),("learned_bias",q),("dynamic_rotation",rot),("away_flip_posthoc",away)]:
                    right=(a>=.5)==y;orig=(p>=.5)==y
                    rec["models"][k]=dict(wins=int(right.sum()),home_picks=int((a>=.5).sum()),brier=float(np.mean((a-y)**2)),fixed=int((right&~orig).sum()),broken=int((~right&orig).sum()))
                results[stage].setdefault(phase,{})[label]=rec
    return dict(scope="post-discovery exploratory results, no deployment; away flip gate selected after seeing these outcomes",stages=results),bias
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--quotes",type=Path,required=True);p.add_argument("--rotation",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    out,_=audit(load(a.archive),json.loads(a.quotes.read_text()),json.loads(a.rotation.read_text())["predictions"])
    a.out.write_text(json.dumps(out,indent=2)+"\n")
