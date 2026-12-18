"""Fixed chronological retest of existing odds-free research candidates.
Prices choose evaluation cohort only, never training or forecast inputs.
Retrospectively examined archive; no promotion evidence.
"""
import argparse,json
from pathlib import Path
from cbb_competitive_research import load,features,predict,actual,day,dt
from cbb_market_price_probe import implied,result,stats

def audit(rows,quotes):
    price={q["id"]:(q.get("price") or {}).get("phases",{}) for q in quotes}
    allg=[r for r in rows if r["g"]]
    f=features(rows);out={}
    for name,start,end in [("validation","2026-12-08","2026-12-13"),("holdout","2026-12-13","2026-12-18")]:
        ev=[r for r in allg if start<=day(r)<end]
        cutoff=min(dt(r["seen"]) for r in ev)
        tr=[r for r in allg if day(r)<start and dt(r["g"][0])<cutoff]
        predictions=predict(tr,ev,f)
        out[name]={}
        for phase in ("open","close"):
            indices=[i for i,r in enumerate(ev) if (q:=price.get(r["id"],{}).get(phase)) and all(-300<=z<=300 for z in (q["home"],q["away"]))]
            by_model={}
            for model,probs in predictions.items():
                v=[]
                for i in indices:
                    r=ev[i];q=price[r["id"]][phase];p=float(probs[i]);home=p>=.5;od=q["home" if home else "away"];other=q["away" if home else "home"]
                    v.append(dict(win=home==(actual(r)>0),odds=od,p=max(p,1-p),fair=implied(od)/(implied(od)+implied(other))))
                by_model[model]=stats(v)
            market_wins=sum((implied(price[ev[i]["id"]][phase]["home"])>=implied(price[ev[i]["id"]][phase]["away"]))==(actual(ev[i])>0) for i in indices)
            out[name][phase]=dict(n=len(indices),market_favorite_wins=market_wins,candidates=by_model)
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--quotes",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.write_text(json.dumps(audit(load(a.archive),json.loads(a.quotes.read_text())),indent=2)+"\n")
