"""Prequential shared-opponent matchup test. No book prices in prediction."""
import argparse,json,math
from pathlib import Path
from collections import defaultdict
from cbb_competitive_research import load,dt,day,actual
from cbb_market_price_probe import implied,stats
from scipy.special import ndtr
def forecast(rows):
    g=defaultdict(list)
    for r in rows:g[dt(r["seen"])].append(r)
    out={}
    for seen,rs in sorted(g.items()):
        edges=defaultdict(lambda:defaultdict(list))
        for r in rows:
            if not r["g"] or dt(r["g"][0])>=seen:continue
            age=max(0,(seen-dt(r["tip"])).total_seconds()/86400);w=2**(-age/21)
            pace=float(r["pace"] or 68.5);m=(actual(r)-(0 if r["neutral"] else 3.5))*100/pace
            edges[r["h"]][r["a"]].append((m,w));edges[r["a"]][r["h"]].append((-m,w))
        for r in rs:
            h,a=r["h"],r["a"];hs,as_=edges[h],edges[a];common=(hs.keys()&as_.keys())-{h,a};est=[]
            for t in common:
                x,y=hs[t],as_[t];wx=sum(w for _,w in x);wy=sum(w for _,w in y)
                d=sum(v*w for v,w in x)/wx-sum(v*w for v,w in y)/wy
                est.append((d,2*wx*wy/(wx+wy)))
            weight=sum(w for _,w in est)
            p=r["p"]
            if weight:
                raw=sum(d*w for d,w in est)/weight*(r["pace"] or 68.5)/100+(0 if r["neutral"] else 3.5)
                candidate=float(ndtr(raw/13.034))
                blended=(p*2+weight*candidate)/(2+weight)
            else:raw=None;candidate=blended=p
            out[r["id"]]=dict(common=len(common),effective_weight=weight,raw_margin=raw,raw_prob=candidate,blended_prob=blended)
    return out
def audit(rows,quotes,f):
    byid={q["id"]:(q.get("price") or {}).get("phases",{}) for q in quotes};out={}
    for stage,start,end in [("validation","2026-12-08","2026-12-13"),("holdout","2026-12-13","2026-12-18"),("all_after_warmup","2026-12-02","2026-12-18")]:
        out[stage]={}
        for phase in ("open","close"):
            ev=[r for r in rows if r["g"] and start<=day(r)<end and (q:=byid.get(r["id"],{}).get(phase)) and all(-300<=q[k]<=300 for k in ("home","away"))]
            groups={"all":ev,"common_1plus":[r for r in ev if f[r["id"]]["common"]>=1],"common_2plus":[r for r in ev if f[r["id"]]["common"]>=2]};z={}
            for k,g in groups.items():
                if not g:z[k]={"n":0};continue
                v={};os=0
                for model in ("champion","raw_prob","blended_prob"):
                    calc=[]
                    for r in g:
                        p=r["p"] if model=="champion" else f[r["id"]][model];h=p>=.5;y=actual(r)>0;q=byid[r["id"]][phase];od=q["home" if h else "away"];oo=q["away" if h else "home"]
                        calc.append(dict(win=h==y,p=max(p,1-p),odds=od,fair=implied(od)/(implied(od)+implied(oo))))
                    v[model]=stats(calc)
                z[k]=dict(n=len(g),models=v)
            out[stage][phase]=z
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--quotes",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();r=load(a.archive);f=forecast(r);a.out.write_text(json.dumps(dict(scope="Sparse exact-receipt common-opponent diagnostic, not enough for model promotion",stages=audit(r,json.loads(a.quotes.read_text()),f)),separators=(',',':'))+"\n")
