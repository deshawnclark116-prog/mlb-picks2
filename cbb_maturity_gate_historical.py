"""Historical multi-season reconstruction, no prices. Conservative two-day UTC
box-score availability; not exact original production champion or receipt.
Fixed schedule method from recent T24 experiment; no parameter retuning.
"""
import argparse,json
from collections import defaultdict
from datetime import datetime,timedelta,timezone
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import ndtr
from sklearn.ensemble import HistGradientBoostingRegressor
from cbb_human_novelty_audit import ident
from cbb_game_engine_v0 import box_data,game_observation,profile,vector,boolean
from cbb_schedule_strength_research import ratings

def read_season(root,season):
    t=pd.read_parquet(root/f"team_box_{season}.parquet")
    t["game_id"]=t["game_id"].map(ident);t["team_id"]=t["team_id"].map(ident)
    boxes,_=box_data(t)
    sched=pd.read_parquet(root/f"mbb_schedule_{season}.parquet")
    out=[]
    for r in sched.drop_duplicates("game_id",keep="last").to_dict("records"):
        d=pd.to_datetime(r["game_date_time"],utc=True,errors="coerce")
        if pd.isna(d) or not boolean(r.get("status_type_completed")):continue
        h,a,i=ident(r["home_id"]),ident(r["away_id"]),ident(r["game_id"]);hb,ab=boxes.get((i,h)),boxes.get((i,a))
        if not hb or not ab or h==a or hb["score"]==ab["score"] or (hb["score"],ab["score"])!=(r.get("home_score"),r.get("away_score")):continue
        out.append(dict(id=i,h=h,a=a,season=season,tip=d.to_pydatetime().isoformat(),day=d.date(),neutral=boolean(r.get("neutral_site")),hb=hb,ab=ab,margin=hb["score"]-ab["score"]))
    return out

def build(seasons):
    past=defaultdict(list);rows=[]
    for season,gs in sorted(seasons.items()):
        byday=defaultdict(list)
        for g in gs:byday[g["day"]].append(g)
        history=[];pending=[];prior={}
        for d,group in sorted(byday.items()):
            # A day before prediction is omitted in entirety; current-day
            # outcomes and yesterday's outcomes are never used.
            for gd,updates in pending[:]:
                if gd>=d-timedelta(days=1):continue
                for g,r in updates:
                    history.append(r)
                    for t,b,o in [(g["h"],g["hb"],g["ab"]),(g["a"],g["ab"],g["hb"])]:
                        past[t].append(dict(season=season,stats=game_observation(b,o),players={}))
                pending.remove((gd,updates))
            current={}
            for t in {g[k] for g in group for k in ("h","a")}:
                current[t]=profile(past,t,season);v=current[t];prior[t]=(v["ortg"]-v["drtg"],d.isoformat())
            seen=datetime.combine(d,datetime.min.time(),timezone.utc)
            a,c=ratings(history,prior,seen);b,e=ratings(history,prior,seen,True,True)
            updates=[]
            for g in group:
                h,v=g["h"],g["a"];hp,ap=current[h],current[v];x,naive=vector(hp,ap,g["neutral"]);pace=(hp["pace"]+ap["pace"])/2;court=0 if g["neutral"] else 1
                raw=naive[0];adj=(a[h]-a[v])*pace/100+c*court;rob=(b[h]-b[v])*pace/100+e*court
                rows.append(dict(id=g["id"],season=season,day=d.isoformat(),neutral=g["neutral"],y=g["margin"],raw=raw,adjusted=adj,robust=rob,x=x,n_prior=min(hp["n_current"],ap["n_current"])))
                updates.append((g,dict(h=h,a=v,tip=g["tip"],pace=pace,g=[None,g["hb"]["score"],g["ab"]["score"]],neutral=g["neutral"])))
            pending.append((d,updates))
        # flush prior season (all completed results available by next season)
        for gd,updates in pending:
            for g,_ in updates:
                for t,b,o in [(g["h"],g["hb"],g["ab"]),(g["a"],g["ab"],g["hb"])]:
                    past[t].append(dict(season=season,stats=game_observation(b,o),players={}))
    return rows

def evaluate(rows):
    train=[r for r in rows if r["season"]<=2025 and not r["neutral"]]
    X=np.array([r["x"] for r in train]);y=np.array([r["y"]-r["raw"] for r in train])
    model=HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,min_samples_leaf=80,l2_regularization=10.,random_state=17).fit(X,y)
    out={"scope":"historical date-forward reconstruction. Fixed raw-model confidence cohorts, no moneylines, HGB is team-only approximation (no player features / neutral specialist), not exact production. Maturity gate hypothesized after prior season results","train":len(train),"seasons":{}}
    for s in (2026,2027):
        ev=[r for r in rows if r["season"]==s and not r["neutral"] and (s!=2027 or r["day"]<"2026-11-27")]
        y=np.array([r["y"] for r in ev]);raw=np.array([r["raw"] for r in ev]);hgb=raw+model.predict(np.array([r["x"] for r in ev]));adjusted=np.array([r["adjusted"] for r in ev]);robust=np.array([r["robust"] for r in ev])
        p=ndtr(raw/13.034);conf=np.maximum(p,1-p)
        hp=ndtr(hgb/13.034);hc=np.maximum(hp,1-hp);mature=np.array([r["n_prior"]>=5 for r in ev]);eligible=mature&(hc<.8);gate=np.where(eligible,adjusted,hgb)
        report={}
        for label,m in [("all",np.ones(len(ev),bool)),("raw_50_69",conf<.7),("raw_under80",conf<.8),("mature_raw_50_69",(conf<.7)&mature),("baseline_50_69",hc<.7),("baseline_under80",hc<.8),("baseline_80plus",hc>=.8),("eligible_mature",eligible)]:
            if not m.any():continue
            z={};truth=y[m]>0
            for k,v in [("raw",raw),("team_hgb_reconstruction",hgb),("schedule_adjusted",adjusted),("robust_schedule",robust),("maturity_gate",gate)]:
                pr=ndtr(v[m]/13.034);win=(pr>=.5)==truth;orig=(hgb[m]>=0)==truth
                z[k]=dict(n=int(m.sum()),wins=int(win.sum()),accuracy=float(win.mean()),brier=float(np.mean((pr-truth)**2)),mae=float(np.mean(abs(v[m]-y[m]))),fixed_vs_hgb=int((win&~orig).sum()),broken_vs_hgb=int((~win&orig).sum()))
            report[label]=z
        out["seasons"][str(s)]=report
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    seasons={y:read_season(a.data,y) for y in (2024,2025,2026,2027)}
    rows=build(seasons);out=evaluate(rows);out["matched_schedule_box_counts"]={str(y):len(v) for y,v in seasons.items()}
    a.out.write_text(json.dumps(out,indent=2)+"\n")
