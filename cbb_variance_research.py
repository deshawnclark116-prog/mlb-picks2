"""CBB causal variance head around frozen graph-margin first-seen forecasts.
Research only: fit on prior receipt outcomes; no alteration of incumbent means.
"""
import argparse,collections,datetime as dt,json,math,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score

def day(t):return pd.Timestamp(t).date()
def fit_variance(x,resid):
    x=np.asarray(x,float);r=np.asarray(resid,float)
    center=x.mean(axis=0);scale=np.maximum(x.std(axis=0),1e-4)
    z=np.clip((x-center)/scale,-4,4);v=np.column_stack([np.ones(len(z)),z])
    sigma=max(5.,float(np.sqrt(np.mean(r*r))))
    def fun(b):
        logv=v@b;ratio=r*r*np.exp(-logv)
        return .5*np.mean(logv+ratio)+.10*np.sum(b[1:]**2),.5*v.T@(1-ratio)/len(v)+np.r_[0,.20*b[1:]]
    opt=minimize(fun,np.r_[2*math.log(sigma),np.zeros(x.shape[1])],jac=True,method="L-BFGS-B",bounds=[(2*math.log(5),2*math.log(30))]+[(-.5,.5)]*x.shape[1])
    if not opt.success:raise ValueError("variance fit failed")
    return center,scale,opt.x,sigma

def predict_sd(x,fit):
    c,s,b,_=fit
    return float(np.clip(np.exp(.5*(b[0]+np.clip((np.asarray(x)-c)/s,-4,4)@b[1:])),5,30))

def features(h,cutoff):
    r=[x for x in h if x[0]<=cutoff][-12:]
    if not r:return [68.,.35,.08,.18,0.,0.]
    a=np.array([x[1:] for x in r],float)
    return [float(a[:,0].mean()),float(a[:,1].mean()),float(a[:,1].std()),float(a[:,2].mean()),float(a[:,3].mean()),float(len(r))]

def report(rows):
    y=np.array([r["y"] for r in rows]);out={"n":len(rows),"dates":len({r["date"] for r in rows})}
    losses={}
    for key in ("incumbent","constant_sigma","variance"):
        p=np.clip([r[key] for r in rows],1e-6,1-1e-6);ll=-y*np.log(p)-(1-y)*np.log1p(-p)
        losses[key]=ll
        out[key]={"logloss":float(ll.mean()),"brier":float(np.mean((p-y)**2)),"auc":float(roc_auc_score(y,p)) if len(set(y))>1 else None}
    b=collections.defaultdict(lambda:[0.,0])
    for r,d in zip(rows,losses["variance"]-losses["incumbent"]):b[r["date"]][0]+=float(d);b[r["date"]][1]+=1
    a=np.array(list(b.values()));rng=np.random.default_rng(20261231)
    if len(a)>1:
        q=a[rng.integers(len(a),size=(2000,len(a)))].sum(axis=1);out["variance_vs_incumbent_cluster_ci"]=np.quantile(q[:,0]/q[:,1],[.025,.975]).tolist()
    return out
def run(root,schedules,boxes,player_boxes):
    schedule=pd.concat([pd.read_parquet(x) for x in schedules],ignore_index=True)
    schedule["tip"]=pd.to_datetime(schedule["game_date_time"],utc=True,errors="coerce");schedule=schedule.drop_duplicates("game_id",keep="last")
    games={str(r["game_id"]):r for r in schedule.to_dict("records") if pd.notna(r["tip"]) and str(r.get("status_type_completed")).lower()=="true"}
    team_boxes=pd.concat([pd.read_parquet(x) for x in boxes],ignore_index=True)
    players=pd.concat([pd.read_parquet(x) for x in player_boxes],ignore_index=True)
    roster=collections.defaultdict(dict)
    for r in players[["game_id","team_id","athlete_id","minutes"]].itertuples(index=False,name=None):
        try:
            if float(r[3])>0:roster[str(r[0]),str(r[1])][str(r[2])]=float(r[3])
        except (ValueError,TypeError):pass
    hist=collections.defaultdict(list);last={}
    for r in sorted(team_boxes.to_dict("records"),key=lambda r:games.get(str(r["game_id"]),{}).get("tip",pd.Timestamp("1900",tz="UTC"))):
        g=games.get(str(r["game_id"]));tid=str(r["team_id"])
        if g is None:continue
        try:
            fga=float(r["field_goals_attempted"]);fta=float(r["free_throws_attempted"]);oreb=float(r["offensive_rebounds"]);to=float(r["total_turnovers"]);three=float(r["three_point_field_goals_attempted"])
            pace=fga-oreb+to+.475*fta
            if not(35<=pace<=140 and 0<=three<=fga):continue
        except (ValueError,TypeError,KeyError):continue
        rr=roster[str(r["game_id"]),tid];prev=last.get(tid,{})
        continuity=sum(m for pid,m in rr.items() if pid in prev)/sum(rr.values()) if rr else 0.
        hist[tid].append((g["tip"].date(),pace,three/fga,to/pace,continuity));last[tid]=rr
    paths=sorted(Path(root).glob("*.json"));data=[];missing=collections.Counter()
    for path in paths:
        r=json.loads(path.read_text());g=r["game"];gid=str(g["game_id"]);f=games.get(gid)
        if f is None:missing["no_final"]+=1;continue
        stamp=pd.Timestamp(r["captured_utc"]);tip=pd.Timestamp(g["tip_utc"])
        if stamp>=tip or stamp>=f["tip"] or str(f["home_id"])!=str(g["home_team_id"]) or str(f["away_id"])!=str(g["away_team_id"]):missing["identity_or_time"]+=1;continue
        cutoff=stamp.date()-dt.timedelta(days=2)
        h,a=features(hist[str(g["home_team_id"])],cutoff),features(hist[str(g["away_team_id"])],cutoff)
        if min(h[-1],a[-1])<4:missing["short_history"]+=1;continue
        try:
            margin=float(g["score_models"]["graph_margin"]["home_margin"]);p=float(g["models"]["graph_margin"]["p_home_win"]);actual=float(f["home_score"])-float(f["away_score"])
        except (KeyError,ValueError,TypeError):missing["score"]+=1;continue
        if not all(math.isfinite(v) for v in (margin,p,actual)) or not 0<p<1 or actual==0:missing["score"]+=1;continue
        cf=next((f[k] for k in ("conference_game","conference_competition","is_conference_game") if k in f and pd.notna(f[k])),None)
        conf=None if cf is None else str(cf).lower() in ("true","1","1.0")
        x=[(h[j]+a[j])/2 for j in range(6)]+[abs(h[0]-a[0]),abs(margin),float(g.get("neutral_site",False))]
        data.append({"stamp":stamp,"tip":f["tip"],"date":f["tip"].date().isoformat(),"x":x,"mu":margin,"actual":actual,"incumbent":p,"y":int(actual>0),"conference":conf})
    rows=[];last_date=None;fit=None
    for r in sorted(data,key=lambda x:x["stamp"]):
        stamp=r["stamp"].date()
        if stamp!=last_date:
            prior=[s for s in data if s["tip"].date()<=stamp-dt.timedelta(days=2) and s["stamp"].date()<stamp]
            fit=fit_variance([s["x"] for s in prior],[s["actual"]-s["mu"] for s in prior]) if len(prior)>=120 else None;last_date=stamp
        if fit is None:continue
        sd=predict_sd(r["x"],fit);rows.append({**r,"variance":float(ndtr(r["mu"]/sd)),"constant_sigma":float(ndtr(r["mu"]/fit[3]))})
    if not rows:raise ValueError(json.dumps({"error":"no eligible forward diagnostic","source_receipts":len(paths),"matched_with_features":len(data),"exclusions":dict(missing),"completed_schedule":len(games),"teams_with_history":len(hist),"team_box_columns":list(team_boxes.columns),"schedule_columns":list(schedule.columns),"sample_game_keys":list(games)[:5]}))
    comp=[r for r in rows if .5<=max(r["incumbent"],1-r["incumbent"])<=.8]
    conf=[r for r in comp if r["conference"] is True]
    return {"source_receipts":len(paths),"matched_with_features":len(data),"evaluation":len(rows),"excluded":dict(missing),
      "all":report(rows),"competitive":report(comp) if comp else None,"competitive_conference":report(conf) if conf else None,
      "conference_flag_known":sum(r["conference"] is not None for r in rows),"comparator":"v4_fixed_nine/graph_margin",
      "historical_research":True,"promotion_eligible":False,"verified_availability_not_available":True,"margin_unchanged":True}
def main():
    a=argparse.ArgumentParser();a.add_argument("--receipts",required=True);a.add_argument("--schedule",action="append",required=True);a.add_argument("--team-box",action="append",required=True);a.add_argument("--player-box",action="append",required=True);a.add_argument("--out",required=True)
    p=a.parse_args();r=run(p.receipts,p.schedule,p.team_box,p.player_box);Path(p.out).write_text(json.dumps(r,indent=2));print("CBB_VARIANCE_REPLAY",json.dumps(r,sort_keys=True))
if __name__=="__main__":main()
