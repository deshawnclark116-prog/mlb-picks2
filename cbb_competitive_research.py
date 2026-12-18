#!/usr/bin/env python3
"""Research-only T24 winner contest. Never reads odds or changes forecasts.
Uses fixed chronological stages; results on this retrospectively examined archive are exploratory.
Run against a checkout of cbb-forward-state or its extracted compact JSONL.
"""
import argparse, json, math
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

FEATURE_KEYS = (
    "offensive_points_per_100_possessions_prior",
    "opponent_defensive_points_allowed_per_100_possessions_prior",
    "shooting_efficiency_vs_defensive_allowance_proxy_pct_points",
    "turnover_rate_vs_opponent_forced_rate_pct_points",
    "offensive_rebound_rate_vs_opponent_allowed_pct_points",
    "foul_drawing_rate_vs_opponent_allowed",
    "prior_team_games_this_season", "recent_3_game_raw_net_rating",
)
def dt(s): return datetime.fromisoformat(s.replace("Z","+00:00"))
def day(r): return dt(r["tip"]).astimezone(ZoneInfo("America/New_York")).date().isoformat()
def compact(o, g):
    gi=o["game_intelligence"]
    def side(v):
        return [v.get(k) for k in FEATURE_KEYS]+[
            [[p["athlete_id"],p["minutes_in_last_3_observed_team_games"],p["minutes_share_of_observed_rotation"],p["points_per_observed_appearance"]]
            for p in v.get("top_previous_rotation_players",[])]]
    return dict(id=o["game_id"],sha=o["receipt_sha256"],h=o["home_team_id"],a=o["away_team_id"],
        home=o["home"],away=o["away"],tip=o["tip_utc"],seen=o["first_seen_utc"],version=o["model_version"],
        neutral=o["neutral_site"],p=o["probabilities"]["home_win"],m=o["projected_home_margin"],sd=o["estimated_margin_sd"],
        pace=gi.get("shared_pace_proxy"),hpace=gi.get("home_pace_prior"),apace=gi.get("away_pace_prior"),
        hs=side(gi["home_offense_vs_away_defense"]),as_=side(gi["away_offense_vs_home_defense"]),
        g=[g["graded_at_utc"],g["grade"]["home_score"],g["grade"]["away_score"],g["grade"]["status"]] if g else None)
def load(root):
    if root.is_file():
        rows=[json.loads(s) for s in root.read_text().splitlines()]
    else:
        rows=[]
        for p in sorted((root/"originals/T24").rglob("*.json")):
            o=json.loads(p.read_text())
            gp=root/"grades/T24"/p.relative_to(root/"originals/T24")
            g=json.loads(gp.read_text()) if gp.exists() else None
            if g and g["source_receipt_sha256"]!=o["receipt_sha256"]: raise ValueError(f"receipt mismatch: {p}")
            row=compact(o,g);row["as"]=row.pop("as_");rows.append(row)
    ids=set()
    for r in rows:
        if r["id"] in ids or r["version"]!="CBB_HYBRID_V1" or dt(r["seen"])>=dt(r["tip"]): raise ValueError(f"invalid receipt {r['id']}")
        ids.add(r["id"])
        if r["g"] and (r["g"][3]!="GRADED" or dt(r["g"][0])<=dt(r["tip"]) or r["g"][1]==r["g"][2]): raise ValueError(f"invalid grade {r['id']}")
    return sorted(rows,key=lambda r:(dt(r["seen"]),r["id"]))
def actual(r):return r["g"][1]-r["g"][2]
def competitive(r):return max(r["p"],1-r["p"])<.8
def rotation(s):
    p=s[8]; shares=np.array([float(x[2] or 0) for x in p]); pts=np.array([float(x[3] or 0) for x in p])
    return np.array([shares.sum(),sum(shares**2),sum(pts),max(pts,default=0),sum(shares*pts),len(p)],dtype=float)
def continuity(s,old):
    if old is None:return np.array([0.,0.,0.])
    c={str(x[0]):float(x[2] or 0) for x in s[8]}; p={str(x[0]):float(x[2] or 0) for x in old[8]}
    return np.array([sum(v for k,v in p.items() if k not in c),sum(v for k,v in c.items() if k not in p),
                     sum(abs(c.get(k,0)-p.get(k,0)) for k in c.keys()|p.keys())])
def features(rows):
    # All information, including finals, must have been available BEFORE the particular receipt.
    from scipy.sparse import coo_matrix, eye
    from scipy.sparse.linalg import spsolve
    history=[]; old={}; out={}
    teams=sorted({r[k] for r in rows for k in ("h","a")}); ix={t:i for i,t in enumerate(teams)}; n=len(teams)
    grades=sorted([r for r in rows if r["g"]],key=lambda r:dt(r["g"][0])); j=0
    for seen in sorted({dt(r["seen"]) for r in rows}):
        while j<len(grades) and dt(grades[j]["g"][0])<seen:
            history.append(grades[j]);j+=1
        # Weighted graph: solve opponent-coupled recent rating and residual-rating separately.
        # Residual is against the immutable champion, not a sportsbook.
        rr=[];cc=[];vv=[]; target=[]; residual=[]
        for k,r in enumerate(history):
            age=max(0.,(seen-dt(r["tip"])).total_seconds()/86400)
            w=math.sqrt(2**(-age/10))
            rr.extend([k,k]);cc.extend([ix[r["h"]],ix[r["a"]]]);vv.extend([w,-w])
            target.append(w*(actual(r)-(0 if r["neutral"] else 3)))
            residual.append(w*(actual(r)-r["m"]))
        X=coo_matrix((vv,(rr,cc)),shape=(len(history),n)).tocsr()
        G=X.T@X+4*eye(n,format="csr")
        strength=spsolve(G,X.T@np.asarray(target)); correction=spsolve(G,X.T@np.asarray(residual))
        group=[r for r in rows if dt(r["seen"])==seen]
        for r in group:
            h,a=r["hs"],r["as"]; li=lambda q:np.array([v if v is not None else 0 for v in q[:8]],float)
            hm,am=li(h),li(a); hi,ai=ix[r["h"]],ix[r["a"]]
            court=float(not r["neutral"])
            rating= float(strength[hi]-strength[ai]); res=float(correction[hi]-correction[ai])
            base=np.r_[hm-am, hm+am, r["pace"],r["hpace"]-r["apace"],court]
            players=np.r_[rotation(h)-rotation(a),rotation(h)+rotation(a),continuity(h,old.get(r["h"]))-continuity(a,old.get(r["a"]))]
            out[r["id"]]=dict(base=base,players=players,rating=rating,res=res,margin=r["m"],sd=r["sd"],p=r["p"],court=court)
        # Same capture batch is invisible for previous-rotation comparison.
        for r in group:
            old[r["h"]]=r["hs"];old[r["a"]]=r["as"]
    return out

# Fixed candidates, no parameter sweep on validation/holdout.
CANDIDATES=("champion","prior_close_rule","graph_residual","direct_matchup","direct_player_graph","hybrid_player_graph")
def vector(f,kind):
    if kind=="direct_matchup":return f["base"]
    if kind=="direct_player_graph":return np.r_[f["base"],f["players"],f["rating"],f["res"]]
    if kind=="hybrid_player_graph":return np.r_[f["margin"]/f["sd"],f["base"],f["players"],f["rating"],f["res"]]
    raise ValueError(kind)
def predict(train, evalrows, feats):
    out={k:[] for k in CANDIDATES}
    models={}
    # Train direct winner models exclusively on champion-defined competitive games.
    training=[r for r in train if competitive(r)]
    for k in ("direct_matchup","direct_player_graph","hybrid_player_graph"):
        X=np.array([vector(feats[r["id"]],k) for r in training]);y=np.array([actual(r)>0 for r in training])
        models[k]=make_pipeline(StandardScaler(),LogisticRegression(C=.025,max_iter=1000)).fit(X,y)
    for r in evalrows:
        f=feats[r["id"]];p=r["p"];out["champion"].append(p)
        # Known retired close-game rule: 0.8*margin minus 1.5 home points; nonneutral, mature sample only.
        apply=(not r["neutral"] and min(r["hs"][6],r["as"][6])>=7 and abs(r["m"])<10)
        out["prior_close_rule"].append(float(ndtr((.8*r["m"]-1.5)/r["sd"])) if apply else p)
        out["graph_residual"].append(float(ndtr((r["m"]+f["res"])/r["sd"])) if competitive(r) else p)
        for k,model in models.items():
            # Preserve the strong champion on all games it rated >=80%.
            out[k].append(float(model.predict_proba([vector(f,k)])[0,1]) if competitive(r) else p)
    return {k:np.array(v) for k,v in out.items()}
def selective_graph_probability(r, f):
    """Post-hoc hypothesis frozen for prospective validation, not a proven model."""
    gp=float(ndtr((r["m"]+f["res"])/r["sd"]))
    return gp if competitive(r) and max(gp,1-gp)>=.8 else None

def metrics(p, y):
    p=np.asarray(p); y=np.asarray(y);conf=np.maximum(p,1-p); right=(p>=.5)==y
    return dict(n=len(p),wins=int(right.sum()),acc=float(right.mean()),brier=float(np.mean((p-y)**2)),
                high_n=int((conf>=.8).sum()),high_wins=int((right&(conf>=.8)).sum()))
def run(rows):
    feats=features(rows)
    result={"archive_originals":len(rows),"archive_grades":sum(r["g"] is not None for r in rows),
            "stages":{},"baseline_full":{}}
    allg=[r for r in rows if r["g"]]
    for low,high in [(0.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,1.01)]:
        rr=[r for r in allg if low<=max(r["p"],1-r["p"])<high]
        result["baseline_full"][str(low)]=metrics([r["p"] for r in rr],[actual(r)>0 for r in rr])
    for stage,start,end in [("validation","2026-12-08","2026-12-13"),("holdout","2026-12-13","2026-12-18")]:
        ev=[r for r in allg if start<=day(r)<end]
        cutoff=min(dt(r["seen"]) for r in ev)
        tr=[r for r in allg if dt(r["g"][0])<cutoff and day(r)<start]
        p=predict(tr,ev,feats); y=np.array([actual(r)>0 for r in ev]); m=np.array([competitive(r) for r in ev])
        rec=dict(train=len(tr),train_competitive=sum(map(competitive,tr)),cutoff=cutoff.isoformat(),all={},competitive={})
        for k,pp in p.items():
            rec["all"][k]=metrics(pp,y); rec["competitive"][k]=metrics(pp[m],y[m])
        result["stages"][stage]=rec
    v=result["stages"]["validation"]["competitive"]
    eligible=[k for k in CANDIDATES if k not in ("champion","prior_close_rule") and v[k]["brier"]<v["champion"]["brier"] and v[k]["wins"]>v["champion"]["wins"]]
    result["validation_selected"]=min(eligible,key=lambda k:v[k]["brier"]) if eligible else None
    # Descriptive only: selected after seeing the graph results, NOT independent validation.
    rr=[r for r in allg if "2026-12-08"<=day(r)<"2026-12-18" and selective_graph_probability(r,feats[r["id"]]) is not None]
    result["exploratory_graph_80_subset"]=metrics([selective_graph_probability(r,feats[r["id"]]) for r in rr],[actual(r)>0 for r in rr])
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);p.add_argument("--out",type=Path);args=p.parse_args()
    result=run(load(args.archive));s=json.dumps(result,indent=2)
    if args.out: args.out.write_text(s+"\n")
    print(s)
