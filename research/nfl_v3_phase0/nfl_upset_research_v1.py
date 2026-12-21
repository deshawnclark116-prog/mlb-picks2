"""Independent NFL game-winner research, never a serving model.

Historical nflverse schedules and team weekly stats. Strict prior-date features;
same-day games excluded, no target QB identity or odds as features. Historical
provider data are retrospective, not archived pregame snapshots. Research only.
"""
import argparse, json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss

KEYS = ("margin","off_epa","def_epa","pass_epa","pass_def_epa",
        "giveaways","takeaways","qb_hits","hits_allowed","sacks","sacks_allowed")
BASE = ["neutral","rest_diff"] + [f"season_{k}" for k in KEYS]
EXTRA = [f"{w}_{k}" for w in ("last3","last6","drift") for k in KEYS] + [
    "home_pressure_mismatch","away_pressure_mismatch","home_turnover_mismatch",
    "away_turnover_mismatch","division","home_big_win","away_big_win",
    "home_week","away_week","home_history","away_history"]

def number(x):
    return float(x) if pd.notna(x) else np.nan

def rate(a,b):
    return a/b if pd.notna(a) and pd.notna(b) and b>0 else np.nan

def team_stats(row, opp, margin):
    def get(r,k): return number(r.get(k,np.nan))
    def offense(r):
        return rate(get(r,"passing_epa")+get(r,"rushing_epa"),
                    get(r,"attempts")+get(r,"sacks_suffered")+get(r,"carries"))
    def pe(r): return rate(get(r,"passing_epa"),get(r,"attempts")+get(r,"sacks_suffered"))
    def gv(r): return get(r,"passing_interceptions")+get(r,"fumbles_lost_total")
    return dict(zip(KEYS,[margin,offense(row),offense(opp),pe(row),pe(opp),
        gv(row),gv(opp),get(row,"def_qb_hits"),get(opp,"def_qb_hits"),
        get(row,"def_sacks"),get(row,"sacks_suffered")]))

def average(h,key,n=None):
    vals=[x[key] for x in (h[-n:] if n else h) if pd.notna(x[key])]
    return float(np.mean(vals)) if vals else np.nan

def feature(home,away,row):
    out={"neutral":int(row.location!="Home"),"rest_diff":number(row.home_rest)-number(row.away_rest),
         "division":number(row.div_game),"home_history":len(home),"away_history":len(away)}
    for k in KEYS:
        b=average(home,k)-average(away,k)
        out["season_"+k]=b
        for n in (3,6):
            out[f"last{n}_{k}"]=average(home,k,n)-average(away,k,n)
        out["drift_"+k]=out["last3_"+k]-b
    for name,h,o in [("home",home,away),("away",away,home)]:
        out[name+"_pressure_mismatch"]=average(h,"qb_hits",6)*average(o,"hits_allowed",3)
        out[name+"_turnover_mismatch"]=average(h,"takeaways",6)*average(o,"giveaways",3)
        out[name+"_big_win"]=int(h[-1]["margin"]>=14) if h else np.nan
        out[name+"_week"]=int(row.week)
    return out

def build(games,stats):
    if stats.duplicated(["game_id","team"]).any(): raise ValueError("duplicate game/team stats")
    s={(r.game_id,r.team):r._asdict() for r in stats.itertuples(index=False)}
    history=defaultdict(list); rows=[]
    games=games[games.game_type=="REG"].sort_values(["gameday","game_id"])
    for date, group in games.groupby("gameday",sort=True):
        pending=[]
        for g in group.itertuples(index=False):
            hh=history[(g.season,g.home_team)]; ah=history[(g.season,g.away_team)]
            if min(len(hh),len(ah))>=3:
                row=feature(hh,ah,g)
                row.update(game_id=g.game_id,season=int(g.season),week=int(g.week),date=date,
                    home=g.home_team,away=g.away_team,margin=number(g.home_score)-number(g.away_score),
                    spread=number(g.spread_line))
                rows.append(row)
            if pd.notna(g.home_score) and pd.notna(g.away_score):
                hs=s.get((g.game_id,g.home_team)); aws=s.get((g.game_id,g.away_team))
                if hs is not None and aws is not None:
                    m=float(g.home_score-g.away_score)
                    pending.extend([((g.season,g.home_team),team_stats(hs,aws,m)),
                                    ((g.season,g.away_team),team_stats(aws,hs,-m))])
        # Never expose results of another game on the same calendar day.
        for k,v in pending: history[k].append(v)
    return pd.DataFrame(rows)

def metrics(d,p):
    y=(d.margin>0).astype(int).to_numpy()
    call=(p>=.5).astype(int)
    odds=d.spread.to_numpy()
    dog=(odds!=0)&np.isfinite(odds)&((call==1)!=(odds>0))
    up=(odds!=0)&np.isfinite(odds)&((y==1)!=(odds>0))
    return {"n":len(d),"wins":int((call==y).sum()),"accuracy":round(float((call==y).mean()),5),
      "brier":round(float(brier_score_loss(y,p)),5),"logloss":round(float(log_loss(y,p,labels=[0,1])),5),
      "underdog_calls":int(dog.sum()),"correct_underdog_calls":int((dog&(call==y)).sum()),
      "actual_underdogs_won":int(up.sum()),"upset_recall":round(float((dog&up).sum()/up.sum()),5) if up.sum() else None}

def run(games,stats):
    d=build(games,stats)
    d=d[d.margin.notna() & (d.margin!=0)].copy()
    train=d[d.season<=2023]
    if train.empty: raise ValueError("empty training data")
    y=(train.margin>0).astype(int)
    models={
      "season_logistic":(BASE,make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LogisticRegression(C=.3,max_iter=1000))),
      "rolling_matchup_tree":(BASE+EXTRA,HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=7,min_samples_leaf=70,l2_regularization=5,learning_rate=.05,random_state=7))}
    report={"protocol":"retrospective fixed train through 2023; 2024-25 and 2026 weeks 1-14 separately; exclude ties; no odds inputs",
            "training_games":len(train),"models":{}}
    for name,(cols,model) in models.items():
        model.fit(train[cols],y)
        res={}
        for label,sub in [("2024",d[d.season==2024]),("2025",d[d.season==2025]),
            ("2026_w01_14",d[(d.season==2026)&(d.week<=14)])]:
            if len(sub):res[label]=metrics(sub,model.predict_proba(sub[cols])[:,1])
        report["models"][name]=res
    report["limits"]=["Not a comparison with production player-prop model.","Pregame news, practice, QB injury, coordinator regime and motivation are not in this historical dataset.","Historical line is for retrospective upset labels only; no line timestamp or ROI validation.","Historical stats are not archived as-of snapshots; prior-date guard controls game-result leakage only.","Minimum 3 same-season prior games with stats for both teams; no early-slate coverage claim."]
    return report

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--games",required=True);p.add_argument("--team",nargs="+",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    report=run(pd.read_csv(a.games,low_memory=False),pd.concat([pd.read_csv(x,low_memory=False) for x in a.team],ignore_index=True))
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n");print(json.dumps(report,indent=2))

