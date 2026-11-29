"""Whole-game scenario retrieval from raw NFL plays and weekly player outcomes.
Independent of every existing Prop Edge model. A scenario is a paired historical game,
not independent draws from each player's average. Strictly chronological week-start
features, pre-week role assignment, and actual-dependent scoring only after prediction.
Research: player outcomes conditional on verified historical participation, not bets.
"""
import argparse, json, math, hashlib, sys
from collections import defaultdict, deque
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"nfl_lineup_lab"))
from lineup_evidence import load_depth, before, qb_expected, normalize_roles, kickoff, team as depth_team

MARKETS = {
    "rushing_yards": "rushing_yards", "receiving_yards": "receiving_yards",
    "passing_yards": "passing_yards", "receptions": "receptions",
    "rushing_tds": "rushing_tds", "receiving_tds": "receiving_tds",
    "passing_tds": "passing_tds", "sacks": "def_sacks",
    "interceptions": "def_interceptions", "tackles": "tackles",
    "anytime_touchdowns": "offense_special_tds",
}
STATS = ["plays", "drives", "pass_rate", "pass_epa", "run_epa", "success",
         "explosive", "sack_rate", "turnover", "drive_score", "red_zone",
         "neutral_pass", "start_field", "first_down"]
ROLE_ORDER = ["QB1","RB1","RB2","RB3","WR1","WR2","WR3","WR4","TE1","TE2",
              "DL1","DL2","DL3","DL4","LB1","LB2","LB3","LB4","DB1","DB2","DB3","DB4","DB5"]
POSITION = {"QB":"QB","RB":"RB","FB":"RB","WR":"WR","TE":"TE",
            "DE":"DL","DT":"DL","NT":"DL","DL":"DL","EDGE":"DL",
            "LB":"LB","ILB":"LB","OLB":"LB","MLB":"LB",
            "CB":"DB","DB":"DB","S":"DB","FS":"DB","SS":"DB"}
YARDS = {"rushing_yards","receiving_yards","passing_yards"}
COLS = {"game_id","season","week","season_type","posteam","defteam","drive",
        "play_type","epa","yards_gained","pass_attempt","rush_attempt","qb_dropback",
        "sack","interception","fumble_lost","yardline_100","score_differential",
        "game_seconds_remaining","touchdown","field_goal_result","posteam_score",
        "posteam_score_post","first_down"}

def finite(v):
    try: return math.isfinite(float(v))
    except (TypeError, ValueError): return False

def number(v): return float(v) if finite(v) else np.nan

def team_name(x):
    return {"OAK":"LV","SD":"LAC","STL":"LA","JAC":"JAX","LAR":"LA"}.get(str(x),str(x))

def pbp_units(files):
    units={}
    for f in files:
        df=pd.read_csv(f,usecols=lambda c:c in COLS,low_memory=False)
        required={"game_id","season_type","posteam","defteam","drive","epa","play_type",
                  "pass_attempt","rush_attempt","qb_dropback","yards_gained"}
        if not required.issubset(df.columns): raise ValueError(f"missing required PBP fields {required-set(df.columns)}")
        df=df[df.season_type.eq("REG") & df.posteam.notna() & df.defteam.notna()].copy()
        for c in COLS-set(df.columns): df[c]=np.nan
        for (gid,t),g in df.groupby(["game_id","posteam"],sort=False):
            p=g[g.play_type.isin(["pass","run"])].copy()
            if len(p)<15: continue
            passing=p[p.qb_dropback.fillna(0).eq(1)|p.pass_attempt.fillna(0).eq(1)]
            rushing=p[p.rush_attempt.fillna(0).eq(1)&~p.index.isin(passing.index)]
            dr=g[g.drive.notna()].groupby("drive",sort=False)
            starts=dr.yardline_100.first()
            point_delta=(g.posteam_score_post-g.posteam_score).clip(lower=0)
            scores=point_delta.groupby(g.drive).sum(min_count=1)
            neutral=p[p.score_differential.abs().le(8)&p.game_seconds_remaining.gt(300)]
            rz=p[p.yardline_100.le(20)]
            values=[len(p),len(dr),len(passing)/len(p),passing.epa.mean(),rushing.epa.mean(),
                    p.epa.gt(0).mean(),((p.yards_gained>=20)&p.index.isin(passing.index) |
                    (p.yards_gained>=12)&p.index.isin(rushing.index)).mean(),
                    passing.sack.mean(),(p.interception.fillna(0)+p.fumble_lost.fillna(0)).mean(),
                    scores.gt(0).mean() if scores.notna().any() else np.nan,
                    rz.epa.mean(),neutral.qb_dropback.mean(),starts.mean(),p.first_down.mean()]
            units[(str(gid),team_name(t))]=np.array(values,dtype=float)
    return units

def load_players(files):
    players=defaultdict(list);audit={"source_rows":0,"excluded_identity":0,"excluded_duplicate":0,"excluded_position":0}
    for f in files:
        d=pd.read_csv(f,low_memory=False,dtype={"player_id":str})
        if "team" not in d and "recent_team" in d: d["team"]=d.recent_team
        if "season_type" not in d: raise ValueError("missing season_type")
        d=d[d.season_type.eq("REG")].copy();audit["source_rows"]+=len(d)
        necessary={"player_id","team","position","season","week","carries","targets","attempts"}
        if not necessary.issubset(d.columns):raise ValueError(f"missing player columns {necessary-set(d.columns)}")
        good=d.player_id.notna()&d.team.notna()&d.season.notna()&d.week.notna()
        audit["excluded_identity"]+=int((~good).sum());d=d[good].copy()
        d["team"]=d.team.map(team_name);d["position"]=d.position.map(POSITION)
        good=d.position.notna();audit["excluded_position"]+=int((~good).sum());d=d[good]
        dup=d.duplicated(["season","week","player_id","team"],keep=False)
        audit["excluded_duplicate"]+=int(dup.sum());d=d[~dup].copy()
        if {"def_tackles_solo","def_tackles_with_assist"}.issubset(d.columns):
            d["tackles"]=d.def_tackles_solo+d.def_tackles_with_assist
        else:d["tackles"]=np.nan
        # This is offensive/special-teams TDs only, not QB passing TDs or defensive returns.
        td=["rushing_tds","receiving_tds","special_teams_tds"]
        d["offense_special_tds"]=d[td].sum(axis=1,min_count=3) if set(td).issubset(d.columns) else np.nan
        for c in set(MARKETS.values())|{"carries","targets","attempts","def_sacks","tackles"}:
            if c not in d:d[c]=np.nan
        for r in d.to_dict("records"):
            players[(int(r["season"]),int(r["week"]),r["team"])].append(r)
    return players,audit

def usage(r):
    pos=r["position"]
    def v(k):return number(r.get(k))
    if pos=="QB":return v("attempts")
    if pos=="RB":return v("carries")+v("targets")
    if pos in {"WR","TE"}:return v("targets")
    return v("tackles")

def allowed(pos,m):
    if m in {"sacks","interceptions","tackles"}:return pos in {"DL","LB","DB"}
    if pos in {"DL","LB","DB"}:return False
    if m in {"passing_yards","passing_tds"}:return pos=="QB"
    return True

def role_map(team,latest,hist,season,week,snapshot=None):
    groups=defaultdict(list)
    if snapshot is not None:
        expected_qb,_=qb_expected(snapshot)
        for pid,info in normalize_roles(snapshot).items():
            pos=POSITION.get(info["position"])
            if pos is None:continue
            if pos=="QB" and pid!=expected_qb:continue
            past=list(hist[pid])[-4:]
            u=[usage(x) for x in past if x.get("position")==pos and finite(usage(x))]
            volume=float(np.mean(u)) if u else np.nan
            groups[pos].append((float(info["rank"]),-volume if finite(volume) else 0.,pid,info,past,volume))
        mapped={}
        for pos,group in groups.items():
            for i,(_,__,pid,info,past,volume) in enumerate(sorted(group,key=lambda z:(z[0],z[1],z[2])),1):
                role=f"{pos}{i}"
                if role in ROLE_ORDER:mapped[role]={"id":pid,"u":volume,"pos":pos,"name":info["name"],"past":past,"source":"TIMESTAMPED_DEPTH_EXPECTED_NOT_CONFIRMED"}
        return mapped
    for pid,r in latest.items():
        if r["team"]!=team:continue
        if int(r["season"])==season and week-int(r["week"])>3:continue
        if int(r["season"])<season and not(int(r["season"])==season-1 and week<=3 and int(r["week"])>=14):continue
        past=[x for x in hist[pid] if x["team"]==team][-4:]
        if len(past)<2:continue
        u=[usage(x) for x in past if finite(usage(x))]
        if not u or np.mean(u)<=0:continue
        groups[r["position"]].append((float(np.mean(u)),str(pid),r,past))
    mapped={}
    for pos,group in groups.items():
        for i,(u,pid,r,past) in enumerate(sorted(group,key=lambda x:(-x[0],x[1])),1):
            role=f"{pos}{i}"
            if role in ROLE_ORDER:mapped[role]={"id":pid,"u":u,"pos":pos,"name":r.get("player_display_name",r.get("player_name",pid)),"past":past}
    return mapped

def fingerprint(team,role,team_hist):
    h=team_hist[team]
    if len(h)<4:return None
    recent=list(h)[-8:]
    w=np.exp(np.linspace(-1.1,0,len(recent)))
    # Missing columns remain missing; similarity compares only observed overlapping dimensions.
    x=np.vstack(recent);v=np.nansum(x*w[:,None],axis=0)/np.maximum(np.sum(np.isfinite(x)*w[:,None],axis=0),1e-12)
    v[np.sum(np.isfinite(x),axis=0)==0]=np.nan
    # Role opportunity profile is part of the game-level similarity, never a future lineup.
    return np.r_[v,[role[r]["u"] if r in role else np.nan for r in ROLE_ORDER]]

def weighted_quantile(x,w,q):
    order=np.argsort(x);x=x[order];w=w[order];return float(x[min(len(x)-1,np.searchsorted(np.cumsum(w)/w.sum(),q))])

def summarize_scores(h,a,w):
    diff=h-a;total=h+a
    return {"home_mean":float(w@h),"away_mean":float(w@a),"home_win":float(w@(diff>0)),
            "away_win":float(w@(diff<0)),"tie":float(w@(diff==0)),
            "margin_p10":weighted_quantile(diff,w,.1),"margin_p90":weighted_quantile(diff,w,.9),
            "total_p10":weighted_quantile(total,w,.1),"total_p90":weighted_quantile(total,w,.9)}

def model(schedule,units,players,depth=None,incumbent=None,now=None):
    team_hist=defaultdict(lambda:deque(maxlen=12));hist=defaultdict(lambda:deque(maxlen=8));latest={}
    library=[];team_rows=[];player_rows=[];future=[];unverified=defaultdict(int)
    now=pd.Timestamp.now(tz="UTC") if now is None else now
    old_map={};paired=[];threshold=[];volume=[];role_evidence=defaultdict(int)
    for r in incumbent or []:
        k=(int(r["season"]),int(r["week"]),str(r["player_id"]),team_name(r["team"]),r["market"])
        old_map[k]=r if k not in old_map else None
    grids={"rushing_yards":[25,50,75,100],"receiving_yards":[25,50,75,100],"passing_yards":[150,200,250,300],
           "receptions":[2,4,6,8],"rushing_tds":[1],"receiving_tds":[1],"passing_tds":[1,2,3],
           "anytime_touchdowns":[1],"sacks":[.5,1,2],"tackles":[3,5,7,9],"interceptions":[1]}
    schedule=schedule.sort_values(["season","week","gameday","game_id"])
    for (season,week),batch in schedule.groupby(["season","week"],sort=True):
        season,week=int(season),int(week);pending=[]
        # Compute all preweek contexts and forecasts before ingesting any result in this week.
        for g in batch.to_dict("records"):
            h,a=team_name(g["home_team"]),team_name(g["away_team"]);gid=str(g["game_id"])
            ko=kickoff(g)
            snapshots=[before(depth,depth_team(t),min(ko-pd.Timedelta(minutes=90),now)) if depth and ko is not None else None for t in [h,a]]
            roles=[role_map(t,latest,hist,season,week,snapshots[i]) for i,t in enumerate([h,a])]
            for snap in snapshots:role_evidence["TIMESTAMPED" if snap else "PRIOR_USAGE_ONLY"]+=1
            f1,f2=fingerprint(h,roles[0],team_hist),fingerprint(a,roles[1],team_hist)
            if f1 is None or f2 is None:continue
            f=np.r_[f1,f2,number(g.get("home_rest"))-number(g.get("away_rest")),float(g.get("location")=="Neutral")]
            hs,as_=number(g["home_score"]),number(g["away_score"])
            actual=[{str(r["player_id"]):r for r in players.get((season,week,t),[])} for t in [h,a]]
            # Scenario library stores both scores plus all mapped role outcomes from the same historical game.
            if len(library)>=160:
                L=[x for x in library if x["season"]>=season-4]
                X=np.vstack([x["f"] for x in L]);valid=np.isfinite(X)&np.isfinite(f)
                scale=np.nanstd(X,axis=0);scale=np.where(np.isfinite(scale)&(scale>1e-5),scale,1.)
                delta=np.where(valid,(X-f)/scale,0.)
                dist=np.sum(np.minimum(delta**2,16),axis=1)/np.maximum(valid.sum(axis=1),1)
                dist+=.5*(1-valid.sum(axis=1)/len(f))
                ix=np.argsort(dist,kind="stable")[:min(128,len(L))]
                weights=np.exp(-(dist[ix]-dist[ix].min())/.5);weights/=weights.sum()
                examples=[L[i] for i in ix]
                hh=np.array([x["h"] for x in examples]);aa=np.array([x["a"] for x in examples])
                forecast=summarize_scores(hh,aa,weights)
                baseline=[]
                for t in [h,a]:
                    # baseline points scored from historical actuals, stored in the unit vector.
                    baseline.append(float(np.mean([v[-2] for v in list(team_hist[t])[-5:]])))
                if finite(hs) and finite(as_):
                    y=1. if hs>as_ else 0. if hs<as_ else .5
                    p=forecast["home_win"]+.5*forecast["tie"]
                    team_rows.append({"season":season,"week":week,"game_id":gid,"winner_brier":(p-y)**2,
                        "correct":float((p>=.5)==(hs>as_)) if hs!=as_ else None,
                        "score_mae":(abs(forecast["home_mean"]-hs)+abs(forecast["away_mean"]-as_))/2,
                        "baseline_score_mae":(abs(baseline[0]-hs)+abs(baseline[1]-as_))/2,
                        "baseline_correct":float((baseline[0]>=baseline[1])==(hs>as_)) if hs!=as_ else None})
                row={"game_id":gid,"season":season,"week":week,"home":h,"away":a,"team_distribution":forecast,
                     "scenario_count":len(examples),"player_distributions":[],"availability":"UNVERIFIED_PREWEEK_ROLE_CONDITIONAL"}
                for side in range(2):
                    for role,info in roles[side].items():
                        for m,source in MARKETS.items():
                            if not allowed(info["pos"],m):continue
                            values=[];ww=[]
                            for e,w in zip(examples,weights):
                                v=e["roles"][side].get(role,{}).get(m)
                                if finite(v):values.append(float(v));ww.append(float(w))
                            if len(values)<24:unverified["INSUFFICIENT_SCENARIO_ROLE_OBSERVATIONS"]+=1;continue
                            v=np.array(values);w=np.array(ww);coverage=float(w.sum());w/=coverage
                            effective_n=1/float(w@w)
                            if effective_n<15 or coverage<.35:unverified["LOW_SCENARIO_ROLE_COVERAGE"]+=1;continue
                            p10,mid,p90=[weighted_quantile(v,w,q) for q in [.1,.5,.9]]
                            actual_r=actual[side].get(info["id"],{})
                            av=actual_r.get(source)
                            baseline_vals=[float(r[source]) for r in info["past"][-3:] if finite(r.get(source))]
                            if finite(hs) and finite(as_):
                                if not baseline_vals:unverified["NO_INDEPENDENT_PLAYER_BASELINE"]+=1;continue
                                if not finite(av):unverified["MISSING_VERIFIED_PLAYER_ACTUAL"]+=1;continue
                                val=float(av);base=float(np.median(baseline_vals))
                                player_rows.append({"season":season,"week":week,"market":m,
                                    "model_abs":abs(mid-val),"baseline_abs":abs(base-val),
                                    "baseline_mean_abs":abs(np.mean(baseline_vals)-val),
                                    "coverage80":float(p10<=val<=p90),
                                    "within10":float(abs(mid-val)<=10),
                                    "brier_ge1":(float(w@(v>=1))-float(val>=1))**2})
                                team_id=[h,a][side];old=old_map.get((season,week,info["id"],team_id,m))
                                if old and finite(old.get("median_original")) and finite(old.get("actual")) and float(old["actual"])==val:
                                    paired.append({"season":season,"week":week,"game_id":gid,"player_id":info["id"],"team":team_id,
                                                   "market":m,"actual":val,"model":mid,"incumbent":float(old["median_original"]),
                                                   "model_abs":abs(mid-val),"incumbent_abs":abs(float(old["median_original"])-val)})
                                u=info["u"];high=finite(u) and ((m=="passing_yards" and u>=20) or (m in {"receiving_yards","receptions"} and info["pos"] in {"WR","TE"} and u>=5) or (m=="rushing_yards" and info["pos"]=="RB" and u>=8))
                                if high:volume.append({"season":season,"market":m,"model_abs":abs(mid-val),"baseline_abs":abs(base-val)})
                                for t in grids[m]:
                                    pp=float(w@(v>=t));bp=(sum(x>=t for x in baseline_vals)+1)/(len(baseline_vals)+2);hit=float(val>=t)
                                    threshold.append({"season":season,"market":m,"threshold":t,"bin":min(90,int(pp*10)*10),
                                                      "p":pp,"hit":hit,"brier":(pp-hit)**2,"baseline_brier":(bp-hit)**2})
                            else:
                                unique=np.unique(v)
                                row["player_distributions"].append({"id":info["id"],"player":info["name"],"role":role,"team":[h,a][side],
                                    "market":m,"median":mid,"mean":float(w@v),"p10":p10,"p90":p90,"role_source":info.get("source","PRIOR_USAGE_ONLY"),
                                    "p_at_least_one":float(w@(v>=1)),"role_scenario_coverage":coverage,
                                    "effective_scenario_n":effective_n,
                                    "mass":[[float(z),float(w[v==z].sum())] for z in unique]})
                if not finite(hs) or not finite(as_):
                    score_mass=defaultdict(float)
                    for s1,s2,ww in zip(hh,aa,weights):score_mass[(int(s1),int(s2))]+=float(ww)
                    row["team_distribution"]["joint_score_mass"]=[[s1,s2,p] for (s1,s2),p in sorted(score_mass.items())]
                    future.append(row)
            if finite(hs) and finite(as_):
                mapped=[]
                for side in range(2):
                    z={}
                    for role,info in roles[side].items():
                        r=actual[side].get(info["id"],{})
                        z[role]={m:float(r[source]) for m,source in MARKETS.items() if finite(r.get(source))}
                    mapped.append(z)
                pending.append({"season":season,"f":f,"h":hs,"a":as_,"roles":mapped})
        library.extend(pending)
        for g in batch.to_dict("records"):
            gid=str(g["game_id"]);h,a=team_name(g["home_team"]),team_name(g["away_team"])
            hs,as_=number(g["home_score"]),number(g["away_score"])
            if not finite(hs) or not finite(as_):continue
            H,A=units.get((gid,h)),units.get((gid,a))
            if H is not None and A is not None:
                team_hist[h].append(np.r_[H,A,hs,as_]);team_hist[a].append(np.r_[A,H,as_,hs])
            for t in [h,a]:
                for r in players.get((season,week,t),[]):
                    pid=str(r["player_id"]);hist[pid].append(r);latest[pid]=r
    def aggregate(rows,keys):
        if not rows:return []
        d=pd.DataFrame(rows);return json.loads(d.groupby(keys,dropna=False).agg(n=(d.columns[-1],"size"),**{c:(c,"mean") for c in d.select_dtypes("number").columns if c not in keys and c!="week"}).reset_index().to_json(orient="records"))
    return {"status":"RESEARCH_ONLY_NOT_PROMOTED","architecture":"paired whole-game historical scenarios conditioned on raw play-by-play unit fingerprints and preweek role ranks",
            "team_results":aggregate(team_rows,["season"]),"player_results":aggregate(player_rows,["season","market"]),
            "verified_team_rows":len(team_rows),"verified_player_market_rows":len(player_rows),
            "scenario_library_size":len(library),"unverified":dict(unverified),
            "forecast_unconfirmed":future,"role_evidence":dict(role_evidence),
            "matched_incumbent":aggregate(paired,["market"]),"paired_rows":paired,
            "high_usage":aggregate(volume,["season","market"]),
            "threshold_calibration":aggregate(threshold,["season","market","threshold","bin"])}

def main():
    p=argparse.ArgumentParser();p.add_argument("--schedule",required=True);p.add_argument("--pbp",nargs="+",required=True);p.add_argument("--players",nargs="+",required=True);p.add_argument("--out",required=True);p.add_argument("--depth",nargs="+");p.add_argument("--incumbent");args=p.parse_args()
    schedule=pd.read_csv(args.schedule,low_memory=False)
    schedule=schedule[schedule.game_type.eq("REG")&schedule.season.ge(2021)&schedule.season.le(2026)].copy()
    units=pbp_units(args.pbp);players,audit=load_players(args.players)
    if len(units)<3000 or audit["source_rows"]<40000:raise ValueError("inadequate raw data")
    depth=load_depth(args.depth) if args.depth else None
    incumbent=json.loads(Path(args.incumbent).read_text())["results"] if args.incumbent else None
    result=model(schedule,units,players,depth,incumbent);result["input_audit"]=audit;result["pbp_team_game_rows"]=len(units)
    if result["verified_team_rows"]<500 or result["verified_player_market_rows"]<5000:raise ValueError("inadequate forecast coverage")
    result["source_hashes"]={str(x):hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in [args.schedule,*args.pbp,*args.players,*(args.depth or [])]}
    Path(args.out).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:result[k] for k in ["status","verified_team_rows","verified_player_market_rows","team_results","player_results","input_audit","unverified","role_evidence","matched_incumbent","high_usage"]},indent=2))

if __name__=="__main__":main()
