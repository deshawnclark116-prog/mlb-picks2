"""Timestamped pregame role evidence: not an official active/inactive designation.
Compare expected quarterback role against previous-usage role, independently of model scoring.
"""
import argparse, json
from collections import defaultdict, deque
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

def team(x):
    return {"WSH":"WAS","LAR":"LA","JAC":"JAX","OAK":"LV","SD":"LAC","STL":"LA"}.get(str(x),str(x))

def kickoff(g):
    if pd.isna(g.get("gametime")):return None
    try:return pd.Timestamp(str(g["gameday"])+" "+str(g["gametime"]),tz=ZoneInfo("America/New_York")).tz_convert("UTC")
    except (ValueError,TypeError):return None

def load_depth(paths):
    index={}
    for path in paths:
        d=pd.read_csv(path,usecols=["dt","team","player_name","gsis_id","pos_abb","pos_slot","pos_rank"],dtype={"gsis_id":str},low_memory=False)
        d["time"]=pd.to_datetime(d.dt,format="mixed",utc=True,errors="coerce")
        d=d[d.time.notna() & d.team.notna()].copy();d["team"]=d.team.map(team)
        d["pos_rank"]=pd.to_numeric(d.pos_rank,errors="coerce")
        for (t,tm),z in d.groupby(["team","time"],sort=True):
            # retain complete snapshot including missing GSIS identity for ambiguity detection
            index.setdefault(t,[]).append((tm,z[["gsis_id","player_name","pos_abb","pos_slot","pos_rank"]].to_dict("records")))
    for t in index:index[t].sort(key=lambda x:x[0])
    return index

def before(index,t,cutoff):
    import bisect
    candidates=index.get(t,[])
    if not candidates:return None
    ts=[x[0] for x in candidates]
    i=bisect.bisect_right(ts,cutoff)-1
    if i<0:return None
    tm,rows=candidates[i]
    if cutoff-tm>pd.Timedelta(days=7):return None
    if tm>=cutoff:return None
    return tm,rows

def qb_expected(snapshot):
    if snapshot is None:return None,"NO_TIMESTAMPED_DEPTH_CHART"
    tm,rows=snapshot
    qb=[r for r in rows if r["pos_abb"]=="QB" and r["pos_rank"]==1]
    ids={str(r["gsis_id"]) for r in qb if pd.notna(r["gsis_id"])}
    if len(ids)!=1 or any(pd.isna(r["gsis_id"]) for r in qb):return None,"AMBIGUOUS_OR_UNRESOLVED_QB1"
    return next(iter(ids)),"EXPECTED_QB1_NOT_OFFICIAL_STARTER"

def normalize_roles(snapshot):
    if snapshot is None:return {}
    _,rows=snapshot
    roles={}
    for r in rows:
        if pd.isna(r["gsis_id"]) or pd.isna(r["pos_rank"]):continue
        pid=str(r["gsis_id"]);rank=float(r["pos_rank"])
        if pid not in roles or rank<roles[pid]["rank"]:
            roles[pid]={"rank":rank,"position":str(r["pos_abb"]),"name":str(r["player_name"])}
    return roles

def run(games,depth,players,now=None):
    now=pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    hist=defaultdict(lambda:deque(maxlen=4));latest={};actual=defaultdict(list)
    for r in players.to_dict("records"):
        if pd.isna(r["player_id"]) or pd.isna(r["team"]):continue
        r["team"]=team(r["team"]);actual[(int(r["season"]),int(r["week"]),r["team"])].append(r)
    report=[];by_game={}
    for (season,week),games_week in games.sort_values(["season","week","gameday"]).groupby(["season","week"],sort=True):
        pending=[]
        for g in games_week.to_dict("records"):
            ko=kickoff(g)
            if ko is None:continue
            # For future games never use a depth chart timestamp later than actual capture.
            cutoff=min(ko-pd.Timedelta(minutes=90),now)
            for t in [team(g["home_team"]),team(g["away_team"])]:
                snapshot=before(depth,t,cutoff);qid,status=qb_expected(snapshot)
                candidates=[]
                for pid,r in latest.items():
                    if r["team"]!=t or r["position"]!="QB":continue
                    if int(r["season"])==int(season) and int(week)-int(r["week"])>3:continue
                    if int(r["season"])<int(season) and (int(r["season"])!=int(season)-1 or int(week)>3):continue
                    prev=[x for x in hist[pid] if x["team"]==t and pd.notna(x.get("attempts"))]
                    if prev:candidates.append((float(np.mean([x["attempts"] for x in prev])),pid))
                previous=max(candidates)[1] if candidates else None
                actual_rows=actual.get((int(season),int(week),t),[])
                # Leading passer is an outcome proxy, not official starter truth.
                passing=[r for r in actual_rows if r.get("position")=="QB" and pd.notna(r.get("attempts")) and r["attempts"]>0]
                lead=None
                if passing:
                    passing.sort(key=lambda x:x["attempts"],reverse=True)
                    if len(passing)==1 or passing[0]["attempts"]>passing[1]["attempts"]:lead=str(passing[0]["player_id"])
                complete=pd.notna(g.get("home_score")) and pd.notna(g.get("away_score")) and ko<now
                evidence={"team":t,"cutoff_utc":str(cutoff),"snapshot_utc":str(snapshot[0]) if snapshot else None,
                          "expected_qb_id":qid,"previous_usage_qb_id":previous,"status":status,"depth_roles":normalize_roles(snapshot)}
                by_game.setdefault(str(g["game_id"]),{})[t]=evidence
                if complete and lead is not None:
                    report.append({"season":int(season),"week":int(week),"game_id":g["game_id"],"team":t,"lead_passer":lead,
                                   "chart_qb":qid,"previous_qb":previous,"chart_correct":int(qid==lead) if qid else None,
                                   "previous_correct":int(previous==lead) if previous else None})
                if complete:pending.extend(actual_rows)
        for r in pending:
            pid=str(r["player_id"]);hist[pid].append(r);latest[pid]=r
    d=pd.DataFrame(report);summary=[]
    for year,g in d.groupby("season"):
        paired=g[g.chart_qb.notna()&g.previous_qb.notna()]
        conflict=paired[paired.chart_qb.ne(paired.previous_qb)]
        summary.append({"season":int(year),"observed_leading_passers":len(g),"chart_covered":int(g.chart_qb.notna().sum()),
            "previous_covered":int(g.previous_qb.notna().sum()),"paired_n":len(paired),
            "chart_paired_accuracy":float(paired.chart_correct.mean()) if len(paired) else None,
            "prior_usage_paired_accuracy":float(paired.previous_correct.mean()) if len(paired) else None,
            "conflicting_n":len(conflict),"chart_conflict_correct":int(conflict.chart_correct.sum()),
            "prior_usage_conflict_correct":int(conflict.previous_correct.sum())})
    upcoming={k:v for k,v in by_game.items() if k.startswith("2026_12_")}
    return {"status":"PREGAME_DEPTH_CHART_EXPECTATION_NOT_OFFICIAL_ACTIVE_STATUS","summary":summary,"evidence":by_game,
            "current_week_qb_evidence":{k:{t:{a:z[a] for a in ["expected_qb_id","previous_usage_qb_id","snapshot_utc","status"]} for t,z in v.items()} for k,v in upcoming.items()}}

def main():
    p=argparse.ArgumentParser();p.add_argument("--schedule",required=True);p.add_argument("--depth",nargs="+",required=True);p.add_argument("--players",nargs="+",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    g=pd.read_csv(a.schedule,low_memory=False);g=g[g.game_type.eq("REG")&g.season.ge(2024)&g.season.le(2026)]
    data=[]
    for f in a.players:
        d=pd.read_csv(f,usecols=lambda c:c in {"season","week","season_type","team","recent_team","player_id","position","attempts"},low_memory=False,dtype={"player_id":str})
        if "team" not in d:d["team"]=d.recent_team
        data.append(d[d.season_type.eq("REG")])
    r=run(g,load_depth(a.depth),pd.concat(data,ignore_index=True))
    if sum(x["paired_n"] for x in r["summary"])<200:raise ValueError("insufficient matched depth-chart evidence")
    Path(a.out).write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print("LINEUP_EVIDENCE_JSON "+json.dumps({k:r[k] for k in ["status","summary","current_week_qb_evidence"]}))
if __name__=="__main__":main()
