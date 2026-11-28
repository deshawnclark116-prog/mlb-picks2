"""Probe actual pregame roster and injury coverage; not a betting model.
No negative inference from missing names, absent reports, or roster membership.
Retain source URLs, capture timestamps and raw evidence for inspection.
"""
import argparse,json,re,hashlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone,timedelta
from pathlib import Path
from urllib.request import Request,urlopen
import pandas as pd
from cbb_player_availability_research import parse_feed,time

SITE="https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
CORE="https://sports.core.api.espn.com/v2/sports/basketball/leagues/mens-college-basketball"
OFFICIAL={
 "ACC":"https://theacc.com/sports/2025/12/29/availability-reporting-mbb.aspx",
 "Big12":"https://big12sports.com/sports/2026/1/1/MBBreporting.aspx",
 "SEC":"https://www.secsports.com/reports",
 "BigEast_policy":"https://www.bigeast.com/news/2025/12/12/general-big-east-to-provide-public-availability-reports-for-mens-and-womens-basketball.aspx"
}
def fetch(url,expect_json=True):
    now=datetime.now(timezone.utc)
    result={"url":url,"captured_utc":now.isoformat()}
    try:
        with urlopen(Request(url,headers={"User-Agent":"Mozilla/5.0 (CBB coverage research)","Accept":"application/json" if expect_json else "text/html"}),timeout=12) as f:
            data=f.read(5_000_001);result["http_status"]=f.status
        if len(data)>5_000_000:raise ValueError("response too large")
        result["sha256"]=hashlib.sha256(data).hexdigest()
        result["state"]="FETCHED"
        result["body"]=json.loads(data) if expect_json else data.decode("utf-8",errors="replace")
    except Exception as e:result.update(state="UNAVAILABLE",error=type(e).__name__)
    return result
def team_roster(doc,tid):
    if not isinstance(doc,dict):return []
    team=doc.get("team",{})
    if isinstance(team,dict) and team.get("id") is not None and str(team["id"])!=tid:return []
    entries=doc.get("athletes")
    if not isinstance(entries,list):return []
    out={}
    def walk(items):
        for e in items:
            if not isinstance(e,dict):continue
            if isinstance(e.get("items"),list):walk(e["items"])
            elif str(e.get("id","")).isdigit() and (e.get("displayName") or e.get("fullName")):
                out[str(e["id"])]=str(e.get("displayName") or e.get("fullName"))
    walk(entries)
    return [{"id":k,"name":v} for k,v in sorted(out.items())]
def event_roster(doc):
    if not isinstance(doc,dict) or not isinstance(doc.get("entries"),list):return []
    out={}
    for e in doc["entries"]:
        if not isinstance(e,dict):continue
        pid=str(e.get("playerId") or "")
        if not pid.isdigit():continue
        # Preserve source flag, but never equate it with medical clearance.
        out[pid]={"id":pid,"source_active_flag":e.get("active"),"source_starter_flag":e.get("starter")}
    return list(out.values())
def injuries(doc,tid,asof,source):
    if not isinstance(doc,dict) or not isinstance(doc.get("injuries"),list):return [],"UNRECOGNIZED"
    flat=[]
    for e in doc["injuries"]:
        if not isinstance(e,dict):continue
        if isinstance(e.get("injuries"),list):
            parent=str((e.get("team") or {}).get("id") or e.get("id") or "")
            if parent!=tid:continue
            for child in e["injuries"]:
                if isinstance(child,dict):flat.append(dict(child,team={"id":parent}))
        else:
            parent=str((e.get("team") or {}).get("id") or tid)
            if parent==tid:flat.append(dict(e,team={"id":parent}))
    p,_=parse_feed({"injuries":flat},asof)
    return [{"team_id":t,"player_id":pid,**v,"source":source} for (t,pid),v in p.items()], "REPORTED_ENTRIES" if p else "NO_VERIFIED_REPORT"
def no_body(r):return {k:v for k,v in r.items() if k!="body"}
def probe(schedule,players,asof):
    s=schedule.copy()
    s["tip"]=pd.to_datetime(s["game_date_time"],utc=True,errors="coerce")
    s=s[(s.tip>asof)&(s.tip<=asof+timedelta(hours=36))]
    s=s[~s.status_type_completed.astype(str).str.lower().isin(["true","1"])]
    games=[]
    for r in s.drop_duplicates("game_id").to_dict("records"):
        gid,h,a=map(str,(r["game_id"],r["home_id"],r["away_id"]))
        if all(v.isdigit() for v in (gid,h,a)):
            games.append({"game_id":gid,"home_team_id":h,"away_team_id":a,"tip_utc":r["tip"].isoformat()})
    teams=sorted({g[k] for g in games for k in ("home_team_id","away_team_id")})
    jobs={}
    for t in teams:
        jobs["team_roster:"+t]=(SITE+"/teams/"+t+"/roster?season=2027",True)
        jobs["team_injuries:"+t]=(SITE+"/teams/"+t+"/injuries",True)
    for g in games:
        gid=g["game_id"]
        for t in (g["home_team_id"],g["away_team_id"]):
            jobs["event_roster:"+gid+":"+t]=(CORE+"/events/"+gid+"/competitions/"+gid+"/competitors/"+t+"/roster",True)
    for n,u in OFFICIAL.items():jobs["official:"+n]=(u,False)
    def run(item):
        key,(u,js)=item;return key,fetch(u,js)
    with ThreadPoolExecutor(max_workers=6) as ex:raw=dict(ex.map(run,jobs.items()))
    # Compare roster membership against named players from last three completed games.
    completed=schedule.copy()
    completed["tip"]=pd.to_datetime(completed["game_date_time"],utc=True,errors="coerce")
    completed=completed[(completed.tip<asof)&completed.status_type_completed.astype(str).str.lower().isin(["true","1"])]
    p=players.copy();p["team_id"]=p.team_id.astype(str);p["game_id"]=p.game_id.astype(str)
    p["athlete_id"]=p.athlete_id.astype(str);p["minutes"]=pd.to_numeric(p.minutes,errors="coerce").fillna(0)
    player_groups={t:q for t,q in p.groupby("team_id")}
    teamdata={}
    for t in teams:
        rr=raw["team_roster:"+t];ir=raw["team_injuries:"+t]
        roster=team_roster(rr.get("body"),t)
        reports,state=injuries(ir.get("body"),t,time(ir["captured_utc"]),ir["url"])
        recent=completed[(completed.home_id.astype(str)==t)|(completed.away_id.astype(str)==t)].sort_values("tip").tail(3)
        subset=player_groups.get(t,p.iloc[:0]);subset=subset[subset.game_id.isin(recent.game_id.astype(str))]
        top=subset.groupby("athlete_id").minutes.sum().sort_values(ascending=False).head(5)
        ids={r["id"] for r in roster}
        teamdata[t]={"season_roster":roster,"season_roster_source":no_body(rr),
            "injury_source":no_body(ir),"injury_state":state,"reported_injuries":reports,
            "recent_top5":[{"id":pid,"minutes_last3":float(v),"in_season_roster":pid in ids if roster else None} for pid,v in top.items()],
            "confirmed_starting_five":False}
    for g in games:
        gid=g["game_id"];g["sides"]={}
        for t in (g["home_team_id"],g["away_team_id"]):
            rr=raw["event_roster:"+gid+":"+t]
            entries=event_roster(rr.get("body"))
            captured=time(rr["captured_utc"])
            if captured>=time(g["tip_utc"]):entries=[];state="POSTTIP_EXCLUDED"
            else:state="EVENT_ENTRIES_NOT_CONFIRMED_LINEUP" if entries else "NO_EVENT_ROSTER"
            g["sides"][t]={"event_roster":entries,"state":state,"source":no_body(rr)}
    official={}
    for n in OFFICIAL:
        r=raw["official:"+n];html=r.get("body","")
        official[n]={**no_body(r),"iframe_urls":re.findall(r'<iframe[^>]+src=["\']([^"\']+)',html,re.I)[:20],
                     "state":"SOURCE_REACHABLE_NOT_PARSED" if r["state"]=="FETCHED" else r["state"]}
    return {"schema":"cbb_availability_source_probe_v1","research_only":True,"asof_utc":asof.isoformat(),
        "teams":teamdata,"games":games,"official_sources":official,
        "counts":{"games":len(games),"teams":len(teams),"season_rosters":sum(bool(v["season_roster"]) for v in teamdata.values()),
        "team_injury_reports":sum(bool(v["reported_injuries"]) for v in teamdata.values()),
        "reported_players":sum(len(v["reported_injuries"]) for v in teamdata.values()),
        "event_roster_sides":sum(bool(v["event_roster"]) for g in games for v in g["sides"].values()),
        "confirmed_lineups":0}}
def self_test():
    assert team_roster({"team":{"id":"2"},"athletes":[{"items":[{"id":"3","displayName":"Player"}]}]},"2")==[{"id":"3","name":"Player"}]
    assert not team_roster({"team":{"id":"4"},"athletes":[{"id":"3","displayName":"P"}]},"2")
    assert event_roster({"entries":[{"playerId":"3","active":True}]})[0]["source_active_flag"] is True
    now=datetime.now(timezone.utc)
    e={"athlete":{"id":"3","displayName":"P"},"status":"Out","date":now.isoformat()}
    for d in ({"injuries":[e]},{"injuries":[{"id":"2","injuries":[e]}]}):
        p,s=injuries(d,"2",now,"test");assert len(p)==1 and p[0]["status"]=="out"
    assert injuries({"injuries":[]},"2",now,"test")==([],"NO_VERIFIED_REPORT")
    print("PASS source identity, nested injuries, empty report, roster-not-lineup semantics",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--schedule");p.add_argument("--players");p.add_argument("--out");p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    result=probe(pd.read_parquet(a.schedule),pd.read_parquet(a.players),datetime.now(timezone.utc))
    Path(a.out).write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("AVAILABILITY_COVERAGE",json.dumps(result["counts"],sort_keys=True),flush=True)
    print("OFFICIAL_SOURCE_STATES",json.dumps({k:v["state"] for k,v in result["official_sources"].items()}),flush=True)
if __name__=="__main__":main()
