"""Independent NFL receiving workload shadow input health; never create predictions.
V6B baseline snapshots are separately reported: they are NOT the workload
receiving challenger and are NOT sufficient to certify active participation.
"""
import argparse,datetime as dt,hashlib,json,re,urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo
UTC=dt.timezone.utc;ET=ZoneInfo("America/New_York")
URL="https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
ALIASES={"WSH":"WAS","JAC":"JAX","LA":"LAR"}
TEAMS=set("ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LAC LAR LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS".split())
def utc(s):
    val=dt.datetime.fromisoformat(s.replace("Z","+00:00"))
    if val.tzinfo is None:raise ValueError("naive timestamp")
    return val.astimezone(UTC)
def now():return dt.datetime.now(UTC)
def team(s):
    key=ALIASES.get(s,s)
    if key not in TEAMS:raise ValueError("unhandled NFL team abbreviation")
    return key
def events(doc,t):
    if not isinstance(doc.get("events"),list) or not doc.get("leagues"):raise ValueError("invalid schedule payload")
    out=[]
    for e in doc["events"]:
        c,=e["competitions"];st=c["status"]["type"];tip=utc(c["date"])
        if st["state"]!="pre" or any(s in st.get("name","").upper() for s in ("POSTPON","CANCEL","SUSPEND")) or not t<tip<=t+dt.timedelta(hours=36):continue
        season=e.get("season") or doc.get("season");week=e.get("week") or doc.get("week")
        y=int(season["year"]);w=int(week["number"])
        sides={x["homeAway"]:team(x["team"]["abbreviation"]) for x in c["competitors"]}
        if set(sides)!={"home","away"} or len(c["competitors"])!=2 or sides["home"]==sides["away"]:raise ValueError("ambiguous schedule teams")
        gid=f'{y}_{w:02d}_{sides["away"]}_{sides["home"]}'
        if str(e["id"])!=str(c["id"]) or any(x["game_id"]==gid for x in out):raise ValueError("duplicate or conflicting schedule identifier")
        out.append(dict(game_id=gid,provider_event_id=str(e["id"]),kickoff_utc=tip.isoformat(),home=sides["home"],away=sides["away"],season=y,week=w))
    return out
def baseline(root,event):
    path=root/(event["game_id"]+".json")
    if not path.is_file():return dict(status="MISSING_BASELINE")
    raw=path.read_bytes();r=json.loads(raw)
    if r.get("schema")!="NFL_V6B_REAL_PREGAME_FIRSTSEEN_RESEARCH_A" or r.get("game_id")!=event["game_id"]:return dict(status="BASELINE_IDENTITY_MISMATCH")
    if utc(r["kickoff_utc"])!=utc(event["kickoff_utc"]):return dict(status="BASELINE_SCHEDULE_REVISION_REQUIRED")
    if utc(r["source_snapshot_utc"])>=utc(event["kickoff_utc"]):return dict(status="BASELINE_NOT_PREGAME")
    rows=[q for q in r["projections"] if q["market"]=="receiving_yards"]
    if not rows or len({q["player_id"] for q in rows})!=len(rows):return dict(status="BASELINE_NO_UNIQUE_RECEIVING_ROWS")
    return dict(status="BASELINE_PREKICKOFF_EVIDENCE_ONLY",rows=len(rows),sha256=hashlib.sha256(raw).hexdigest(),source_snapshot_utc=r["source_snapshot_utc"],active_certified=r.get("team_roster_active_verified",False),history_publication_verified=r.get("historical_snap_publication_timing_verified",False))
def run(a):
    t=now();end=t+dt.timedelta(hours=36)
    day=t.astimezone(ET).date();last=end.astimezone(ET).date();urls=[URL+"?dates="+(day+dt.timedelta(days=i)).strftime("%Y%m%d")+"&limit=100" for i in range((last-day).days+1)]
    status={"checked_at_utc":t.isoformat(),"window_end_utc":end.isoformat(),"schedule_sources":urls,"status":"BLOCKED_NO_INPUTS","live_receiving_challenger_rows":0,"not_predictions":True,"production_changed":False}
    try:
        upcoming=[];hashes=[]
        for url in urls:
            with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"PropEdgeReceivingShadowReadiness/1.0"}),timeout=25) as r:raw=r.read()
            hashes.append(hashlib.sha256(raw).hexdigest())
            upcoming.extend(events(json.loads(raw),t))
        fetched=now()
        if len({e["game_id"] for e in upcoming})!=len(upcoming):raise ValueError("duplicate schedule across day sources")
        for e in upcoming:
            e["baseline"]=baseline(Path(a.baseline),e)
            e["challenger_state"]="BLOCKED_NO_VERIFIED_LIVE_WORKLOAD_ADAPTER"
            e["promotion_held"]=True
        status.update(schedule_sha256=hashlib.sha256("|".join(hashes).encode()).hexdigest(),schedule_source_sha256=hashes,schedule_retrieved_at_utc=fetched.isoformat(),scheduled_pregame_games=len(upcoming),games=upcoming)
        if not upcoming:status["status"]="NO_36H_PREGAME_WINDOW"
    except Exception as ex:status.update(status="BLOCKED_SOURCE_OR_VALIDATION",error=type(ex).__name__+": "+str(ex)[:400])
    p=Path(a.out);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(status,sort_keys=True)+"\n");print("NFL_RECEIVING_SHADOW_INPUT_GATE",json.dumps(status,sort_keys=True))
    return 0 if status["status"]=="NO_36H_PREGAME_WINDOW" else 2
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--baseline",default="docs/nfl_v6b_firstseen");p.add_argument("--out",required=True);raise SystemExit(run(p.parse_args()))
