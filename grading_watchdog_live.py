"""Read-only cross-sport grading artifact checks; no scoring or model writes.
This is a source integrity monitor, not a proof of timely outcome settlement.
The runner persists transitions and delivers issues separately.
"""
import argparse, hashlib, json, subprocess, urllib.request
from pathlib import Path
from datetime import datetime, timezone

def require(ok,msg):
    if not ok: raise ValueError(msg)

def count(v):
    require(type(v) is int and v>=0,"invalid count")
    return v

def read(path): return json.loads(Path(path).read_text())

def remote(path):
    url="https://raw.githubusercontent.com/deshawnclark116-prog/mlb-picks3/main/"+path
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"PropEdge-grading-watchdog"}),timeout=45) as r:
        data=r.read(12_000_001)
    require(len(data)<=12_000_000,"source exceeds configured size")
    return json.loads(data)

def checked(sport, d):
    if sport=="NFL":
        require(d["schema"]=="NFL_NUMERICAL_FIRST_SEEN_FORWARD_GRADE_V1","schema")
        n=count(d["graded_count"]); require(n==len(d["results"]) and n<=count(d["first_seen_count"]),"numeric row count")
        return n,"numerical forecast rows"
    if sport=="Tennis":
        s=d["summary"];n=count(s["total"])
        require(n==len(d["results"]) and n==count(s["hits"])+count(s["misses"])+count(s.get("pushes",0)),"public grade accounting")
        require("moneyline" in d["by_market"] and d["by_market"]["moneyline"]["total"]>0,"moneyline not published")
        require("legacy_migration" in d,"migration receipts not published")
        return n,"public settled/push rows"
    if sport=="CFB":
        n=len(d["evaluations"]); require(n==sum(count(x["graded"]) for x in d["by_market"].values()),"numeric evaluation accounting")
        return n,"numeric evaluation rows (not full archive)"
    if sport=="NBA":
        return count(d["first"]["games_graded"]),"V5 first-seen graded games"
    if sport=="NHL":
        require(d["schema"]=="NHL_V2_PROSPECTIVE_SHOT_PROBABILITY_GRADE_V1","schema")
        n=count(d["verified_milestone_outcomes"])
        require(n+count(d["unverified_milestone_outcomes"])==count(d["original_milestone_predictions"]),"milestone accounting")
        return n,"milestone rows (not independent games)"
    if sport=="Soccer":
        n=count(d["graded"]);require(n+count(d["ungraded"])==count(d["originallyFrozen"]),"match conservation")
        return n,"wide first-seen match grades"
    if sport=="CBB":
        n=count(d["graded"]); require(n>0,"no neutral first-seen grades")
        return n,"neutral first-seen distinct graded game IDs only"
    raise ValueError("unknown sport")

def cbb():
    subprocess.run(["git","fetch","--no-tags","--depth=1","origin","cbb-neutral-forward-state"],check=True,capture_output=True,timeout=90)
    files=subprocess.check_output(["git","ls-tree","-r","--name-only","FETCH_HEAD","neutral_history/grades"],text=True,timeout=30).splitlines()
    ids=[Path(x).stem for x in files if x.endswith(".json")]
    require(len(ids)==len(set(ids)),"duplicate neutral grade IDs")
    return {"graded":len(ids)}

def observe():
    sources={"NFL":lambda:read("docs/nfl_numeric_forward_grade.json"),"CFB":lambda:read("docs/cfb_numeric_forward_grade.json"),
             "Tennis":lambda:read("docs/tennis_record.json"),"NBA":lambda:remote("docs/nba_v5_grades/summary.json"),
             "NHL":lambda:remote("docs/nhl_v2_probability_forward_grade.json"),"Soccer":lambda:remote("docs/soccer_wide/status.json"),"CBB":cbb}
    out={}
    for sport,load in sources.items():
        try:
            d=load();n,unit=checked(sport,d)
            out[sport]={"status":"PASS","count":n,"unit":unit}
        except Exception as e:
            out[sport]={"status":"FAIL","reason":type(e).__name__+": "+str(e)[:250]}
    return out

def transition(previous, observed):
    """Persist status or high-water progress changes; identical samples produce no write.
    Issue delivery is status-transition-only."""
    result={};changes=[]
    for sport,v in sorted(observed.items()):
        old=previous.get(sport,{});status=v["status"]
        if status=="PASS" and old.get("count") is not None and old.get("unit")==v.get("unit") and v["count"]<old["count"]:
            v={**v,"status":"FAIL","reason":"count regressed below last persisted high water"}
        status=v["status"]
        if old.get("status")==status:
            result[sport]=({**old,"count":v["count"],"unit":v["unit"]}
                           if status=="PASS" else old)
            continue
        seq=old.get("seq",0)+1
        result[sport]={"status":status,"seq":seq,"count":v.get("count") if status=="PASS" else old.get("count"),"unit":v.get("unit") if status=="PASS" else old.get("unit")}
        changes.append({"sport":sport,"previous":old.get("status"),"status":status,"seq":seq,"observation":v})
    return result,changes

def main():
    p=argparse.ArgumentParser();p.add_argument("--previous",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    prev=read(a.previous) if a.previous and a.previous.exists() else {}
    obs=observe();state,changes=transition(prev,obs)
    data={"observations":obs,"state":state,"transitions":changes,"scope":"Source artifact contract only; no live grading deadline or independent actual verification."}
    a.out.write_text(json.dumps(data,indent=2)+"\n"); print(json.dumps(data,indent=2))
if __name__=="__main__": main()
