"""Read-only comparison of immutable champion receipts and challenger forecasts.
Live ESPN scoreboard finals supplement stale downloaded schedule; no receipt
rewrites. Compare exact original T24 forecasts, not reconstructed incumbent.
"""
import argparse,hashlib,json,math
from collections import Counter,defaultdict
from datetime import datetime,timedelta,timezone
from pathlib import Path
from urllib.request import Request,urlopen
from zoneinfo import ZoneInfo
from cbb_challenger_forward_grade import digest,stamp
from cbb_forward_receipts import finals_from_schedule
import pandas as pd
import numpy as np

def champion_receipts(root):
    out={}
    for path in sorted((root/"T24").glob("**/*.json")):
        r=json.loads(path.read_text())
        if r.get("model_version")!="CBB_HYBRID_V1":continue
        checksum=r["receipt_sha256"]
        assert hashlib.sha256(json.dumps({k:v for k,v in r.items() if k!="receipt_sha256"},sort_keys=True,separators=(",",":")).encode()).hexdigest()==checksum
        assert stamp(r["model_generated_utc"])<=stamp(r["first_seen_utc"])<stamp(r["tip_utc"])
        gid=str(r["game_id"])
        if gid in out:raise ValueError("duplicate champion")
        out[gid]=r
    return out
def challengers(root):
    out={}
    for path in sorted((root/"receipts").glob("*.json")):
        r=json.loads(path.read_text())
        assert digest({k:v for k,v in r.items() if k!="sha256"})==r["sha256"]
        assert stamp(r["data_asof_utc"])<=stamp(r["captured_utc"])<stamp(r["game"]["tip_utc"])
        gid=str(r["game"]["game_id"])
        if gid in out:raise ValueError("duplicate challenger")
        out[gid]=r
    return out
def parse_scoreboard(doc):
    out={}
    for e in doc.get("events",[]):
        if not e.get("status",{}).get("type",{}).get("completed"):continue
        if e["status"]["type"].get("name") not in ("STATUS_FINAL","STATUS_FINAL_OVERTIME"):continue
        games=e.get("competitions",[])
        if len(games)!=1:continue
        c=games[0];teams={t.get("homeAway"):t for t in c.get("competitors",[])}
        if set(teams)!={"home","away"}:continue
        try:
            h,a=teams["home"],teams["away"];hs,as_=int(h["score"]),int(a["score"])
            if hs<0 or as_<0 or hs==as_:continue
            gid=str(e["id"])
            if gid!=str(c["id"]):continue
            out[gid]={"completed":True,"game_id":gid,"home_team_id":str(h["team"]["id"]),
                "away_team_id":str(a["team"]["id"]),"home_score":hs,"away_score":as_,
                "source":"ESPN_LIVE_SCOREBOARD"}
        except (ValueError,KeyError,TypeError):continue
    return out
def live_finals(dates):
    result={};errors=[]
    for day in sorted(dates):
        url="https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard?groups=50&limit=1000&dates="+day
        try:
            with urlopen(Request(url,headers={"User-Agent":"CBBResearch/1.0","Accept":"application/json"}),timeout=30) as f:doc=json.load(f)
            result.update(parse_scoreboard(doc))
        except Exception as e:errors.append({"date":day,"error":type(e).__name__})
    return result,errors
def identity(g):return tuple(str(g[k]) for k in ("game_id","home_team_id","away_team_id"))
def final_key(f):return identity(f)+(float(f["home_score"]),float(f["away_score"]))
def aggregate(rows):
    if not rows:return {}
    names=sorted(rows[0]["models"]);report={}
    for name in names:
        def stats(rs):
            if not rs:return None
            p=np.array([r["models"][name] for r in rs]);y=np.array([r["home_won"] for r in rs])
            return {"n":len(rs),"wins":int(((p>=.5)==y).sum()),"brier":float(np.mean((p-y)**2)),
               "accuracy":float(np.mean((p>=.5)==y)),"mean_confidence":float(np.maximum(p,1-p).mean())}
        report[name]={"all":stats(rows),"60plus":stats([r for r in rows if max(r["models"][name],1-r["models"][name])>=.6])}
    return report
def report(ch,ca,finals):
    rows=[];standalone=[];audit=Counter()
    for gid,c in ch.items():
        g=c["game"];a=ca.get(gid)
        f=finals.get(gid)
        if not f:audit["pending_final"]+=1;continue
        if identity(g)!=identity(f):audit["final_identity_conflict"]+=1;continue
        h,aw=float(f["home_score"]),float(f["away_score"])
        if not math.isfinite(h+aw) or min(h,aw)<0 or h==aw:audit["invalid_final"]+=1;continue
        p={k:float(v["p_home_win"]) for k,v in g["models"].items()}
        standalone.append({"game_id":gid,"home_won":h>aw,"neutral":g["neutral_site"],"models":p.copy()})
        audit["challenger_graded"]+=1
        if a is None:audit["no_champion_receipt"]+=1;continue
        if identity(g)!=identity(a) or stamp(g["tip_utc"])!=stamp(a["tip_utc"]):
            audit["identity_conflict"]+=1;continue
        p["actual_champion_t24"]=float(a["probabilities"]["home_win"])
        if any(not 0<=v<=1 for v in p.values()):raise ValueError("invalid probability")
        rows.append({"game_id":gid,"tip_utc":g["tip_utc"],"home":g["home"],"away":g["away"],
           "home_score":h,"away_score":aw,"home_won":h>aw,"neutral":g["neutral_site"],"models":p,
           "champion_receipt":a["receipt_sha256"],"challenger_receipt":c["sha256"],
           "capture_difference_minutes":(stamp(c["captured_utc"])-stamp(a["first_seen_utc"])).total_seconds()/60,
           "source":f.get("source","ESPN_HOOPR_SCHEDULE")})
        audit["paired_graded"]+=1
    def confidence(r):p=r["models"]["actual_champion_t24"];return max(p,1-p)
    def subset(rows):return {"all":aggregate(rows),"neutral":aggregate([r for r in rows if r["neutral"]]),
        "champion_60_to_80":aggregate([r for r in rows if .6<=confidence(r)<.8]),
        "champion_60plus":aggregate([r for r in rows if confidence(r)>=.6])}
    comparable=[r for r in rows if abs(r["capture_difference_minutes"])<=90]
    return {"audit":dict(audit),"challenger_only":aggregate(standalone),"all_paired":subset(rows),"matched_capture_90min":subset(comparable),
       "games":rows,"note":"Exact original champion T24 vs immutable challenger first capture. Report 90-minute subset separately; no equal information assumption."}
def main():
    p=argparse.ArgumentParser();p.add_argument("--challenger");p.add_argument("--champion");p.add_argument("--schedule");p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args()
    sample={"events":[{"id":"123","status":{"type":{"completed":True,"name":"STATUS_FINAL"}},"competitions":[{"id":"123","competitors":[{"homeAway":"home","team":{"id":"1"},"score":"75"},{"homeAway":"away","team":{"id":"2"},"score":"70"}]}]}]}
    assert parse_scoreboard(sample)["123"]["home_score"]==75
    sample["events"][0]["status"]["type"]["completed"]=False
    assert not parse_scoreboard(sample)
    print("PASS final-only scoreboard parser and identity checks",flush=True)
    if a.self_test:return
    ch=challengers(Path(a.challenger));ca=champion_receipts(Path(a.champion));f=finals_from_schedule(pd.read_parquet(a.schedule))
    now=datetime.now(timezone.utc);est=ZoneInfo("America/New_York")
    dates={stamp(c["game"]["tip_utc"]).astimezone(est).strftime("%Y%m%d") for gid,c in ch.items() if gid not in f and stamp(c["game"]["tip_utc"])<now-timedelta(hours=2)}
    live,errors=live_finals(dates);conflicts=[]
    for gid,v in live.items():
        if gid in f and final_key(v)!=final_key(f[gid]):conflicts.append(gid);f.pop(gid);continue
        f[gid]=v
    result=report(ch,ca,f);result["live_sources"]={"dates":sorted(dates),"finals":len(live),"errors":errors,"conflicts":conflicts}
    result["generated_utc"]=now.isoformat()
    Path(a.out).write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print("EXACT_FORWARD_REPORT",json.dumps({k:v for k,v in result.items() if k!="games"},sort_keys=True),flush=True)
if __name__=="__main__":main()
