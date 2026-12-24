"""Read-only reproduction of legacy grader identity guards, and stale/empty-slate diagnosis.
Never compute forecasts, write archive grades, access sportsbook odds, or edit serving code.
"""
import argparse,collections,datetime as dt,hashlib,json,urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd
FAMILIES=("v4_fixed_nine","v5_distinct_score_models","v6_independent_event_models")
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def scalar(x):
    return None if pd.isna(x) else str(x)
def event(row):
    return {k:scalar(row.get(k)) for k in ("game_id","home_id","away_id","home_display_name","away_display_name","home_score","away_score","neutral_site","game_date_time","status_type_completed","status_type_state","status_type_name")}
def normalized(s):
    return s[:-2] if s and s.endswith(".0") and s[:-2].isdigit() else s
def official(gid):
    url="https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/summary?event="+gid
    try:
        with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"CBBReadOnlyReceiptAudit/1.0"}),timeout=15) as resp: raw=json.load(resp)
        h=raw["header"];c=h["competitions"][0]
        return {"event_id":str(h.get("id")),"competition_id":str(c.get("id")),"tip":c.get("date"),"neutral":c.get("neutralSite"),
                "completed":c["status"]["type"]["completed"],"teams":{x["homeAway"]:{"id":str(x["team"]["id"]),"name":x["team"].get("displayName"),"score":x.get("score")} for x in c["competitors"]},
                "source":url,"source_sha256":digest(raw)}
    except Exception as e:return {"source":url,"error":repr(e)}
def main():
    p=argparse.ArgumentParser();p.add_argument("--state",type=Path,required=True);p.add_argument("--schedule",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    df=pd.read_parquet(a.schedule)
    raw={};finals={}
    for x in df.to_dict("records"):
        if not x.get("game_id"):continue
        gid=str(x["game_id"]);raw.setdefault(gid,[]).append(event(x))
        # Reproduce exact legacy finals_from_schedule: completed final only, raw string IDs and last row wins.
        if str(x.get("status_type_completed","")).lower() not in ("true","1"):continue
        finals[gid]=event(x)
    all_conflicts={};families={}
    for family in FAMILIES:
        rows=[];pending=[];bad_hash=[];matches=0
        root=a.state/"cbb_challenger_forward"/family/"receipts"
        for path in sorted(root.glob("*.json")):
            receipt=json.loads(path.read_text());g=receipt["game"];gid=str(g["game_id"])
            if digest({k:v for k,v in receipt.items() if k!="sha256"})!=receipt["sha256"]:bad_hash.append(path.name);continue
            final=finals.get(gid)
            if final is None:pending.append(gid);continue
            old=[str(g["home_team_id"]),str(g["away_team_id"])];new=[final["home_id"],final["away_id"]]
            if old==new:matches+=1;continue
            oldnorm=[normalized(y) for y in old];newnorm=[normalized(y) for y in new]
            reason="format_only" if oldnorm==newnorm else "reversed" if oldnorm==newnorm[::-1] else "different_team_identity"
            match={"family":family,"game_id":gid,"receipt_home":g["home"],"receipt_away":g["away"],
                   "receipt_home_id":old[0],"receipt_away_id":old[1],"receipt_tip_utc":g["tip_utc"],"receipt_neutral":g["neutral_site"],
                   "receipt_sha256":receipt["sha256"],"captured_utc":receipt["captured_utc"],"provider_rows":raw[gid],
                   "legacy_selected_final":final,"reason":reason}
            rows.append(match);all_conflicts[gid]=None
        families[family]={"receipts":matches+len(pending)+len(bad_hash)+len(rows),"strict_matches":matches,"missing_final":pending,"bad_hash":bad_hash,"identity_mismatches":rows,"first_mismatch":rows[0] if rows else None}
    for gid in all_conflicts:all_conflicts[gid]=official(gid)
    # Compare the actual 2-day horizon used by the failed 19:33 UTC champion run.
    t=pd.to_datetime("2026-12-24T19:33:39Z");tips=pd.to_datetime(df["game_date_time"],utc=True,errors="coerce")
    win=df.loc[(tips>t)&(tips<=t+pd.Timedelta(days=2))].copy()
    n=win["game_id"].nunique();known=win.dropna(subset=["home_id","away_id","game_id"])
    known=known[known["home_id"]!=known["away_id"]]
    known=known[~known["status_type_completed"].astype(str).str.lower().isin(("true","1"))]
    latest=df[tips>t].copy();latest["audit_tip"]=tips[tips>t]
    first=latest.sort_values("audit_tip").head(8)
    day=tips.dt.tz_convert("America/New_York").dt.strftime("%Y-%m-%d")
    days={x:int(df.loc[day==x,"game_id"].nunique()) for x in ("2026-12-24","2026-12-25","2026-12-26","2026-12-27","2026-12-28","2026-12-29")}
    res={"schedule_sha256":hashlib.sha256(a.schedule.read_bytes()).hexdigest(),"schedule_rows":len(df),"schedule_completed_ids":len(finals),"families":families,"espn_identity_crosschecks":all_conflicts,
         "empty_slate":{"failed_run_asof":str(t),"horizon_end":str(t+pd.Timedelta(days=2)),"all_schedule_distinct_ids":int(n),"known_team_pending_distinct_ids":int(known["game_id"].nunique()),"raw_rows":[event(x) for x in win.to_dict("records")],"date_counts_eastern":days,"first_games_after_asof":[event(x) for x in first.to_dict("records")]}}
    a.out.write_text(json.dumps(res,sort_keys=True,indent=2,allow_nan=False))
    print("CBB_LEGACY_IDENTITY_AUDIT",json.dumps(res,sort_keys=True,separators=(",",":")))
if __name__=="__main__":main()
