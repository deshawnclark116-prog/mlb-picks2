"""Audit frozen champion and three challenger CBB families. Shadow outputs only."""
import argparse
import collections
import hashlib
import json
import math
import subprocess
import urllib.request
from datetime import datetime,timezone
from pathlib import Path

UTC=timezone.utc
URL="https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/summary?event="
FAMILIES=("v4_fixed_nine","v5_distinct_score_models","v6_independent_event_models")

def stamp(x):
    t=datetime.fromisoformat(str(x).replace("Z","+00:00"))
    if t.tzinfo is None:raise ValueError("missing timezone")
    return t.astimezone(UTC)

def sha(raw):return hashlib.sha256(raw).hexdigest()
def canonical(obj):return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def write(path,obj):
    with path.open("x") as h:json.dump(obj,h,indent=2,sort_keys=True,allow_nan=False)

def commit_proofs(root,folder):
    # A file's introduction commit is stronger than a self-reported timestamp.
    raw=subprocess.check_output(["git","-C",str(root),"log","--format=COMMIT:%H|%cI","--name-only",
                                 "--diff-filter=A","--",folder],text=True)
    out={};commit=None
    for line in raw.splitlines():
        if line.startswith("COMMIT:"):
            h,at=line[7:].split("|");commit={"commit":h,"commit_time_utc":at}
        elif line and commit:out[line]=commit
    return out

def final_source(payload,gid):
    h=payload["header"]; c=h["competitions"][0]
    if str(h["id"])!=gid or str(c["id"])!=gid:raise ValueError("provider event ID mismatch")
    sides={r["homeAway"]:r for r in c["competitors"]}
    if set(sides)!={"home","away"}:raise ValueError("provider home/away mismatch")
    out={"game_id":gid,"tip_utc":c["date"],"neutral_site":c.get("neutralSite") is True,
         "completed":c["status"]["type"]["completed"] is True,
         "home_team_id":str(sides["home"]["team"]["id"]),"away_team_id":str(sides["away"]["team"]["id"])}
    if out["completed"]:
        for side in ("home","away"):
            v=float(sides[side]["score"])
            if not math.isfinite(v) or v<0 or v!=int(v):raise ValueError("invalid final score")
            out[side+"_score"]=int(v)
        if out["home_score"]==out["away_score"]:raise ValueError("tied final")
    return out

def metadata(table):
    rows=collections.defaultdict(list)
    for r in table.to_dict("records"):
        if str(r.get("status_type_completed")).lower() not in ("true","1"):continue
        try:
            gid=str(r["game_id"])
            rows[gid].append({"game_id":gid,"home_team_id":str(r["home_id"]),"away_team_id":str(r["away_id"]),
                 "tip_utc":str(r["game_date_time"]),"neutral_site":str(r.get("neutral_site")).lower() in ("true","1"),
                 "home_score":int(r["home_score"]),"away_score":int(r["away_score"])})
        except (KeyError,ValueError,TypeError):continue
    return rows

def align(game,official,sched):
    original=[str(game["home_team_id"]),str(game["away_team_id"])]
    source=[official["home_team_id"],official["away_team_id"]]
    if str(game["game_id"])!=official["game_id"] or len(set(original))!=2 or set(original)!=set(source):
        raise ValueError("TEAM_ID_MISMATCH")
    original_tip=stamp(game["tip_utc"]); official_tip=stamp(official["tip_utc"])
    delay=(official_tip-original_tip).total_seconds()/60
    # A later same-event tip revision does not move the frozen pregame
    # receipt or permit leakage. Require agreement from the schedule and
    # summary, exact teams and a bounded delay; never repair earlier starts.
    if delay and (delay<0 or delay>180 or not sched):
        raise ValueError("TIP_TIME_MISMATCH")
    if not official["completed"]:return None,None,None
    scores=dict(zip(source,[official["home_score"],official["away_score"]]))
    reverse=original!=source
    if reverse:
        if not game.get("neutral_site") or not official["neutral_site"] or not sched:
            raise ValueError("NEUTRAL_REVERSAL_UNVERIFIED")
        for row in sched:
            rs={row["home_team_id"]:row["home_score"],row["away_team_id"]:row["away_score"]}
            if not row["neutral_site"] or stamp(row["tip_utc"])!=official_tip or rs!=scores:
                raise ValueError("NEUTRAL_REVERSAL_SCHEDULE_DISAGREEMENT")
    # Sportsdataverse is ESPN-derived, not a second independent provider.
    if sched:
        for row in sched:
            rs={row["home_team_id"]:row["home_score"],row["away_team_id"]:row["away_score"]}
            if stamp(row["tip_utc"])!=official_tip or rs!=scores:
                raise ValueError("SOURCE_DISAGREEMENT")
    return (scores[original[0]],scores[original[1]]),reverse,delay

def receipt_grade(row,h,a):
    if "game" in row:
        g=row["game"];probs={n:float(v["p_home_win"]) for n,v in g["models"].items()}
        score=g.get("score_models",{})
    else:
        probs={row["model_version"]:float(row["probabilities"]["home_win"])}
        score={row["model_version"]:{"home_margin":row["projected_home_margin"],"total":row["projected_total"]}}
    result={}
    for n,p in probs.items():
        if not math.isfinite(p) or not 0<=p<=1:raise ValueError("INVALID_PROBABILITY")
        result[n]={"correct":(p>=.5)==(h>a),"brier":(p-float(h>a))**2,"p_home_win":p}
        if n in score:
            result[n]["margin_abs_error"]=abs(float(score[n]["home_margin"])-(h-a))
            result[n]["total_abs_error"]=abs(float(score[n]["total"])-(h+a))
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--champion",type=Path,required=True);ap.add_argument("--challengers",type=Path,required=True);ap.add_argument("--schedule",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=False);rawdir=out/"raw";rawdir.mkdir()
    import pandas as pd
    table=metadata(pd.read_parquet(a.schedule));now=datetime.now(UTC)
    configs=[("champion",a.champion,"cbb_forward/champion_v1/originals","cbb_forward/champion_v1/grades")]
    configs.extend((f,a.challengers,f"cbb_challenger_forward/{f}/receipts",f"cbb_challenger_forward/{f}/grades") for f in FAMILIES)
    statuses=collections.defaultdict(collections.Counter); details=[];manifest=[];cache={};errors={}
    def get(gid):
        if gid not in cache:
            try:
                with urllib.request.urlopen(urllib.request.Request(URL+gid,headers={"User-Agent":"PropEdgeCBBSettlement/1.0"}),timeout=15) as resp:raw=resp.read()
                digest=sha(raw)
                with (rawdir/(gid+".json")).open("xb") as h:h.write(raw)
                cache[gid]=(final_source(json.loads(raw),gid),digest,datetime.now(UTC).isoformat())
            except Exception as exc:cache[gid]=None;errors[gid]=str(exc)
        return cache[gid]
    for family,root,orig,grades in configs:
        proofs=commit_proofs(root,orig)
        for p in sorted((root/orig).rglob("*.json")):
            source=p.read_bytes();relative=str(p.relative_to(root));saved=root/grades/p.relative_to(root/orig)
            manifest.append({"family":family,"path":relative,"sha256":sha(source),"creation":proofs.get(relative),
                             "existing_grade_sha256":sha(saved.read_bytes()) if saved.exists() else None})
            result={"family":family,"source_receipt":relative,"source_sha256":sha(source),"graded_at_utc":now.isoformat()}
            try:
                row=json.loads(source);g=row.get("game") or row;gid=str(g["game_id"]);result["game_id"]=gid
                hkey="sha256" if "game" in row else "receipt_sha256"
                if sha(canonical({k:v for k,v in row.items() if k!=hkey}))!=row[hkey]:raise ValueError("RECEIPT_HASH_MISMATCH")
                if saved.exists():
                    prior=json.loads(saved.read_bytes())
                    if prior.get("source_receipt_sha256",prior.get("receipt_sha256"))!=row[hkey]:raise ValueError("EXISTING_GRADE_RECEIPT_MISMATCH")
                    result["status"]="EXISTING_GRADE_PRESERVED"
                else:
                    created=stamp(row.get("captured_utc") or row["first_seen_utc"]);tip=stamp(g["tip_utc"])
                    proof=proofs.get(relative);result["pregame_proof"]=proof
                    if not proof or not created<=stamp(proof["commit_time_utc"])<tip:
                        result["status"]="UNVERIFIED_PREGAME_TIMESTAMP"
                    elif tip>now:result["status"]="PENDING_START"
                    else:
                        fetched=get(gid)
                        if fetched is None:result["status"]="PROVIDER_SCHEMA_ERROR"
                        else:
                            official,h,at=fetched;result.update(source_sha256_official=h,retrieved_at_utc=at)
                            scores,reverse,delay=align(g,official,table.get(gid,[]))
                            if scores is None:result["status"]="AWAITING_OFFICIAL"
                            else:
                                result.update(status="SINGLE_SOURCE_PROVISIONAL",home_score=scores[0],away_score=scores[1],
                                              neutral_orientation_corrected=reverse,tip_delay_minutes=delay,
                                              original_tip_utc=g["tip_utc"],official_tip_utc=official["tip_utc"],grades=receipt_grade(row,*scores))
            except (KeyError,TypeError,ValueError,OverflowError) as exc:
                reason=str(exc);result["status"]="SOURCE_DISAGREEMENT" if "DISAGREEMENT" in reason else "IDENTITY_UNRESOLVED"
                result["reason"]=reason
            statuses[family][result["status"]]+=1;details.append(result)
    report={"shadow":True,"production_writes":False,"states":{"champion":subprocess.check_output(["git","-C",str(a.champion),"rev-parse","HEAD"],text=True).strip(),
          "challengers":subprocess.check_output(["git","-C",str(a.challengers),"rev-parse","HEAD"],text=True).strip()},
          "schedule_sha256":sha(a.schedule.read_bytes()),"status_by_family":{n:dict(c) for n,c in statuses.items()},
          "new_candidate_grades":sum(x["status"]=="SINGLE_SOURCE_PROVISIONAL" for x in details),
          "verified_neutral_orientation_repairs":sum(x.get("neutral_orientation_corrected") is True for x in details),
          "verified_delayed_tip_repairs":sum(bool(x.get("tip_delay_minutes")) for x in details),
          "unresolved_reasons":dict(collections.Counter(x.get("reason",x["status"]) for x in details if x["status"] in ("IDENTITY_UNRESOLVED","SOURCE_DISAGREEMENT","UNVERIFIED_PREGAME_TIMESTAMP"))),
          "source_errors":errors,"existing_rows_changed":0,"note":"ESPN and sportsdataverse ESPN-derived schedule are one provider; candidate grades are provisional, not independent-source verified."}
    write(out/"manifest.json",manifest);write(out/"grade_candidates.json",details);write(out/"report.json",report)
    print(json.dumps(report,indent=2))
    if report["unresolved_reasons"] or errors:raise SystemExit("Unresolved records see shadow artifact")

if __name__=="__main__":main()
