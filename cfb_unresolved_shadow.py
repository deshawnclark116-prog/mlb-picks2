"""Diagnose raw unmatched CFB ledger rows against independent postgame evidence.
Never generate a forecast or change a production grade. Not a canonical backfill.
"""
import argparse
import collections
import concurrent.futures
import datetime as dt
import hashlib
import json
import re
import urllib.request
from pathlib import Path

BASE="https://site.api.espn.com/apis/site/v2/sports/football/college-football/summary?event="
UTC=dt.timezone.utc
KEYS=("season","week","market","player_id","team","opponent","pick","logged_at")

def key(row):return tuple(str(row.get(k)) for k in KEYS)
def sha(data):return hashlib.sha256(data).hexdigest()
def stamp(s):
    t=dt.datetime.fromisoformat(str(s).replace("Z","+00:00"))
    if t.tzinfo is None:raise ValueError("missing timezone")
    return t.astimezone(UTC)

def identity(row,header):
    game=header["competitions"][0];gid=str(row["game_id"])
    if str(header["id"])!=gid or str(game["id"])!=gid:return "EVENT_ID_MISMATCH",None
    sides={p["homeAway"]:p for p in game["competitors"]}
    if set(sides)!={"home","away"}:return "AMBIGUOUS_HOME_AWAY",None
    names={side:p["team"]["displayName"] for side,p in sides.items()}
    if row.get("opponent")=="TBD":return "PREGAME_OPPONENT_UNCONFIRMED",None
    if set(names.values())!={row["team"],row["opponent"]}:return "TEAM_NAME_OR_ROSTER_IDENTITY_GAP",None
    start=stamp(game["date"])
    if stamp(row["logged_at"])>=start:return "POST_START_OR_UNVERIFIABLE",None
    if row.get("kickoff_utc") and stamp(row["kickoff_utc"])!=start:return "SCHEDULE_START_REVISION",None
    stage=header.get("season",{}).get("type") or game.get("season",{}).get("type")
    if not game["status"]["type"]["completed"]:
        return "NOT_COMPLETED",{"stage":stage,"status":game["status"]["type"].get("name")}
    return "FINAL_EVENT_IDENTITY_MATCH",{"stage":stage,"home":names["home"],"away":names["away"],
              "home_score":int(sides["home"]["score"]),"away_score":int(sides["away"]["score"])}

def player_stat(row,payload):
    """Exact recorded ESPN player ID and team only; no display-name recovery."""
    matches=[];other=[]
    for block in payload.get("boxscore",{}).get("players",[]):
        club=block["team"]["displayName"]
        for category in block.get("statistics",[]):
            labels=category.get("keys") or category.get("labels") or []
            for p in category.get("athletes",[]):
                if str(p.get("athlete",{}).get("id"))!=str(row.get("player_id")):continue
                if club!=row["team"]:other.append(club);continue
                vals=p.get("stats") or []
                if len(labels)!=len(vals):continue
                matches.append((str(category.get("name")).lower(),dict(zip(labels,vals))))
    if not matches:
        return ("PLAYER_OTHER_TEAM" if other else "PLAYER_NOT_IN_BOX"),None
    market=row["market"].removesuffix("_early_season")
    def find(cat,keys):
        values=[]
        for c,d in matches:
            if c==cat:
                for k in keys:
                    if k in d:
                        try:values.append(int(d[k]))
                        except (TypeError,ValueError):pass
                        break
        return values[0] if len(values)==1 else None
    if market=="rushing_yards":val=find("rushing",("rushingYards","YDS","yards"))
    elif market=="passing_touchdowns":val=find("passing",("passingTouchdowns","TD","touchdowns"))
    elif market=="anytime_touchdowns":
        r=find("rushing",("rushingTouchdowns","TD","touchdowns"))
        c=find("receiving",("receivingTouchdowns","TD","touchdowns"))
        val=(r+c) if r is not None and c is not None else None
        if any(x is not None and x>0 for x in (r,c)):
            # Positive evidence of at least one TD is sufficient for an
            # originally recorded anytime-touchdown threshold, not a count.
            val=max(r or 0,c or 0)
    else:val=None
    return ("EXACT_PLAYER_STAT_AVAILABLE",val) if val is not None else ("PLAYER_STAT_FIELD_ABSENT",None)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--repo",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=False);raw=out/"raw";raw.mkdir()
    ledger=a.repo/"docs/cfb_picks_log.jsonl";prior=a.repo/"docs/cfb_record.json"
    originals=[json.loads(l) for l in ledger.read_text().splitlines() if l.strip()]
    previous=json.loads(prior.read_bytes());represented={key(x) for x in previous["results"]}
    unmatched=[x for x in originals if key(x) not in represented]
    gids=sorted({str(x["game_id"]) for x in unmatched if x.get("game_id")})
    errors={};cache={};now=dt.datetime.now(UTC)
    def fetch(gid):
        try:
            req=urllib.request.Request(BASE+gid,headers={"User-Agent":"PropEdgeCFBSettlement/1.0","Accept":"application/json"})
            with urllib.request.urlopen(req,timeout=15) as response:data=response.read()
            with (raw/(gid+".json")).open("xb") as h:h.write(data)
            return gid,(json.loads(data),sha(data),dt.datetime.now(UTC).isoformat()),None
        except Exception as exc:return gid,None,str(exc)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for gid,value,error in pool.map(fetch,gids):
            cache[gid]=value
            if error:errors[gid]=error
    known=collections.defaultdict(set)
    for x in previous["results"]:
        if x.get("game_id"):known[(x["season"],x["week"],tuple(sorted((x["team"],x["opponent"]))))].add(str(x["game_id"]))
    rows=[]
    for index,row in enumerate(unmatched):
        entry={"raw_unmatched_index":index,"original":row,"prediction_sha256":sha(json.dumps(row,sort_keys=True,separators=(",",":")).encode())}
        try:
            if not row.get("game_id"):
                related=known.get((row["season"],row["week"],tuple(sorted((row["team"],row["opponent"])))),set())
                entry.update(status="LEGACY_NO_PROVIDER_GAME_ID",possible_prior_game_ids=sorted(related))
            else:
                gid=str(row["game_id"]);f=cache[gid]
                if f is None:entry["status"]="PROVIDER_SOURCE_ERROR"
                else:
                    payload,h,at=f;entry.update(source_sha256=h,retrieved_at_utc=at)
                    result,event=identity(row,payload["header"]);entry.update(status=result,event=event)
                    if result=="FINAL_EVENT_IDENTITY_MATCH":
                        if str(row["market"]).startswith("moneyline"):entry["status"]="EXACT_FINAL_SCORE_AVAILABLE"
                        else:entry["status"],entry["actual_candidate"]=player_stat(row,payload)
        except (KeyError,TypeError,ValueError) as exc:entry.update(status="SOURCE_SCHEMA_OR_IDENTITY_ERROR",reason=str(exc))
        rows.append(entry)
    report={"dry_run":True,"production_writes":False,"ledger_sha256":sha(ledger.read_bytes()),"prior_grade_sha256":sha(prior.read_bytes()),
          "recorded_canonical_ungraded":previous["forward_evaluation"]["ungraded"],"ledger_rows":len(originals),
          "existing_record_rows":len(previous["results"]),"raw_unmatched_rows":len(unmatched),"raw_unmatched_distinct_provider_events":len(gids),
          "diagnostic_status_counts":dict(collections.Counter(x["status"] for x in rows)),
          "by_model_market":{m:dict(collections.Counter(x["status"] for x in rows if x["original"]["market"]==m)) for m in sorted({x["market"] for x in unmatched})},
          "source_errors":errors,"note":"Raw unmatched rows include duplicates and pregame exclusions. They are not the canonical 659, and no candidate actual becomes a grade without archive proof and canonical reconciliation."}
    for f,data in (("rows.json",rows),("report.json",report)):
        with (out/f).open("x") as handle:json.dump(data,handle,indent=2,sort_keys=True)
    print(json.dumps(report,indent=2))
    if errors:raise SystemExit("Some source fetches failed; preserved explicit errors")

if __name__=="__main__":main()
