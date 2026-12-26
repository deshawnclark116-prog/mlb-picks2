"""Read-only NHL outcome recovery. No training, forecast regeneration or public writes."""
import argparse
import collections
import datetime as dt
import hashlib
import json
import re
import subprocess
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

from settlement_spine import canonical_bytes, digest, file_digest, grade_event, write_new, timestamp

UTC = dt.timezone.utc
NHL = "https://api-web.nhle.com/v1/"
ESPN = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/"
PART = "nhl_models/nhl_player_outcome_v2/phase1a_sog_forward/ledger.part-0002.jsonl"
ALIASES = {"Anaheim Ducks":"ANA","Boston Bruins":"BOS","Buffalo Sabres":"BUF",
 "Calgary Flames":"CGY","Carolina Hurricanes":"CAR","Chicago Blackhawks":"CHI",
 "Colorado Avalanche":"COL","Columbus Blue Jackets":"CBJ","Dallas Stars":"DAL",
 "Detroit Red Wings":"DET","Edmonton Oilers":"EDM","Florida Panthers":"FLA",
 "Los Angeles Kings":"LAK","Minnesota Wild":"MIN","Montreal Canadiens":"MTL",
 "Montréal Canadiens":"MTL","Nashville Predators":"NSH","New Jersey Devils":"NJD",
 "New York Islanders":"NYI","New York Rangers":"NYR","Ottawa Senators":"OTT",
 "Philadelphia Flyers":"PHI","Pittsburgh Penguins":"PIT","San Jose Sharks":"SJS",
 "Seattle Kraken":"SEA","St. Louis Blues":"STL","Tampa Bay Lightning":"TBL",
 "Toronto Maple Leafs":"TOR","Utah Mammoth":"UTA","Vancouver Canucks":"VAN",
 "Vegas Golden Knights":"VGK","Washington Capitals":"WSH","Winnipeg Jets":"WPG",
 "LA":"LAK","SJ":"SJS","NJ":"NJD","TB":"TBL","MON":"MTL","WAS":"WSH",
 "UTAH":"UTA","VEG":"VGK"}
SIDES=("awayTeam","homeTeam")
FINAL={"OFF","FINAL"}


def team(x):
    x=str(x or "").strip()
    return ALIASES.get(x,x.upper())


def norm(x):
    return "".join(c for c in unicodedata.normalize("NFKD",str(x or "")).lower()
                   if c.isascii() and c.isalnum())


def integer(x):
    if isinstance(x,bool):
        raise ValueError("boolean is not a statistic")
    if isinstance(x,int) and x>=0:
        return x
    if isinstance(x,str) and x.isdecimal():
        return int(x)
    raise ValueError("missing/noninteger statistic")


def git(root,*args):
    return subprocess.check_output(["git","-C",str(root),*args])


class Vault:
    def __init__(self,root):
        self.root=root
        self.receipts=[]
        self.permanent=set()

    def fetch(self,provider,url):
        key=(provider,url.split("?")[0].rsplit("/",1)[0])
        if key in self.permanent:
            raise ValueError("provider contract circuit open")
        for attempt in range(2):
            try:
                req=urllib.request.Request(url,headers={"User-Agent":"PropEdge NHL recovery/1.0","Accept":"application/json"})
                with urllib.request.urlopen(req,timeout=18) as rsp:
                    body=rsp.read(); status=rsp.status
                h=digest(body); p=self.root/(h+".json")
                if not p.exists():
                    write_new(p,body)
                receipt={"provider":provider,"url":url,"sha256":h,
                           "retrieved_at_utc":dt.datetime.now(UTC).isoformat(),"http_status":status}
                self.receipts.append(receipt)
                return json.loads(body),h
            except urllib.error.HTTPError as exc:
                body=exc.read();h=digest(body);p=self.root/(h+".json")
                if not p.exists():write_new(p,body)
                self.receipts.append({"provider":provider,"url":url,"sha256":h,"http_status":exc.code,
                    "retrieved_at_utc":dt.datetime.now(UTC).isoformat(),"error":str(exc)})
                if exc.code in (400,401,403,404,422):
                    if attempt: self.permanent.add(key)
                if attempt: raise
            except (OSError,ValueError) as exc:
                self.receipts.append({"provider":provider,"url":url,"retrieved_at_utc":dt.datetime.now(UTC).isoformat(),"error":str(exc)})
                if attempt: raise
            time.sleep(1)


def nhl_identity(game):
    return tuple(team(game[s]["abbrev"]) for s in SIDES)


def score_pair(game):
    return tuple(integer(game[s]["score"]) for s in SIDES)


def final_box(score,box):
    """Exact provider game, teams, final status and score; no inferred player zero."""
    if str(score["id"])!=str(box["id"]) or nhl_identity(score)!=nhl_identity(box):
        raise ValueError("wrong event or teams")
    if score.get("gameState") not in FINAL or box.get("gameState") not in FINAL:
        raise ValueError("not final")
    if score_pair(score)!=score_pair(box) or score_pair(score)[0]==score_pair(score)[1]:
        raise ValueError("final score disagreement")
    if timestamp(score["startTimeUTC"])!=timestamp(box["startTimeUTC"]):
        raise ValueError("kickoff mismatch")
    result={}
    for side,club in zip(SIDES,nhl_identity(box)):
        groups=box["playerByGameStats"][side]
        for group in ("forwards","defense","goalies"):
            if not isinstance(groups.get(group),list):
                raise ValueError("missing dressed-player group")
            for p in groups[group]:
                pid=str(p["playerId"])
                if pid in result:
                    raise ValueError("duplicate final player ID")
                stats={}
                if group=="goalies":
                    saves=p.get("saves")
                    if saves is None and isinstance(p.get("saveShotsAgainst"),str):
                        saves=p["saveShotsAgainst"].split("/")[0]
                    if saves is not None:
                        stats["goalie_saves"]=integer(saves)
                else:
                    for k,v in (("points","points"),("shots_on_goal","sog")):
                        if p.get(v) is not None:stats[k]=integer(p[v])
                    if "points" not in stats and p.get("goals") is not None and p.get("assists") is not None:
                        stats["points"]=integer(p["goals"])+integer(p["assists"])
                name=p.get("name",{})
                result[pid]={"team":club,"name":name.get("default") if isinstance(name,dict) else name,"stats":stats}
    if len(result)<30:
        raise ValueError("incomplete final player table")
    return result


def espn_final(event):
    if event.get("status",{}).get("type",{}).get("completed") is not True:
        return None
    c=event["competitions"][0]
    side={p["homeAway"]:p for p in c["competitors"]}
    if set(side)!={"away","home"}:raise ValueError("ESPN home/away mismatch")
    return (tuple(team(side[x]["team"]["abbreviation"]) for x in ("away","home")),
            tuple(integer(side[x]["score"]) for x in ("away","home")),
            timestamp(event["date"]))


def verify_pbp(score,pbp,players):
    """Same NHL provider consistency check: played shot/goal events, no shootout."""
    if str(score["id"])!=str(pbp["id"]) or nhl_identity(score)!=nhl_identity(pbp):
        raise ValueError("PBP wrong event")
    if pbp.get("gameState") not in FINAL or score_pair(score)!=score_pair(pbp):
        raise ValueError("PBP not matching final")
    shots=collections.Counter();points=collections.Counter()
    if not isinstance(pbp.get("plays"),list) or not pbp["plays"]:
        raise ValueError("missing PBP event list")
    for play in pbp["plays"]:
        if play.get("periodDescriptor",{}).get("periodType")=="SO":continue
        typ=play.get("typeDescKey"); detail=play.get("details",{})
        if typ=="shot-on-goal":
            shots[str(detail["shootingPlayerId"])]+=1
        elif typ=="goal":
            pid=str(detail["scoringPlayerId"]);shots[pid]+=1;points[pid]+=1
            for a in ("assist1PlayerId","assist2PlayerId"):
                if detail.get(a):points[str(detail[a])]+=1
    mismatches={}
    for pid,p in players.items():
        for market,calc in (("shots_on_goal",shots),("points",points)):
            if market in p["stats"] and p["stats"][market]!=calc[pid]:
                mismatches[(pid,market)]=(p["stats"][market],calc[pid])
    return mismatches


def espn_players(payload):
    """Actual ESPN player box if available. Ambiguous/unknown fields remain absent."""
    result=collections.defaultdict(list)
    for block in payload.get("boxscore",{}).get("players",[]):
        club=team(block["team"]["abbreviation"])
        for group in block.get("statistics",[]):
            # ESPN hockey display label SOG actually means shootoutGoals.
            # Only documented machine keys observed in the real payload are
            # accepted; never interpret a display abbreviation alone.
            keys=group.get("keys") or []
            for row in group.get("athletes",[]):
                a=row.get("athlete",{}); name=a.get("displayName") or a.get("fullName"); vals=row.get("stats") or []
                if not name or not keys or len(keys)!=len(vals) or len(set(keys))!=len(keys):continue
                stats={}; values=dict(zip(keys,vals))
                for key,market in (("shotsTotal","shots_on_goal"),("shotsOnGoal","shots_on_goal"),
                                    ("points","points"),("saves","goalie_saves")):
                    if key in values:
                        try:stats[market]=integer(values[key])
                        except ValueError:pass
                if "points" not in stats and "goals" in values and "assists" in values:
                    try:stats["points"]=integer(values["goals"])+integer(values["assists"])
                    except ValueError:pass
                if stats:result[(club,norm(name))].append(stats)
    return result


def evaluate_player(player_id,club,market,name,game):
    p=game["players"].get(str(player_id))
    if not p:return "PARTICIPATION_UNVERIFIED",None,{}
    if p["team"]!=club:return "IDENTITY_UNRESOLVED",None,{}
    val=p["stats"].get(market)
    if val is None:return "AWAITING_BOXSCORE",None,{}
    obs={"NHL":val}
    if (str(player_id),market) in game["pbp_mismatches"]:
        return "SOURCE_DISAGREEMENT",None,obs
    # Cross-provider athlete name must match the recorded team AND exactly one ESPN observation.
    matches=game["espn_players"].get((club,norm(name)),[])
    vals=[m[market] for m in matches if market in m]
    if len(vals)==1 and game["score_quorum"]:
        obs["ESPN"]=vals[0]
        if vals[0]!=val:return "SOURCE_DISAGREEMENT",None,obs
        return "VERIFIED_FINAL",val,obs
    return "SINGLE_SOURCE_PROVISIONAL",val,obs


def read_chain(paths,lo,hi):
    prev="0"*64; seq=-1; selected=[]; decisions=[]; hashes={}
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():continue
                r=json.loads(line);seq+=1
                encoded=json.dumps({k:v for k,v in r.items() if k!="row_hash"},
                    sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
                if r.get("prev_hash")!=prev or r.get("row_hash")!=digest(encoded) or r.get("seq")!=seq:
                    raise ValueError(f"ledger hash-chain broken at {seq}")
                prev=r["row_hash"];hashes[seq]=prev
                day=r.get("schedule_date") or r.get("scheduled_start","")[:10]
                if lo<=day<=hi:
                    if r.get("record_type")=="FORECAST":selected.append(r)
                    elif r.get("record_type") not in ("DECISION_STATE",None):decisions.append(r)
    return selected,decisions,hashes


def last_at(root,sha,path):
    process=subprocess.Popen(["git","-C",str(root),"show",f"{sha}:{path}"],stdout=subprocess.PIPE)
    last=None
    for line in process.stdout:
        if line.strip():last=line
    if process.wait()!=0 or last is None:raise ValueError("missing historical ledger boundary")
    return json.loads(last)


def proof_boundaries(root,checkpoints,forecasts,hashes):
    # Use the most recent immutable ledger-changing Git commit before each
    # scheduled game; its chain-tip hash authenticates the whole prefix.
    selected={}
    for row in forecasts:
        start=timestamp(row["scheduled_start"])
        possible=[(sha,at) for sha,at in checkpoints if timestamp(at)<start]
        if possible:
            sha,at=max(possible,key=lambda x:timestamp(x[1]))
            selected[sha]=at
    if selected:
        subprocess.run(["git","-C",str(root),"fetch","--no-tags","--depth=1","origin",*selected],check=True)
    result=[]
    for sha,at in selected.items():
        actual=git(root,"show","-s","--format=%cI",sha).decode().strip()
        if timestamp(actual)!=timestamp(at):raise ValueError("checkpoint timestamp mismatch")
        last=last_at(root,sha,PART)
        if hashes.get(last["seq"])!=last["row_hash"]:raise ValueError("historical prefix is not identical")
        result.append({"git_commit":sha,"commit_time_utc":actual,"last_seq":last["seq"],"last_row_hash":last["row_hash"]})
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument("--repo",type=Path,required=True);p.add_argument("--v2",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=False);raw=out/"raw";raw.mkdir()
    vault=Vault(raw);config=json.loads((a.repo/"nhl_recovery_checkpoints.json").read_text());lo,hi=config["date_window"]
    now=dt.datetime.now(UTC);errors=[];games={};days={}
    for day in (dt.date.fromisoformat(lo)+dt.timedelta(days=i) for i in range((dt.date.fromisoformat(hi)-dt.date.fromisoformat(lo)).days+1)):
        ds=day.isoformat()
        try:
            score,score_hash=vault.fetch("NHL",NHL+"score/"+ds)
            if not isinstance(score.get("games"),list):raise ValueError("NHL score missing game list")
        except Exception as exc:
            errors.append({"day":ds,"reason":"NHL_SCORE_SOURCE_ERROR","detail":str(exc)});continue
        try:
            espn,espn_hash=vault.fetch("ESPN",ESPN+"scoreboard?dates="+ds.replace("-",""))
            if not isinstance(espn.get("events"),list):raise ValueError("ESPN event list missing")
        except Exception as exc:
            espn={"events":[]};espn_hash=None;errors.append({"day":ds,"reason":"ESPN_SCORE_SOURCE_ERROR","detail":str(exc)})
        days[ds]={"events":len(score["games"]),"final":0}
        for entry in score["games"]:
            try:
                gid=str(entry["id"]);clubs=nhl_identity(entry)
                if entry.get("gameState") not in FINAL:
                    games[gid]={"state":entry.get("gameState"),"score":entry,"day":ds};continue
                days[ds]["final"]+=1
                box,bhash=vault.fetch("NHL",NHL+"gamecenter/"+gid+"/boxscore")
                players=final_box(entry,box)
                try:
                    pbp,phash=vault.fetch("NHL",NHL+"gamecenter/"+gid+"/play-by-play")
                    mismatch=verify_pbp(entry,pbp,players)
                except Exception as exc:
                    phash=None;mismatch={};errors.append({"game_id":gid,"reason":"PBP_CONSISTENCY_UNAVAILABLE","detail":str(exc)})
                matches=[]
                for ev in espn["events"]:
                    try:
                        ef=espn_final(ev)
                        if ef and ef[0]==clubs and ef[2]==timestamp(entry["startTimeUTC"]):matches.append((ev,ef))
                    except (KeyError,TypeError,ValueError):continue
                eq=len(matches)==1 and matches[0][1][1]==score_pair(entry)
                score_conflict=len(matches)==1 and not eq
                ep={};ehash=None
                if eq:
                    try:
                        summ,ehash=vault.fetch("ESPN",ESPN+"summary?event="+str(matches[0][0]["id"]))
                        ep=espn_players(summ)
                    except Exception as exc:errors.append({"game_id":gid,"reason":"ESPN_PLAYER_SOURCE_ERROR","detail":str(exc)})
                games[gid]={"state":"FINAL","score":entry,"day":ds,"players":players,"score_quorum":eq,
                    "score_conflict":score_conflict,"espn_players":ep,"pbp_mismatches":mismatch,
                    "source_hashes":{"nhl_score":score_hash,"nhl_box":bhash,"nhl_pbp":phash,"espn_score":espn_hash,"espn_summary":ehash}}
            except Exception as exc:
                errors.append({"game_id":entry.get("id"),"reason":"FINAL_BOX_SOURCE_ERROR","detail":str(exc)})
                if entry.get("id") is not None:games[str(entry["id"])]={"state":"SOURCE_ERROR","score":entry,"day":ds}
    # Preserve exact frozen forecast/grade evidence, not data created by a new forecast run.
    fwd=a.v2/PART;paths=[fwd.with_name("ledger.jsonl")]+ sorted(fwd.parent.glob("ledger.part-*.jsonl"))
    forecasts,decisions,hashes=read_chain(paths,lo,hi)
    prior_path=fwd.parent/"graded.jsonl";prior_rows,_,_=read_chain([prior_path],"0000","9999")
    # Grade ledgers contain GRADE and UNGRADED, not FORECAST. Read the verified file into an exact-key index.
    prior={}
    with prior_path.open() as h:
        for line in h:
            if line.strip():
                x=json.loads(line)
                if x.get("forecast_row_hash"):prior[x["forecast_row_hash"]]=x
    boundaries=proof_boundaries(a.v2,config["v2_checkpoints"],forecasts,hashes)
    sources={"v2_git_commit":git(a.v2,"rev-parse","HEAD").decode().strip(),
             "v2_ledger_files":{x.name:file_digest(x) for x in paths},"v2_prior_grade_sha256":file_digest(prior_path),
             "checkpoints":boundaries}
    old_data=git(a.repo,"show",config["legacy_commit"]+":docs/nhl_predictions_2026_2026-12-17.json")
    old=json.loads(old_data);old_at=git(a.repo,"show","-s","--format=%cI",config["legacy_commit"]).decode().strip()
    write_new(out/"legacy_published_snapshot.json",old_data)
    sources["legacy_snapshot"]={"git_commit":config["legacy_commit"],"commit_time_utc":old_at,"sha256":digest(old_data)}
    old_record=json.loads((a.repo/"docs/nhl_record.json").read_text())
    sources["legacy_existing_grade_sha256"]=file_digest(a.repo/"docs/nhl_record.json")
    old_prior={(r.get("game_date"),str(r.get("player_id") or ""),r.get("market"),team(r.get("team"))):r
               for r in old_record.get("results",[])}
    rows=[];comparison=collections.Counter();seen=set()
    def settle(row,model,identity,gid,proof,market,club,name,oldkey=None):
        g=games.get(str(gid),{}); status="AWAITING_OFFICIAL";actual=None;obs={}
        if not proof:status="UNVERIFIED_PREGAME_TIMESTAMP"
        elif identity in seen:status="IDENTITY_UNRESOLVED"
        elif g.get("state") in ("FUT","PRE"):status="PENDING_START"
        elif g.get("state")=="SOURCE_ERROR":status="PROVIDER_SCHEMA_ERROR"
        elif g.get("state")=="FINAL":
            try:
                if timestamp(row.get("scheduled_start") or row["kickoff_utc"])!=timestamp(g["score"]["startTimeUTC"]) or set(nhl_identity(g["score"]))!={club,team(row["opponent"])}:
                    status="IDENTITY_UNRESOLVED"
                elif g["score_conflict"]:status="SOURCE_DISAGREEMENT"
                elif market=="moneyline":
                    away,home=nhl_identity(g["score"]);aas,hs=score_pair(g["score"])
                    actual=int(club==(home if hs>aas else away));obs={"NHL":actual}
                    if g["score_quorum"]:obs["ESPN"]=actual
                    status="VERIFIED_FINAL" if g["score_quorum"] else "SINGLE_SOURCE_PROVISIONAL"
                else:status,actual,obs=evaluate_player(row.get("player_id"),club,market,name,g)
            except (KeyError,TypeError,ValueError) as exc:
                status="IDENTITY_UNRESOLVED";errors.append({"prediction":identity,"reason":str(exc)})
        seen.add(identity)
        extra={"model_version":model,"game_id":str(gid),"sport":"NHL","market":market,
               "original_prediction":row,"prediction_sha256":digest(canonical_bytes(row)),"pregame_receipt":proof,
               "source_hashes":g.get("source_hashes",{})}
        if actual is not None:
            if model.startswith("V2"):
                extra["absolute_stat_error"]=abs(actual-row["expected_sog"])
                prev=prior.get(row["row_hash"])
                if prev and prev.get("record_type")=="GRADE":
                    comparison["agree_existing" if prev.get("actual_sog")==actual else "disagree_existing"]+=1
                    if prev.get("actual_sog")!=actual:status="SOURCE_DISAGREEMENT";actual=None
                else:comparison["new_candidate_actual"]+=1
            else:
                if market=="moneyline":extra["direction_grade"]="hit" if actual else "miss"
                else:
                    m=re.fullmatch(r"(OVER|UNDER)\s+(-?\d+(?:\.\d+)?)",str(row.get("pick","")).upper())
                    if m:
                        line=float(m.group(2));extra["direction_grade"]="push" if actual==line else "hit" if (actual>line if m.group(1)=="OVER" else actual<line) else "miss"
                prev=old_prior.get(oldkey)
                if prev:
                    comparison["agree_existing" if prev.get("result")==extra.get("direction_grade") else "disagree_existing"]+=1
                    if prev.get("result")!=extra.get("direction_grade"):status="SOURCE_DISAGREEMENT";actual=None
                else:comparison["new_candidate_actual"]+=1
        rows.append(grade_event(identity,status,actual,obs,now.isoformat(),**extra))
    for row in old["picks"]:
        club=team(row["team"]);opp=team(row["opponent"]); candidates=[k for k,g in games.items() if g["day"]==row["game_date"] and set(nhl_identity(g["score"]))=={club,opp}]
        gid=candidates[0] if len(candidates)==1 else "UNRESOLVED"
        try:ok=timestamp(old["generated_at_utc"])<=timestamp(old_at)<timestamp(row["kickoff_utc"])
        except (KeyError,TypeError,ValueError):ok=False
        market=row["market"].removesuffix("_early_season")
        identity=digest(canonical_bytes([config["legacy_commit"],row]))
        oldkey=(row["game_date"],str(row.get("player_id") or ""),row["market"],club)
        settle(row,"LEGACY_PUBLISHED",identity,gid,sources["legacy_snapshot"] if ok else None,market,club,row.get("player"),oldkey)
    collisions=collections.Counter((str(r["game_id"]),r["forecast_horizon"],r["scheduled_start"],r["player_id"]) for r in forecasts)
    for r in forecasts:
        proof=None
        try:
            if timestamp(r["generated_at"])<=timestamp(r["cutoff_at"])<timestamp(r["scheduled_start"]):
                proof=next((b for b in boundaries if b["last_seq"]>=r["seq"] and timestamp(r["generated_at"])<=timestamp(b["commit_time_utc"])<timestamp(r["scheduled_start"])),None)
        except (KeyError,ValueError,TypeError):pass
        if collisions[(str(r["game_id"]),r["forecast_horizon"],r["scheduled_start"],r["player_id"])]>1:proof=None
        settle(r,"V2:"+r["forecast_horizon"],r["row_hash"],r["game_id"],proof,"shots_on_goal",team(r["team"]),(r.get("receipt") or {}).get("player_name"))
    write_new(out/"grade_events.jsonl",b"".join(canonical_bytes(x)+b"\n" for x in rows))
    write_new(out/"source_receipts.json",canonical_bytes(vault.receipts))
    write_new(out/"input_manifest.json",canonical_bytes(sources))
    counts=collections.defaultdict(collections.Counter)
    for row in rows:counts[row["model_version"]][row["settlement_status"]]+=1
    report={"dry_run":True,"production_writes":False,"days":days,"legacy_latest_archived_day":old["game_date"],
        "legacy_original_rows":len(old["picks"]),"v2_original_rows":len(forecasts),
        "v2_non_forecast_decisions":dict(collections.Counter(x["record_type"] for x in decisions)),
        "grade_rows":len(rows),"counts_by_model":{k:dict(v) for k,v in counts.items()},"compare_existing":dict(comparison),
        "errors":errors,"nhl_pbp_mismatch_count":sum(len(g.get("pbp_mismatches",{})) for g in games.values()),
        "verified_score_games":sum(g.get("score_quorum",False) for g in games.values()),
        "official_final_boxes":sum(g["state"]=="FINAL" for g in games.values()),
        "note":"NHL score, boxscore and PBP are one provider; only independent ESPN agreement qualifies VERIFIED_FINAL. Missing players are not zero. No postgame forecasting."}
    write_new(out/"recovery_report.json",canonical_bytes(report));print(json.dumps(report,indent=2))
    if errors or comparison["disagree_existing"] or any(r["settlement_status"] not in ("VERIFIED_FINAL","PENDING_START") for r in rows):
        raise SystemExit("Incomplete independent settlement coverage; evidence preserved.")


if __name__=="__main__":
    main()
