#!/usr/bin/env python3
"""Independent ESPN final boxscore evidence probe; no grade or zero inference."""
import argparse,json,hashlib,math,urllib.request
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
from datetime import datetime,timezone
from pathlib import Path
from nfl_pending_participation_triage import team,final_scores,load_csv,evidence_id

BASE="https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event="
def numeric(x):
    try:
        v=float(str(x).strip().replace(",",""))
        return v if math.isfinite(v) else None
    except (TypeError,ValueError):return None

def fetch(job):
    gid,espn=job
    try:
        req=urllib.request.Request(BASE+espn,headers={"User-Agent":"PropEdge read-only outcome audit/1.0"})
        with urllib.request.urlopen(req,timeout=18) as r:
            raw=r.read(8_000_001)
        if len(raw)>8_000_000:raise ValueError("oversized")
        obj=json.loads(raw)
        return gid,obj,{"espn_event_id":espn,"sha256":hashlib.sha256(raw).hexdigest(),
            "source_url":BASE+espn,"retrieved_at_utc":datetime.now(timezone.utc).isoformat()}
    except Exception as exc:
        return gid,None,{"espn_event_id":espn,"error":type(exc).__name__,"message":str(exc)[:300]}

def final_ok(payload,g,espn):
    comps=(payload.get("header") or {}).get("competitions") or []
    if len(comps)!=1:return False
    c=comps[0]
    typ=(c.get("status") or {}).get("type") or {}
    if str(c.get("id"))!=espn or typ.get("completed") is not True or typ.get("state")!="post":return False
    scores={}
    for r in c.get("competitors") or []:
        t=team((r.get("team") or {}).get("abbreviation"))
        ha=r.get("homeAway")
        score=numeric(r.get("score"))
        if ha in scores or score is None:return False
        scores[ha]=(t,score)
    expected=final_scores(g)
    return bool(expected and scores=={"home":(team(g["home_team"]),expected[0]),"away":(team(g["away_team"]),expected[1])})

def inspect_box(payload,g,player_team,espn_id,market):
    box=payload.get("boxscore") or {}
    pl=box.get("players") or []
    want={team(g["home_team"]),team(g["away_team"])}
    seen=[team((r.get("team") or {}).get("abbreviation")) for r in pl]
    if len(seen)!=2 or set(seen)!=want:return {"status":"ESPN_TEAM_BOX_MISSING_OR_CONFLICT"}
    target=next(r for r in pl if team((r.get("team") or {}).get("abbreviation"))==player_team)
    categories=defaultdict(list)
    for group in target.get("statistics") or []:
        categories[group.get("name")].append(group)
    def category(name):
        groups=categories.get(name,[])
        if len(groups)!=1:return None
        group=groups[0]
        labels=group.get("labels") or []
        if "YDS" not in labels or len(labels)!=len(set(labels)):return None
        records={}
        for a in group.get("athletes") or []:
            aid=str((a.get("athlete") or {}).get("id") or "")
            v=a.get("stats") or []
            if not aid or aid in records or len(v)!=len(labels):return None
            y=numeric(v[labels.index("YDS")])
            if y is None:return None
            records[aid]=y
        return records if records else None
    # Exact athlete ID, never a name fallback; no absent row interpreted as zero.
    appearances=[]
    for name,groups in categories.items():
        for group in groups:
            if any(str((r.get("athlete") or {}).get("id"))==espn_id for r in group.get("athletes") or []):
                appearances.append(name)
    market_group="rushing" if market=="rushing_yards" else "receiving"
    values=category(market_group)
    total=None; independent_total=None
    if values is not None:
        total=sum(values.values())
        if market_group=="receiving":
            passing=category("passing")
            if passing is not None:independent_total=sum(passing.values())
        else:
            teams=[x for x in box.get("teams") or [] if team((x.get("team") or {}).get("abbreviation"))==player_team]
            if len(teams)==1:
                v=[numeric(x.get("displayValue")) for x in teams[0].get("statistics") or [] if x.get("name")=="rushingYards"]
                if len(v)==1:independent_total=v[0]
    balance=(total==independent_total) if total is not None and independent_total is not None else None
    actual=values.get(espn_id) if values is not None else None
    status=("ESPN_EXPLICIT_MARKET_STAT" if actual is not None else
             "ESPN_MARKET_ABSENT_BALANCED_CATEGORY" if balance is True else
             "ESPN_MARKET_ABSENT_CATEGORY_UNPROVEN")
    return {"status":status,"market_player_total":total,"team_or_passing_gross_total":independent_total,
        "market_totals_balance":balance,"explicit_actual":actual,"athlete_boxscore_groups":sorted(set(appearances)),
        "explicit_stat_group_appearance":bool(appearances),
        "roster_payload_present":isinstance(payload.get("rosters"),list)}

def main():
    p=argparse.ArgumentParser()
    for x in ("triage","pbp-audit","schedule","players","out"):p.add_argument("--"+x,required=True)
    a=p.parse_args()
    triage=json.loads(Path(a.triage).read_text());pbp=json.loads(Path(a.pbp_audit).read_text())
    target=pbp["details"]
    games=set(d["game_id"] for d in target)
    sch,_=load_csv(a.schedule,["game_id","espn","home_team","away_team","home_score","away_score"])
    players,_=load_csv(a.players,["gsis_id","espn_id"])
    gmap=defaultdict(list);pmap=defaultdict(list)
    for g in sch:
        if g["game_id"] in games:gmap[g["game_id"]].append(g)
    for pl in players:
        if pl["gsis_id"]:pmap[pl["gsis_id"]].append(pl)
    jobs=[]
    for gid in sorted(games):
        if len(gmap[gid])==1:
            eid=evidence_id(gmap[gid][0].get("espn"))
            if eid.isdigit():jobs.append((gid,eid))
    with ThreadPoolExecutor(max_workers=6) as pool:
        obtained=dict((gid,(body,receipt)) for gid,body,receipt in pool.map(fetch,jobs))
    by_key={(r["canonical_game_id"],r["player_id"],r["market"]):r for r in triage["rows"]}
    counts=Counter();results=[]
    for d in target:
        gid=d["game_id"];gsis=d["gsis_id"]
        o={"game_id":gid,"player_id":d["player_id"],"market":d["market"],"pbp_status":d["status"],"verified_zero":False}
        payload,receipt=obtained.get(gid,(None,{}))
        o["source_receipt"]=receipt
        if payload is None:status="ESPN_SOURCE_UNAVAILABLE"
        elif not final_ok(payload,gmap[gid][0],receipt["espn_event_id"]):status="ESPN_FINAL_ID_SCORE_GATE_UNMET"
        elif len(pmap[gsis])!=1 or not evidence_id(pmap[gsis][0].get("espn_id")).isdigit():status="ESPN_PLAYER_ID_UNMAPPED_OR_AMBIGUOUS"
        else:
            r=by_key[(gid,d["player_id"],d["market"])]
            evidence=inspect_box(payload,gmap[gid][0],team(r["team"]),evidence_id(pmap[gsis][0]["espn_id"]),d["market"])
            o.update(evidence);status=evidence["status"]
        o["status"]=status;counts[status]+=1;results.append(o)
    result={"target_rows":len(target),"games_requested":len(jobs),"games_retrieved":sum(x[0] is not None for x in obtained.values()),
        "counts":dict(counts),"rows_with_independent_athlete_stat_group":sum(x.get("explicit_stat_group_appearance",False) for x in results),
        "rows_with_balanced_espn_market_totals_and_balanced_pbp":sum(x.get("market_totals_balance") is True and x["pbp_status"]=="NO_MARKET_ID_EVENT_SHARED_SOURCE_BALANCED_NOT_SETTLED" for x in results),
        "new_grades":0,"gamebook_participation_and_snap_conservation_not_yet_verified":True,"details":results}
    assert sum(counts.values())==len(target)
    Path(a.out).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("NFL_INDEPENDENT_ESPN_EVIDENCE",json.dumps({k:v for k,v in result.items() if k!="details"},sort_keys=True))
if __name__=="__main__":main()
