#!/usr/bin/env python3
"""Targeted evidence scan for already exact-ID positive-snap pending forecasts.
No settlement: PBP and stats_player share upstream dependencies.
"""
import argparse,csv,gzip,hashlib,json,math
from collections import Counter,defaultdict
from pathlib import Path
from nfl_pending_participation_triage import team,final_scores,load_csv

def num(v):
    try:
        n=float(v)
        return n if math.isfinite(n) else None
    except (TypeError,ValueError):
        return None

def scan(report, schedules, pbp, stats, fields):
    eligible=[r for r in report["rows"]
        if r["id_outcome_evidence"]["status"]=="EXACT_ID_POSITIVE_SNAPS_STAT_NOT_ESTABLISHED"]
    targets=defaultdict(list)
    for d in eligible:
        targets[d["canonical_game_id"]].append(d)
    schedule=defaultdict(list)
    for g in schedules:
        if g.get("game_id") in targets:schedule[g["game_id"]].append(g)
    by_game=defaultdict(list)
    for play in pbp:
        if play.get("game_id") in targets:by_game[play["game_id"]].append(play)
    stats_totals=defaultdict(lambda:defaultdict(list))
    for r in stats:
        if r.get("season_type")!="REG":continue
        for market in ("rushing_yards","receiving_yards"):
            stats_totals[(r["season"],r["week"],team(r["team"]),team(r["opponent_team"]))][market].append(num(r.get(market)))
    idfields=[f for f in fields if f.endswith("_player_id") or f.endswith("_player_ids")]
    details=[];counts=Counter()
    for gid,rows in targets.items():
        g=schedule[gid][0] if len(schedule[gid])==1 else None
        plays=by_game[gid]
        score=final_scores(g) if g else None
        scoreplays=[(num(p.get("play_id")),num(p.get("total_home_score")),num(p.get("total_away_score"))) for p in plays]
        scoreplays=[x for x in scoreplays if all(v is not None for v in x)]
        final_pbp=tuple(max(scoreplays,key=lambda x:x[0])[1:]) if scoreplays else None
        final_match=bool(score is not None and final_pbp==score)
        duplicate_play_ids=len({p.get("play_id") for p in plays})!=len(plays)
        for d in rows:
            market=d["market"];pid=d["id_outcome_evidence"]["gsis_id"]
            snaps=d["id_outcome_evidence"]["verified_id_snaps"]
            t=team(d["team"])
            role_hits=Counter()
            relevant=[];edge=[]
            for p in plays:
                roles=[f for f in idfields if pid in str(p.get(f) or "").replace(";"," ").replace(","," ").split()]
                if not roles:continue
                role_hits.update(roles)
                main_roles={"rusher_player_id","lateral_rusher_player_id"} if market=="rushing_yards" else {"receiver_player_id","lateral_receiver_player_id"}
                if main_roles.intersection(roles):relevant.append(p.get("play_id"))
                desc=str(p.get("desc") or "").lower()
                if any(num(p.get(k))==1 for k in ("penalty","qb_kneel","qb_spike","two_point_attempt","aborted_play","lateral_rush","lateral_reception")) or any(k in desc for k in ("lateral","aborted","no play","two-point","kneel")):
                    edge.append(p.get("play_id"))
            # Only compare source totals where both sides provide numeric data.
            # PBP and stats_player are shared-source checks, not independence.
            vals=[num(p.get(market)) for p in plays if team(p.get("posteam"))==t and p.get(market) not in (None,"","NA")]
            st=stats_totals[(str(d["season"]),str(d["week"]),t,team(d["opponent"]))][market]
            balance=None
            if vals and st and all(v is not None for v in vals+st):
                balance=abs(sum(vals)-sum(st))<1e-8
            if not final_match or duplicate_play_ids:status="PBP_FINAL_OR_UNIQUE_PLAY_GATE_UNMET"
            elif relevant:status="MARKET_ROLE_EVENT_REQUIRES_MANUAL_REVIEW"
            elif edge:status="OTHER_ROLE_EDGE_EVENT_REQUIRES_REVIEW"
            elif balance is not True:status="SHARED_SOURCE_MARKET_TOTAL_NOT_BALANCED"
            else:status="NO_MARKET_ID_EVENT_SHARED_SOURCE_BALANCED_NOT_SETTLED"
            counts[status]+=1
            details.append({"game_id":gid,"player_id":d["player_id"],"gsis_id":pid,"market":market,
                "offense_snaps":snaps[0],"defense_snaps":snaps[1],"special_teams_snaps":snaps[2],
                "pbp_play_count":len(plays),"schedule_final_score":score,"pbp_last_score":final_pbp,
                "final_score_matches":final_match,"duplicate_play_ids":duplicate_play_ids,
                "role_id_hits":dict(role_hits),"market_role_play_ids":relevant,"edge_play_ids":edge,
                "shared_source_market_total_balances":balance,"status":status,
                "verified_played_zero":False})
    if len(details)!=len(eligible) or sum(counts.values())!=len(eligible):raise ValueError("scan cohort loss")
    return {"target_rows":len(eligible),"distinct_games":len(targets),"counts":dict(counts),
        "snap_role_counts":{"offensive":sum(d["offense_snaps"]>0 for d in details),
            "no_offense":sum(d["offense_snaps"]==0 for d in details)},
        "new_grades":0,"independent_gamebook_or_official_boxscore_required":True,"details":details}

def main():
    p=argparse.ArgumentParser()
    for x in ("triage","schedule","pbp","stats","out"):p.add_argument("--"+x,required=True)
    a=p.parse_args()
    report=json.loads(Path(a.triage).read_text())
    schedule,_=load_csv(a.schedule,["game_id","home_score","away_score"])
    stats,_=load_csv(a.stats,["season","week","team","opponent_team","season_type","rushing_yards","receiving_yards"])
    with gzip.open(a.pbp,"rt",encoding="utf-8-sig",newline="") as f:
        r=csv.DictReader(f)
        fields=r.fieldnames or []
        required={"game_id","play_id","total_home_score","total_away_score","posteam","rusher_player_id","receiver_player_id","rushing_yards","receiving_yards"}
        if not required.issubset(fields):raise ValueError("PBP schema missing "+str(required-set(fields)))
        result=scan(report,schedule,r,stats,fields)
    result["pbp_sha256"]=hashlib.sha256(Path(a.pbp).read_bytes()).hexdigest()
    Path(a.out).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("NFL_POSITIVE_SNAP_PBP_AUDIT",json.dumps({k:v for k,v in result.items() if k!="details"},sort_keys=True))
if __name__=="__main__":main()
