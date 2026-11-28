"""As-of player-availability sensitivity analysis, NOT confirmed lineups.
Evaluate one high-minute player's absence on each side independently, with
reported absences separated from hypothetical shocks. No probability assigned
to unverified availability. Existing research model is unpromoted.
"""
import argparse,json
from datetime import datetime,timezone,timedelta
from pathlib import Path
import numpy as np
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_challenger_forward_freeze import future_elo
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,challenger,predict,scales,probabilities,direct_model,direct_predict
from cbb_player_availability_research import rotations
from cbb_availability_source_probe import time

def splice(normal,changed,home,away):
    half=(len(normal)-22)//2
    assert len(normal)==len(changed)==22+2*half
    return np.r_[normal[:22],(changed if home else normal)[22:22+half],
                 (changed if away else normal)[22+half:]]

def canonical_id(value):
    # Parquet integer identifiers can be represented as decimal-looking strings.
    # Never match on a fuzzy name or coerce unrelated IDs.
    import re
    m=re.fullmatch(r"(\d+)(?:\.0+)?",str(value).strip())
    return str(int(m.group(1))) if m else None

def evidence_for_game(g,coverage,detail,now):
    """Use only source snapshots received before tip, matched by exact IDs."""
    tip=time(g["tip_utc"]);gid=str(g["game_id"]);ev={}
    source_game=next((r for r in coverage["games"] if str(r["game_id"])==gid),None)
    for side in ("home","away"):
        t=str(g[side+"_team_id"]);r=coverage["teams"].get(t,{})
        roster=r.get("season_roster",[]);src=r.get("season_roster_source",{})
        stamp=time(src.get("captured_utc"))
        if not stamp or not stamp<tip or stamp>now:roster=[]
        ids={canonical_id(x["id"]) for x in roster}-{None}
        rd=detail[side]["players"]
        top=[x for x in rd if x["expected_minutes"]>=10]
        top_ids={canonical_id(x["id"]) for x in top}-{None}
        overlap=len(top_ids&ids)
        # A mismatched season, team, or ID namespace must not become mass absence evidence.
        comparable=bool(ids and len(top_ids)>=3 and overlap/len(top_ids)>=.6)
        mismatches=[{"id":x["id"],"name":x["name"],"minutes":x["expected_minutes"]} for x in top
                    if comparable and canonical_id(x["id"]) not in ids]
        diagnostic={"historical_key_ids":len(top_ids),"matched_ids":overlap,
                    "coverage_state":"COMPARABLE" if comparable else "IDENTITY_OR_SAMPLE_UNRESOLVED",
                    "raw_unmatched_count":len(top_ids-ids) if ids else None}
        reports=[]
        it=time(r.get("injury_source",{}).get("captured_utc"))
        for x in r.get("reported_injuries",[]):
            when=time(x.get("reported_utc"))
            if it and when and when<=it<=now and it<tip and now-when<=timedelta(days=7) and str(x["team_id"])==t:
                reports.append(x)
        event={}
        if source_game and all(str(source_game[k])==str(g[k]) for k in ("home_team_id","away_team_id")):
            side_ev=source_game.get("sides",{}).get(t,{})
            et=time(side_ev.get("source",{}).get("captured_utc"))
            if et and et<=now and et<tip:event=side_ev
        ev[side]={"team_id":t,"season_roster_count":len(ids),"roster_mismatch_not_confirmed_out":mismatches,"roster_identity_diagnostic":diagnostic,
            "reported_injuries":reports,"event_roster_count":len(event.get("event_roster",[])),
            "event_roster_state":event.get("state","NOT_AVAILABLE"),
            "confirmed_lineup":False,"availability_state":"REPORTED_ENTRIES_ONLY" if reports else "UNVERIFIED"}
    return ev

def run(schedule,teams,players,coverage,asof):
    rows,up=build_rows(schedule,teams,players,asof=asof)
    up=[r for r in up if r["season"]==2027 and asof<time(r["tip_utc"])<=asof+timedelta(hours=36)]
    if not up:return {"schema":"cbb_availability_sensitivity_v1","games":[]}
    b,p=box_data(teams,players)
    ext=features(rows+up,b);roster=roster_features(rows+up,p,ext);graph=schedule_graph_features(rows+up,b,roster)
    normal,detail,_=rotations(rows+up,p,graph)
    evidence={r["game_id"]:evidence_for_game(r,coverage,detail[r["game_id"]],asof) for r in up}
    # Real reports and counterfactual shocks live in different dictionaries.
    # Do not use same team status on a different game unless independently matched.
    reported={};shocks={};top={}
    for r in up:
        gid=r["game_id"]
        for side in ("home","away"):
            t=str(r[side+"_team_id"]);rd=detail[gid][side]["players"]
            candidates=[x for x in rd if x["expected_minutes"]>=15]
            if candidates:
                x=max(candidates,key=lambda z:z["expected_minutes"])
                top[(gid,side)]={"id":x["id"],"name":x["name"],"expected_minutes":x["expected_minutes"]}
                shocks[(t,str(x["id"]))]={"status":"out","reported_utc":None,"source":"HYPOTHETICAL_ONLY"}
            for x in evidence[gid][side]["reported_injuries"]:
                if x["status"]=="out":reported[(t,str(x["player_id"]))]=x
    hypot,_,_=rotations(rows+up,p,graph,shocks,scenario=True)
    real,_,_=rotations(rows+up,p,graph,reported,scenario=True)
    home={};away={};both={};reported_ext={}
    for r in up:
        gid=r["game_id"];h=(gid,"home") in top;a=(gid,"away") in top
        # Verify global shock selection matches the intended player for this game.
        for side in ("home","away"):
            if (gid,side) in top:
                t=str(r[side+"_team_id"])
                assert (t,str(top[(gid,side)]["id"])) in shocks
        home[gid]=splice(normal[gid],hypot[gid],h,False)
        away[gid]=splice(normal[gid],hypot[gid],False,a)
        both[gid]=splice(normal[gid],hypot[gid],h,a)
        # If a team has conflicting per-event evidence, do not apply a status
        # sourced from another game.
        def valid(side):
            e=evidence[gid][side];t=e["team_id"]
            expected={k[1] for k in reported if k[0]==t}
            actual={str(x["player_id"]) for x in e["reported_injuries"] if x["status"]=="out"}
            return bool(expected) and expected==actual
        reported_ext[gid]=splice(normal[gid],real[gid],valid("home"),valid("away"))
    # Avoid extending any historical feature with current reports.
    fit=[r for r in rows if 2023<=r["season"]<=2026]
    train=[r for r in rows if r["season"] in (2023,2024)]
    val=[r for r in rows if r["season"]==2025]
    elo=future_elo(rows,up)
    dm=direct_model(fit,normal,elo);mm=challenger(fit,normal)
    sd=scales(val,predict(challenger(train,normal),val,normal))
    def estimate(ext):
        m=predict(mm,up,ext);d=direct_predict(dm,up,ext,elo)
        return (d+probabilities(up,m,sd))/2,m
    preds={name:estimate(x) for name,x in (("baseline",normal),("home_key_player_out",home),
        ("away_key_player_out",away),("both_key_players_out",both),("reported_out_only",reported_ext))}
    output=[];captured=datetime.now(timezone.utc)
    for i,r in enumerate(up):
        gid=r["game_id"]
        if time(r["tip_utc"])<=captured:continue
        scenarios={}
        for n,(prob,m) in preds.items():
            scenarios[n]={"home_win":float(prob[i]),"margin":float(m[i,0]),"total":float(m[i,1])}
        bprob=scenarios["baseline"]["home_win"]
        directions=[]
        for n,direction in (("home_key_player_out",-1),("away_key_player_out",1)):
            side="home" if direction==-1 else "away"
            if (gid,side) in top:
                change=scenarios[n]["home_win"]-bprob
                if direction*change<-.005:directions.append(n)
        vals=[s["home_win"] for s in scenarios.values()]
        output.append({"game_id":gid,"tip_utc":r["tip_utc"],"home":r["home"],"away":r["away"],
             "evidence":evidence[gid],"hypothetical_players":{s:top[(gid,s)] for s in ("home","away") if (gid,s) in top},
             "scenarios":scenarios,"home_win_range":[min(vals),max(vals)],
             "winner_changes_under_scenario":min(vals)<.5<=max(vals),
             "unexpected_direction_flags":directions,"scenario_validation":"DIRECTION_UNRESOLVED" if directions else "UNVALIDATED", "research_only":True,
             "lineup_confirmed":False,"official_pick":False})
    return {"schema":"cbb_availability_sensitivity_v1","captured_utc":captured.isoformat(),
       "note":"Counterfactual range is not a confidence interval; no scenario likelihood or causal injury impact validated. Never infer out from missing roster entry.",
       "games":output}
def self_test():
    a=np.arange(46.);b=a+100
    assert np.array_equal(splice(a,b,False,False),a)
    assert np.array_equal(splice(a,b,True,False),np.r_[a[:22],b[22:34],a[34:]])
    assert np.array_equal(splice(a,b,False,True),np.r_[a[:34],b[34:]])
    from datetime import timedelta
    now=datetime.now(timezone.utc);tip=(now+timedelta(hours=1)).isoformat()
    g={"game_id":"1","tip_utc":tip,"home_team_id":"2","away_team_id":"3"}
    cov={"games":[],"teams":{"2":{"season_roster":[{"id":"9"}],"season_roster_source":{"captured_utc":now.isoformat()}}}}
    d={"home":{"players":[{"id":"8","name":"P","expected_minutes":30}]},"away":{"players":[]}}
    e=evidence_for_game(g,cov,d,now)
    assert not e["home"]["roster_mismatch_not_confirmed_out"]
    assert e["home"]["roster_identity_diagnostic"]["coverage_state"]=="IDENTITY_OR_SAMPLE_UNRESOLVED"
    assert canonical_id("123.0")==canonical_id("123")=="123"
    assert not e["home"]["reported_injuries"] and e["home"]["availability_state"]=="UNVERIFIED"
    assert not e["home"]["confirmed_lineup"]
    print("PASS sensitivity side isolation, no false availability confirmation",flush=True)
def main():
    a=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):a.add_argument("--"+n,action="append")
    a.add_argument("--coverage");a.add_argument("--out");a.add_argument("--self-test",action="store_true");p=a.parse_args()
    self_test()
    if p.self_test:return
    r=run(read_data(p.schedule),read_data(p.team_box),read_data(p.player_box),json.loads(Path(p.coverage).read_text()),datetime.now(timezone.utc))
    Path(p.out).write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+"\n")
    games=r["games"]
    print("SENSITIVITY_RESULT",json.dumps({"games":len(games),"winner_flips":sum(g["winner_changes_under_scenario"] for g in games),
      "roster_discrepancies":sum(len(e["roster_mismatch_not_confirmed_out"]) for g in games for e in g["evidence"].values()),
      "direction_flag_games":sum(bool(g["unexpected_direction_flags"]) for g in games),
      "comparable_roster_sides":sum(e["roster_identity_diagnostic"]["coverage_state"]=="COMPARABLE" for g in games for e in g["evidence"].values()),
      "unresolved_roster_sides":sum(e["roster_identity_diagnostic"]["coverage_state"]!="COMPARABLE" for g in games for e in g["evidence"].values()),
      "max_probability_range":max((g["home_win_range"][1]-g["home_win_range"][0] for g in games),default=0)},sort_keys=True),flush=True)
if __name__=="__main__":main()
