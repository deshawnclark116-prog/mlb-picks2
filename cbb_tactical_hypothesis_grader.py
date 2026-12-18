"""Prospective film/news hypotheses: test directional execution, not win probabilities.
An explicit comparison rule is frozen before tip; missing data stays pending/ungradeable.
Historical boxes lack publication timestamps, so baseline uses conservative UTC cutoff.
"""
import argparse,json,math
from datetime import timedelta
from pathlib import Path
from cbb_human_intelligence import dt,https
from cbb_human_novelty_audit import ident
from cbb_competitive_research import load

METRICS={"opponent_two_point_pct","own_turnover_rate","rebound_share","first_half_margin"}
def validate(e,r):
    if e["game_id"]!=r["id"] or e["receipt_sha"]!=r["sha"] or e["team_id"]!=r[e["side"]]:raise ValueError("Receipt/team mismatch")
    if not dt(r["seen"])<=dt(e["frozen_at"])<dt(r["tip"]):raise ValueError("Late hypothesis")
    if not https(e["source_url"]) or dt(e["source_observed_at"])>dt(e["frozen_at"]):raise ValueError("Invalid source")
    if e["metric"] not in METRICS or e["direction"] not in ("lower","higher") or e["reference"] not in ("prior_three","half_share"):raise ValueError("Invalid comparison")
    if e["reference"]=="half_share" and e["metric"]!="rebound_share":raise ValueError("Half share only for rebounds")
    if not e["interpretation"].strip():raise ValueError("Interpretation required")
def metric(b,o,kind):
    if b is None or o is None:return None
    if kind=="first_half_margin":
        if b.get("half") is None or o.get("half") is None:return None
        return b["half"]-o["half"]
    if kind=="opponent_two_point_pct":
        if not {"fga","fgm","tpa","tpm"}<=o.keys():return None
        denom=o["fga"]-o["tpa"]
        return (o["fgm"]-o["tpm"])/denom if denom>0 else None
    if kind=="own_turnover_rate":
        if not {"poss","to"}<=b.keys() or "poss" not in o:return None
        pace=(b["poss"]+o["poss"])/2
        return b["to"]/pace if pace>0 else None
    if kind=="rebound_share":
        if not {"or","dr"}<=b.keys() or not {"or","dr"}<=o.keys():return None
        a=b["or"]+b["dr"];c=o["or"]+o["dr"]
        return a/(a+c) if a+c>0 else None
    raise ValueError(kind)
def grade(events,receipts,games,boxes,frozen_baselines=None):
    out=[];seen=set();byid={g["id"]:g for g in games}
    frozen={(x["game_id"],x["team_id"],x["metric"]):x for x in (frozen_baselines or [])}
    for e in events:
        r=receipts[e["game_id"]];validate(e,r)
        k=(e["game_id"],e["team_id"],e["metric"])
        if k in seen:raise ValueError("Duplicate hypothesis")
        seen.add(k);t=e["team_id"];opp=r["a" if e["side"]=="h" else "h"]
        cutoff=dt(r["seen"]).date()-timedelta(days=1)
        earlier=sorted([g for g in games if g["completed"] and g["day"]<cutoff and t in (g["h"],g["a"])],key=lambda g:(g["day"],g["id"]),reverse=True)[:3]
        vals=[]
        for g in earlier:
            ot=g["a"] if g["h"]==t else g["h"]
            vals.append(metric(boxes.get((g["id"],t)),boxes.get((g["id"],ot)),e["metric"]))
        ref=.5 if e["reference"]=="half_share" else (sum(vals)/3 if len(vals)==3 and all(v is not None for v in vals) else None)
        reference_ids=[g["id"] for g in earlier]
        if frozen_baselines is not None:
            old=frozen.get(k)
            if old is None or any(old.get(key)!=e.get(key) for key in ("receipt_sha","frozen_at","direction","reference","source_url")):raise ValueError("Frozen baseline mismatch")
            if "baseline_supplement_observed_at" in old:
                if e["metric"]!="first_half_margin" or not dt(e["frozen_at"])<=dt(old["baseline_supplement_observed_at"])<dt(r["tip"]) or not https(old.get("baseline_source","")):
                    raise ValueError("Invalid or late baseline supplement")
            ref=old["reference_value"];vals=old["prior_values"];reference_ids=old["reference_game_ids"]
        g=byid.get(e["game_id"]);actual=None
        if r["g"] is None or not g or not g["completed"]:status="pending"
        else:
            if frozen_baselines is None:raise ValueError("Final grading requires frozen baseline artifact")
            if (g["h"],g["a"])!=(r["h"],r["a"]) or (g["hs"],g["as"])!=(r["g"][1],r["g"][2]):raise ValueError("Game outcome mismatch")
            actual=metric(boxes.get((g["id"],t)),boxes.get((g["id"],opp)),e["metric"])
            if actual is None or ref is None:status="missing_metric_or_baseline"
            elif abs(actual-ref)<1e-9:status="tie"
            elif (actual<ref)==(e["direction"]=="lower"):status="supported"
            else:status="not_supported"
        out.append(dict(**e,baseline_cutoff_exclusive=str(cutoff),reference_game_ids=reference_ids,
                        prior_values=vals,reference_value=ref,actual_value=actual,status=status))
    return out
def attach_halves(games,boxes,pbp_games):
    """Use only validated play-by-play whose participants and final scores match."""
    byid={g["id"]:g for g in games if g["completed"]}
    for g in pbp_games:
        old=byid.get(g["id"]);state=g.get("state")
        if not old or not state:continue
        if (old["h"],old["a"],old["hs"],old["as"])!=(g["h"],g["a"],g["hs"],g["as_"]):continue
        for side in ("h","a"):
            half=state["half_home" if side=="h" else "half_away"]
            if not 0<=half<=g["hs" if side=="h" else "as_"]:raise ValueError("Invalid halftime score")
            boxes.setdefault((g["id"],g[side]),{})["half"]=half

def load_data(schedule,team):
    import pandas as pd
    s=pd.read_parquet(schedule);p=pd.read_parquet(team);boxes={}
    fields=("field_goals_attempted","field_goals_made","three_point_field_goals_attempted","three_point_field_goals_made","free_throws_attempted","offensive_rebounds","defensive_rebounds","total_turnovers")
    for gid,t,*v in p[["game_id","team_id",*fields]].itertuples(index=False,name=None):
        try:v=list(map(float,v))
        except (ValueError,TypeError):continue
        if not all(math.isfinite(x) and x>=0 for x in v):continue
        fga,fgm,tpa,tpm,fta,oreb,dr,to=v;poss=fga-oreb+to+.475*fta
        if not 35<=poss<=140 or not 20<=fga or not 0<=tpm<=min(tpa,fgm) or fgm>fga or tpa>fga or fgm-tpm>fga-tpa:continue
        boxes[(ident(gid),ident(t))]=dict(fga=fga,fgm=fgm,tpa=tpa,tpm=tpm,dr=dr,to=to,poss=poss,half=None)
        boxes[(ident(gid),ident(t))]["or"]=oreb
    games=[]
    for r in s.drop_duplicates("game_id",keep="last").to_dict("records"):
        t=pd.to_datetime(r["game_date_time"],utc=True,errors="coerce")
        if pd.isna(t):continue
        games.append(dict(id=ident(r["game_id"]),day=t.date(),h=ident(r["home_id"]),a=ident(r["away_id"]),hs=r["home_score"],as_=r["away_score"],completed=str(r["status_type_completed"]).lower() in {"true","1","1.0"}))
        games[-1]["as"]=games[-1].pop("as_")
    return games,boxes
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--hypotheses",type=Path,required=True);p.add_argument("--archive",type=Path,required=True);p.add_argument("--schedule",type=Path,required=True);p.add_argument("--team",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--frozen-baselines",type=Path);p.add_argument("--pbp-data",type=Path);p.add_argument("--pbp-season",type=int,default=2027);a=p.parse_args()
    games,boxes=load_data(a.schedule,a.team);r={r["id"]:r for r in load(a.archive)}
    if a.pbp_data:
        from cbb_game_state_research import load_season
        attach_halves(games,boxes,load_season(a.pbp_data,a.pbp_season))
    d=grade(json.loads(a.hypotheses.read_text())["events"],r,games,boxes,json.loads(a.frozen_baselines.read_text()) if a.frozen_baselines else None);a.out.write_text(json.dumps(d,indent=2)+"\n");print(json.dumps(d,indent=2))
