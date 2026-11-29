"""Independent V3 and joint uncertainty prospective forecasts.
Past UTC dates only for training. No legacy projection imports. Actual
current-day results are deliberately excluded even if already final.
All predictions must be written before scheduled tip.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime,timezone,timedelta,date
import numpy as np
from cbb_independent_player_simulator import Engine,read,parse_team,parse_players,events,ident,yes,counts,simulate
from cbb_independent_population_priors import fit,forecast,group
from cbb_independent_event_likelihood import player_offset
from cbb_independent_joint_game_uncertainty import observation,moments,joint_sim
import pandas as pd

def live(schedule,asof):
    s=schedule.copy();s["tip"]=pd.to_datetime(s.game_date_time,utc=True,errors="coerce")
    s=s.dropna(subset=["tip"]).sort_values("tip").drop_duplicates("game_id",keep="last")
    out=[]
    for r in s.to_dict("records"):
        tip=r["tip"].to_pydatetime();g,h,a=map(ident,(r.get("game_id"),r.get("home_id"),r.get("away_id")))
        if not g or not h or not a or h==a or int(r["season"])!=2027 or not asof<tip<=asof+timedelta(hours=36):continue
        if yes(r.get("status_type_completed")):continue
        names=[str(r.get(k) or "") for k in ("home_display_name","away_display_name")]
        if any(x.strip().lower() in ("","tbd","tba","nan","none","unknown") for x in names):continue
        out.append({"id":g,"h":h,"a":a,"home":names[0],"away":names[1],"season":2027,"tip":tip.isoformat(),"neutral":yes(r.get("neutral_site"))})
    return out

def replay(rs,asof):
    days=defaultdict(list);e=Engine();past=[];participation=Counter();obs=[];last=None;lastsy=None
    for r in rs:
        if r["tip"][:10]<asof.date().isoformat():days[r["tip"][:10]].append(r)
    assert days
    for d,rows in sorted(days.items()):
        day=date.fromisoformat(d).toordinal();sy=rows[0]["season"];assert all(r["season"]==sy for r in rows)
        # Reproduce the historical out-of-season uncertainty training recipe,
        # with only 2025/26 residuals in the frozen joint shock model.
        collect=sy in (2025,2026)
        if collect and (last is None or day-last>=7 or sy!=lastsy):
            params=fit(past,sy,day);last=day;lastsy=sy
        lp=e.league()
        for r in rows:
            h,a=r["h"],r["a"];gh=group(participation[sy-1,h]);ga=group(participation[sy-1,a]);sign=0 if r["neutral"] else 1
            if collect:obs.append(observation(r,forecast(e,r,day,params,gh,ga)))
            for t,o,g,og,b,v in ((h,a,gh,ga,r["box"][0],sign),(a,h,ga,gh,r["box"][1],-sign)):
                n,dn=counts(b);off,_,_=player_offset(e,t,sy,day,lp)
                past.append((sy,day,t,o,g,og,n,dn,v,off))
        for r in rows:
            participation[sy,r["h"]]+=1;participation[sy,r["a"]]+=1
        e.update_day(rows,day)
    assert len(obs)>=1000
    today=asof.date().toordinal();params=fit(past,2027,today);assert params
    return e,participation,params,moments(obs),max(days),sum(map(len,days.values()))

def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append",required=True)
    p.add_argument("--out",required=True);a=p.parse_args()
    asof=datetime.now(timezone.utc)
    t=parse_team(read(a.team_box));pl=parse_players(read(a.player_box));s=read(a.schedule);rs,source=events(s,t,pl)
    up=live(s,asof)
    if not up:
        result={"schema":"cbb_challenger_pretip_v1","research_only":True,"data_asof_utc":asof.isoformat(),"captured_utc":datetime.now(timezone.utc).isoformat(),"games":[]}
    else:
        e,c,params,cal,last_day,n=replay(rs,asof)
        games=[]
        for r in up:
            tip=datetime.fromisoformat(r["tip"]);day=tip.date().toordinal()
            f=forecast(e,r,day,params,group(c[2026,r["h"]]),group(c[2026,r["a"]]))
            raw=simulate(r,f);joint=joint_sim(r,f,*cal[:2],False);mean=joint_sim(r,f,*cal[:2],True)
            pred={"independent_v3":raw,"independent_joint":joint,"independent_joint_mean":mean}
            games.append({"game_id":r["id"],"home_team_id":r["h"],"away_team_id":r["a"],"home":r["home"],"away":r["away"],"tip_utc":r["tip"],"neutral_site":r["neutral"],
                "verified_lineups":False,"known_player_share":f[5],"minimum_current_games":f[6],
                "models":{k:{"p_home_win":v["p_home"],"p_away_win":1-v["p_home"]} for k,v in pred.items()},
                "score_models":{k:{"home_margin":v["margin"],"total":v["total"]} for k,v in pred.items()}})
        captured=datetime.now(timezone.utc)
        games=[g for g in games if datetime.fromisoformat(g["tip_utc"])>captured]
        result={"schema":"cbb_challenger_pretip_v1","research_only":True,"data_asof_utc":asof.isoformat(),"captured_utc":captured.isoformat(),"games":games,
            "source":source,"last_training_utc_day":last_day,"training_games":n,"joint_prior_forecasts":cal[2]["prior_games"],
            "note":"Fresh weekly-fit recipe refitted at capture; training excludes all capture-day games; no confirmed availability."}
    Path(a.out).write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("INDEPENDENT_FORWARD_CAPTURE",json.dumps({"captured":result["captured_utc"],"games":len(result["games"]),"last_training_utc_day":result.get("last_training_utc_day")},sort_keys=True),flush=True)
if __name__=="__main__":main()
