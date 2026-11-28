"""Research: player-minute forecasting, roster shocks, live injury coverage.
Historical features NEVER use same-game participation or current injury feeds.
Live ESPN entries are timestamped reported status, not confirmed lineups.
"""
import argparse,json,math
from collections import defaultdict,deque
from datetime import datetime,timezone,timedelta
from pathlib import Path
from urllib.request import Request,urlopen
import numpy as np
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_challenger_forward_freeze import future_elo
from cbb_v2_opponent_rest_research import (features,roster_features,schedule_graph_features,
    reverse,mask,targets,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison)
from cbb_style_matchup_research import day_ci,scores

URL="https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/injuries"
UNKNOWN="__unobserved_replacement__"
def time(s):
    try:
        t=datetime.fromisoformat(str(s).replace("Z","+00:00"))
        return t.astimezone(timezone.utc) if t.tzinfo else None
    except (ValueError,TypeError):return None
def parse_feed(doc,asof):
    if not isinstance(doc,dict) or not isinstance(doc.get("injuries"),list):
        raise ValueError("unrecognized injury response")
    out={}; rejected=0
    for e in doc["injuries"]:
        if not isinstance(e,dict):rejected+=1;continue
        team=str((e.get("team") or {}).get("id") or "")
        athlete=e.get("athlete") or {};pid=str(athlete.get("id") or "")
        status=str(e.get("status") or "").lower().strip()
        when=time(e.get("date"))
        if not team or not pid or when is None or when>asof or asof-when>timedelta(days=7):
            rejected+=1;continue
        if status not in ("out","questionable","day-to-day","doubtful","probable","available"):
            rejected+=1;continue
        key=(team,pid);old=out.get(key)
        if old and time(old["reported_utc"])>=when:continue
        out[key]={"status":status,"reported_utc":when.isoformat(),"source":URL,
                  "name":athlete.get("displayName")}
    return out,rejected
def fetch_feed(asof):
    try:
        with urlopen(Request(URL,headers={"User-Agent":"CBBResearch/1.0","Accept":"application/json"}),timeout=20) as f:
            doc=json.load(f)
        statuses,rejected=parse_feed(doc,asof)
        return statuses,{"state":"REPORTED_ENTRIES_ONLY" if statuses else "EMPTY_NO_COVERAGE_ASSERTION",
                         "source":URL,"captured_utc":asof.isoformat(),"fresh_entries":len(statuses),"rejected":rejected}
    except Exception as e:
        return {},{"state":"UNAVAILABLE","source":URL,"error":type(e).__name__,"captured_utc":asof.isoformat()}

def allocate(weights,excluded=()):
    # Exact 200 regulation player-minutes, each known player at most 40.
    weights={k:max(0.,float(v)) for k,v in weights.items() if k not in excluded and v>0}
    result={};remaining=200.
    while weights and remaining>1e-9:
        total=sum(weights.values())
        capped=[k for k,v in weights.items() if remaining*v/total>=40]
        if not capped:
            result.update({k:remaining*v/total for k,v in weights.items()})
            remaining=0.;break
        for k in capped:
            result[k]=40.;remaining-=40.;del weights[k]
    result[UNKNOWN]=max(0.,remaining)
    assert abs(sum(result.values())-200)<1e-6
    return result

def rotations(rows,playerstats,base,statuses=None,scenario=False):
    statuses=statuses or {}; days=defaultdict(list); history=defaultdict(lambda:deque(maxlen=12))
    career=defaultdict(lambda:[0.,0.]); names={};out={};details={};validation=[]
    for r in rows:days[r["tip_utc"][:10]].append(r)
    def forecast(team,season,game_id,live):
        allpast=list(history[team]);cur=[p for s,p in allpast if s==season][-8:]
        old=[p for s,p in allpast if s==season-1][-6:]
        # Prior season alone is NOT today's roster: unknown until a current appearance.
        players=sorted({pid for p in cur for pid in p})
        w=np.array([.78**i for i in range(len(cur)-1,-1,-1)])
        minute={};rate={};active={};var={};status_rows={}
        for pid in players:
            arr=np.array([p.get(pid,(0.,0.))[0] for p in cur])
            raw=float(w@arr/w.sum())
            active[pid]=float(w@(arr>0)/w.sum())
            var[pid]=float(np.sqrt(w@(arr-raw)**2/w.sum()))
            minute[pid]=raw
            m,p=career[pid];rate[pid]=(p+32.)/(m+100.)
            if live and (team,pid) in statuses:status_rows[pid]=statuses[(team,pid)]
        expected=allocate(minute)
        # Only reported OUT changes weights; uncertain statuses are explicit flags,
        # not invented probabilities. Empty feed never marks a player available.
        excluded=[pid for pid,v in status_rows.items() if v["status"]=="out"]
        adjusted=allocate(minute,excluded) if scenario and live else expected
        rot=adjusted
        pts=sum(m*rate.get(pid,.32) for pid,m in rot.items())
        spread=sum(m*var.get(pid,12.) for pid,m in rot.items())/200
        known=sum(m for pid,m in rot.items() if pid!=UNKNOWN and career[pid][0]>=100)/200
        sorted_m=sorted((v for k,v in rot.items() if k!=UNKNOWN),reverse=True)
        old_ids={pid for p in old for pid in p}
        return_minutes=sum(v for pid,v in rot.items() if pid in old_ids)/200
        last=cur[-1] if cur else {}
        recently_missing=sum(v for pid,v in expected.items() if pid!=UNKNOWN and pid not in last)
        uncertain=sum(expected.get(pid,0.) for pid,v in status_rows.items() if v["status"] in ("questionable","day-to-day","doubtful"))
        # Features used for fitting do not encode live report status; only
        # rotation composition is changed in the out-player scenario.
        x=np.array([pts,spread,known,sum(sorted_m[:5])/200,
                    sum(sorted_m[:3])/200,rot.get(UNKNOWN,0.)/200,return_minutes,
                    recently_missing/200,len(cur),len(players),
                    sum(v*active.get(pid,0.) for pid,v in rot.items())/200,
                    sum(v for pid,v in rot.items() if rate.get(pid,0.)>=.5)/200])
        detail={"observed_games":len(cur),"unknown_minutes":rot.get(UNKNOWN,0.),
          "reported_out_minutes_before_adjustment":sum(expected.get(pid,0.) for pid in excluded),
          "reported_uncertain_minutes":uncertain,"confirmed_starting_five":False,
          "players":[{"id":pid,"name":names.get(pid,pid),"expected_minutes":round(expected.get(pid,0.),2),
                      "scenario_minutes":round(rot.get(pid,0.),2),"points_per_minute_prior":round(rate[pid],3),
                      "status":status_rows.get(pid,{}).get("status","UNVERIFIED"),
                      "reported_utc":status_rows.get(pid,{}).get("reported_utc")}
                     for pid in sorted(players,key=lambda p:-expected.get(p,0.))],
          "unmatched_reported_players":[{"id":pid,**v} for (t,pid),v in statuses.items() if live and t==team and pid not in players]}
        return x,detail,rot
    for day,games in sorted(days.items()):
        pending=[]
        for r in games:
            gid=r["game_id"];season=r["season"];live="y" not in r
            x=base[gid];half=(len(x)-22)//2;side=[];d={}
            for label,t in (("home",r["home_team_id"]),("away",r["away_team_id"])):
                feat,det,mins=forecast(t,season,gid,live)
                side.append(feat);d[label]=det
                if not live:
                    p=playerstats.get((gid,t),{})
                    if p:
                        # Normalize overtime to regulation equivalent.
                        raw=sum(v[0] for v in p.values())
                        if raw>=150:
                            actual={pid:200*v[0]/raw for pid,v in p.items()}
                            ids=set(actual)|set(mins)
                            ae=sum(abs(actual.get(pid,0)-mins.get(pid,0)) for pid in ids)
                            top=set(sorted(actual,key=actual.get,reverse=True)[:5])
                            pred=set(sorted((k for k in mins if k!=UNKNOWN),key=mins.get,reverse=True)[:5])
                            validation.append({"game_id":gid,"season":season,"observed":det["observed_games"],
                                "absolute_minute_error":ae,"top5_overlap":len(top&pred),"top5_actual":len(top)})
                        pending.append((t,season,p))
            out[gid]=np.r_[x[:22],x[22:22+half],side[0],x[22+half:],side[1]]
            details[gid]=d
        for t,season,p in pending:
            history[t].append((season,p))
            for pid,v in p.items():
                career[pid][0]+=v[0];career[pid][1]+=v[1]
                names[pid]=v[2] if len(v)>2 else pid
    return out,details,validation

def run(rows,boxes,playerstats):
    train=[r for r in rows if r["season"] in (2023,2024)]
    val=[r for r in rows if r["season"]==2025]
    test=[r for r in rows if r["season"]==2026]
    current=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(train,val,test,current)))>=200
    assert max(r["tip_utc"] for r in train)<min(r["tip_utc"] for r in val)
    assert max(r["tip_utc"] for r in val)<min(r["tip_utc"] for r in test)
    assert max(r["tip_utc"] for r in test)<min(r["tip_utc"] for r in current)
    ext=features(rows,boxes);roster=roster_features(rows,playerstats,ext);graph=schedule_graph_features(rows,boxes,roster)
    rotation,_,validation=rotations(rows,playerstats,graph)
    elo=elo_predict_all(rows)
    gs=scales(val,predict(challenger(train,graph),val,graph))
    rs=scales(val,predict(challenger(train,rotation),val,rotation))
    out={"promotion_allowed":False,"note":"historical minutes inference only; no historical injury report archive, no verified availability backtest","cohorts":{}}
    for name,fit,ev in (("development_2025",train,val),("historical_2026",train+val,test),("reconstructed_2027_pre_nov27",train+val+test,current)):
        gp=direct_predict(direct_model(fit,graph,elo),ev,graph,elo)
        gm=predict(challenger(fit,graph),ev,graph);gb=(gp+probabilities(ev,gm,gs))/2
        rp=direct_predict(direct_model(fit,rotation,elo),ev,rotation,elo)
        rm=predict(challenger(fit,rotation),ev,rotation);rb=(rp+probabilities(ev,rm,rs))/2
        ps={"incumbent":gp,"graph_blend":gb,"rotation_direct":rp,"rotation_blend":rb}
        fixed=fixed_comparison(ev,gm,ps);ids={r["game_id"] for r in ev}
        mv=[v for v in validation if v["game_id"] in ids and v["observed"]>=3]
        minute_report={"n_team_games":len(mv),"avg_absolute_minutes_error_total":float(np.mean([v["absolute_minute_error"] for v in mv])),
                       "top5_overlap_rate":sum(v["top5_overlap"] for v in mv)/max(1,sum(v["top5_actual"] for v in mv))}
        res={"scores":{k:scores(ev,p) for k,p in ps.items()},"fixed":fixed,"minutes":minute_report,
             "rotation_vs_graph_ci":day_ci(ev,rb,gb,np.ones(len(ev),bool)),
             "margin_total_mae":{"graph":np.mean(abs(gm-targets(ev)),axis=0).tolist(),
                                 "rotation":np.mean(abs(rm-targets(ev)),axis=0).tolist()}}
        out["cohorts"][name]=res
        print("ROTATION_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
    return out

def live_preview(schedule,teams,players,asof):
    rows,up=build_rows(schedule,teams,players,asof=asof)
    up=[r for r in up if r["season"]==2027 and asof<datetime.fromisoformat(r["tip_utc"])<=asof+timedelta(hours=36)]
    if not up:return {"state":"NO_UPCOMING_GAMES"}
    boxes,pstats=box_data(teams,players)
    ext=features(rows+up,boxes);roster=roster_features(rows+up,pstats,ext);graph=schedule_graph_features(rows+up,boxes,roster)
    normal,_,_=rotations(rows+up,pstats,graph)
    feed,meta=fetch_feed(asof)
    adjusted,detail,_=rotations(rows+up,pstats,graph,feed,scenario=True)
    fit=[r for r in rows if 2023<=r["season"]<=2026]
    train=[r for r in rows if r["season"] in (2023,2024)]
    val=[r for r in rows if r["season"]==2025]
    elo=future_elo(rows,up)
    model=direct_model(fit,normal,elo);mm=challenger(fit,normal)
    sd=scales(val,predict(challenger(train,normal),val,normal))
    b=direct_predict(model,up,normal,elo);a=direct_predict(model,up,adjusted,elo)
    bm=predict(mm,up,normal);am=predict(mm,up,adjusted)
    bp=(b+probabilities(up,bm,sd))/2;ap=(a+probabilities(up,am,sd))/2
    result=[]
    captured=datetime.now(timezone.utc)
    for i,r in enumerate(up):
        if datetime.fromisoformat(r["tip_utc"])<=captured:continue
        result.append({"game_id":r["game_id"],"tip_utc":r["tip_utc"],"home":r["home"],"away":r["away"],
                       "baseline_home_win":float(bp[i]),"reported_out_scenario_home_win":float(ap[i]),
                       "baseline_margin_total":bm[i].tolist(),"scenario_margin_total":am[i].tolist(),
                       "rotation":detail[r["game_id"]]})
    return {"state":"RESEARCH_ONLY","captured_utc":captured.isoformat(),"feed":meta,"confirmed_lineups":False,
            "note":"Scenarios are unvalidated injury impact estimates, not final picks.","games":result}

def self_test():
    assert allocate({})[UNKNOWN]==200
    a=allocate({str(i):20 for i in range(8)},["0"])
    assert "0" not in a and abs(sum(a.values())-200)<1e-6 and max(v for k,v in a.items() if k!=UNKNOWN)<=40
    now=datetime.now(timezone.utc)
    e={"team":{"id":"1"},"athlete":{"id":"2"},"status":"Out","date":now.isoformat()}
    status,_=parse_feed({"injuries":[e]},now);assert status[("1","2")]["status"]=="out"
    assert not parse_feed({"injuries":[]},now)[0]
    assert not parse_feed({"injuries":[dict(e,date=(now+timedelta(days=1)).isoformat())]},now)[0]
    def row(i,day,done=True):
        r={"game_id":str(i),"tip_utc":day+"T12:00:00+00:00","season":2027,"home_team_id":"1","away_team_id":"3",
           "neutral_site":True,"x":np.r_[0.,140.,1.,70.,np.arange(18.)]}
        if done:r["y"]=np.array([5.,145.])
        return r
    rows=[row(1,"2026-11-01"),row(2,"2026-11-01"),row(3,"2026-11-02",False)]
    p={(r["game_id"],"1"):{str(i):(25.,10.,"P"+str(i)) for i in range(8)} for r in rows}
    base={r["game_id"]:r["x"] for r in rows}
    x,_,_=rotations(rows,p,base)
    y,d,_=rotations(rows,p,base,status,True)
    assert np.array_equal(x["1"],x["2"]) and np.array_equal(x["1"],y["1"])
    assert d["3"]["home"]["reported_out_minutes_before_adjustment"]==25
    assert next(v for v in d["3"]["home"]["players"] if v["id"]=="2")["scenario_minutes"]==0
    assert not d["3"]["home"]["confirmed_starting_five"]
    assert np.allclose(reverse(reverse(np.stack(list(y.values())))),np.stack(list(y.values())))
    p[("3","1")]["2"]=(40.,40.,"P")
    z,_,_=rotations(rows,p,base);assert all(np.array_equal(x[k],z[k]) for k in x)
    print("PASS: minutes conservation, reported-out exclusion, no fake coverage, causal rotation, symmetry",flush=True)

def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--live-out");p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    s=read_data(a.schedule);t=read_data(a.team_box);pl=read_data(a.player_box)
    rows,_=build_rows(s,t,pl);b,players=box_data(t,pl)
    out=run(rows,b,players);Path(a.out).write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
    if a.live_out:
        live=live_preview(s,t,pl,datetime.now(timezone.utc))
        Path(a.live_out).write_text(json.dumps(live,sort_keys=True,indent=2)+"\n")
        games=live.get("games",[])
        print("LIVE_ROTATION",json.dumps({"games":len(games),"feed":live.get("feed"),"changed_games":sum(abs(g["baseline_home_win"]-g["reported_out_scenario_home_win"])>1e-9 for g in games)},sort_keys=True),flush=True)
if __name__=="__main__":main()
