"""Player-specific shot generation under an opposing defense.
Accept only games where event shots reconcile to team totals AND shooter
IDs reconcile to historical player boxes. No current availability claims.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict,Counter,deque
from datetime import date
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,mask,targets,reverse,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison
from cbb_dynamic_state_research import scores,day_ci
from cbb_shot_process_research import parse_shot,shot_features,MIX,RATE,VALUE
from cbb_game_state_process_research import ident

def extract(frame,boxes,players):
    lookup={(ident(g),ident(t)):v for (g,t),v in boxes.items()}
    pmap={(ident(g),ident(t)):{ident(p) for p in v if ident(p)} for (g,t),v in players.items()}
    teams=defaultdict(lambda:np.zeros((4,2)));byplayer=defaultdict(lambda:defaultdict(lambda:np.zeros((4,2))))
    counts=Counter();seen=set();bad=set()
    for r in frame.itertuples(index=False):
        g,t=ident(r.game_id),ident(r.team_id)
        if g:seen.add(g)
        shot=parse_shot(r.text,r.type_text)
        if shot is None or (g,t) not in lookup:continue
        j,m=shot;teams[(g,t)][j]+=np.array([1,m])
        counts["shot_events"]+=1;p=ident(r.athlete_id_1)
        if not p or p not in pmap.get((g,t),set()):
            bad.add((g,t));counts["unmatched_shooter"]+=1;continue
        byplayer[(g,t)][p][j]+=np.array([1,m])
    bygame=defaultdict(list)
    for g,t in lookup:
        if g in seen:bygame[g].append(t)
    out={};team_out={}
    for g,ts in bygame.items():
        if len(ts)!=2:continue
        counts["box_joined"]+=1
        if any((g,t) not in teams or not np.allclose([teams[(g,t)][:,0].sum(),teams[(g,t)][:,1].sum(),teams[(g,t)][2,1]],[lookup[(g,t)][k] for k in ("fga","fgm","three")]) for t in ts):
            counts["team_reconciliation_failed"]+=1;continue
        for t in ts:team_out[(g,t)]=teams[(g,t)]
        if any((g,t) in bad for t in ts):
            counts["player_identity_failed"]+=1;continue
        for t in ts:
            assert np.allclose(sum(byplayer[(g,t)].values()),teams[(g,t)])
            out[(g,t)]=dict(byplayer[(g,t)])
        counts["verified_player_games"]+=1
    return team_out,out,dict(counts)

def player_features(rows,base,players,teamshots,playershots):
    days=defaultdict(list);hist=defaultdict(lambda:deque(maxlen=8));career={};defense={};out={};audit=Counter()
    for r in rows:days[r["tip_utc"][:10]].append(r)
    def get(store,k,sy,today,shape):
        if k not in store:return np.zeros(shape)
        v,old,last=store[k]
        return v*.45**max(0,sy-old)*.99**max(0,today-last)
    def side(t,opp,sy,today):
        past=[v for s,v in hist[t] if s==sy]
        d=get(defense,opp,sy,today,(4,2))
        dm=(d[:,0]+100*MIX)/(d[:,0].sum()+100)
        dr=(d[:,1]+45*RATE)/(d[:,0]+45)
        ids=sorted({p for v in past for p in v})
        w=np.array([.78**i for i in range(len(past)-1,-1,-1)])
        minutes={p:float(w@np.array([v.get(p,0.) for v in past])/w.sum()) for p in ids}
        scale=200/max(200,sum(minutes.values()))
        minutes={p:min(40.,m*scale) for p,m in minutes.items()}
        unknown=200-sum(minutes.values())
        attempt=np.zeros(4);make=np.zeros(4);neutral=np.zeros(4);known=0.;playerscore=[]
        for p,m in minutes.items():
            v=get(career,p,sy,today,(4,3))
            # Per-minute shot generation, separately shrunk from conversion.
            rates=(v[:,0]+100*.30*MIX)/(v[0,2]+100)
            shotrate=(v[:,1]+30*RATE)/(v[:,0]+30)
            matchup=expit(logit(np.clip(shotrate,.05,.95))+logit(np.clip(dr,.05,.95))-logit(RATE))
            raw=rates*m
            adj=raw*np.sqrt(dm/np.maximum(MIX,.01))
            attempt+=adj;make+=adj*matchup;neutral+=raw*shotrate
            known+=m*float(v[0,2]>=100)
            playerscore.append(float((adj*matchup)@VALUE))
        raw=unknown*.30*MIX;adj=raw*np.sqrt(dm/np.maximum(MIX,.01))
        attempt+=adj;make+=adj*dr;neutral+=raw*RATE
        pc=sorted(playerscore,reverse=True)
        return np.r_[attempt,make,neutral,make-neutral,dm,dr,make@VALUE,neutral@VALUE,
            sum(pc[:2])/max(1,sum(pc)),known/200,unknown/200,len(past),d[:,0].sum()]
    for day,rs in sorted(days.items()):
        today=date.fromisoformat(day).toordinal();pending=[]
        for r in rs:
            g=r["game_id"];h,a=r["home_team_id"],r["away_team_id"];sy=r["season"]
            x=base[g];half=(len(x)-22)//2;hv=side(h,a,sy,today);av=side(a,h,sy,today)
            out[g]=np.r_[x[:22],x[22:22+half],hv,x[22+half:],av]
            audit["games"]+=1;audit["both_known_half"]+=int(min(hv[-4],av[-4])>=.5)
            if "y" not in r:continue
            for t,opp in ((h,a),(a,h)):
                p=players.get((g,t),{})
                if p:pending.append((sy,t,p,teamshots.get((ident(g),ident(opp))),playershots.get((ident(g),ident(t)))))
        for sy,t,p,ds,ps in pending:
            mins={ident(pid):float(v[0]) for pid,v in p.items() if ident(pid)}
            total=sum(mins.values())
            if total>=150:hist[t].append((sy,{pid:m*200/total for pid,m in mins.items()}))
            if ds is not None:
                defense[t]=(get(defense,t,sy,today,(4,2))+ds,sy,today)
            if ps is not None:
                # Include zero-attempt players from verified games, not from
                # unverified shot records. Career minutes use the same sample.
                for pid,m in mins.items():
                    v=get(career,pid,sy,today,(4,3))
                    v[:,:2]+=ps.get(pid,np.zeros((4,2)));v[:,2]+=m
                    career[pid]=(v,sy,today)
                audit["verified_side_updates"]+=1
    return out,dict(audit)

def run(rows,boxes,players,teamshots,playershots,source):
    tr=[r for r in rows if r["season"] in (2023,2024)]
    va=[r for r in rows if r["season"]==2025]
    te=[r for r in rows if r["season"]==2026]
    cu=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(tr,va,te,cu)))>=200
    assert max(r["tip_utc"] for r in tr)<min(r["tip_utc"] for r in va)
    assert max(r["tip_utc"] for r in va)<min(r["tip_utc"] for r in te)
    assert max(r["tip_utc"] for r in te)<min(r["tip_utc"] for r in cu)
    ext=features(rows,boxes);roster=roster_features(rows,players,ext);graph=schedule_graph_features(rows,boxes,roster)
    team,_=shot_features(rows,graph,teamshots);person,audit=player_features(rows,team,players,teamshots,playershots)
    print("PLAYER_SHOT_COVERAGE",json.dumps(audit,sort_keys=True),flush=True)
    out={"promotion_allowed":False,"source":source,"coverage":audit,"note":"Player shot descriptions and estimated minutes only, not individual defender assignments or verified lineups. Historical cohorts inspected.","cohorts":{}}
    if audit["both_known_half"]<.25*audit["games"]:
        out["state"]="BLOCKED_INSUFFICIENT_PLAYER_SHOT_HISTORY";return out
    elo=elo_predict_all(rows);configs={"graph":graph,"team":team,"player":person}
    sd={k:scales(va,predict(challenger(tr,v),va,v)) for k,v in configs.items()}
    for name,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        ps={};ms={}
        for k,v in configs.items():
            m=predict(challenger(fit,v),ev,v);q=direct_predict(direct_model(fit,v,elo),ev,v,elo)
            ms[k]=m;ps[k+"_blend"]=(q+probabilities(ev,m,sd[k]))/2
        ps["incumbent"]=ps["graph_blend"];ps["player_half_blend"]=(ps["graph_blend"]+ps["player_blend"])/2
        fixed=fixed_comparison(ev,ms["graph"],ps)
        res={"scores":{k:scores(ev,p) for k,p in ps.items()},"score_mae":{k:abs(m-targets(ev)).mean(axis=0).tolist() for k,m in ms.items()},"equal_coverage":fixed["equal_coverage"],"moderate":fixed["incumbent_60_to_80"],
          "ci":{k:{label:day_ci(ev,ps[k],ps["team_blend"],m) for label,m in (("all",np.ones(len(ev),bool)),("competitive",abs(ms["graph"][:,0])<=10),("neutral",mask(ev)))} for k in ("player_blend","player_half_blend")}}
        out["cohorts"][name]=res;print("PLAYER_SHOT_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
    return out
def self_test():
    f=pd.DataFrame([{"game_id":1,"team_id":t,"type_text":"LayUpShot","text":"X made Layup","athlete_id_1":p} for t,p in [(1,11),(2,22)]])
    boxes={("1",str(t)):{"fga":1,"fgm":1,"three":0} for t in (1,2)}
    players={("1","1"):{"11":(40,2)},("1","2"):{"22":(40,2)}}
    team,person,a=extract(f,boxes,players)
    assert a["verified_player_games"]==1 and len(person)==2
    f.loc[0,"athlete_id_1"]=999
    team,person,a=extract(f,boxes,players)
    assert len(team)==2 and not person and a["player_identity_failed"]==1
    print("PASS shooter identity and independent shot reconciliation",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule","pbp"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box);rows,_=build_rows(read_data(a.schedule),t,pl)
    b,ps=box_data(t,pl);ts={};pps={};source={}
    for f in a.pbp:
        q,r,audit=extract(pd.read_parquet(f,columns=["game_id","team_id","athlete_id_1","type_text","text"]),b,ps)
        if set(ts)&set(q):raise ValueError("duplicate source")
        ts.update(q);pps.update(r);source[Path(f).name]=audit
        print("PLAYER_SHOT_SOURCE",Path(f).name,json.dumps(audit,sort_keys=True),flush=True)
    result=run(rows,b,ps,ts,pps,source);Path(a.out).write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
