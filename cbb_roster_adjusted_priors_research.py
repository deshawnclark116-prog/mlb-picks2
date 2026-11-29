"""Roster-conditioned preseason strength. Prior-season team state is not the
current roster's state. Update continuity only from prior observed current
season appearances, not future rosters or future minutes.
Transfer source strength is descriptive, not individual causal impact.
"""
import argparse,json
from collections import defaultdict,deque
from datetime import date
from pathlib import Path
import numpy as np
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,mask,targets,reverse,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison
from cbb_dynamic_state_research import state_features,scores,day_ci,INIT,OBS,DAILY,CARRY

def adaptive(rows,boxes,players,base):
    days=defaultdict(list)
    for r in rows:days[r["tip_utc"][:10]].append(r)
    states={};previous={};minute_history=defaultdict(lambda:deque(maxlen=6))
    affiliations=defaultdict(lambda:defaultdict(float))
    out={};diag=defaultdict(int);last_season=None
    def roster_prior(t,sy):
        current=[p for ss,p in minute_history[t] if ss==sy]
        totals=defaultdict(float)
        for p in current:
            for pid,z in p.items():totals[pid]+=max(0.,float(z[0]))
        total=sum(totals.values())
        old=previous.get(t)
        own=old[0] if old is not None and old[2]==sy-1 else np.zeros(3)
        if not total:
            return own*CARRY,np.array([0.,0.,0.,0.])
        ret=transfer=0.;source=np.zeros(3)
        for pid,mins in totals.items():
            prior=affiliations.get((sy-1,pid),{})
            if not prior:continue
            # Primary previous season team; multi-team history is not guessed.
            oldteam=max(prior,key=prior.get)
            if prior[oldteam]<40:continue
            oldstate=previous.get(oldteam)
            if oldstate is None or oldstate[2]!=sy-1:continue
            share=mins/total
            if oldteam==t:ret+=share
            else:
                transfer+=share;source+=share*oldstate[0]
        # Conservative prior: continuity preserves more of the old team
        # state; transfer-origin team strength is a weak contextual prior.
        # Do not treat unidentified newcomers as below-average players.
        weight=min(1.,len(current)/3)
        target=(.25+.55*ret)*own+.20*source
        adjusted=(1-weight)*CARRY*own+weight*target
        return adjusted,np.array([ret,transfer,1-ret-transfer,weight])
    for day,group in sorted(days.items()):
        today=date.fromisoformat(day).toordinal();sy=group[0]["season"]
        if last_season!=sy:
            # Copy only the terminal state observed before this season.
            previous={t:(s[0].copy(),s[1].copy(),s[2]) for t,s in states.items()}
            last_season=sy
        snaps={};evidence=defaultdict(list);pending=[]
        def snapshot(t):
            if t in snaps:return snaps[t]
            anchor,composition=roster_prior(t,sy)
            old=states.get(t)
            if old is None or old[2]!=sy:
                m=anchor.copy();v=INIT.copy();n=0
            else:
                m,v,_,last,n,old_anchor=old
                # Update only the unabsorbed portion of the preseason prior,
                # never repeatedly add the full anchor to the posterior.
                influence=3/(3+n)
                delta=anchor-old_anchor
                m=m+influence*delta
                v=np.minimum(INIT,v+DAILY*max(0,today-last)+influence*delta**2)
            snaps[t]=(m.copy(),v.copy(),n,anchor,composition)
            return snaps[t]
        for r in group:
            h,a=r["home_team_id"],r["away_team_id"];gid=r["game_id"]
            hm,hv,hn,ha,hc=snapshot(h);am,av,an,aa,ac=snapshot(a)
            x=base[gid];half=(len(x)-22)//2
            def vec(m,v,n,anchor,c):return np.r_[m,np.sqrt(v),m[0]-m[1],np.sqrt(v[0]+v[1]),n,anchor,c]
            out[gid]=np.r_[x[:22],x[22:22+half],vec(hm,hv,hn,ha,hc),x[22+half:],vec(am,av,an,aa,ac)]
            for c in (hc,ac):
                diag["sides"]+=1;diag["observed_roster_sides"]+=int(c[3]>0)
                diag["low_continuity_sides"]+=int(c[3]>0 and c[0]<.35)
            if "y" not in r:continue
            for t in (h,a):
                p=players.get((gid,t),{})
                if p:pending.append((t,p))
            hb,ab=boxes.get((gid,h)),boxes.get((gid,a))
            if hb is None or ab is None:continue
            poss=(hb["poss"]+ab["poss"])/2
            if not np.isfinite(poss) or not 35<=poss<=140:continue
            margin,total=r["y"];adv=0. if r["neutral_site"] else 3.5
            oh=(total+margin)*50/poss-105-adv*50/poss
            oa=(total-margin)*50/poss-105+adv*50/poss
            p=float(np.clip(poss,50,95))-70
            for t,m,v,opp,ov,obs in ((h,hm,hv,am,av,np.array([oh,oa,p])),
                                       (a,am,av,hm,hv,np.array([oa,oh,p]))):
                noise=OBS+ov[[1,0,2]]
                z=obs-opp[[1,0,2]]
                z=m+np.clip(z-m,-3*np.sqrt(v+noise),3*np.sqrt(v+noise))
                evidence[t].append((z,noise))
        for t,ev in evidence.items():
            m,v,n,anchor,_=snaps[t];prec=1/v;moment=m/v
            for z,noise in ev:prec=prec+1/noise;moment=moment+z/noise
            nv=1/prec;states[t]=(nv*moment,nv,sy,today,n+len(ev),anchor.copy())
        for t,p in pending:
            minute_history[t].append((sy,p))
            for pid,v in p.items():affiliations[(sy,pid)][t]+=max(0.,float(v[0]))
    return out,dict(diag)

def run(rows,boxes,players):
    tr=[r for r in rows if r["season"] in (2023,2024)]
    va=[r for r in rows if r["season"]==2025]
    te=[r for r in rows if r["season"]==2026]
    cu=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(tr,va,te,cu)))>=200
    assert max(r["tip_utc"] for r in tr)<min(r["tip_utc"] for r in va)
    assert max(r["tip_utc"] for r in va)<min(r["tip_utc"] for r in te)
    assert max(r["tip_utc"] for r in te)<min(r["tip_utc"] for r in cu)
    ext=features(rows,boxes);roster=roster_features(rows,players,ext);graph=schedule_graph_features(rows,boxes,roster)
    dyn,_=state_features(rows,boxes,graph);ad,coverage=adaptive(rows,boxes,players,graph)
    print("ADAPTIVE_ROSTER_COVERAGE",json.dumps(coverage,sort_keys=True),flush=True)
    elo=elo_predict_all(rows);configs={"graph":graph,"dynamic":dyn,"adaptive":ad}
    sd={k:scales(va,predict(challenger(tr,v),va,v)) for k,v in configs.items()}
    out={"promotion_allowed":False,"coverage":coverage,"note":"Previously examined seasons. Roster knowledge from prior current-season appearances only; no confirmed lineup.","cohorts":{}}
    for name,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        ps={};ms={}
        for k,v in configs.items():
            m=predict(challenger(fit,v),ev,v);p=direct_predict(direct_model(fit,v,elo),ev,v,elo)
            ps[k+"_direct"]=p;ps[k+"_blend"]=(p+probabilities(ev,m,sd[k]))/2;ms[k]=m
        ps["incumbent"]=ps["graph_blend"]
        early=np.array([min(r["home_prior_games"],r["away_prior_games"])<=5 for r in ev])
        y=targets(ev)
        def sub(p,m):
            if not m.any():return None
            return {"n":int(m.sum()),"wins":int(((p[m]>=.5)==(y[m,0]>0)).sum()),"brier":float(np.mean((p[m]-(y[m,0]>0))**2))}
        res={"scores":{k:scores(ev,p) for k,p in ps.items()},"fixed":fixed_comparison(ev,ms["graph"],ps),
            "score_mae":{k:np.mean(abs(m-y),axis=0).tolist() for k,m in ms.items()},
            "early":{k:sub(p,early) for k,p in ps.items()},
            "early_neutral":{k:sub(p,early&mask(ev)) for k,p in ps.items()},
            "paired_brier_ci":{k:day_ci(ev,ps["adaptive_blend"],ps["dynamic_blend"],m) for k,m in (("all",np.ones(len(ev),bool)),("early",early),("neutral",mask(ev)))}}
        out["cohorts"][name]=res
        print("ADAPTIVE_ROSTER_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
    return out
def self_test():
    rows=[]
    for i,(sy,day) in enumerate(((2026,"2025-11-01"),(2026,"2025-11-02"),(2027,"2026-11-01"),(2027,"2026-11-02"),(2027,"2026-11-02"))):
        rows.append({"game_id":str(i),"tip_utc":day+"T12:00:00+00:00","season":sy,"home_team_id":"1","away_team_id":"2","neutral_site":True,"y":np.array([12.,150.])})
    b={(r["game_id"],t):{"poss":70.} for r in rows for t in ("1","2")}
    p={(r["game_id"],t):{t+"p":(40.,10.)} for r in rows for t in ("1","2")}
    base={r["game_id"]:np.r_[0.,140.,1.,70.,np.zeros(18)] for r in rows}
    a,_=adaptive(rows,b,p,base)
    assert a["2"][34]==0 and a["3"][34]>0
    assert np.array_equal(a["3"],a["4"])
    p[("4","1")]={"new":(40.,20.)}
    q,_=adaptive(rows,b,p,base);assert all(np.array_equal(a[k],q[k]) for k in a)
    x=np.stack(list(a.values()));assert np.isfinite(x).all() and np.allclose(reverse(reverse(x)),x)
    print("PASS roster prior timing, same-day isolation, season reset, future participation invariance",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box)
    rows,_=build_rows(read_data(a.schedule),t,pl);b,ps=box_data(t,pl)
    r=run(rows,b,ps);Path(a.out).write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
