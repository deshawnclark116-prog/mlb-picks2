#!/usr/bin/env python3
"""Round 6: joint player/team latent-strength learner and prospective receipts.
Ratings are game-level regularized associations, not causal on-court plus/minus.
No future participants, scores, or sportsbook quotes are used in forecasts.
Historical diagnostics are NOT new holdout evidence; no promotion.
"""
import argparse,json,hashlib
from pathlib import Path
from datetime import datetime,timedelta,timezone
from collections import defaultdict,deque
import numpy as np
from cbb_schedule_strength_lab import read_data,box_data,build_rows,strength_features,metrics,compare,SIGNED
from cbb_schedule_strength_lab_v2 import advanced,EXTRA_SIGN,fit_predict
from cbb_player_network_lab import player_features,P_SIGN
from cbb_game_engine_v0 import evaluate_and_forecast

# A joint additive model of team and player strengths. A game residual is
# allocated by minutes exposure and independent regularization, not credited
# in full to every participant. Players retain a portable discounted prior.
P_RATE=.17
T_RATE=.14
REG_PLAYER=.002
REG_TEAM=.004
N=16
SIGN=np.r_[-np.ones(N),np.ones(N)]
def latent_features(rows,boxes,players):
    rating=defaultdict(float); exposure=defaultdict(float)
    team=defaultdict(float); team_n=defaultdict(int)
    recent=defaultdict(lambda:deque(maxlen=5))
    old_roster=defaultdict(dict); current=defaultdict(lambda:defaultdict(float))
    previous_ratings={}
    prior_team={}
    out={};buckets=defaultdict(list)
    for r in rows:buckets[(r["season"],r["tip_utc"][:10])].append(r)
    prev=None
    def roster_weights(rot):
        w=defaultdict(float)
        for i,g in enumerate(rot):
            for p,m in g.items():w[p]+=.73**(len(rot)-1-i)*m
        return w
    def normalized(w):
        total=sum(w.values())
        return {p:v/total for p,v in w.items()} if total else {}
    def strength(w):
        return sum(v*rating[p] for p,v in w.items())
    def vector(t):
        w=normalized(roster_weights(recent[t]))
        available=bool(w)
        if not w:w=normalized(old_roster.get(t,{}))
        old=normalized(old_roster.get(t,{}))
        val=strength(w)
        pri=sum(v*previous_ratings.get(p,0.) for p,v in w.items())
        oldval=sum(v*previous_ratings.get(p,0.) for p,v in old.items())
        variance=sum(v*v*144/(1+exposure[p]/250) for p,v in w.items())
        sd=np.sqrt(sum(v*(rating[p]-val)**2 for p,v in w.items()))
        top=sorted(w,key=w.get,reverse=True)[:3]
        topval=sum(w[p]*rating[p] for p in top)/max(1e-9,sum(w[p] for p in top))
        return np.array([team[t],val,team[t]+val,pri,pri-oldval,sd,topval,
            variance,sum(v*exposure[p] for p,v in w.items()),
            sum(v for p,v in w.items() if p in previous_ratings),
            sum(v for p,v in w.items() if p in old),float(available),
            len(w),min(40,team_n[t]),prior_team.get(t,0.),
            1/max(1e-9,sum(v*v for v in w.values())) if w else 0.])
    for (yr,d),group in sorted(buckets.items()):
        if yr!=prev:
            previous_ratings=dict(rating)
            prior_team=dict(team)
            old_roster=defaultdict(dict,{t:dict(v) for t,v in current.items()})
            current=defaultdict(lambda:defaultdict(float))
            for p in rating:rating[p]*=.75;exposure[p]*=.7
            for t in team:team[t]*=.5
            recent.clear();team_n.clear();prev=yr
        updates=[]
        for r in group:
            gid,h,a=r["game_id"],r["home_team_id"],r["away_team_id"]
            H,A=vector(h),vector(a);out[gid]=np.r_[H-A,H+A]
            if "y" not in r:continue
            hb,ab=boxes[(gid,h)],boxes[(gid,a)]
            poss=(hb["poss"]+ab["poss"])/2
            actual=100*(hb["score"]-ab["score"])/poss
            # Actual minutes may be used to fit on a completed game, never to
            # construct the pregame feature vector or test-time forecast.
            hp={p:v[0] for p,v in players.get((gid,h),{}).items()}
            ap={p:v[0] for p,v in players.get((gid,a),{}).items()}
            hw,aw=normalized(hp),normalized(ap)
            venue=0. if r["neutral_site"] else 5.
            residual=np.clip(actual-(team[h]-team[a]+strength(hw)-strength(aw)+venue),-50,50)
            denom=2+sum(v*v for v in hw.values())+sum(v*v for v in aw.values())
            updates.extend([(h,hp,hw,residual/denom),(a,ap,aw,-residual/denom)])
        for t,mins,w,e in updates:
            team[t]=(1-REG_TEAM)*team[t]+T_RATE*e
            team_n[t]+=1
            if mins:recent[t].append(mins)
            for p,v in w.items():
                rating[p]=(1-REG_PLAYER)*rating[p]+P_RATE*v*e
                exposure[p]+=mins[p];current[t][p]+=mins[p]
    return out

def matrices(rows,b,ad,p,l):
    B=np.stack([b[r["game_id"]] for r in rows]);A=np.stack([ad[r["game_id"]] for r in rows])
    P=np.stack([p[r["game_id"]] for r in rows]);L=np.stack([l[r["game_id"]] for r in rows])
    Br,Ar,Pr,Lr=B*SIGNED,A*EXTRA_SIGN,P*P_SIGN,L*SIGN
    return {"v1":(B,Br),"v2":(np.c_[B,A],np.c_[Br,Ar]),
        "player_v1":(np.c_[B,P],np.c_[Br,Pr]),
        "player_v2":(np.c_[B,A,P],np.c_[Br,Ar,Pr]),
        "latent_v2":(np.c_[B,A,L],np.c_[Br,Ar,Lr]),
        "latent_player":(np.c_[B,A,P,L],np.c_[Br,Ar,Pr,Lr])}
def predict(tr,te,y):
    ps={k:fit_predict(tr[k],te[k],y) for k in tr}
    ps["dual_player"]=(ps["player_v1"]+ps["player_v2"])/2
    ps["fixed_latent_ensemble"]=(ps["latent_v2"]+ps["latent_player"]+ps["dual_player"])/3
    return ps
def self_test():
    def row(g,d,h,a,year,y=None):
        r={"game_id":g,"season":year,"tip_utc":d+"T12:00:00+00:00",
            "home_team_id":h,"away_team_id":a,"neutral_site":True}
        if y is not None:r["y"]=np.array(y)
        return r
    old=row("1","2024-12-01","a","b",2025,[20,140])
    first=row("2","2025-11-01","c","b",2026,[20,140])
    same=row("3","2025-11-01","c","d",2026)
    later=row("4","2025-11-02","c","d",2026)
    rev=row("5","2025-11-02","d","c",2026)
    b={(g,t):{"poss":70,"score":s} for g,h,a in [("1","a","b"),("2","c","b")] for t,s in [(h,80),(a,60)]}
    p={("1","a"):{"transfer":(30,20,"P")},("2","c"):{"transfer":(35,25,"P")}}
    f=latent_features([old,first,same,later,rev],b,p)
    assert np.allclose(f["3"],latent_features([old,same],b,p)["3"])
    assert f["4"][1]>0 and f["4"][3]>0 and f["4"][11]==1
    assert np.allclose(f["4"]*SIGN,f["5"])
    # Current matchup roster must not influence its pregame forecast.
    q={**p,("3","c"):{"future_player":(40,99,"Future")}}
    assert np.allclose(f["3"],latent_features([old,first,same,later,rev],b,q)["3"])
    print("PASS: latent joint ratings, portable player prior, unknown future roster, date isolation, symmetry")
def main():
    ap=argparse.ArgumentParser()
    for k in ("team-box","player-box","schedule"):ap.add_argument("--"+k,action="append",default=[])
    ap.add_argument("--out",default="cbb_latent_lab_report.json")
    ap.add_argument("--receipts",default="cbb_research_receipts.json")
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args();self_test()
    if a.self_test:return
    team,schedule,player=read_data(a.team_box),read_data(a.schedule),read_data(a.player_box)
    asof=datetime.now(timezone.utc)
    rows,up=build_rows(schedule,team,player,asof=asof)
    up=[r for r in up if r["season"]==2027 and asof<datetime.fromisoformat(r["tip_utc"])<=asof+timedelta(days=2)]
    boxes,players=box_data(team,player);allrows=rows+up
    b=strength_features(allrows,boxes);ad=advanced(allrows,boxes,players)
    p=player_features(allrows,boxes,players);l=latent_features(allrows,boxes,players)
    out={"status":"DIAGNOSTIC_ONLY_ALREADY_INSPECTED_SEASONS","promotion_allowed":False,
         "benchmarks":["v1","v2","player_v2","dual_player"],"cohorts":{}}
    for year in (2025,2026,2027):
        tr=[r for r in rows if 2023<=r["season"]<year];te=[r for r in rows if r["season"]==year]
        y=np.array([int(r["y"][0]>0) for r in tr]);ty=np.array([int(r["y"][0]>0) for r in te])
        ps=predict(matrices(tr,b,ad,p,l),matrices(te,b,ad,p,l),y)
        out["cohorts"][str(year)]={}
        for k,v in ps.items():
            if k in ("v1","v2","player_v1","player_v2","dual_player"):
                print("LATENT BASE",year,k,json.dumps(metrics(v,ty)),flush=True);continue
            checks={f"vs_{base}":compare(te,ty,v,ps[base]) for base in ("v2","player_v2","dual_player")}
            out["cohorts"][str(year)][k]=checks
            print("LATENT RESULT",year,k,json.dumps({"metrics":metrics(v,ty),
                "ci_v2":checks["vs_v2"]["brier_delta_day_block_ci95"],
                "ci_player_v2":checks["vs_player_v2"]["brier_delta_day_block_ci95"],
                "ci_dual":checks["vs_dual_player"]["brier_delta_day_block_ci95"]}),flush=True)
    choice=min(out["cohorts"]["2025"],key=lambda k:out["cohorts"]["2025"][k]["vs_dual_player"]["slices"]["all"]["candidate"]["brier"])
    out["selected_2025"]=choice
    out["diagnostic_gates"]={str(y):all(out["cohorts"][str(y)][choice][base]["brier_delta_day_block_ci95"][1]<0
       for base in ("vs_v2","vs_player_v2","vs_dual_player")) for y in (2026,2027)}
    Path(a.out).write_text(json.dumps(out,indent=2))
    print("LATENT FINAL",json.dumps({"selected":choice,"gates":out["diagnostic_gates"],"promotion_allowed":False}),flush=True)
    # Freeze ALL hypotheses rather than cherry-pick a winner from seen seasons.
    # Trained only on seasons through 2026, current season updates feature state.
    tr=[r for r in rows if 2023<=r["season"]<=2026]
    receipts=[]
    if up:
        y=np.array([int(r["y"][0]>0) for r in tr])
        ps=predict(matrices(tr,b,ad,p,l),matrices(up,b,ad,p,l),y)
        _,champ=evaluate_and_forecast(rows,up,horizon_days=2)
        by={str(r["game_id"]):r for r in champ}
        now=datetime.now(timezone.utc)
        for i,r in enumerate(up):
            tip=datetime.fromisoformat(r["tip_utc"])
            # Sufficient buffer for workflow persistence, never write past games.
            if not now+timedelta(minutes=15)<tip<=now+timedelta(days=2):continue
            gid=str(r["game_id"])
            if gid not in by:continue
            pred={k:round(float(v[i]),8) for k,v in ps.items()}
            pred["production_champion"]=float(by[gid]["p_home_win"])
            rec={"schema":"CBB_INDEPENDENT_RESEARCH_FIRST_SEEN_V1","game_id":gid,
                 "tip_utc":r["tip_utc"],"generated_utc":now.isoformat(),"source_asof_utc":asof.isoformat(),
                 "home":r["home"],"away":r["away"],"home_team_id":r["home_team_id"],
                 "away_team_id":r["away_team_id"],"neutral_site":r["neutral_site"],
                 "p_home_win":pred,"model_commit":"INJECTED_BY_WORKFLOW","research_only":True}
            receipts.append(rec)
    Path(a.receipts).write_text(json.dumps(receipts,indent=2))
    print("PROSPECTIVE_RECEIPTS_READY",len(receipts),flush=True)
if __name__=="__main__":main()
