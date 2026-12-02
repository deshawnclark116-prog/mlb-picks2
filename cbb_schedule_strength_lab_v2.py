#!/usr/bin/env python3
"""CBB strength lab round 2. Freeze architecture before results.
Baseline = round-1 adjusted_strength_tree, not the weaker production model.
All seasons examined already; no automatic production promotion.
"""
import argparse,json
from collections import defaultdict,deque
from datetime import date
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from cbb_schedule_strength_lab import (strength_features,box_data,read_data,
    build_rows,xy,tree,symfit,symprob,metrics,compare,SIGNED,FEATURE_NAMES,self_test as v1_test)
from cbb_game_engine_v0 import causal_residual_features

# Each team-side vector: dynamic strength across 3 time scales, uncertainty,
# recent opponent-adjusted performance, schedule exposure, roster continuity.
# All state updated only after an entire UTC day has been forecast.
RATES=(.035,.09,.20)
SIDE_NAMES=tuple(f"{k}_{rate}" for rate in RATES for k in ("off","def","margin"))+(
    "rating_variance","games","rest_days","opponent_strength","residual_mean",
    "residual_sd","recent_offense","recent_defense","last_season_minutes_retained",
    "returning_player_scoring_rate","rotation_overlap","rotation_minutes_top5",
    "player_box_observed","prior_season_strength","prior_season_games")
N=len(SIDE_NAMES)
EXTRA_SIGN=np.r_[-np.ones(N),np.ones(N)]
# Existing 22-feature raw profile and extended residuals are transformed on reversal.
RAW_SWAP=((4,5),(6,7),(8,9),(10,11),(12,13),(14,15),(16,17),(20,21))
def raw_pair(x):
    z=x.copy()
    for i,j in RAW_SWAP:z[i],z[j]=x[j],x[i]
    z[[0,18,19]]*=-1
    if len(z)>22:
        z[22:28],z[28:34]=x[28:34],x[22:28]
    return z

def empty():
    return {"r":np.zeros((3,3)),"var":100.,"n":0,"last":None,"hist":deque(maxlen=10),
            "players":defaultdict(lambda:np.zeros(2)),"prev_players":{},"prior":0.,"prior_n":0}

def advanced(rows,boxes,players):
    state={}; features={}; buckets=defaultdict(list)
    for r in rows:buckets[(r["season"],r["tip_utc"][:10])].append(r)
    prev=None
    for (yr,day),group in sorted(buckets.items()):
        today=date.fromisoformat(day)
        if yr!=prev:
            for s in state.values():
                s["prior"]=s["r"][1,2];s["prior_n"]=s["n"]
                s["prev_players"]={k:v.copy() for k,v in s["players"].items()}
                s["players"]=defaultdict(lambda:np.zeros(2))
                s["r"]*=.60;s["var"]=min(144.,s["var"]+64.)
                s["n"]=0;s["last"]=None;s["hist"].clear()
            prev=yr
        def get(t):
            if t not in state:state[t]=empty()
            return state[t]
        def vec(s):
            hist=list(s["hist"])
            histv=np.array([h[:4] for h in hist]) if hist else np.zeros((1,4))
            w=.84**np.arange(len(histv)-1,-1,-1)
            avg=(w@histv)/(w.sum()+2.)
            recent=defaultdict(float);older=defaultdict(float)
            for h in hist[-3:]:
                for p,v in h[4].items():recent[p]+=v[0]
            for h in hist[:-3]:
                for p,v in h[4].items():older[p]+=v[0]
            den=sum(recent.values());prevden=sum(v[0] for v in s["prev_players"].values())
            retention=sum(v[0] for p,v in s["prev_players"].items() if p in recent)/prevden if prevden and den else 0.
            prior_pts=sum(s["prev_players"][p][1] for p in recent if p in s["prev_players"])
            prior_min=sum(s["prev_players"][p][0] for p in recent if p in s["prev_players"])
            overlap=sum(v for p,v in recent.items() if p in older)/den if den and older else 0.
            concentration=sum(sorted(recent.values(),reverse=True)[:5])/den if den else .65
            rest=min(21,(today-s["last"]).days) if s["last"] else 7
            return np.r_[s["r"].ravel(),s["var"],min(s["n"],40),rest,avg[0],avg[1],
                np.std(histv[:,1]),avg[2],avg[3],retention,prior_pts/max(1.,prior_min),
                overlap,concentration,float(den>0),s["prior"],min(40,s["prior_n"])]
        pending=[]
        for r in group:
            gid,h,a=r["game_id"],r["home_team_id"],r["away_team_id"]
            H,A=get(h),get(a);hv,av=vec(H),vec(A)
            assert len(hv)==N,(len(hv),N)
            features[gid]=np.r_[hv-av,hv+av]
            if "y" not in r:continue
            hb,ab=boxes[(gid,h)],boxes[(gid,a)]
            pos=(hb["poss"]+ab["poss"])/2
            hs,aws=100*hb["score"]/pos,100*ab["score"]/pos
            v=0 if r["neutral_site"] else 1
            hr,ar=H["r"],A["r"]
            eh=np.clip(hs-(105+hr[:,0]-ar[:,1]+2.5*v),-45,45)
            ea=np.clip(aws-(105+ar[:,0]-hr[:,1]-2.5*v),-45,45)
            em=np.clip(hs-aws-(hr[:,2]-ar[:,2]+5*v),-50,50)
            rates=np.asarray(RATES)
            hd=np.column_stack((eh,-ea,em))*rates[:,None]
            ad=np.column_stack((ea,-eh,-em))*rates[:,None]
            # Separate uncertainty-adaptive margin estimate, with process noise.
            ph,pa=min(144,H["var"]+5),min(144,A["var"]+5)
            innovation=hs-aws-(hr[1,2]-ar[1,2]+5*v)
            # Bayesian residual uncertainty is a feature, not a claim of exact posterior calibration.
            vh=ph-ph*ph/(ph+pa+225.);va=pa-pa*pa/(ph+pa+225.)
            hp,ap=players.get((gid,h),{}),players.get((gid,a),{})
            pending.extend([(h,hd,vh,(ar[1,2],innovation,eh[1],ea[1],hp)),
                            (a,ad,va,(hr[1,2],-innovation,ea[1],eh[1],ap))])
        # Ratings, playing time and scores from the current day never enter its features.
        for t,delta,var,hist in pending:
            s=get(t);s["r"]+=delta;s["var"]=var;s["n"]+=1;s["last"]=today
            s["hist"].append(hist)
            for p,v in hist[4].items():s["players"][p]+=np.array(v[:2],float)
    return features

def build_matrices(rows,basic,adv,ext):
    b=np.stack([basic[r["game_id"]] for r in rows])
    a=np.stack([adv[r["game_id"]] for r in rows])
    raw=np.stack([ext[r["game_id"]] for r in rows])
    br=b*SIGNED;ar=a*EXTRA_SIGN;rr=np.stack([raw_pair(x) for x in raw])
    return {"v1_tree":(b,br),"multiscale":(np.c_[b,a],np.c_[br,ar]),
            "raw_fusion":(np.c_[b,raw],np.c_[br,rr]),
            "full_fusion":(np.c_[b,a,raw],np.c_[br,ar,rr])}
def fit_predict(tr,te,y):
    x,xr=tr;z,zr=te
    model=tree().fit(np.r_[x,xr],np.r_[y,1-y])
    return (model.predict_proba(z)[:,1]+1-model.predict_proba(zr)[:,1])/2
def self_test():
    v1_test()
    def row(g,d,h,a,y=None,season=2025):
        r={"game_id":g,"season":season,"tip_utc":d+"T12:00:00+00:00","home_team_id":h,"away_team_id":a,"neutral_site":True}
        if y is not None:r["y"]=np.array(y)
        return r
    r1=row("1","2025-01-01","a","b",[20,140])
    r2=row("2","2025-01-01","a","c")
    r3=row("3","2025-01-02","a","c")
    r4=row("4","2025-01-02","c","a")
    b={("1","a"):{"poss":70,"score":80},("1","b"):{"poss":70,"score":60}}
    p={("1","a"):{"p":(30.,15.,"P")}}
    f=advanced([r1,r2,r3,r4],b,p)
    assert np.allclose(f["1"],f["2"])
    assert np.allclose(f["3"]*EXTRA_SIGN,f["4"])
    assert np.allclose(f["2"],advanced([r2],{}, {})["2"])
    assert f["3"][0]>0 and f["3"][1]>0
    x=np.arange(34,dtype=float)
    assert np.array_equal(raw_pair(raw_pair(x)),x)
    print("PASS: round2 roster/ratings same-day exclusion, symmetry, reverse transform")
def main():
    ap=argparse.ArgumentParser()
    for k in ("team-box","player-box","schedule"):ap.add_argument("--"+k,action="append",default=[])
    ap.add_argument("--out",default="cbb_strength_lab_v2_report.json")
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args();self_test()
    if a.self_test:return
    team,schedule,player=read_data(a.team_box),read_data(a.schedule),read_data(a.player_box)
    rows,_=build_rows(schedule,team,player)
    boxes,players=box_data(team,player)
    basic=strength_features(rows,boxes);adv=advanced(rows,boxes,players)
    ext=causal_residual_features(rows,[])
    out={"status":"DIAGNOSTIC_ONLY_ALREADY_INSPECTED_SEASONS","promotion_allowed":False,
         "benchmark":"v1_tree","cohorts":{}}
    for year in (2025,2026,2027):
        tr=[r for r in rows if 2023<=r["season"]<year];te=[r for r in rows if r["season"]==year]
        y=np.array([int(r["y"][0]>0) for r in tr]);ty=np.array([int(r["y"][0]>0) for r in te])
        tm=build_matrices(tr,basic,adv,ext);em=build_matrices(te,basic,adv,ext)
        ps={k:fit_predict(tm[k],em[k],y) for k in tm}
        # Fixed ensemble is predeclared, not optimized on any evaluation season.
        ps["fixed_ensemble"]=(ps["v1_tree"]+ps["multiscale"]+ps["raw_fusion"]+ps["full_fusion"])/4
        base=ps["v1_tree"];out["cohorts"][str(year)]={}
        print("ROUND2 BASE",year,json.dumps(metrics(base,ty)),flush=True)
        for k,p in ps.items():
            if k=="v1_tree":continue
            result=compare(te,ty,p,base)
            out["cohorts"][str(year)][k]=result
            print("ROUND2 RESULT",year,k,json.dumps({"metrics":metrics(p,ty),"ci":result["brier_delta_day_block_ci95"],
                "neutral":result["slices"].get("neutral"),"road":result["slices"].get("champion_road_pick")}),flush=True)
    selected=min(out["cohorts"]["2025"],key=lambda k:out["cohorts"]["2025"][k]["slices"]["all"]["candidate"]["brier"])
    out["selected_2025"]=selected
    out["diagnostic_gates"]={str(y):out["cohorts"][str(y)][selected]["brier_delta_day_block_ci95"][1]<0 for y in (2026,2027)}
    Path(a.out).write_text(json.dumps(out,indent=2))
    print("ROUND2 FINAL",json.dumps({"selected":selected,"gates":out["diagnostic_gates"],"promotion_allowed":False}),flush=True)
if __name__=="__main__":main()
