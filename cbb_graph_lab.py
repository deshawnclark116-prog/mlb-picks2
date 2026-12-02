#!/usr/bin/env python3
"""Round 3: solve the opponent network jointly, rather than rating each team locally.
All historical evaluation is diagnostic; no serving changes or odds input.
"""
import argparse,json
from collections import defaultdict
from datetime import date
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,eye,vstack
from scipy.sparse.linalg import lsqr
from cbb_schedule_strength_lab import (strength_features,box_data,read_data,build_rows,
    tree,metrics,compare,SIGNED)
from cbb_schedule_strength_lab_v2 import fit_predict

# Frozen parameters, not fitted on the test seasons.
HALF_LIFE=(28.,90.)
PRIOR_WEIGHT=5.
PRIOR_CARRY=.65
SIDE_NAMES=("off28","def28","margin28","effective_games28","opponent28",
            "off90","def90","margin90","effective_games90","opponent90")
N=len(SIDE_NAMES)
SIGN=np.r_[-np.ones(N),np.ones(N)]

def solve(records,prior,today,half):
    # Current-season active teams only; previous-season-only teams get the prior.
    teams=sorted({t for g in records for t in g[:2]})
    if not teams:return {}
    ids={t:i for i,t in enumerate(teams)};n=len(teams)
    # Data equation: home efficiency = league + home attack - away defense + venue.
    # Two score observations plus a separate margin-only network equation.
    ii=[];jj=[];vv=[];yy=[];mi=[];mj=[];mv=[];my=[]
    count=np.zeros(n); opp=defaultdict(list)
    for h,a,day,hs,aws,v in records:
        i,j=ids[h],ids[a];w=2**(-(today-day).days/half);s=np.sqrt(w)
        k=len(yy);ii.extend([k,k,k+1,k+1]);jj.extend([i,n+j,j,n+i]);vv.extend([s,-s,s,-s])
        yy.extend([s*(hs-105-2.5*v),s*(aws-105+2.5*v)])
        k=len(my);mi.extend([k,k]);mj.extend([i,j]);mv.extend([s,-s]);my.append(s*(hs-aws-5*v))
        count[i]+=w;count[j]+=w;opp[h].append((j,w));opp[a].append((i,w))
    mat=coo_matrix((vv,(ii,jj)),shape=(len(yy),2*n)).tocsr()
    marg=coo_matrix((mv,(mi,mj)),shape=(len(my),n)).tocsr()
    old=np.array([prior.get(t,np.zeros(3)) for t in teams]);r=np.sqrt(PRIOR_WEIGHT)
    b=np.r_[yy,r*old[:,0],r*old[:,1]]
    z=lsqr(vstack([mat,r*eye(2*n,format="csr")]).tocsr(),b,atol=1e-7,btol=1e-7,iter_lim=150)[0]
    m=lsqr(vstack([marg,r*eye(n,format="csr")]).tocsr(),np.r_[my,r*old[:,2]],atol=1e-7,btol=1e-7,iter_lim=150)[0]
    return {t:np.array([z[i],z[n+i],m[i],count[i],
         sum(m[j]*w for j,w in opp[t])/max(1.,count[i])]) for t,i in ids.items()}

def graph_features(rows,boxes):
    buckets=defaultdict(list)
    for r in rows:buckets[(r["season"],r["tip_utc"][:10])].append(r)
    prev=None;records=[];priors=[{},{}];last=[{},{}];result={}
    for (yr,d),group in sorted(buckets.items()):
        today=date.fromisoformat(d)
        if yr!=prev:
            if prev is not None:
                # Use all previous-season finals, including last date, before resetting.
                last=[solve(records,priors[i],last_day,half) for i,half in enumerate(HALF_LIFE)]
                priors=[{t:PRIOR_CARRY*v[:3] for t,v in s.items()} for s in last]
            records=[];prev=yr
        current=[solve(records,priors[i],today,half) for i,half in enumerate(HALF_LIFE)]
        def vec(t):
            return np.concatenate([s.get(t,np.r_[priors[i].get(t,np.zeros(3)),0.,0.])
                                    for i,s in enumerate(current)])
        pending=[]
        for row in group:
            g,h,a=row["game_id"],row["home_team_id"],row["away_team_id"]
            H,A=vec(h),vec(a);result[g]=np.r_[H-A,H+A]
            if "y" not in row:continue
            hb,ab=boxes[(g,h)],boxes[(g,a)]
            poss=(hb["poss"]+ab["poss"])/2
            pending.append((h,a,today,100*hb["score"]/poss,100*ab["score"]/poss,
                            0. if row["neutral_site"] else 1.))
        records.extend(pending);last_day=today
    return result

def self_test():
    def row(g,d,h,a,y=None):
        r={"game_id":g,"season":2025,"tip_utc":d+"T12:00:00+00:00","home_team_id":h,"away_team_id":a,"neutral_site":True}
        if y is not None:r["y"]=np.array(y)
        return r
    r1=row("1","2025-01-01","a","b",[20,140]);r2=row("2","2025-01-01","a","c")
    r3=row("3","2025-01-02","a","c");r4=row("4","2025-01-02","c","a")
    b={("1","a"):{"poss":70,"score":80},("1","b"):{"poss":70,"score":60}}
    f=graph_features([r1,r2,r3,r4],b)
    assert np.allclose(f["1"],f["2"])
    assert np.allclose(f["3"]*SIGN,f["4"])
    assert f["3"][0]>0 and f["3"][1]>0 and f["3"][2]>0
    assert np.allclose(f["2"],graph_features([r2],{})["2"])
    print("PASS: joint graph opponent adjustment, sign symmetry, same-day isolation")
def matrices(rows,basic,graph):
    b=np.stack([basic[r["game_id"]] for r in rows])
    g=np.stack([graph[r["game_id"]] for r in rows])
    # Include signed venue in graph-only model, and raw sample counts.
    v=b[:,[0]]
    return {"v1_tree":(b,b*SIGNED),"graph_only":(np.c_[v,g],np.c_[-v,g*SIGN]),
            "graph_fusion":(np.c_[b,g],np.c_[b*SIGNED,g*SIGN])}
def main():
    ap=argparse.ArgumentParser()
    for k in ("team-box","player-box","schedule"):ap.add_argument("--"+k,action="append",default=[])
    ap.add_argument("--out",default="cbb_graph_lab_report.json")
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args();self_test()
    if a.self_test:return
    team,schedule,player=read_data(a.team_box),read_data(a.schedule),read_data(a.player_box)
    rows,_=build_rows(schedule,team,player);boxes,_=box_data(team)
    basic=strength_features(rows,boxes)
    graph=graph_features(rows,boxes)
    out={"status":"DIAGNOSTIC_ONLY_ALREADY_INSPECTED_SEASONS","promotion_allowed":False,
         "benchmark":"v1_tree","cohorts":{}}
    for year in (2025,2026,2027):
        tr=[r for r in rows if 2023<=r["season"]<year];te=[r for r in rows if r["season"]==year]
        y=np.array([int(r["y"][0]>0) for r in tr]);ty=np.array([int(r["y"][0]>0) for r in te])
        tm=matrices(tr,basic,graph);em=matrices(te,basic,graph)
        ps={k:fit_predict(tm[k],em[k],y) for k in tm}
        ps["fixed_graph_ensemble"]=(ps["v1_tree"]+ps["graph_only"]+ps["graph_fusion"])/3
        base=ps["v1_tree"];out["cohorts"][str(year)]={}
        print("GRAPH BASE",year,json.dumps(metrics(base,ty)),flush=True)
        for k,p in ps.items():
            if k=="v1_tree":continue
            result=compare(te,ty,p,base);out["cohorts"][str(year)][k]=result
            print("GRAPH RESULT",year,k,json.dumps({"metrics":metrics(p,ty),"ci":result["brier_delta_day_block_ci95"],
              "neutral":result["slices"].get("neutral"),"road":result["slices"].get("champion_road_pick")}),flush=True)
    selected=min(out["cohorts"]["2025"],key=lambda k:out["cohorts"]["2025"][k]["slices"]["all"]["candidate"]["brier"])
    out["selected_2025"]=selected
    out["diagnostic_gates"]={str(y):out["cohorts"][str(y)][selected]["brier_delta_day_block_ci95"][1]<0 for y in (2026,2027)}
    Path(a.out).write_text(json.dumps(out,indent=2))
    print("GRAPH FINAL",json.dumps({"selected":selected,"gates":out["diagnostic_gates"],"promotion_allowed":False}),flush=True)
if __name__=="__main__":main()
