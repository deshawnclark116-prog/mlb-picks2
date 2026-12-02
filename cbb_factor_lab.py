#!/usr/bin/env python3
"""Round 5: opponent-adjust each basketball scoring mechanism, not only score.
Historical cohorts are already examined. Compare to V1 and V2, no promotion.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict
import numpy as np
from cbb_schedule_strength_lab import (read_data,box_data,build_rows,strength_features,metrics,compare,SIGNED)
from cbb_schedule_strength_lab_v2 import advanced,EXTRA_SIGN,fit_predict
from cbb_game_engine_v0 import game_observation,LEAGUE_PRIOR
FACTORS=("efg","tov","orb","ftr")
# Standardize on predetermined plausible variation, no full-data fit.
SCALE=np.array([.07,.055,.09,.13])
PRIOR=np.array([LEAGUE_PRIOR[k] for k in FACTORS])
RATES=(.06,.18)
N=2*len(RATES)*4+2+4+4 # attacks/allowances, pace, experience, expected factor diff/sum
SIGN=np.r_[-np.ones(18),np.ones(18),-np.ones(4),np.ones(4)]
def initial():
    return {"off":np.zeros((2,4)),"def":np.zeros((2,4)),"pace":68.5,"n":0}
def factor_features(rows,boxes):
    state={};features={};buckets=defaultdict(list)
    for r in rows:buckets[(r["season"],r["tip_utc"][:10])].append(r)
    prev=None
    for (yr,d),group in sorted(buckets.items()):
        if yr!=prev:
            for s in state.values():
                s["off"]*=.5;s["def"]*=.5;s["pace"]=68.5+(s["pace"]-68.5)*.5;s["n"]=0
            prev=yr
        def get(t):
            if t not in state:state[t]=initial()
            return state[t]
        def v(s):return np.r_[s["off"].ravel(),s["def"].ravel(),s["pace"],min(40,s["n"])]
        pending=[]
        for r in group:
            gid,h,a=r["game_id"],r["home_team_id"],r["away_team_id"]
            H,A=get(h),get(a);hv,av=v(H),v(A)
            # "def" represents how much the opponent allows, so it adds to offense.
            predh=.5*(H["off"][0]+A["def"][0])+.5*(H["off"][1]+A["def"][1])
            preda=.5*(A["off"][0]+H["def"][0])+.5*(A["off"][1]+H["def"][1])
            features[gid]=np.r_[hv-av,hv+av,predh-preda,predh+preda]
            if "y" not in r:continue
            hb,ab=boxes[(gid,h)],boxes[(gid,a)]
            ho,ao=game_observation(hb,ab),game_observation(ab,hb)
            hy=(np.array([ho[k] for k in FACTORS])-PRIOR)/SCALE
            ay=(np.array([ao[k] for k in FACTORS])-PRIOR)/SCALE
            eh=np.clip(hy-(H["off"]+A["def"]),-4.,4.)
            ea=np.clip(ay-(A["off"]+H["def"]),-4.,4.)
            rates=np.array(RATES)[:,None]
            pending.extend([(h,rates*eh,rates*ea,ho["pace"]),(a,rates*ea,rates*eh,ao["pace"])])
        for t,off,df,pace in pending:
            s=get(t);s["off"]+=off;s["def"]+=df;s["pace"]+=.12*(pace-s["pace"]);s["n"]+=1
    return features
def matrices(rows,basic,adv,f):
    b=np.stack([basic[r["game_id"]] for r in rows]);a=np.stack([adv[r["game_id"]] for r in rows]);z=np.stack([f[r["game_id"]] for r in rows])
    br,ar,zr=b*SIGNED,a*EXTRA_SIGN,z*SIGN
    return {"v1":(b,br),"v2":(np.c_[b,a],np.c_[br,ar]),
        "factor_only":(np.c_[b[:,0],z],np.c_[br[:,0],zr]),
        "factor_v1":(np.c_[b,z],np.c_[br,zr]),
        "factor_v2":(np.c_[b,a,z],np.c_[br,ar,zr])}
def self_test():
    def row(g,d,h,a,y=None):
        r={"game_id":g,"season":2025,"tip_utc":d+"T12:00:00+00:00","home_team_id":h,"away_team_id":a,"neutral_site":True}
        if y is not None:r["y"]=np.array(y)
        return r
    r1=row("1","2025-01-01","a","b",[20,140]);r2=row("2","2025-01-01","a","c")
    r3=row("3","2025-01-02","a","c");r4=row("4","2025-01-02","c","a")
    def box(score,fgm):
        return {"score":score,"poss":70,"fga":60,"fgm":fgm,"three":8,"fta":16,"oreb":12,"dreb":28,"tov":12}
    b={("1","a"):box(80,30),("1","b"):box(60,20)}
    f=factor_features([r1,r2,r3,r4],b)
    assert len(f["1"])==len(SIGN)
    assert np.allclose(f["1"],f["2"])
    assert np.allclose(f["3"]*SIGN,f["4"])
    assert f["3"][0]>0 and f["3"][8]<0
    assert np.allclose(f["2"],factor_features([r2],{})["2"])
    print("PASS: four factor sign, same-day isolation, matchup symmetry")
def main():
    ap=argparse.ArgumentParser()
    for k in ("team-box","player-box","schedule"):ap.add_argument("--"+k,action="append",default=[])
    ap.add_argument("--out",default="cbb_factor_lab_report.json");ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args();self_test()
    if a.self_test:return
    team,schedule,player=read_data(a.team_box),read_data(a.schedule),read_data(a.player_box)
    rows,_=build_rows(schedule,team,player);boxes,players=box_data(team,player)
    b=strength_features(rows,boxes);ad=advanced(rows,boxes,players);f=factor_features(rows,boxes)
    out={"status":"DIAGNOSTIC_ONLY_ALREADY_INSPECTED_SEASONS","promotion_allowed":False,"cohorts":{}}
    for year in (2025,2026,2027):
        tr=[r for r in rows if 2023<=r["season"]<year];te=[r for r in rows if r["season"]==year]
        y=np.array([int(r["y"][0]>0) for r in tr]);ty=np.array([int(r["y"][0]>0) for r in te])
        tm=matrices(tr,b,ad,f);em=matrices(te,b,ad,f)
        ps={k:fit_predict(tm[k],em[k],y) for k in tm}
        ps["fixed_factor_ensemble"]=(ps["v2"]+ps["factor_only"]+ps["factor_v2"])/3
        out["cohorts"][str(year)]={}
        for k,p in ps.items():
            if k in ("v1","v2"):
                print("FACTOR BASE",year,k,json.dumps(metrics(p,ty)),flush=True);continue
            r1=compare(te,ty,p,ps["v1"]);r2=compare(te,ty,p,ps["v2"])
            out["cohorts"][str(year)][k]={"vs_v1":r1,"vs_v2":r2}
            print("FACTOR RESULT",year,k,json.dumps({"metrics":metrics(p,ty),"ci_v2":r2["brier_delta_day_block_ci95"],
                "ci_v1":r1["brier_delta_day_block_ci95"],"neutral":r2["slices"].get("neutral"),"road":r2["slices"].get("champion_road_pick")}),flush=True)
    chosen=min(out["cohorts"]["2025"],key=lambda k:out["cohorts"]["2025"][k]["vs_v2"]["slices"]["all"]["candidate"]["brier"])
    out["selected_2025"]=chosen
    out["diagnostic_gates"]={str(y):all(out["cohorts"][str(y)][chosen][b]["brier_delta_day_block_ci95"][1]<0 for b in ("vs_v1","vs_v2")) for y in (2026,2027)}
    Path(a.out).write_text(json.dumps(out,indent=2))
    print("FACTOR FINAL",json.dumps({"selected":chosen,"gates":out["diagnostic_gates"],"promotion_allowed":False}),flush=True)
if __name__=="__main__":main()
