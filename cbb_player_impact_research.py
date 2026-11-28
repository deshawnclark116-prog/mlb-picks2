"""As-of player contribution estimates from team-game outcomes and minutes.
These are regularized associations, NOT possession-level adjusted plus-minus
or causal injury effects. No same-day or future player minutes enter forecasts.
"""
import argparse,json
from collections import defaultdict
from datetime import date
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,reverse,targets,mask,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison
from cbb_player_availability_research import rotations
from cbb_style_matchup_research import scores,day_ci

def fractions(p):
    total=sum(float(v[0]) for v in p.values())
    if total<150:return {}
    return {str(k):5*float(v[0])/total for k,v in p.items() if v[0]>0}

def impact_fit(past,today,season):
    # Two observations per game: offense of each team against opposing defense.
    # Team effects absorb stable team/context differences; player terms are
    # deliberately more strongly regularized than team intercepts.
    col={};rr=[];cc=[];vv=[];y=[];support=defaultdict(float)
    def add(i,key,value):
        if key not in col:col[key]=len(col)
        rr.append(i);cc.append(col[key]);vv.append(value)
    for sy,day,h,a,hp,ap,oh,oa in past:
        if sy<season-1 or sy>season:continue
        age=max(0,today-day)
        weight=2**(-age/100) if sy==season else .25*2**(-max(0,age-200)/180)
        w=np.sqrt(weight)
        for team,opp,own,other,obs in ((h,a,hp,ap,oh),(a,h,ap,hp,oa)):
            i=len(y);y.append(w*obs)
            add(i,("to",team),w);add(i,("td",opp),w)
            for pid,f in own.items():add(i,("po",pid),w*f/5)
            for pid,f in other.items():add(i,("pd",pid),w*f/5)
        for group in (hp,ap):
            for pid,f in group.items():support[pid]+=weight*f*40
    if not y:return {},{}
    n=len(col);offset=len(y)
    for key,j in col.items():
        rr.append(offset+j);cc.append(j)
        vv.append(np.sqrt(5. if key[0] in ("to","td") else 3.))
    matrix=coo_matrix((vv,(rr,cc)),shape=(offset+n,n)).tocsr()
    coef=lsqr(matrix,np.r_[y,np.zeros(n)],atol=1e-5,btol=1e-5,iter_lim=150)[0]
    return {k:float(coef[j]) for k,j in col.items()},dict(support)

def impact_features(rows,boxes,players,base,details):
    days=defaultdict(list)
    for r in rows:days[r["tip_utc"][:10]].append(r)
    past=[];fit={};support={};last=None;last_season=None;out={}
    def team_features(d):
        ps=d["players"]
        w=np.array([float(p["expected_minutes"])/200 for p in ps])
        po=np.array([fit.get(("po",str(p["id"])),0.) for p in ps])
        pd=np.array([fit.get(("pd",str(p["id"])),0.) for p in ps])
        n=np.array([support.get(str(p["id"]),0.) for p in ps])
        return np.array([w@po,w@pd,w@np.abs(po-pd),w@np.log1p(n),
                         w@(n>=100),np.max(w*(po-pd)) if len(w) else 0.,
                         np.min(w*(po-pd)) if len(w) else 0.,
                         np.sum(w),w@((po-pd)**2)])
    for day,group in sorted(days.items()):
        today=date.fromisoformat(day).toordinal();season=group[0]["season"]
        if last is None or today-last>=7 or season!=last_season:
            fit,support=impact_fit(past,today,season);last=today;last_season=season
        pending=[]
        for r in group:
            gid=r["game_id"];h=r["home_team_id"];a=r["away_team_id"];x=base[gid];half=(len(x)-22)//2
            out[gid]=np.r_[x[:22],x[22:22+half],team_features(details[gid]["home"]),
                            x[22+half:],team_features(details[gid]["away"])]
            if "y" not in r:continue
            hb,ab=boxes.get((gid,h)),boxes.get((gid,a))
            hp=fractions(players.get((gid,h),{}));ap=fractions(players.get((gid,a),{}))
            if hb is None or ab is None or not hp or not ap:continue
            poss=(hb["poss"]+ab["poss"])/2
            if not np.isfinite(poss) or poss<=0:continue
            margin,total=r["y"];adv=0 if r["neutral_site"] else 1.75*100/poss
            oh=(total+margin)*50/poss-105-adv;oa=(total-margin)*50/poss-105+adv
            pending.append((r["season"],today,h,a,hp,ap,oh,oa))
        past.extend(pending)
    return out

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
    rot,details,_=rotations(rows,players,graph)
    impact=impact_features(rows,boxes,players,graph,details)
    impact_rot=impact_features(rows,boxes,players,rot,details)
    elo=elo_predict_all(rows)
    configs={"graph":graph,"rotation":rot,"impact":impact,"impact_rotation":impact_rot}
    sd={k:scales(va,predict(challenger(tr,v),va,v)) for k,v in configs.items()}
    result={"promotion_allowed":False,"note":"All inspected historical cohorts. Player associations from team box scores, no possession-level plus-minus or causal injury effects.","cohorts":{}}
    for name,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        ps={};ms={}
        for k,v in configs.items():
            m=predict(challenger(fit,v),ev,v)
            p=direct_predict(direct_model(fit,v,elo),ev,v,elo)
            ps[k+"_direct"]=p;ps[k+"_blend"]=(p+probabilities(ev,m,sd[k]))/2;ms[k]=m
        ps["incumbent"]=ps["graph_direct"]
        res={"scores":{k:scores(ev,p) for k,p in ps.items()},
             "fixed":fixed_comparison(ev,ms["graph"],ps),
             "score_mae":{k:np.mean(abs(m-targets(ev)),axis=0).tolist() for k,m in ms.items()},
             "impact_vs_graph_brier_ci":{k:day_ci(ev,ps[k],ps["graph_blend"],np.ones(len(ev),bool)) for k in ("impact_blend","impact_rotation_blend")}}
        result["cohorts"][name]=res
        print("IMPACT_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
    return result

def self_test():
    rows=[]
    for i,day in enumerate((1,1,9,17)):
        rows.append({"game_id":str(i),"tip_utc":f"2026-11-{day:02d}T12:00:00+00:00","season":2027,
            "home_team_id":"a","away_team_id":"b","neutral_site":True,"x":np.r_[0.,140.,1.,70.,np.arange(18.)],"y":np.array([15.,145.])})
    boxes={(r["game_id"],t):{"poss":70.} for r in rows for t in ("a","b")}
    players={(r["game_id"],t):{t+str(j):(25.,10.,"P") for j in range(8)} for r in rows for t in ("a","b")}
    base={r["game_id"]:r["x"] for r in rows}
    _,details,_=rotations(rows,players,base)
    x=impact_features(rows,boxes,players,base,details)
    assert np.array_equal(x["0"],x["1"]) and np.isfinite(x["3"]).all()
    assert np.any(x["2"][22:]!=0)
    altered=[dict(r) for r in rows];altered[-1]["y"]=np.array([-50.,200.])
    players[("3","a")]["new"]=(30.,25.,"new")
    _,d2,_=rotations(altered,players,base);y=impact_features(altered,boxes,players,base,d2)
    assert all(np.array_equal(x[k],y[k]) for k in x)
    a=np.stack(list(x.values()));assert np.allclose(reverse(reverse(a)),a)
    print("PASS player contribution as-of, same-day isolation, future minutes invariance, neutral symmetry",flush=True)

def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    rows,_=build_rows(read_data(a.schedule),read_data(a.team_box),read_data(a.player_box))
    b,ps=box_data(read_data(a.team_box),read_data(a.player_box))
    r=run(rows,b,ps);Path(a.out).write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
