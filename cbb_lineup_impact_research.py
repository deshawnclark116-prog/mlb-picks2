"""Research only: regularized offensive/defensive lineup impact from QA-passed
historical stints. Scores per 40 clock minutes (not possessions); no causal
injury claims. Use only prior days' stints and inferred future minutes.
"""
import argparse,json
from collections import defaultdict
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg, LinearOperator
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import (features,roster_features,schedule_graph_features,reverse,
    targets,mask,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison)
from cbb_player_availability_research import rotations
from cbb_style_matchup_research import scores,day_ci
from cbb_pbp_lineup_audit import ident

def load_stints(paths):
    out=defaultdict(list); seen=set(); stats=defaultdict(int)
    for path in paths:
        frame=pd.read_parquet(path)
        if frame.empty:continue
        frame=frame[frame["full_game_minutes_qa"]==True]
        for gid0,group in frame.groupby("game_id"):
            gid=ident(gid0)
            if not gid or gid in seen:raise ValueError("duplicate/invalid game")
            seen.add(gid);pending=[];bad=False
            for r in group.itertuples(index=False):
                h,a=ident(r.home_team_id),ident(r.away_team_id)
                hp=tuple(ident(p) for p in str(r.home_lineup).split("|"))
                ap=tuple(ident(p) for p in str(r.away_lineup).split("|"))
                sec=float(r.seconds);hs=float(r.home_points);as_=float(r.away_points)
                if not (h and a and h!=a and len(set(hp))==len(set(ap))==5 and
                        None not in hp+ap and not set(hp)&set(ap) and
                        all(np.isfinite(v) and v>=0 for v in (sec,hs,as_))):
                    bad=True;break
                # Dead-ball free throws can score without advancing game clock.
                # Preserve their actual lineup and score; never divide by zero.
                if sec==0 and hs+as_==0:continue
                if sec==0:stats["zero_clock_scoring_segments"]+=1
                pending.append((h,a,hp,ap,sec,hs,as_))
            if bad or not pending:stats["rejected_games"]+=1;continue
            if sum(x[4] for x in pending)<2399:stats["short_games"]+=1;continue
            out[gid]=pending;stats["games"]+=1;stats["segments"]+=len(pending)
    return out,dict(stats)

def fit_rates(past,today,season):
    """Solve regularized exposure-weighted scoring moment equations.

    For a row with clock exposure e, score y, lineup vector x and decay w,
    information is w*e*x*x' and the score moment is w*x*(y-72*e).
    Zero-clock scoring contributes only to the score moment. This preserves
    scoring identity without inventing playing time or dividing by zero.
    This is a descriptive clock-time rate model, not possession RAPM.
    """
    col={};ri=[];ci=[];va=[];exposure=[];moments=[];support=defaultdict(float)
    def add(i,k,v):
        if k not in col:col[k]=len(col)
        ri.append(i);ci.append(col[k]);va.append(v)
    for sy,d,neutral,stints in past:
        if sy<season-1 or sy>season:continue
        age=max(0,today-d)
        decay=2**(-age/100) if sy==season else .25*2**(-max(0,age-200)/180)
        for h,a,hp,ap,sec,hs,as_ in stints:
            e=sec/2400
            for own,opp,op,dp,pts,home in ((h,a,hp,ap,hs,True),(a,h,ap,hp,as_,False)):
                i=len(exposure)
                exposure.append(decay*e)
                moments.append(decay*(pts-72.*e))
                add(i,("team_o",own),1.);add(i,("team_d",opp),1.)
                add(i,("venue",0),0. if neutral else (1. if home else -1.))
                for pid in op:add(i,("player_o",pid),.2)
                for pid in dp:add(i,("player_d",pid),.2)
            for pid in hp+ap:support[pid]+=decay*sec/60
    if not exposure:return {},{}
    n=len(col)
    x=coo_matrix((va,(ri,ci)),shape=(len(exposure),n)).tocsr()
    w=np.asarray(exposure);z=np.asarray(moments)
    ridge=np.empty(n)
    for k,j in col.items():
        ridge[j]=.5 if k[0]=="venue" else 4. if k[0].startswith("team") else 1.5
    rhs=x.T@z
    diagonal=ridge+x.power(2).T@w
    operator=LinearOperator((n,n),matvec=lambda b:x.T@(w*(x@b))+ridge*b)
    preconditioner=LinearOperator((n,n),matvec=lambda b:b/diagonal)
    coef,info=cg(operator,rhs,M=preconditioner,rtol=1e-7,maxiter=200)
    if info!=0 or not np.isfinite(coef).all():raise RuntimeError("lineup rate solver did not converge")
    return {k:float(coef[j]) for k,j in col.items()},dict(support)

def lineup_features(rows,stints,base,detail):
    days=defaultdict(list)
    for r in rows:days[r["tip_utc"][:10]].append(r)
    past=[];last=None;lastseason=None;fit={};support={};out={};diagnostics=defaultdict(int)
    def side(d):
        ps=d["players"]
        w=np.array([p["expected_minutes"]/200 for p in ps])
        o=np.array([fit.get(("player_o",ident(p["id"])),0.) for p in ps])
        df=np.array([fit.get(("player_d",ident(p["id"])),0.) for p in ps])
        n=np.array([support.get(ident(p["id"]),0.) for p in ps])
        return [w@o,w@df,w@(o-df),w@np.log1p(n),w@(n>=100),
                float(np.max(w*(o-df))) if len(w) else 0.,
                float(np.min(w*(o-df))) if len(w) else 0.,float(w.sum())]
    for day,group in sorted(days.items()):
        today=date.fromisoformat(day).toordinal();season=group[0]["season"]
        if last is None or today-last>=14 or season!=lastseason:
            fit,support=fit_rates(past,today,season);last=today;lastseason=season
        updates=[]
        for r in group:
            gid=r["game_id"];x=base[gid];half=(len(x)-22)//2
            out[gid]=np.r_[x[:22],x[22:22+half],side(detail[gid]["home"]),
                           x[22+half:],side(detail[gid]["away"])]
            q=stints.get(ident(gid),[])
            if "y" not in r or not q:continue
            h,a=ident(r["home_team_id"]),ident(r["away_team_id"])
            if any((z[0],z[1])!=(h,a) for z in q):
                diagnostics["team_mismatch"]+=1;continue
            # Reconcile final against independent game score before admitting stints.
            margin,total=r["y"]
            if abs(sum(z[5] for z in q)-(total+margin)/2)>1e-5 or abs(sum(z[6] for z in q)-(total-margin)/2)>1e-5:
                diagnostics["score_mismatch"]+=1;continue
            diagnostics["admitted_games"]+=1
            updates.append((r["season"],today,bool(r["neutral_site"]),q))
        past.extend(updates)
    print("LINEUP_JOIN_DIAGNOSTICS",json.dumps(dict(diagnostics),sort_keys=True),flush=True)
    return out

def run(rows,boxes,players,stints,source_stats):
    train=[r for r in rows if r["season"] in (2023,2024)]
    val=[r for r in rows if r["season"]==2025]
    test=[r for r in rows if r["season"]==2026]
    current=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(train,val,test,current)))>=200
    assert max(r["tip_utc"] for r in train)<min(r["tip_utc"] for r in val)
    assert max(r["tip_utc"] for r in val)<min(r["tip_utc"] for r in test)
    assert max(r["tip_utc"] for r in test)<min(r["tip_utc"] for r in current)
    coverage={str(season):sum(ident(r["game_id"]) in stints for r in rows if r["season"]==season) for season in (2023,2024,2025,2026,2027)}
    result={"promotion_allowed":False,"source_stats":source_stats,"qualified_games_by_season":coverage,
            "note":"Inspected historical cohorts; clock-minute scoring associations, no possession-level causal estimate.","cohorts":{}}
    if min(coverage.values())<100:
        result["state"]="BLOCKED_INSUFFICIENT_QA_STINTS"
        print("LINEUP_IMPACT_BLOCKED",json.dumps(result,sort_keys=True),flush=True);return result
    ext=features(rows,boxes);roster=roster_features(rows,players,ext);graph=schedule_graph_features(rows,boxes,roster)
    rot,detail,_=rotations(rows,players,graph)
    lu=lineup_features(rows,stints,graph,detail)
    elo=elo_predict_all(rows)
    configs={"graph":graph,"lineup":lu}
    sd={k:scales(val,predict(challenger(train,v),val,v)) for k,v in configs.items()}
    for name,fit,ev in (("development_2025",train,val),("historical_2026",train+val,test),("reconstructed_2027_pre_nov27",train+val+test,current)):
        ps={};ms={}
        for k,v in configs.items():
            m=predict(challenger(fit,v),ev,v);p=direct_predict(direct_model(fit,v,elo),ev,v,elo)
            ps[k+"_direct"]=p;ps[k+"_blend"]=(p+probabilities(ev,m,sd[k]))/2;ms[k]=m
        ps["incumbent"]=ps["graph_direct"]
        neutral=mask(ev)
        res={"scores":{k:scores(ev,p) for k,p in ps.items()},"fixed":fixed_comparison(ev,ms["graph"],ps),
             "score_mae":{k:np.mean(abs(m-targets(ev)),axis=0).tolist() for k,m in ms.items()},
             "paired_brier_ci":{k:day_ci(ev,ps["lineup_blend"],ps["graph_blend"],m) for k,m in
                 (("all",np.ones(len(ev),bool)),("neutral",neutral),("competitive",np.abs(ms["graph"][:,0])<=10))}}
        result["cohorts"][name]=res
        print("LINEUP_IMPACT_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
    return result

def self_test():
    rows=[]
    for i,day in enumerate((1,1,16,31)):
        rows.append({"game_id":str(i+100),"tip_utc":f"2026-10-{day:02d}T12:00:00+00:00","season":2027,
             "home_team_id":"1","away_team_id":"2","neutral_site":True,"x":np.r_[0.,140.,1.,70.,np.arange(18.)],"y":np.array([10.,140.])})
    hp=tuple(str(i) for i in range(10,15));ap=tuple(str(i) for i in range(20,25))
    stints={r["game_id"]:[("1","2",hp,ap,2400.,75.,65.)] for r in rows}
    detail={r["game_id"]:{s:{"players":[{"id":p,"expected_minutes":40.} for p in ids]} for s,ids in (("home",hp),("away",ap))} for r in rows}
    base={r["game_id"]:r["x"] for r in rows};a=lineup_features(rows,stints,base,detail)
    assert np.array_equal(a["100"],a["101"]) and a["102"][22]!=0
    stints["103"]=[("1","2",hp,ap,2400.,100.,50.)]
    b=lineup_features(rows,stints,base,detail)
    assert all(np.array_equal(a[k],b[k]) for k in a)
    v=np.stack(list(a.values()));assert np.allclose(reverse(reverse(v)),v)
    # Zero-clock scoring survives the exposure model without fake time.
    pure=[(2027,date(2026,10,1).toordinal(),True,[("1","2",hp,ap,2400.,72.,72.)])]
    extra=[(2027,date(2026,10,1).toordinal(),True,[("1","2",hp,ap,2400.,72.,72.),("1","2",hp,ap,0.,2.,0.)])]
    f0,s0=fit_rates(pure,date(2026,10,2).toordinal(),2027)
    f1,s1=fit_rates(extra,date(2026,10,2).toordinal(),2027)
    assert s0==s1 and f1[("player_o",hp[0])]>f0[("player_o",hp[0])]
    print("PASS prior-day stints, zero-clock scoring, score identity, neutral swap, no future lineup leakage",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule","lineups"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box)
    rows,_=build_rows(read_data(a.schedule),t,pl);b,ps=box_data(t,pl)
    st,stats=load_stints(a.lineups);r=run(rows,b,ps,st,stats)
    Path(a.out).write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
