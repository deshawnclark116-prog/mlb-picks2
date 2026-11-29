"""Independent unit-matchup model. Learns scoring from raw play-level team
profiles and timestamped expected QB evidence. Joint score distributions use
only previous out-of-sample residual pairs; no sportsbook inputs are features.
"""
import argparse, json, math, sys
from collections import defaultdict, deque
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"nfl_scenario_lab"))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"nfl_lineup_lab"))
from scenario_engine import pbp_units, team_name, finite, number, weighted_quantile, STATS
from lineup_evidence import kickoff, team as depth_team

def load_qb(pathlist):
    data=defaultdict(list)
    for path in pathlist:
        d=pd.read_csv(path,usecols=["dt","team","gsis_id","pos_abb","pos_rank"],dtype={"gsis_id":str},low_memory=False)
        d=d[d.pos_abb.eq("QB")&pd.to_numeric(d.pos_rank,errors="coerce").eq(1)].copy()
        d["dt"]=pd.to_datetime(d.dt,utc=True,format="mixed",errors="coerce");d=d[d.dt.notna()]
        for (team,dt),g in d.groupby(["team","dt"],sort=True):
            ids=g.gsis_id.dropna().unique()
            data[depth_team(team)].append((dt,str(ids[0]) if len(ids)==1 and g.gsis_id.notna().all() else None))
    for t in data:data[t].sort(key=lambda x:x[0])
    return data

def expected_qb(data,t,ko,now):
    if ko is None:return None
    cutoff=min(ko-pd.Timedelta(minutes=90),now)
    rows=data.get(depth_team(t),[])
    import bisect
    i=bisect.bisect_left([x[0] for x in rows],cutoff)-1
    return rows[i][1] if i>=0 and cutoff-rows[i][0]<pd.Timedelta(days=7) else None

def load_passers(paths):
    result=defaultdict(list)
    cols={"season","week","season_type","team","recent_team","player_id","position","attempts",
          "passing_yards","passing_epa","completions","passing_interceptions","sacks_suffered"}
    for p in paths:
        d=pd.read_csv(p,usecols=lambda x:x in cols,dtype={"player_id":str},low_memory=False)
        if "team" not in d:d["team"]=d.recent_team
        d=d[d.season_type.eq("REG")&d.position.eq("QB")&d.player_id.notna()&d.team.notna()].copy()
        for c in cols-set(d.columns):d[c]=np.nan
        for r in d.to_dict("records"):
            r["team"]=team_name(r["team"]);result[(int(r["season"]),int(r["week"]),r["team"])].append(r)
    return result

def unit_profile(hist):
    if len(hist)<4:return None
    a=np.vstack(list(hist)[-10:]);w=np.exp(np.linspace(-1.6,0,len(a)))
    denom=np.sum(np.isfinite(a)*w[:,None],axis=0)
    return np.divide(np.nansum(a*w[:,None],axis=0),denom,out=np.full(a.shape[1],np.nan),where=denom>0)

def qb_profile(pid,hist):
    if pid is None:return np.full(7,np.nan)
    rows=[r for r in hist[pid] if finite(r.get("attempts")) and r["attempts"]>0][-8:]
    if not rows:return np.full(7,np.nan)
    attempts=sum(r["attempts"] for r in rows)
    def rate(col):
        v=[(r.get(col),r["attempts"]) for r in rows if finite(r.get(col))]
        return sum(x for x,_ in v)/sum(y for _,y in v) if v else np.nan
    return np.array([rate("passing_epa"),rate("passing_yards"),rate("completions"),
                     rate("passing_interceptions"),rate("sacks_suffered"),attempts/len(rows),len(rows)],float)

def inferred_qb(t,latest,hist,season,week):
    cand=[]
    for pid,r in latest.items():
        if r["team"]!=t:continue
        if int(r["season"])==season and week-int(r["week"])>3:continue
        if int(r["season"])<season and not(int(r["season"])==season-1 and week<=3):continue
        vals=[x["attempts"] for x in hist[pid] if x["team"]==t and finite(x.get("attempts"))][-4:]
        if vals:cand.append((float(np.mean(vals)),pid))
    return max(cand)[1] if cand else None

def standardize(X):
    # Missing feature values are filled using training-only means; no current result.
    count=np.sum(np.isfinite(X),axis=0)
    center=np.divide(np.nansum(X,axis=0),count,out=np.zeros(X.shape[1]),where=count>0)
    filled=np.where(np.isfinite(X),X,center)
    scale=filled.std(axis=0);scale=np.where(scale>1e-6,scale,1.)
    return center,scale,(filled-center)/scale

def transform(x,center,scale):return (np.where(np.isfinite(x),x,center)-center)/scale

def ridge(X,y,alpha):
    c,s,z=standardize(X);A=np.c_[np.ones(len(z)),z];pen=np.eye(A.shape[1])*alpha;pen[0,0]=0
    beta=np.linalg.solve(A.T@A+pen,A.T@y)
    return lambda x:float(np.r_[1.,transform(x,c,s)]@beta)

def logistic(X,y,alpha=12):
    c,s,z=standardize(X);A=np.c_[np.ones(len(z)),z];pen=np.eye(A.shape[1])*alpha;pen[0,0]=.1
    beta=np.zeros(A.shape[1])
    for _ in range(15):
        p=1/(1+np.exp(-np.clip(A@beta,-30,30)));w=np.maximum(p*(1-p),1e-5)
        delta=np.linalg.solve((A.T*w)@A+pen,A.T@(y-p)-pen@beta)
        beta+=delta
        if np.max(np.abs(delta))<1e-6:break
    return lambda x:float(1/(1+np.exp(-np.clip(np.r_[1.,transform(x,c,s)]@beta,-30,30))))

def matchup(own,opp,own_q,opp_q,home,rest,neutral):
    # Same model in both orientations; explicit opponent defensive/offensive matchup.
    N=len(STATS)
    return np.r_[own[:N],opp[N:2*N],own[N:2*N],opp[:N],own[-2:],opp[-2:],
                 own_q,opp_q,home,rest,neutral]

def paired_distribution(h,a,resid):
    x=np.maximum(0,np.rint(h+resid[:,0])).astype(int)
    y=np.maximum(0,np.rint(a+resid[:,1])).astype(int)
    margin=x-y;total=x+y;n=len(x);p=(np.count_nonzero(margin>0)+.5*np.count_nonzero(margin==0)+1)/(n+2)
    return x,y,margin,total,float(p)

def go(games,units,passers,depth,now):
    team_hist=defaultdict(lambda:deque(maxlen=14));qh=defaultdict(lambda:deque(maxlen=12));latest={}
    training=[];resid=[];graded=[];future=[]
    for (season,week),batch in games.sort_values(["season","week","gameday","game_id"]).groupby(["season","week"],sort=True):
        season,week=int(season),int(week);pool=[t for t in training if t["season"]>=season-4]
        score=classifier=None
        if len(pool)>=180:
            X=np.vstack([z for t in pool for z in [t["xh"],t["xa"]]])
            y=np.array([z for t in pool for z in [t["h"],t["a"]]])
            score=ridge(X,y,35.)
            D=np.vstack([t["diff"] for t in pool])
            winner=np.array([1. if t["h"]>t["a"] else 0. if t["h"]<t["a"] else .5 for t in pool])
            classifier=logistic(D,winner,18.)
        pending=[]
        for g in batch.to_dict("records"):
            gid=str(g["game_id"]);h,a=team_name(g["home_team"]),team_name(g["away_team"]);H,A=unit_profile(team_hist[h]),unit_profile(team_hist[a])
            hs,as_=number(g["home_score"]),number(g["away_score"])
            completed=finite(hs) and finite(as_)
            if H is None or A is None:continue
            ko=kickoff(g);hq=expected_qb(depth,h,ko,now);aq=expected_qb(depth,a,ko,now)
            hsource="TIMESTAMPED_DEPTH" if hq else "PRIOR_USAGE";asource="TIMESTAMPED_DEPTH" if aq else "PRIOR_USAGE"
            hq=hq or inferred_qb(h,latest,qh,season,week);aq=aq or inferred_qb(a,latest,qh,season,week)
            Hq,Aq=qb_profile(hq,qh),qb_profile(aq,qh)
            neutral=float(g.get("location")=="Neutral");home=1-neutral;rest=np.clip(number(g.get("home_rest"))-number(g.get("away_rest")),-7,7)
            xh=matchup(H,A,Hq,Aq,home,rest,neutral);xa=matchup(A,H,Aq,Hq,-home,-rest,neutral)
            diff=np.r_[H-A,Hq-Aq,home,rest,neutral]
            row={"season":season,"week":week,"game_id":gid,"home":h,"away":a,"qh":hq,"qa":aq,
                 "qh_source":hsource,"qa_source":asource}
            if score is not None:
                hp,ap=float(np.clip(score(xh),3,48)),float(np.clip(score(xa),3,48))
                row.update(home_points=hp,away_points=ap,logistic_win_prob=classifier(diff))
                if len(resid)>=120:
                    R=np.array(resid[-1200:]);x,y,margin,total,p=paired_distribution(hp,ap,R)
                    row.update(home_win_half_tie=p,home_win=float(np.mean(margin>0)),away_win=float(np.mean(margin<0)),
                               tie=float(np.mean(margin==0)),mean_margin=float(np.mean(margin)),mean_total=float(np.mean(total)),
                               margin_p10=float(np.quantile(margin,.1)),margin_p90=float(np.quantile(margin,.9)),
                               total_p10=float(np.quantile(total,.1)),total_p90=float(np.quantile(total,.9)))
                    if completed:
                        win=1. if hs>as_ else 0. if hs<as_ else .5
                        bh=np.mean([z[-2] for z in list(team_hist[h])[-5:]])
                        ba=np.mean([z[-2] for z in list(team_hist[a])[-5:]])
                        base=1/(1+np.exp(-(bh-ba)/7.5));p2=row["logistic_win_prob"]
                        row.update(actual_h=hs,actual_a=as_,brier=(p-win)**2,logistic_brier=(p2-win)**2,
                            baseline_brier=(base-win)**2,correct=float((p>=.5)==(win==1.)) if win!=.5 else None,
                            logistic_correct=float((p2>=.5)==(win==1.)) if win!=.5 else None,
                            baseline_correct=float((base>=.5)==(win==1.)) if win!=.5 else None,
                            score_mae=(abs(hs-hp)+abs(as_-ap))/2,baseline_score_mae=(abs(hs-bh)+abs(as_-ba))/2,
                            margin_mae=abs((hs-as_)-(hp-ap)),total_mae=abs((hs+as_)-(hp+ap)),
                            confidence=max(p,1-p),hit=float((p>=.5)==(win==1.)) if win!=.5 else None)
                        # Archived market thresholds are used solely as diagnostic target events.
                        for market,sim,actual,line in [("spread",margin,hs-as_,g.get("spread_line")),("total",total,hs+as_,g.get("total_line"))]:
                            if finite(line) and actual!=float(line):
                                prob=float(np.mean(sim>float(line)))
                                row[market+"_brier"]=(prob-float(actual>float(line)))**2
                                row[market+"_correct"]=float((prob>=.5)==(actual>float(line)))
                        graded.append(row)
                    else:
                        counts=defaultdict(int)
                        for s1,s2 in zip(x,y):counts[(int(s1),int(s2))]+=1
                        row["joint_score_mass"]=[[s1,s2,n/len(x)] for (s1,s2),n in sorted(counts.items())]
                        row["status"]="RESEARCH_ONLY_EXPECTED_QB_NOT_CONFIRMED"
                        future.append(row)
                if completed:pending.append(("residual",(hs-hp,as_-ap)))
            if completed:pending.append(("training",{"season":season,"xh":xh,"xa":xa,"diff":diff,"h":hs,"a":as_}))
        for typ,z in pending:
            if typ=="training":training.append(z)
            else:resid.append(z)
        for g in batch.to_dict("records"):
            if not finite(g.get("home_score")) or not finite(g.get("away_score")):continue
            gid=str(g["game_id"]);h,a=team_name(g["home_team"]),team_name(g["away_team"])
            H,A=units.get((gid,h)),units.get((gid,a));hs,as_=float(g["home_score"]),float(g["away_score"])
            if H is not None and A is not None:
                team_hist[h].append(np.r_[H,A,hs,as_]);team_hist[a].append(np.r_[A,H,as_,hs])
            for t in [h,a]:
                for r in passers.get((season,week,t),[]):
                    pid=str(r["player_id"]);qh[pid].append(r);latest[pid]=r
    d=pd.DataFrame(graded);summary=[]
    for yr,g in d.groupby("season"):
        summary.append({"season":int(yr),"n":len(g),**{k:float(g[k].mean()) for k in ["brier","logistic_brier","baseline_brier","correct","logistic_correct","baseline_correct","score_mae","baseline_score_mae","margin_mae","total_mae","spread_brier","total_brier","spread_correct","total_correct"] if k in g and g[k].notna().any()},
                        "depth_both":int((g.qh_source.eq("TIMESTAMPED_DEPTH")&g.qa_source.eq("TIMESTAMPED_DEPTH")).sum()),
                        "confidence":{str(lo):{"n":int(len(z)),"average_confidence":float(z.confidence.mean()),"observed_hit":float(z.hit.mean())} for lo in [50,60,70,80,90] if len(z:=g[g.confidence.ge(lo/100)&g.confidence.lt((lo+10)/100)&g.hit.notna()])}})
    return {"status":"RESEARCH_NOT_PROMOTED","design":"shared orientation ridge score model with opponent raw unit fingerprints and paired chronological residuals; direct regularized logistic challenger",
            "summary":summary,"graded_n":len(graded),"future":future}

def main():
    p=argparse.ArgumentParser();p.add_argument("--schedule",required=True);p.add_argument("--pbp",nargs="+",required=True);p.add_argument("--players",nargs="+",required=True);p.add_argument("--depth",nargs="+",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    g=pd.read_csv(a.schedule,low_memory=False);g=g[g.game_type.eq("REG")&g.season.ge(2021)&g.season.le(2026)]
    result=go(g,pbp_units(a.pbp),load_passers(a.players),load_qb(a.depth),pd.Timestamp.now(tz="UTC"))
    if result["graded_n"]<700:raise ValueError("insufficient independent test sample")
    Path(a.out).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("UNIT_MATCHUP_JSON "+json.dumps({k:result[k] for k in ["status","summary","graded_n"]}))
if __name__=="__main__":main()
