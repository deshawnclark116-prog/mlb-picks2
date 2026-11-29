"""Independent tactical matchup experiment. FTN Data via nflverse (CC BY-SA 4.0).
Tests new hand-charted football information, not model-version proliferation.
A fixed direct-learning architecture compares conventional pregame context against
the identical model with tactical matchup evidence. Chronological 2022–23 train,
2024–26 retrospective tests; these seasons were previously examined in other labs.
"""
import argparse,json,math,hashlib
from collections import defaultdict,deque
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor,HistGradientBoostingClassifier

TEAM_ALIASES={"LAR":"LA","STL":"LA","SD":"LAC","OAK":"LV","WSH":"WAS","JAC":"JAX"}
POS={"QB":"QB","RB":"RB","FB":"RB","WR":"WR","TE":"TE","DL":"DL","DE":"DL","DT":"DL","NT":"DL","EDGE":"DL","LB":"LB","ILB":"LB","OLB":"LB","MLB":"LB","DB":"DB","CB":"DB","S":"DB","FS":"DB","SS":"DB"}
MARKETS={"rushing_yards":[25,50,75,100],"receiving_yards":[25,50,75,100],"passing_yards":[150,200,250,300],"receptions":[2,4,6],"anytime_touchdowns":[1],"sacks":[.5,1],"tackles":[3,5,7],"interceptions":[1],"passing_tds":[1,2]}
CORE=["yards_gained","epa","success","pass","rush","down","ydstogo","yardline_100","shotgun","no_huddle","complete_pass","air_yards","yards_after_catch","sack","interception"]
CHART=["is_motion","is_play_action","is_screen_pass","is_rpo","n_defense_box","n_offense_backfield","n_blitzers","n_pass_rushers","is_qb_out_of_pocket","is_interception_worthy","is_catchable_ball","is_contested_ball","is_created_reception","is_drop","is_qb_fault_sack","first_read","checkdown"]
CONCEPTS=["motion","play_action","screen","rpo","heavy_box","light_box","blitz","four_rush","out_pocket","first_read","checkdown","contested"]
PLAYER_IDS=["rusher_player_id","receiver_player_id","passer_player_id","sack_player_id","half_sack_1_player_id","half_sack_2_player_id","interception_player_id","solo_tackle_1_player_id","solo_tackle_2_player_id","assist_tackle_1_player_id","assist_tackle_2_player_id","assist_tackle_3_player_id","assist_tackle_4_player_id"]
BASE_METRICS=list(MARKETS)+["carries","targets","attempts"]
def team(x):return TEAM_ALIASES.get(str(x),str(x))
def f(x):
    try:return math.isfinite(float(x))
    except (TypeError,ValueError):return False
def num(x):return float(x) if f(x) else np.nan
def numcol(d,c):
    if c not in d:return np.full(len(d),np.nan)
    s=d[c]
    if s.dtype==bool:return s.astype(float).to_numpy()
    return pd.to_numeric(s.replace({"true":1,"false":0,"True":1,"False":0,"TRUE":1,"FALSE":0,"t":1,"f":0}),errors="coerce").to_numpy(float)
def pack(a):
    # Retain counts/denominators; unknown chart flags are never treated as no.
    a=np.asarray(a,dtype=float)
    return np.r_[np.nansum(a,axis=0),np.sum(np.isfinite(a),axis=0),len(a)]
def hist_profile(h,d):
    if not h:return np.full(d+1,np.nan)
    a=np.array(h);w=np.exp(np.linspace(-1.1,0,len(a)))
    s=w@a[:,:d];n=w@a[:,d:2*d]
    return np.r_[np.divide(s,n,out=np.full(d,np.nan),where=n>0),float(w@a[:,-1]/w.sum())]
def build_concepts(d):
    c={k:numcol(d,k) for k in CHART if k not in {"first_read","checkdown"}}
    reads=d["read_thrown"] if "read_thrown" in d else pd.Series(index=d.index,dtype=object)
    for k,val in [("first_read","0"),("checkdown","CHK")]:
        c[k]=np.where(reads.notna(),reads.astype(str).eq(val).astype(float),np.nan)
    def flag(x,p):return np.where(np.isfinite(x),p(x).astype(float),np.nan)
    q=[c["is_motion"],c["is_play_action"],c["is_screen_pass"],c["is_rpo"],flag(c["n_defense_box"],lambda x:x>=8),flag(c["n_defense_box"],lambda x:x<=6),flag(c["n_blitzers"],lambda x:x>=1),flag(c["n_pass_rushers"],lambda x:x==4),c["is_qb_out_of_pocket"],c["first_read"],c["checkdown"],c["is_contested_ball"]]
    base=np.c_[*[numcol(d,x) for x in CORE]]
    # Conditional performance evidence (not a future opportunity estimate).
    epa=numcol(d,"epa");success=numcol(d,"success");gain=numcol(d,"yards_gained")
    interaction=[]
    for z in q:
        interaction.extend([z,np.where(z==1,epa,np.nan),np.where(z==1,success,np.nan),np.where(z==1,gain,np.nan)])
    tac=np.c_[*[c[x] for x in CHART],*interaction]
    return base,tac
def load_plays(root,years):
    games={};audit={}
    cols={"game_id","play_id","season_type","posteam","defteam","play_type",*CORE,*PLAYER_IDS}
    for y in years:
        p=pd.read_csv(root/f"pbp_{y}.csv.gz",usecols=lambda x:x in cols,low_memory=False)
        p=p[p.season_type.eq("REG")&p.play_type.isin(["run","pass"])&p.posteam.notna()&p.defteam.notna()].copy()
        for k in cols-set(p.columns):p[k]=np.nan
        p["pass"]=p.play_type.eq("pass").astype(float);p["rush"]=p.play_type.eq("run").astype(float)
        c=pd.read_csv(root/f"ftn_{y}.csv",low_memory=False)
        keys={"nflverse_game_id","nflverse_play_id"}
        if not keys.issubset(c.columns):raise ValueError("FTN key schema missing")
        c=c.rename(columns={"nflverse_game_id":"game_id","nflverse_play_id":"play_id"})
        c=c.drop_duplicates(["game_id","play_id"],keep=False)
        c=c[["game_id","play_id",*[x for x in CHART+["read_thrown"] if x in c.columns]]].copy()
        c["charted"]=1
        p=p.merge(c,on=["game_id","play_id"],how="left",validate="many_to_one")
        audit[y]={"raw_plays":len(p),"charted_plays":int(p.charted.notna().sum()),"chart_coverage":float(p.charted.notna().mean())}
        if audit[y]["chart_coverage"]<.5:raise ValueError(f"Insufficient FTN coverage {y}: {audit[y]}")
        p=p.reset_index(drop=True);base,tac=build_concepts(p)
        for gid,df in p.groupby("game_id",sort=False):
            entry={"units":{},"players":{}}
            for direction in ["posteam","defteam"]:
                for tm,z in df.groupby(direction,sort=False):
                    idx=z.index.to_numpy();entry["units"][(team(tm),direction)]=(pack(base[idx]),pack(tac[idx]))
            # The three offensive event identities distinguish a carry/target/pass.
            # For defenders only recorded involvements are known, not all defensive snaps.
            indexes=defaultdict(set)
            for col in PLAYER_IDS:
                for ix,pid in df[col].dropna().items():
                    if isinstance(pid,str) and pid and pid!="NA":indexes[pid].add(ix)
            for pid,idx in indexes.items():
                ix=list(idx);entry["players"][pid]=(pack(base[ix]),pack(tac[ix]))
            games[gid]=entry
    return games,audit
def load_players(root,years):
    by=defaultdict(list);audit=defaultdict(int)
    for y in years:
        d=pd.read_csv(root/f"player_{y}.csv",low_memory=False,dtype={"player_id":str})
        if "team" not in d:d["team"]=d.recent_team
        d=d[d.season_type.eq("REG")].copy();audit["raw_rows"]+=len(d)
        d["pos"]=d.position.map(POS);d["team"]=d.team.map(team)
        good=d.player_id.notna()&d.pos.notna()&d.team.ne("nan")
        audit["excluded_identity_or_position"]+=int((~good).sum());d=d[good]
        dup=d.duplicated(["season","week","player_id","team"],keep=False);audit["duplicates"]+=int(dup.sum());d=d[~dup].copy()
        d["sacks"]=d.get("def_sacks",np.nan);d["interceptions"]=d.get("def_interceptions",np.nan)
        d["tackles"]=d.get("def_tackles_solo",np.nan)+d.get("def_tackles_with_assist",np.nan)
        cols=["rushing_tds","receiving_tds","special_teams_tds"]
        d["anytime_touchdowns"]=d[cols].sum(axis=1,min_count=3) if set(cols).issubset(d.columns) else np.nan
        for k in BASE_METRICS:
            if k not in d:d[k]=np.nan
        for r in d.to_dict("records"):by[(int(r["season"]),int(r["week"]),r["team"])].append(r)
    return by,dict(audit)
def position_market(p,m):
    if m in {"sacks","tackles","interceptions"}:return p in {"DL","LB","DB"}
    if p in {"DL","LB","DB"}:return False
    if m in {"passing_yards","passing_tds"}:return p=="QB"
    return True
def role_value(r):
    fields={"QB":["attempts"],"RB":["carries","targets"],"WR":["targets"],"TE":["targets"],"DL":["tackles"],"LB":["tackles"],"DB":["tackles"]}
    a=[num(r.get(k)) for k in fields[r["pos"]]]
    return np.nansum(a) if np.isfinite(a).any() else 0
def stat_features(h):
    # Control only: standard pregame baselines. No outcome values from current week.
    values=np.array([[num(r.get(k)) for k in BASE_METRICS] for r in h])
    result=[]
    for k in [3,8]:
        a=values[-k:]
        with np.errstate(invalid="ignore"):
            result.extend(np.nanmean(a,axis=0));result.extend(np.nanmedian(a,axis=0))
    return np.array(result)
def build_rows(schedule,plays,players):
    bh=defaultdict(lambda:deque(maxlen=8));th=defaultdict(lambda:deque(maxlen=8))
    ph=defaultdict(lambda:deque(maxlen=8));pt=defaultdict(lambda:deque(maxlen=8))
    sh=defaultdict(lambda:deque(maxlen=8));latest={};out=defaultdict(list);games=[];audit=defaultdict(int)
    D=len(CORE);T=len(CHART)+4*len(CONCEPTS)
    quotas={"QB":2,"RB":5,"WR":7,"TE":4,"DL":8,"LB":7,"DB":9}
    def profiles(t,direction):return hist_profile(bh[(t,direction)],D),hist_profile(th[(t,direction)],T)
    def feats(t,opp):
        ob,ot=profiles(t,"posteam");db,dt=profiles(opp,"defteam")
        # Match the *same charted tactical concept* on offense and defense.
        # Cross-products use observed prior usage and historical conditional defense efficiency.
        x=[]
        for i in range(len(CONCEPTS)):
            ix=len(CHART)+4*i
            x.extend([ot[ix]*dt[ix],ot[ix]*dt[ix+1],ot[ix+1]-dt[ix+1]])
        return np.r_[ob,db],np.r_[ot,dt,x]
    for (season,week),batch in schedule.sort_values(["season","week","gameday","game_id"]).groupby(["season","week"],sort=True):
        season,week=int(season),int(week);pending=[]
        for g in batch.to_dict("records"):
            gid=g["game_id"];h,a=team(g["home_team"]),team(g["away_team"])
            complete=f(g["home_score"]) and f(g["away_score"])
            actual={t:{r["player_id"]:r for r in players.get((season,week,t),[])} for t in [h,a]}
            if complete:pending.append((g,h,a,actual))
            if min(len(bh[(h,"posteam")]),len(bh[(a,"posteam")]))<3:continue
            H,HT=feats(h,a);A,AT=feats(a,h)
            rest=num(g.get("home_rest"))-num(g.get("away_rest"))
            G=np.r_[H,A,rest,float(g["location"]=="Neutral")]
            GT=np.r_[HT,AT]
            if complete:
                hs,aw=float(g["home_score"]),float(g["away_score"])
                games.append({"season":season,"week":week,"game_id":gid,"base":G,"tac":GT,"home":hs,"away":aw,
                              "win":float(hs>aw) if hs!=aw else np.nan,"spread":num(g.get("spread_line")),"total":num(g.get("total_line"))})
            for t,opp,B,TT in [(h,a,H,HT),(a,h,A,AT)]:
                groups=defaultdict(list)
                for pid,r in latest.items():
                    if r["team"]!=t:continue
                    if int(r["season"])==season and week-int(r["week"])>3:continue
                    if int(r["season"])<season and not(int(r["season"])==season-1 and week<=3 and int(r["week"])>=14):continue
                    prev=[x for x in sh[pid] if x["team"]==t]
                    if len(prev)<2:continue
                    v=np.mean([role_value(x) for x in prev[-3:]])
                    if v>0:groups[r["pos"]].append((v,pid,r,prev))
                for pos,candidates in groups.items():
                    for rank,(v,pid,r,prev) in enumerate(sorted(candidates,key=lambda x:(-x[0],x[1]))[:quotas[pos]],1):
                        old=actual[t].get(pid)
                        if old is None:
                            if complete:audit["missing_player_outcome"]+=1
                            continue
                        PB=hist_profile(ph[pid],D);PT=hist_profile(pt[pid],T)
                        # Player-by-opponent tactical interaction; no future opportunity prediction.
                        defense=profiles(opp,"defteam")[1];cross=[]
                        for i in range(len(CONCEPTS)):
                            ix=len(CHART)+4*i
                            cross.extend([PT[ix]*defense[ix],PT[ix]*defense[ix+1],PT[ix+1]-defense[ix+1]])
                        control=np.r_[list(POS.values()).index(pos),rank,v,float(t==h),rest if t==h else -rest,B,PB,stat_features(prev)]
                        tactical=np.r_[TT,PT,cross]
                        for m in MARKETS:
                            if not position_market(pos,m) or not f(old.get(m)):continue
                            pr=[num(x.get(m)) for x in prev[-3:] if f(x.get(m))]
                            if not pr:continue
                            out[m].append({"season":season,"week":week,"game_id":gid,"pid":pid,"team":t,"position":pos,
                                           "role_volume":v,"base":control,"tac":tactical,"actual":float(old[m]),"median":float(np.median(pr))})
        for g,h,a,actual in pending:
            gid=g["game_id"];ev=plays.get(gid)
            if ev:
                for k,(b,t) in ev["units"].items():bh[k].append(b);th[k].append(t)
                for pid,(b,t) in ev["players"].items():ph[pid].append(b);pt[pid].append(t)
            for t in [h,a]:
                for pid,r in actual[t].items():sh[pid].append(r);latest[pid]=r
    return out,games,dict(audit)
def matrix(rows,mode):
    if mode=="base":return np.vstack([r["base"] for r in rows])
    if mode=="tactical_only":return np.vstack([r["tac"] for r in rows])
    return np.vstack([np.r_[r["base"],r["tac"]] for r in rows])
def reg():
    return HistGradientBoostingRegressor(loss="quantile",quantile=.5,max_iter=110,max_leaf_nodes=15,min_samples_leaf=35,l2_regularization=4,learning_rate=.055,early_stopping=False,random_state=733)
def clf():
    return HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=15,min_samples_leaf=35,l2_regularization=4,learning_rate=.055,early_stopping=False,random_state=733)
def scores(y,p):return float(np.mean(abs(y-p)))
def evaluate_player(rows,market,old):
    train=[r for r in rows if r["season"]<=2023];test=[r for r in rows if r["season"]>=2024]
    if len(train)<300 or len(test)<300:return {"status":"INSUFFICIENT_SAMPLE","train":len(train),"test":len(test)}
    y=np.array([r["actual"] for r in train]);z=np.array([r["actual"] for r in test]);res={"train":len(train),"test":len(test),"seasons":{},"matched":{}}
    preds={};prob={}
    for mode in ["base","tactical_only","combined"]:
        x=matrix(train,mode);xx=matrix(test,mode);model=reg().fit(x,y);preds[mode]=model.predict(xx)
        prob[mode]={}
        for cut in MARKETS[market]:
            yy=(y>=cut).astype(int)
            if yy.sum()<40 or len(yy)-yy.sum()<40:continue
            c=clf().fit(x,yy);prob[mode][cut]=c.predict_proba(xx)[:,1]
    for yr in [2024,2025,2026]:
        ix=np.array([r["season"]==yr for r in test]);a=z[ix];base=np.array([r["median"] for r in test])[ix]
        if not len(a):continue
        r={"n":len(a),"simple_median_mae":scores(a,base),**{m+"_mae":scores(a,p[ix]) for m,p in preds.items()}}
        for mode,d in prob.items():
            r[mode+"_threshold_brier"]={str(c):float(np.mean((p[ix]-(a>=c))**2)) for c,p in d.items()}
        high=np.array([((r["position"]=="QB" and r["role_volume"]>=20) if market in {"passing_yards","passing_tds"} else (r["position"]=="RB" and r["role_volume"]>=8) if market=="rushing_yards" else (r["position"] in {"WR","TE"} and r["role_volume"]>=5) if market in {"receiving_yards","receptions"} else False) and r["season"]==yr for r in test])
        if high.sum():r["high_usage"]={"n":int(high.sum()),**{m+"_mae":scores(z[high],p[high]) for m,p in preds.items()}}
        res["seasons"][str(yr)]=r
    ix=[];inc=[]
    for i,r in enumerate(test):
        a=old.get((r["season"],r["week"],r["pid"],r["team"],market))
        if a and f(a.get("actual")) and float(a["actual"])==r["actual"] and f(a.get("median_original")):
            ix.append(i);inc.append(float(a["median_original"]))
    if ix:
        res["matched"]={"n":len(ix),"incumbent_mae":scores(z[ix],np.array(inc)),**{m+"_mae":scores(z[ix],p[ix]) for m,p in preds.items()}}
    return res
def evaluate_teams(rows):
    train=[r for r in rows if r["season"]<=2023];test=[r for r in rows if r["season"]>=2024];res={}
    if len(train)<400:raise ValueError("team training cohort too small")
    for mode in ["base","tactical_only","combined"]:
        x=matrix(train,mode);xx=matrix(test,mode)
        win=np.array([r["win"] for r in train]);valid=np.isfinite(win)
        w=clf().fit(x[valid],win[valid].astype(int)).predict_proba(xx)[:,1]
        home=reg().fit(x,[r["home"] for r in train]).predict(xx);away=reg().fit(x,[r["away"] for r in train]).predict(xx)
        for yr in [2024,2025,2026]:
            mask=np.array([r["season"]==yr for r in test]);win=np.array([r["win"] for r in test]);v=mask&np.isfinite(win)
            if not mask.sum():continue
            hh=np.array([r["home"] for r in test]);aa=np.array([r["away"] for r in test])
            s={"n":int(mask.sum()),"win_accuracy":float(np.mean((w[v]>=.5)==win[v])),"brier":float(np.mean((w[v]-win[v])**2)),"score_mae":float(np.mean((abs(home[mask]-hh[mask])+abs(away[mask]-aa[mask]))/2))}
            for name,p,actual,line in [("spread",home-away,hh-aa,np.array([r["spread"] for r in test])),("total",home+away,hh+aa,np.array([r["total"] for r in test]))]:
                valid=mask&np.isfinite(line)&(actual!=line)
                if valid.sum():s[name+"_direction_accuracy"]=float(np.mean((p[valid]>line[valid])==(actual[valid]>line[valid])))
            res.setdefault(str(yr),{})[mode]=s
    return res
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",required=True);p.add_argument("--incumbent",required=True);p.add_argument("--out",required=True);a=p.parse_args();root=Path(a.root);years=list(range(2022,2027))
    schedule=pd.read_csv(root/"games.csv",low_memory=False);schedule=schedule[schedule.game_type.eq("REG")&schedule.season.between(2022,2026)]
    plays,chart=load_plays(root,years);players,pa=load_players(root,years)
    print("CHART_COVERAGE "+json.dumps(chart),flush=True)
    rows,games,audit=build_rows(schedule,plays,players)
    old={}
    for r in json.loads(Path(a.incumbent).read_text())["results"]:
        k=(r["season"],r["week"],r["player_id"],team(r["team"]),r["market"]);old[k]=r if k not in old else None
    results={}
    for m,r in rows.items():
        results[m]=evaluate_player(r,m,old)
        print("TACTICAL_MARKET_JSON "+json.dumps({"market":m,**results[m]},allow_nan=False),flush=True)
    team_result=evaluate_teams(games);print("TACTICAL_TEAM_JSON "+json.dumps(team_result,allow_nan=False),flush=True)
    output={"status":"RESEARCH_NOT_PROMOTED","source":"FTN Data via nflverse CC BY-SA 4.0, nflverse PBP and weekly statistics","training_seasons":[2022,2023],"evaluation_seasons":[2024,2025,2026],"player":results,"team":team_result,"coverage":chart,"player_audit":pa,"availability_audit":audit}
    Path(a.out).write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
