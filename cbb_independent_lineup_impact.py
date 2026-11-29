"""Independent lineup scoring likelihood. No legacy model imports.
Use verified five-on-five stints to estimate player/team offensive and
defensive scoring associations; fit clock exposure and zero-clock scoring
without inventing elapsed time. Forecast from prior rotations only.
"""
import argparse,json
from collections import defaultdict,Counter
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg,LinearOperator
from cbb_independent_player_simulator import Engine,read,parse_team,parse_players,events,ident,simulate,summarize
from cbb_independent_population_priors import fit,forecast,group
from cbb_independent_event_likelihood import player_offset

def load(paths):
    out={};audit=Counter()
    for path in paths:
        frame=pd.read_parquet(path)
        frame=frame[frame.full_game_minutes_qa==True]
        for gid,x in frame.groupby("game_id"):
            g=ident(gid)
            if not g or g in out:raise ValueError("duplicate lineup game")
            rows=[];valid=True
            for r in x.itertuples(index=False):
                h,a=ident(r.home_team_id),ident(r.away_team_id)
                hp=tuple(ident(p) for p in str(r.home_lineup).split("|"));ap=tuple(ident(p) for p in str(r.away_lineup).split("|"))
                sec,hs,aw=map(float,(r.seconds,r.home_points,r.away_points))
                if not h or not a or h==a or len(hp)!=5 or len(ap)!=5 or len(set(hp+ap))!=10 or None in hp+ap or not np.isfinite([sec,hs,aw]).all() or min(sec,hs,aw)<0:
                    valid=False;break
                if sec+hs+aw>0:rows.append((h,a,hp,ap,sec,hs,aw))
            if valid and rows and sum(z[4] for z in rows)>=2399:
                out[g]=rows;audit["games"]+=1;audit["segments"]+=len(rows)
            else:audit["rejected"]+=1
    return out,dict(audit)
def fit_stints(past,sy,day):
    col={};rr=[];cc=[];vv=[];w=[];y=[];support=Counter()
    def add(i,key,val):
        if key not in col:col[key]=len(col)
        rr.append(i);cc.append(col[key]);vv.append(val)
    for s,d,neutral,stints in past:
        if s<sy-1 or s>sy or d>=day:continue
        decay=2**(-(day-d)/100.)*(1. if s==sy else .40)
        for h,a,hp,ap,sec,hs,aw in stints:
            e=sec/2400
            for own,opp,op,dp,pts,home in ((h,a,hp,ap,hs,True),(a,h,ap,hp,aw,False)):
                i=len(w);w.append(decay*e);y.append(decay*(pts-72*e))
                add(i,("intercept",0),1)
                add(i,("venue",0),0 if neutral else (1 if home else -1))
                add(i,("team_o",own),1);add(i,("team_d",opp),1)
                for p in op:add(i,("player_o",p),.2)
                for p in dp:add(i,("player_d",p),.2)
            for p in hp+ap:support[p]+=decay*sec/60
    if not w:return {},support
    n=len(col);x=coo_matrix((vv,(rr,cc)),shape=(len(w),n)).tocsr();w=np.asarray(w);y=np.asarray(y)
    ridge=np.array([.5 if k[0] in ("venue","intercept") else 4. if k[0].startswith("team") else 1.5 for k in col])
    diag=ridge+x.power(2).T@w
    op=LinearOperator((n,n),matvec=lambda z:x.T@(w*(x@z))+ridge*z)
    pre=LinearOperator((n,n),matvec=lambda z:z/diag)
    coef,info=cg(op,x.T@y,M=pre,rtol=1e-7,maxiter=300)
    if info!=0 or not np.isfinite(coef).all():raise ValueError("lineup solver")
    return {k:float(coef[i]) for k,i in col.items()},support
def rotation(engine,t,sy):
    games=[v for s,v in engine.rotation[t] if s==sy]
    ids=sorted({p for v in games for p in v})
    w=.78**np.arange(len(games)-1,-1,-1)
    return {p:float(w@np.array([v.get(p,0.) for v in games])/w.sum()/200) for p in ids}
def matchup(engine,r,coef,support):
    h,a,sy=r["h"],r["a"],r["season"];hm=rotation(engine,h,sy);am=rotation(engine,a,sy)
    def side(t,o,mins,opp,sign):
        own=sum(w*coef.get(("player_o",p),0.) for p,w in mins.items())
        defense=sum(w*coef.get(("player_d",p),0.) for p,w in opp.items())
        # Estimate scoring associations in points per regulation game.
        score=72+coef.get(("intercept",0),0)+coef.get(("team_o",t),0)+coef.get(("team_d",o),0)+own+defense+sign*coef.get(("venue",0),0)
        cov=sum(w*min(1.,support.get(p,0)/150) for p,w in mins.items())
        return score,cov
    s=0 if r["neutral"] else 1
    hscore,hcov=side(h,a,hm,am,s);ascore,acov=side(a,h,am,hm,-s)
    return hscore,ascore,min(hcov,acov)
def adjusted(r,raw,h,a,coverage):
    # Standalone lineup score estimates affect the original independent V3
    # event simulation's mean, not its winner labels. Preserve raw simulated
    # scale, and use an exposure-driven gate fixed before testing.
    from scipy.special import ndtr
    w=.5*coverage if coverage>=.5 else 0.
    margin=(1-w)*raw["margin"]+w*(h-a)
    total=(1-w)*raw["total"]+w*(h+a)
    p=float(ndtr(margin/max(1,raw["margin_sd"])))
    if w==0:return dict(raw)
    return dict(raw,p_home=p,margin=margin,total=total)
def run(rs,stints):
    days=defaultdict(list)
    for r in rs:days[r["tip"][:10]].append(r)
    e=Engine();past=[];spast=[];participation=Counter();out={"raw":[],"lineup":[]};audit=Counter()
    last=None;lastsy=None;s_last=None;s_sy=None;coef={};support=Counter()
    for d,rows in sorted(days.items()):
        day=date.fromisoformat(d).toordinal();sy=rows[0]["season"]
        ev=sy>=2025 and (sy<2027 or d<"2026-11-27")
        if ev and (last is None or day-last>=7 or sy!=lastsy):
            params=fit(past,sy,day);last=day;lastsy=sy
        if ev and (s_last is None or day-s_last>=14 or sy!=s_sy):
            coef,support=fit_stints(spast,sy,day);s_last=day;s_sy=sy
        lp=e.league()
        for r in rows:
            h,a=r["h"],r["a"];gh=group(participation[sy-1,h]);ga=group(participation[sy-1,a]);sign=0 if r["neutral"] else 1
            if ev:
                raw=simulate(r,forecast(e,r,day,params,gh,ga));hp,ap,c=matchup(e,r,coef,support)
                base={"game_id":r["id"],"season":sy,"tip_utc":r["tip"],"home_team_id":h,"away_team_id":a,"neutral_site":r["neutral"],
                      "actual_margin":r["score"][0]-r["score"][1],"actual_total":sum(r["score"]),"lineup_coverage":c}
                out["raw"].append(dict(base,**raw));out["lineup"].append(dict(base,**adjusted(r,raw,hp,ap,c)))
                audit["forecast_games"]+=1;audit["covered"]+=int(c>=.5)
            q=stints.get(r["id"])
            if q:
                if any((z[0],z[1])!=(h,a) for z in q) or tuple([sum(z[5] for z in q),sum(z[6] for z in q)])!=tuple(r["score"]):
                    audit["independent_identity_mismatch"]+=1
                else:spast.append((sy,day,r["neutral"],q));audit["admitted_lineup_games"]+=1
            for t,o,g,og,b,v in ((h,a,gh,ga,r["box"][0],sign),(a,h,ga,gh,r["box"][1],-sign)):
                from cbb_independent_player_simulator import counts
                n,den=counts(b);off,_,_=player_offset(e,t,sy,day,lp)
                past.append((sy,day,t,o,g,og,n,den,v,off))
        for r in rows:
            participation[sy,r["h"]]+=1;participation[sy,r["a"]]+=1
        e.update_day(rows,day)
    return out,dict(audit)
def self_test():
    h=tuple(str(p) for p in range(10,15));a=tuple(str(p) for p in range(20,25))
    pure=[(2026,10,True,[("1","2",h,a,2400.,72.,72.)])]
    c,s=fit_stints(pure,2026,11)
    d,t=fit_stints([(2026,10,True,pure[0][3]+[("1","2",h,a,0.,2.,0.)])],2026,11)
    assert s==t and d["player_o",h[0]]>c["player_o",h[0]]
    assert fit_stints(pure,2026,10)[0]=={}
    print("PASS lineup clock exposure, zero-clock scoring and future exclusion",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule","lineups"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=parse_team(read(a.team_box));pl=parse_players(read(a.player_box));rs,source=events(read(a.schedule),t,pl)
    st,qa=load(a.lineups);out,audit=run(rs,st);print("INDEPENDENT_LINEUP_COVERAGE",json.dumps(audit,sort_keys=True),flush=True)
    for sy in (2025,2026,2027):
        q={k:[r for r in v if r["season"]==sy] for k,v in out.items()}
        assert [r["game_id"] for r in q["raw"]]==[r["game_id"] for r in q["lineup"]]
        res={k:{"all":summarize(v),"covered":summarize([r for r in v if r["lineup_coverage"]>=.5]) if any(r["lineup_coverage"]>=.5 for r in v) else None} for k,v in q.items()}
        print("INDEPENDENT_LINEUP_RESULT",sy,json.dumps(res,sort_keys=True),flush=True)
    for k,v in out.items():
        Path(a.out).with_name(Path(a.out).stem+"_"+k+".json").write_text(json.dumps({"architecture":"independent_lineup_"+k,"promotion_allowed":False,"source":source,"lineup_source":qa,"coverage":audit,"forecasts":v},allow_nan=False)+"\n")
if __name__=="__main__":main()
