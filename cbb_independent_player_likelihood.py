"""Independent bottom-up player event likelihood.
Player offensive event rates and opponent defensive effects fitted jointly
from verified player counts. No scores, winner labels, legacy ratings or
legacy prediction inputs. V3 raw team event fit supplies rebound and fallback
rates only; a separately declared blended variant measures robustness.
"""
import argparse,json
from collections import Counter,defaultdict
from datetime import date
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from cbb_independent_player_simulator import Engine,read,parse_team,parse_players,events,counts,prob,simulate,summarize,N
from cbb_independent_population_priors import fit as team_fit,forecast as team_forecast,group
from cbb_independent_event_likelihood import player_offset

# FGA, FTA, TO per player minute; 3PA/FGA, 2PM/2PA, 3PM/3PA, FTM/FTA.
BASE=np.array([.29,.09,.06,.36,.51,.34,.72])
PRIOR=np.r_[np.log(BASE[:3]),logit(BASE[3:])]
def exposure(m,v,pace):
    a,b,c,d,e,f,g=v
    return np.array([a+c,e,g,c,b,d,f]),np.array([m*pace/69]*3+[a+c,a,c,e])
def fit_players(past,sy,day):
    rows=[r for r in past if sy-1<=r[0]<=sy and r[1]<day]
    if not rows:return None
    ids=[sorted({r[i] for r in rows}) for i in (2,3,4)]
    lookup=[{t:i for i,t in enumerate(q)} for q in ids]
    indexes=[np.array([lookup[j][r[2+j]] for r in rows]) for j in range(3)]
    indexes.extend([np.array([r[5] for r in rows]),np.array([r[6] for r in rows])])
    sizes=[len(q) for q in ids]+[4,4]
    # Player, offensive team context, opposing defense, offensive population,
    # defensive population. Priors keep a player with small samples stable.
    penalties=[30.,50.,45.,15.,15.]
    weights=np.array([2**(-(day-r[1])/120.)*(1. if r[0]==sy else .45) for r in rows])
    y=np.stack([r[7] for r in rows]);d=np.stack([r[8] for r in rows])
    venue=np.array([r[9] for r in rows],float)
    coef=[np.zeros((size,7)) for size in sizes]
    intercept=PRIOR.copy();home=np.zeros(7)
    for j in range(7):
        eta=np.full(len(rows),intercept[j]);target=y[:,j];den=d[:,j]
        assert np.all(target>=0) and np.all(den>=0) and (j<3 or np.all(target<=den+1e-7))
        def grad():
            p=np.exp(np.clip(eta,-8,2)) if j<3 else expit(np.clip(eta,-8,8))
            return weights*(target-den*p),weights*den*(p if j<3 else p*(1-p))
        # Block coordinate Newton. Each grouped update is a diagonal block,
        # avoiding expensive dense inverse across thousands of players.
        for it in range(14):
            g,h=grad();step=np.clip((g.sum()-10*(intercept[j]-PRIOR[j]))/(h.sum()+10),-.5,.5)
            intercept[j]+=step;eta+=step
            g,h=grad();step=np.clip((g@venue-60*home[j])/(h@(venue**2)+60),-.5,.5)
            home[j]+=step;eta+=step*venue
            for k,(ix,size,pen) in enumerate(zip(indexes,sizes,penalties)):
                g,h=grad();v=coef[k][:,j]
                delta=np.clip((np.bincount(ix,weights=g,minlength=size)-pen*v)/(np.bincount(ix,weights=h,minlength=size)+pen),-.5,.5)
                coef[k][:,j]+=delta;eta+=delta[ix]
    return intercept,home,[{key:coef[i][j] for j,key in enumerate(keys)} for i,keys in enumerate(ids)],coef[3],coef[4]
def player_logits(engine,r,day,fit,t,o,gt,go,sign,base,rotation=None):
    mu,venue,params,pop_o,pop_d=fit;sy=r["season"]
    games=[x for s,x in engine.rotation[t] if s==sy]
    ids=sorted({p for g in games for p in g})
    w=.78**np.arange(len(games)-1,-1,-1)
    mins={p:float(w@np.array([g.get(p,0.) for g in games])/w.sum()) for p in ids}
    scale=200/max(200,sum(mins.values()));mins={p:min(40.,m*scale) for p,m in mins.items()}
    if rotation is not None:
        mins=rotation
        assert sum(mins.values())<=200+1e-6 and all(0<=m<=40+1e-6 for m in mins.values())
    unknown=max(0.,200-sum(mins.values()))
    z=mu+sign*venue+params[1].get(t,0.)+params[2].get(o,0.)+pop_o[gt]+pop_d[go]
    def raw(logits,m):
        rate=np.exp(np.clip(logits[:3],-6,1));p=expit(logits[3:])
        fga,fta,to=m*rate;a=fga*(1-p[0]);c=fga*p[0]
        return np.array([a,a*p[1],c,c*p[2],fta,fta*p[3],to,0,0])
    v=raw(z,unknown);known=0.
    for p,m in mins.items():
        v+=raw(z+params[0].get(p,0.),m)
        if p in params[0]:known+=m
    n,d=counts(v);lp=expit(base)
    p=prob(n,d,lp,np.full(7,2.));p[-1]=lp[-1]
    # Unknown rotation minutes retain the independently fitted team prior,
    # rather than asserting that unidentified players are league-average.
    share=known/200
    out=share*logit(p)+(1-share)*base
    return out,share
def run(rs,rotation_forecasts=None):
    rotation_forecasts=rotation_forecasts or {}
    days=defaultdict(list)
    for r in rs:days[r["tip"][:10]].append(r)
    engine=Engine();past=[];tpast=[];participation=Counter();out={"player_primary":[],"player_team_half":[]};audit=Counter();last=None;lastsy=None
    for day,rows in sorted(days.items()):
        today=date.fromisoformat(day).toordinal();sy=rows[0]["season"]
        ev=sy>=2025 and (sy<2027 or day<"2026-11-27")
        if ev and (last is None or today-last>=14 or sy!=lastsy):
            params=fit_players(past,sy,today);tfit=team_fit(tpast,sy,today)
            assert params is not None and tfit is not None
            last=today;lastsy=sy;audit["refits"]+=1
        lp=engine.league()
        for r in rows:
            h,a=r["h"],r["a"];gh=group(participation[sy-1,h]);ga=group(participation[sy-1,a]);sign=0 if r["neutral"] else 1
            if ev:
                tf=team_forecast(engine,r,today,tfit,gh,ga)
                hl,hc=player_logits(engine,r,today,params,h,a,gh,ga,sign,tf[0],rotation_forecasts.get((r["id"],h)))
                al,ac=player_logits(engine,r,today,params,a,h,ga,gh,-sign,tf[1],rotation_forecasts.get((r["id"],a)))
                for key,w in (("player_primary",1.),("player_team_half",.5)):
                    f=(w*hl+(1-w)*tf[0],w*al+(1-w)*tf[1],*tf[2:])
                    p=simulate(r,f)
                    out[key].append({"game_id":r["id"],"season":sy,"tip_utc":r["tip"],"home_team_id":h,"away_team_id":a,"neutral_site":r["neutral"],"actual_margin":r["score"][0]-r["score"][1],"actual_total":sum(r["score"]),**p})
                audit["forecast_games"]+=1;audit["both_known_half"]+=int(min(hc,ac)>=.5)
            for t,o,gt,go,box,ps,v in ((h,a,gh,ga,r["box"][0],r["players"][0],sign),(a,h,ga,gh,r["box"][1],r["players"][1],-sign)):
                n,d=counts(box);off,_,_=player_offset(engine,t,sy,today,lp)
                tpast.append((sy,today,t,o,gt,go,n,d,v,off))
                for pid,(m,z) in ps.items():
                    y,den=exposure(m,z,r["pace"])
                    past.append((sy,today,pid,t,o,gt,go,y,den,v))
                    audit["verified_player_observations"]+=1
        for r in rows:
            participation[sy,r["h"]]+=1;participation[sy,r["a"]]+=1
        engine.update_day(rows,today)
    return out,dict(audit)
def self_test():
    v=np.array([10,6,5,2,4,3,2]);y,d=exposure(30,v,69)
    assert np.array_equal(y,[15,4,2,5,6,2,3]) and np.all(y[3:]<=d[3:])
    past=[]
    for day in range(1,10):
        for p,t,o,z in (("11","1","2",v),("22","2","1",np.array([10,2,5,1,4,2,2]))):
            past.append((2026,day,p,t,o,3,3,*exposure(30,z,69),0))
    f=fit_players(past,2026,10);q=fit_players(past+[(2026,10,"11","1","2",3,3,*exposure(30,v,69),0)],2026,10)
    assert np.array_equal(f[0],q[0]) and f[2][0]["11"][4]>f[2][0]["22"][4]
    print("PASS player event exposure, shooting direction and chronological exclusion",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--rotation-forecasts");p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    teams=parse_team(read(a.team_box));players=parse_players(read(a.player_box));rs,source=events(read(a.schedule),teams,players)
    rotations=None
    if a.rotation_forecasts:
        q=json.loads(Path(a.rotation_forecasts).read_text())["forecasts"]
        rotations={(v["game_id"],v["team_id"]):v["minutes"] for v in q}
        assert len(rotations)==len(q)
    variants,audit=run(rs,rotations);print("PLAYER_LIKELIHOOD_COVERAGE",json.dumps(audit,sort_keys=True),flush=True)
    for key,rows in variants.items():
        for sy in (2025,2026,2027):
            q=[r for r in rows if r["season"]==sy]
            print("PLAYER_LIKELIHOOD_RESULT",key,sy,json.dumps(summarize(q),sort_keys=True),flush=True)
        path=Path(a.out).with_name(Path(a.out).stem+"_"+key+".json")
        path.write_text(json.dumps({"architecture":("independent_rotation_states_" if rotations is not None else "independent_bottom_up_")+key,"promotion_allowed":False,"source":source,"coverage":audit,"simulations_per_game":N,"forecasts":rows},allow_nan=False)+"\n")
if __name__=="__main__":main()
