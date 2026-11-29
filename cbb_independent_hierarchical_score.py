"""Independent hierarchical paired-score likelihood.
Directly estimate points per estimated possession (not event probabilities)
from raw scores, with persistent program, season-specific and player effects.
No legacy predictions or fitted feature vectors. Robust Student-t residual
likelihood; probability uncertainty is learned from previous out-of-season
predictions only. Possessions remain a box-count proxy, not exact PBP.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict,Counter
from datetime import date
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import cg,LinearOperator
from scipy.stats import t as student
from cbb_independent_player_simulator import Engine,read,parse_team,parse_players,events,summarize
from cbb_independent_population_priors import group

def minutes(e,t,sy):
    games=[m for s,m in e.rotation[t] if s==sy];ids=sorted({p for q in games for p in q})
    w=.78**np.arange(len(games)-1,-1,-1)
    return {p:float(w@np.array([v.get(p,0.) for v in games])/w.sum()/200) for p in ids}
def design(t,o,sy,gt,go,venue,own,opp,with_players):
    x={("intercept",0):1.,("venue",0):venue,("pop_o",gt):1.,("pop_d",go):1.,
       ("program_o",t):1.,("program_d",o):1.,("year_o",sy,t):1.,("year_d",sy,o):1.}
    if with_players:
        x.update({("player_o",p):m for p,m in own.items() if m>0})
        x.update({("player_d",p):m for p,m in opp.items() if m>0})
    return x
PEN={"intercept":1.,"venue":8.,"pop_o":8.,"pop_d":8.,"program_o":25.,"program_d":25.,
     "year_o":18.,"year_d":18.,"player_o":16.,"player_d":22.}
def fit(past,sy,day,with_players):
    rows=[q for q in past if sy-2<=q[0]<=sy and q[1]<day]
    if not rows:return {}
    col={};rr=[];cc=[];vv=[];ys=[];ws=[]
    for i,(s,d,t,o,gt,go,venue,own,opp,score,pace) in enumerate(rows):
        for k,v in design(t,o,s,gt,go,venue,own,opp,with_players).items():
            if k not in col:col[k]=len(col)
            rr.append(i);cc.append(col[k]);vv.append(v)
        # Express score per 69 estimated possessions. No score-dependent
        # truncation; a Student-t likelihood reduces leverage of extremes.
        ys.append(score*69/pace-72)
        ws.append(2**(-(day-d)/180.)*.70**(sy-s)*np.clip(pace/69,.6,1.6))
    x=coo_matrix((vv,(rr,cc)),shape=(len(rows),len(col))).tocsr()
    y=np.array(ys);w=np.array(ws);pen=np.array([PEN[k[0]] for k in col]);b=np.zeros(len(col))
    for _ in range(10):
        residual=y-x@b;rw=w*5/(4+(residual/10.)**2)
        diag=pen+x.power(2).T@rw
        op=LinearOperator((len(col),len(col)),matvec=lambda z:x.T@(rw*(x@z))+pen*z)
        pre=LinearOperator((len(col),len(col)),matvec=lambda z:z/diag)
        new,info=cg(op,x.T@(rw*y),x0=b,M=pre,rtol=1e-7,maxiter=300)
        if info or not np.isfinite(new).all():raise ValueError("hierarchical score fit failed")
        if np.max(abs(new-b))<1e-4:b=new;break
        b=new
    return {k:float(b[i]) for k,i in col.items()}
def rate(coef,t,o,sy,gt,go,venue,own,opp,players):
    x=design(t,o,sy,gt,go,venue,own,opp,players)
    # Carry partially learned team-season effects into opening games.
    z=0.
    for k,v in x.items():
        b=coef.get(k,0.)
        if k[0] in ("year_o","year_d") and k not in coef:b=.35*coef.get((k[0],sy-1,k[2]),0.)
        z+=v*b
    return float(np.clip(72+z,30,130))
def predict(e,r,day,coef,gh,ga,players,scale):
    h,a,sy=r["h"],r["a"],r["season"];hm=minutes(e,h,sy);am=minutes(e,a,sy)
    _,_,hp,_=e.state(h,sy,day);_,_,ap,_=e.state(a,sy,day);pace=np.clip((hp+ap)/2,55,90)
    v=0 if r["neutral"] else 1.
    hs=rate(coef,h,a,sy,gh,ga,v,hm,am,players)*pace/69
    as_=rate(coef,a,h,sy,ga,gh,-v,am,hm,players)*pace/69
    margin=hs-as_;total=hs+as_
    # Student-t forecast with season-held residual scale.
    p=float(student.cdf(margin/scale,8))
    return {"p_home":p,"margin":margin,"total":total,"margin_sd":scale*np.sqrt(8/6),
      "known_player_share":min(sum(hm.values()),sum(am.values())),"prior_games":min(len([s for s,_ in e.rotation[h] if s==sy]),len([s for s,_ in e.rotation[a] if s==sy]))}
def scale_from(residuals):
    if len(residuals)<500:return 11.
    # robust scale estimate from prior-season out-of-sample errors, no
    # current-season probability tuning.
    return float(np.clip(np.median(abs(np.asarray(residuals)))/student.ppf(.75,8),6,22))
def run(rs):
    days=defaultdict(list)
    for r in rs:days[r["tip"][:10]].append(r)
    e=Engine();participation=Counter();past=[];out={"score_team":[],"score_player":[]}
    prior={k:[] for k in out};current={k:[] for k in out};active=None;last=None;lastsy=None;refits=0
    for d,rows in sorted(days.items()):
        day=date.fromisoformat(d).toordinal();sy=rows[0]["season"]
        ev=sy>=2025 and (sy<2027 or d<"2026-11-27")
        if sy!=active:
            for k in out:prior[k].extend(current[k]);current[k]=[]
            scales={k:scale_from(v) for k,v in prior.items()};active=sy
        if ev and (last is None or day-last>=7 or sy!=lastsy):
            coefs={k:fit(past,sy,day,k=="score_player") for k in out};last=day;lastsy=sy;refits+=1
        for r in rows:
            h,a=r["h"],r["a"];gh=group(participation[sy-1,h]);ga=group(participation[sy-1,a]);sign=0 if r["neutral"] else 1.
            if ev:
                for k in out:
                    p=predict(e,r,day,coefs[k],gh,ga,k=="score_player",scales[k]);margin=r["score"][0]-r["score"][1]
                    out[k].append({"game_id":r["id"],"season":sy,"tip_utc":r["tip"],"home_team_id":h,"away_team_id":a,
                        "neutral_site":r["neutral"],"actual_margin":margin,"actual_total":sum(r["score"]),**p})
                    current[k].append(p["margin"]-margin)
            # Actual historical on-court minutes are used as fit exposures,
            # never as the same game's forecast input.
            hm,am=[{p:m/sum(z[0] for z in ps.values()) for p,(m,v) in ps.items()} if ps else {} for ps in r["players"]]
            past.append((sy,day,h,a,gh,ga,sign,hm,am,r["score"][0],r["pace"]))
            past.append((sy,day,a,h,ga,gh,-sign,am,hm,r["score"][1],r["pace"]))
        for r in rows:
            participation[sy,r["h"]]+=1;participation[sy,r["a"]]+=1
        e.update_day(rows,day)
    return out,refits
def self_test():
    past=[]
    for d in range(1,40):
        past.extend([(2026,d,"1","2",3,3,0,{"11":1.},{"22":1.},85.,69.),(2026,d,"2","1",3,3,0,{"22":1.},{"11":1.},60.,69.)])
    c=fit(past,2026,40,True)
    assert rate(c,"1","2",2026,3,3,0,{"11":1.},{"22":1.},True)>rate(c,"2","1",2026,3,3,0,{"22":1.},{"11":1.},True)
    assert fit(past+[(2026,40,"1","2",3,3,0,{}, {},130.,69.)],2026,40,True)==c
    e=Engine();r={"id":"1","h":"1","a":"2","season":2026,"neutral":True}
    a=predict(e,r,40,c,3,3,True,11);b=predict(e,dict(r,h="2",a="1"),40,c,3,3,True,11)
    assert abs(a["p_home"]+b["p_home"]-1)<1e-12 and a["total"]==b["total"]
    print("PASS robust score likelihood, future exclusion, neutral reversal",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=parse_team(read(a.team_box));pl=parse_players(read(a.player_box));rs,source=events(read(a.schedule),t,pl)
    out,n=run(rs);print("HIERARCHICAL_SCORE_REFITS",n,flush=True)
    for k,rows in out.items():
        for sy in (2025,2026,2027):
            q=[r for r in rows if r["season"]==sy]
            print("HIERARCHICAL_SCORE_RESULT",k,sy,json.dumps(summarize(q),sort_keys=True),flush=True)
        Path(a.out).with_name(Path(a.out).stem+"_"+k+".json").write_text(json.dumps({"architecture":"independent_hierarchical_"+k,"promotion_allowed":False,"source":source,"forecasts":rows},allow_nan=False)+"\n")
if __name__=="__main__":main()
