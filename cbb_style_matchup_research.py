"""Causal style-conditioned matchup research; never writes production predictions."""
import argparse,json
from collections import defaultdict,deque
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize_scalar
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import (features,roster_features,schedule_graph_features,
    reverse,mask,targets,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison)

# eFG, turnover rate, offensive rebounding, FT attempt rate, made threes per
# field goal attempt (NOT three-point attempt rate), shared possessions.
PRIOR=np.array([.50,.19,.29,.33,.12,69.])
SCALE=np.array([.07,.05,.08,.15,.05,7.])

def observed(own,opp):
    poss=(own["poss"]+opp["poss"])/2
    return np.array([(own["fgm"]+.5*own["three"])/own["fga"],
        own["tov"]/poss,own["oreb"]/max(1,own["oreb"]+opp["dreb"]),
        own["fta"]/own["fga"],own["three"]/own["fga"],poss])

def style_features(rows,boxes,base):
    days=defaultdict(list)
    hist=defaultdict(lambda:deque(maxlen=40))
    out={}
    for r in rows:days[r["tip_utc"][:10]].append(r)
    def weights(entries,season):
        return np.array([(.88**i)*(.30 if e[0]!=season else 1.) for i,e in enumerate(reversed(entries))][::-1])
    def history(t,season):return [e for e in hist[t] if e[0]>=season-1]
    def profile(entries,season):
        if not entries:return PRIOR.copy(),PRIOR.copy()
        w=weights(entries,season); den=5+w.sum()
        return ((w@np.stack([e[1] for e in entries])+5*PRIOR)/den,
                (w@np.stack([e[2] for e in entries])+5*PRIOR)/den)
    def side(entries,op_off,op_def,season):
        own_off,own_def=profile(entries,season)
        if not entries:return np.r_[own_off,own_def,np.zeros(18)]
        w=weights(entries,season)
        # Each prior opponent's profile was frozen before that game.
        off_res=np.stack([e[3] for e in entries]);def_res=np.stack([e[4] for e in entries])
        off_dist=np.stack([(e[6]-op_def)/SCALE for e in entries])
        def_dist=np.stack([(e[5]-op_off)/SCALE for e in entries])
        wo=w*np.exp(-.5*np.mean(off_dist**2,axis=1))
        wd=w*np.exp(-.5*np.mean(def_dist**2,axis=1))
        # Similar-opponent responses are shrunk to the overall adjusted history.
        off_adj=(w@off_res)/(4+w.sum());def_adj=(w@def_res)/(4+w.sum())
        off_style=(wo@off_res+4*off_adj)/(4+wo.sum())
        def_style=(wd@def_res+4*def_adj)/(4+wd.sum())
        # historical shooting/turnover volatility and similarity evidence
        raw=np.stack([e[1] for e in entries])
        var=np.sqrt(np.average((raw-own_off)**2,axis=0,weights=w))
        return np.r_[own_off,own_def,off_style,def_style,var[:4],wo.sum(),wd.sum()]
    for day,games in sorted(days.items()):
        pending=[]
        for r in games:
            h,a=r["home_team_id"],r["away_team_id"];gid=r["game_id"];season=r["season"]
            hh,ah=history(h,season),history(a,season)
            ho,hd=profile(hh,season);ao,ad=profile(ah,season)
            x=base[gid];half=(len(x)-22)//2
            out[gid]=np.r_[x[:22],x[22:22+half],side(hh,ao,ad,season),
                          x[22+half:],side(ah,ho,hd,season)]
            if "y" not in r:continue
            hb,ab=boxes.get((gid,h)),boxes.get((gid,a))
            if hb is None or ab is None:continue
            hv,av=observed(hb,ab),observed(ab,hb)
            if not (np.isfinite(hv).all() and np.isfinite(av).all()):continue
            # Opponent adjustment uses only their pregame profile, never final-season numbers.
            pending.extend([(h,(season,hv,av,hv-ad,av-ao,ao,ad)),
                            (a,(season,av,hv,av-hd,hv-ho,ho,hd))])
        for team,e in pending:hist[team].append(e)
    return out

def fit_temperature(p,y,neutral):
    z=logit(np.clip(p,1e-6,1-1e-6)); y=np.asarray(y,float)
    out={}
    for m in (False,True):
        a=z[neutral==m];b=y[neutral==m]
        # Fixed regularizer, slopes only so neutral reversal stays exact.
        def loss(t):
            return np.sum(np.logaddexp(0,t*a)-b*t*a)+25*(t-1)**2
        out[m]=float(minimize_scalar(loss,bounds=(.25,2.5),method="bounded").x)
    return out

def calibrate(p,neutral,t):
    return expit(logit(np.clip(p,1e-6,1-1e-6))*np.array([t[bool(m)] for m in neutral]))

def scores(rows,p):
    y=targets(rows)[:,0]>0
    return {"n":len(rows),"accuracy":float(np.mean((p>=.5)==y)),
            "brier":float(np.mean((p-y)**2)),"logloss":float(np.mean(-y*np.log(np.clip(p,1e-8,1))-(~y)*np.log(np.clip(1-p,1e-8,1))))}

def day_ci(rows,p,q,subset):
    y=targets(rows)[:,0]>0
    delta=(p-y)**2-(q-y)**2
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        if subset[i]:groups[r["tip_utc"][:10]].append(float(delta[i]))
    if not groups:return None
    ds=np.array([sum(g) for g in groups.values()]);ns=np.array([len(g) for g in groups.values()])
    rng=np.random.default_rng(519);ix=rng.integers(0,len(ds),size=(1000,len(ds)))
    vals=ds[ix].sum(axis=1)/ns[ix].sum(axis=1)
    return [float(np.mean(delta[subset])),*map(float,np.quantile(vals,[.025,.975]))]

def run(rows,boxes,playerstats):
    train=[r for r in rows if r["season"] in (2023,2024)]
    val=[r for r in rows if r["season"]==2025]
    test=[r for r in rows if r["season"]==2026]
    current=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(train,val,test,current)))>=200
    assert len({r["game_id"] for r in rows})==len(rows)
    assert max(r["tip_utc"] for r in train)<min(r["tip_utc"] for r in val)
    assert max(r["tip_utc"] for r in val)<min(r["tip_utc"] for r in test)
    assert max(r["tip_utc"] for r in test)<min(r["tip_utc"] for r in current)
    ext=features(rows,boxes); roster=roster_features(rows,playerstats,ext)
    graph=schedule_graph_features(rows,boxes,roster); style=style_features(rows,boxes,graph)
    elo=elo_predict_all(rows)
    gs=scales(val,predict(challenger(train,graph),val,graph))
    ss=scales(val,predict(challenger(train,style),val,style))
    output={"promotion_allowed":False,"note":"All seasons are inspected research cohorts; calibration uses 2025 only and its own results are not out-of-sample.","cohorts":{}}
    for name,fit,ev in (("development_2025",train,val),("historical_2026",train+val,test),("reconstructed_2027_pre_nov27",train+val+test,current)):
        gp=direct_predict(direct_model(fit,graph,elo),ev,graph,elo)
        gm=predict(challenger(fit,graph),ev,graph);gmp=probabilities(ev,gm,gs)
        sp=direct_predict(direct_model(fit,style,elo),ev,style,elo)
        sm=predict(challenger(fit,style),ev,style);smp=probabilities(ev,sm,ss)
        gb=(gp+gmp)/2;sb=(sp+smp)/2
        n=mask(ev);truth=targets(ev)[:,0]>0
        if name=="development_2025":
            gt=fit_temperature(gb,truth,n);st=fit_temperature(sb,truth,n)
        ps={"incumbent":gp,"graph_blend":gb,"style_direct":sp,"style_margin":smp,
             "style_blend":sb,"graph_calibrated":calibrate(gb,n,gt),"style_calibrated":calibrate(sb,n,st)}
        fixed=fixed_comparison(ev,gm,ps)
        res={"fixed":fixed,"scores":{k:scores(ev,p) for k,p in ps.items()},
            "style_vs_graph_brier_day_ci":{label:day_ci(ev,sb,gb,m) for label,m in
              (("all",np.ones(len(ev),bool)),("neutral",n),("competitive",np.abs(gm[:,0])<=10))},
            "score_mae":{"graph":np.mean(abs(gm-targets(ev)),axis=0).tolist(),
                         "style":np.mean(abs(sm-targets(ev)),axis=0).tolist()},
            "temperature":{"graph":gt,"style":st}}
        output["cohorts"][name]=res
        print("STYLE_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
    return output

def self_test():
    def row(i,day,y):
        return {"game_id":str(i),"tip_utc":day+"T12:00:00+00:00","season":2027,"home_team_id":"a","away_team_id":"b",
                 "neutral_site":True,"x":np.r_[0.,140.,1.,70.,np.arange(18.)],"y":np.array(y,float)}
    rows=[row(1,"2026-11-01",[5,145]),row(2,"2026-11-01",[5,145]),row(3,"2026-11-02",[5,145])]
    box={(r["game_id"],t):dict(poss=70,fgm=25,fga=60,three=8,tov=12,oreb=9,dreb=22,fta=18) for r in rows for t in ("a","b")}
    base={r["game_id"]:r["x"] for r in rows}
    a=style_features(rows,box,base);assert np.array_equal(a["1"],a["2"])
    assert len(a["1"])==82 and np.isfinite(a["3"]).all()
    box[("3","a")]["fgm"]=50
    b=style_features(rows,box,base);assert all(np.array_equal(a[k],b[k]) for k in a)
    x=np.stack(list(a.values()));assert np.allclose(reverse(reverse(x)),x)
    p=np.array([.2,.8,.3,.7]);m=np.array([1,1,0,0],bool)
    t=fit_temperature(p,np.array([0,1,0,1]),m);q=calibrate(p,m,t)
    assert abs(q[0]+q[1]-1)<1e-8 and abs(q[2]+q[3]-1)<1e-8
    print("PASS style as-of, future-boxscore isolation, reversal, calibration symmetry",flush=True)

def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    s=read_data(a.schedule);t=read_data(a.team_box);pl=read_data(a.player_box)
    rows,_=build_rows(s,t,pl);b,players=box_data(t,pl)
    out=run(rows,b,players);Path(a.out).write_text(json.dumps(out,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
