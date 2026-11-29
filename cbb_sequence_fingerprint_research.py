"""Incremental signal test: game-path fingerprints beyond team strength.
Use independently reconciled historical two-minute scoring blocks. Separate
within-game shape from overall net margin, and measure responses to state
relative to a league context model. No same-day updates or live in-game inputs.
"""
import argparse,json
from collections import defaultdict,Counter
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,mask,targets,reverse,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison
from cbb_dynamic_state_research import scores,day_ci
from cbb_game_state_process_research import extract,ident,state,phase,kernel,strength,SUP,D

def fingerprint(d,tot,expected):
    """Dimensionless dynamics and de-meaned scoring pattern. No final-result
    selection. Every available historical block contributes."""
    centered=d-d.mean()
    res=d-expected;res-=res.mean()
    start=np.r_[0,np.cumsum(d)[:-1]]
    st=state(start)
    # Conditional response: center out overall team-game strength.
    groups=[st<=1,st==2,st>=3]
    sums=np.array([res[m].sum() for m in groups])
    n=np.array([m.sum() for m in groups],float)
    # Maximum three-block swing, consecutive scoring direction,
    # short-run volatility, early/late contrast and scoring rhythm.
    run=np.convolve(centered,np.ones(3),mode="valid")
    v=np.r_[centered.reshape(4,5).mean(axis=1),
            res.reshape(4,5).mean(axis=1),
            np.mean(centered**2),np.mean(centered[1:]*centered[:-1]),
            np.max(run),np.min(run),np.mean(abs(np.diff(d))),
            np.mean((d[:-1]>0)&(d[1:]>0)),
            np.mean((d[:-1]<0)&(d[1:]<0)),
            np.mean(tot.reshape(4,5),axis=1)-tot.mean(),
            np.std(tot),np.mean((start[:-1]>0)&(start[1:]<0)),
            np.mean((start[:-1]<0)&(start[1:]>0))]
    return v,sums,n

def build(rows,base,blocks,elo):
    days=defaultdict(list)
    for r in rows:days[r["tip_utc"][:10]].append(r)
    league=np.zeros((3,5,9,len(SUP)));history={};out={};audit=Counter()
    # Fingerprint length is derived from the actual transform.
    nfeat=len(fingerprint(np.zeros(20),np.zeros(20),np.zeros(20))[0])
    def get(t,sy,today):
        if t not in history:return np.zeros(nfeat),0.,np.zeros(3),np.zeros(3)
        v,n,s,c,old,last=history[t]
        w=.40**max(0,sy-old)*.985**max(0,today-last)
        return v*w,n*w,s*w,c*w
    def side(t,sy,today):
        v,n,s,c=get(t,sy,today)
        # Explicit exposure and state support; unavailable history is not
        # represented as evidence of zero volatility.
        return np.r_[v/(n+5),s/(c+30),np.log1p(c),np.log1p(n),float(n>0)]
    for day,rs in sorted(days.items()):
        today=date.fromisoformat(day).toordinal();pending=[]
        for r in rs:
            gid=r["game_id"];h,a=r["home_team_id"],r["away_team_id"];sy=r["season"]
            x=base[gid];half=(len(x)-22)//2
            out[gid]=np.r_[x[:22],x[22:22+half],side(h,sy,today),x[22+half:],side(a,sy,today)]
            audit["games"]+=1;audit["both_3plus_history"]+=int(min(get(h,sy,today)[1],get(a,sy,today)[1])>=3)
            if "y" not in r:continue
            b=blocks.get(ident(gid))
            if b is None or (b["home"],b["away"])!=(ident(h),ident(a)):continue
            d=b["blocks"][:,0]-b["blocks"][:,1];tot=b["blocks"].sum(axis=1)
            p=float(elo[gid]);ph=np.array([phase(i) for i in range(20)])
            st=state(np.r_[0,np.cumsum(d)[:-1]])
            expected=np.array([kernel(league,i,j,p,True)@SUP for i,j in zip(ph,st)])
            pending.append((h,a,sy,p,ph,st,d,tot,expected))
        for h,a,sy,p,ph,st,d,tot,expected in pending:
            k=strength(p)
            np.add.at(league,(ph,st,np.full(20,k),d+D),1.)
            np.add.at(league,(ph,4-st,np.full(20,8-k),-d+D),1.)
            for t,dd,ee in ((h,d,expected),(a,-d,-expected)):
                v,n,s,c=get(t,sy,today);f,ss,nn=fingerprint(dd,tot,ee)
                history[t]=(v+f,n+1,s+ss,c+nn,sy,today)
            audit["historical_updates"]+=1
    return out,dict(audit)

def run(rows,boxes,players,blocks,source):
    tr=[r for r in rows if r["season"] in (2023,2024)]
    va=[r for r in rows if r["season"]==2025]
    te=[r for r in rows if r["season"]==2026]
    cu=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(tr,va,te,cu)))>=200
    assert max(r["tip_utc"] for r in tr)<min(r["tip_utc"] for r in va)
    assert max(r["tip_utc"] for r in va)<min(r["tip_utc"] for r in te)
    assert max(r["tip_utc"] for r in te)<min(r["tip_utc"] for r in cu)
    ext=features(rows,boxes);roster=roster_features(rows,players,ext);graph=schedule_graph_features(rows,boxes,roster)
    elo=elo_predict_all(rows);f,audit=build(rows,graph,blocks,elo)
    print("FINGERPRINT_COVERAGE",json.dumps(audit,sort_keys=True),flush=True)
    out={"promotion_allowed":False,"source":source,"coverage":audit,"note":"Previously inspected seasons; historical within-game patterns, not causal or current in-game evidence.","cohorts":{}}
    if audit["both_3plus_history"]<.3*audit["games"]:
        out["state"]="BLOCKED_INSUFFICIENT_SEQUENCE_COVERAGE";return out
    configs={"graph":graph,"fingerprint":f}
    sd={k:scales(va,predict(challenger(tr,v),va,v)) for k,v in configs.items()}
    for name,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        ps={};ms={}
        for k,v in configs.items():
            m=predict(challenger(fit,v),ev,v);q=direct_predict(direct_model(fit,v,elo),ev,v,elo)
            ms[k]=m;ps[k+"_direct"]=q;ps[k+"_blend"]=(q+probabilities(ev,m,sd[k]))/2
        ps["incumbent"]=ps["graph_blend"];ps["fingerprint_half_blend"]=(ps["graph_blend"]+ps["fingerprint_blend"])/2
        fixed=fixed_comparison(ev,ms["graph"],ps)
        res={"scores":{k:scores(ev,p) for k,p in ps.items()},"score_mae":{k:abs(m-targets(ev)).mean(axis=0).tolist() for k,m in ms.items()},"equal_coverage":fixed["equal_coverage"],"moderate":fixed["incumbent_60_to_80"],
          "ci":{k:{label:day_ci(ev,p,ps["graph_blend"],m) for label,m in (("all",np.ones(len(ev),bool)),("competitive",abs(ms["graph"][:,0])<=10),("neutral",mask(ev)))} for k,p in ps.items() if k.startswith("fingerprint")}}
        out["cohorts"][name]=res;print("FINGERPRINT_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
    return out
def self_test():
    d=np.arange(20)%5-2;tot=np.full(20,8);ex=np.zeros(20)
    a,s,n=fingerprint(d,tot,ex);b,_,_=fingerprint(d+2,tot,ex+2)
    assert np.allclose(a[:8],b[:8]) and n.sum()==20 and np.isfinite(a).all()
    rows=[{"game_id":str(i+1),"tip_utc":f"2026-11-{day:02d}T12:00:00+00:00","season":2027,"home_team_id":"1","away_team_id":"2","neutral_site":True,"y":np.array([1.,140.])} for i,day in enumerate((1,1,2))]
    base={r["game_id"]:np.r_[0.,140.,1.,70.,np.zeros(18)] for r in rows};elo={r["game_id"]:.5 for r in rows}
    blocks={r["game_id"]:{"home":"1","away":"2","blocks":np.column_stack([4+d,np.full(20,4)])} for r in rows}
    x,_=build(rows,base,blocks,elo);assert np.array_equal(x["1"],x["2"]) and not np.array_equal(x["1"],x["3"])
    blocks["3"]["blocks"][:,0]+=2
    y,_=build(rows,base,blocks,elo);assert all(np.array_equal(x[k],y[k]) for k in x)
    z=np.stack(list(x.values()));assert np.allclose(reverse(reverse(z)),z)
    print("PASS within-game centering, same-day isolation, future sequence invariance, reversal",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule","pbp"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box);rows,_=build_rows(read_data(a.schedule),t,pl)
    b,ps=box_data(t,pl);blocks={};source={}
    cols=["game_id","game_play_number","home_team_id","away_team_id","period_number","clock_display_value","home_score","away_score"]
    for f in a.pbp:
        q,audit=extract(pd.read_parquet(f,columns=cols),b)
        if set(blocks)&set(q):raise ValueError("duplicate sequence games")
        blocks.update(q);source[Path(f).name]=audit
        print("FINGERPRINT_SOURCE",Path(f).name,json.dumps(audit,sort_keys=True),flush=True)
    result=run(rows,b,ps,blocks,source);Path(a.out).write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
