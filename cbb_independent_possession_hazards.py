"""Direct possession-value distribution engine, independent of box-score
event-rate simulation. Fits six continuation hazards from validated
possession histograms, never game scores or winner labels."""
import argparse,json
from pathlib import Path
from collections import defaultdict,Counter
from datetime import date
import numpy as np
from scipy.special import expit,logit
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import spsolve
from cbb_independent_player_simulator import read,parse_team,parse_players,events,summarize,Engine
from cbb_independent_population_priors import group
K=6
N=4096
PRIOR=np.array([.49,.86,.27,.045,.06,.06])
def hazards(hist):
    tail=np.cumsum(np.asarray(hist,float)[::-1])[::-1]
    return tail[1:],tail[:-1]
def pmf(h):
    survival=np.r_[np.ones((*h.shape[:-1],1)),np.cumprod(h,axis=-1)] if h.ndim==1 else np.concatenate([np.ones((*h.shape[:-1],1)),np.cumprod(h,axis=-1)],axis=-1)
    return np.concatenate([survival[...,:-1]-survival[...,1:],survival[...,-1:]],axis=-1)
def fit(past,sy,day):
    data=[r for r in past if sy-1<=r[0]<=sy and r[1]<day]
    if not data:return None
    ids=sorted({t for r in data for t in r[2:4]});ix={t:i for i,t in enumerate(ids)};k=len(ids);size=10+2*k
    rr=[];cc=[];vv=[]
    for i,r in enumerate(data):
        t,o,gt,go=r[2:6]
        rr.extend([i]*6);cc.extend([0,1+gt,5+go,9+ix[t],9+k+ix[o],size-1]);vv.extend([1,1,1,1,1,r[8]])
    X=coo_matrix((vv,(rr,cc)),shape=(len(data),size)).tocsr()
    w=np.array([2**(-(day-r[1])/100.)*(1. if r[0]==sy else .4) for r in data])
    y=np.stack([r[6] for r in data]);d=np.stack([r[7] for r in data])
    base=logit(np.clip(((w[:,None]*y).sum(axis=0)+100*PRIOR)/((w[:,None]*d).sum(axis=0)+100),.002,.998))
    pen=np.r_[10.,np.full(8,20.),np.full(k,35.),np.full(k,50.),50.]
    P=diags(pen);coef=np.zeros((size,K))
    for j in range(K):
        b=np.zeros(size)
        for i in range(15):
            p=expit(np.clip(X@b+base[j],-9,9));h=w*d[:,j]*p*(1-p)
            grad=X.T@(w*(y[:,j]-d[:,j]*p))-pen*b
            step=spsolve((X.T@diags(h)@X+P).tocsc(),grad)
            if not np.isfinite(step).all():raise ValueError("nonfinite hazard")
            b+=np.clip(step,-1,1)
            if max(abs(step))<1e-5:break
        coef[:,j]=b
    return base+coef[0],coef[1:5],coef[5:9],coef[-1],{t:(coef[9+i],coef[9+k+i]) for t,i in ix.items()}
def predict(r,fit,gh,ga,pace):
    base,off,defe,venue,teams=fit;h,a=r["h"],r["a"]
    ho,hd=teams.get(h,(np.zeros(K),np.zeros(K)));ao,ad=teams.get(a,(np.zeros(K),np.zeros(K)))
    v=0 if r["neutral"] else venue
    hl=base+off[gh]+defe[ga]+ho+ad+v;al=base+off[ga]+defe[gh]+ao+hd-v
    import hashlib
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(r["id"].encode()).digest()[:8],"little"))
    possessions=np.clip(np.rint(rng.normal(pace,4.5,N)),40,105).astype(int)
    streams=[np.random.default_rng(int(v)) for v in rng.integers(0,2**63-1,size=2,dtype=np.int64)]
    def side(z,stream):
        q=pmf(expit(z+stream.normal(0,.16,(N,K))))
        remain=possessions.copy();pts=np.zeros(N,int);surv=np.ones(N)
        for j in range(K):
            x=stream.binomial(remain,np.clip(q[:,j]/np.maximum(surv,1e-12),0,1))
            remain-=x;pts+=j*x;surv-=q[:,j]
        return pts+K*remain
    i=int(h>a);hp=side(hl,streams[i]);ap=side(al,streams[1-i]);d=hp-ap
    return {"p_home":float(np.mean(d>0)+.5*np.mean(d==0)),"margin":float(d.mean()),"total":float((hp+ap).mean()),"margin_sd":float(d.std()),"tie":float(np.mean(d==0))}
def run(rs,source):
    days=defaultdict(list)
    for r in rs:days[r["tip"][:10]].append(r)
    engine=Engine();past=[];counts=Counter();support=Counter();out=[];audit=Counter();params=None;last=None;lastsy=None
    for date_,rows in sorted(days.items()):
        day=date.fromisoformat(date_).toordinal();sy=rows[0]["season"]
        ev=sy>=2025 and (sy<2027 or date_<"2026-11-27")
        if ev and (last is None or day-last>=7 or sy!=lastsy):
            params=fit(past,sy,day);last=day;lastsy=sy
        for r in rows:
            h,a=r["h"],r["a"];gh=group(counts[sy-1,h]);ga=group(counts[sy-1,a])
            if ev and params is not None:
                _,_,hp,_=engine.state(h,sy,day);_,_,ap,_=engine.state(a,sy,day)
                p=predict(r,params,gh,ga,np.clip((hp+ap)/2,55,90))
                out.append({"game_id":r["id"],"season":sy,"tip_utc":r["tip"],"home_team_id":h,"away_team_id":a,"neutral_site":r["neutral"],"actual_margin":r["score"][0]-r["score"][1],"actual_total":sum(r["score"]),**p})
                audit["forecast_games"]+=1;audit["both_3plus_current"]+=int(min(support[sy,h],support[sy,a])>=3)
            q=source.get(r["id"])
            if q and (q["home"],q["away"])==(h,a):
                for t,o,gt,go,hist,sign in ((h,a,gh,ga,q["home_hist"],0 if r["neutral"] else 1),(a,h,ga,gh,q["away_hist"],0 if r["neutral"] else -1)):
                    past.append((sy,day,t,o,gt,go,*hazards(hist),sign))
                audit["verified_updates"]+=1
        for r in rows:
            for t in (r["h"],r["a"]):
                counts[sy,t]+=1
                if r["id"] in source:support[sy,t]+=1
        engine.update_day(rows,day)
    return out,dict(audit)
def self_test():
    h=np.array([30,5,25,10,1,0,0]);y,n=hazards(h)
    assert np.all(y<=n) and np.allclose(pmf(y/np.maximum(n,1)),h/h.sum())
    assert np.allclose(pmf(np.tile(PRIOR,(3,1))).sum(axis=1),1)
    print("PASS possession hazard and exact distribution conservation",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--possession-source");p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    src=json.loads(Path(a.possession_source).read_text());source=src["games"]
    # Do not claim full-season comparison if source is too sparse.
    report={"architecture":"independent_possession_hazards_v1","promotion_allowed":False,"source":src["source"],"forecasts":[]}
    if len(source)<3000:
        report["state"]="BLOCKED_INSUFFICIENT_VALIDATED_POSSESSIONS"
    else:
        t=parse_team(read(a.team_box));pl=parse_players(read(a.player_box));rs,_=events(read(a.schedule),t,pl)
        rows,audit=run(rs,source);report.update(coverage=audit,forecasts=rows)
        for sy in (2025,2026,2027):
            q=[r for r in rows if r["season"]==sy]
            if q:print("POSSESSION_HAZARD_RESULT",sy,json.dumps(summarize(q),sort_keys=True),flush=True)
        report["state"]="RESEARCH_ONLY" if audit.get("both_3plus_current",0)>=.3*audit.get("forecast_games",1) else "BLOCKED_LOW_TEAM_HISTORY"
        print("POSSESSION_HAZARD_COVERAGE",json.dumps(audit,sort_keys=True),flush=True)
    Path(a.out).write_text(json.dumps(report,allow_nan=False)+"\n")
    print("POSSESSION_HAZARD_STATE",report["state"],flush=True)
if __name__=="__main__":main()
