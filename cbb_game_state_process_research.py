"""Game-state transition process from raw scoring sequences, not box averages.
Reconstruct 20 regulation two-minute blocks. Learn score-difference transition
distributions conditional on pregame Elo, score state and game phase, with
past-only team residuals. Propagate a full discrete margin distribution.
No possession-level or causal effect claims. Research only.
"""
import argparse,json,re
from collections import defaultdict,Counter
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,mask,targets,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison
from cbb_dynamic_state_research import scores,day_ci

D=32
SUP=np.arange(-D,D+1)
CENTERS=np.linspace(.1,.9,9)
LIMIT=160
MARGINS=np.arange(-LIMIT,LIMIT+1)
# Score state is measured BEFORE each two-minute block, never its end.
def state(m):return np.digitize(m,[-8.5,-2.5,2.5,8.5])
def phase(i):return 0 if i<14 else 1 if i<19 else 2
def ident(x):
    m=re.fullmatch(r"(\d+)(?:\.0+)?",str(x))
    return m.group(1) if m else None
def parse_clock(x):
    s=x.astype(str)
    z=s.str.extract(r"^(\d+):(\d{2}(?:\.\d+)?)$")
    out=60*pd.to_numeric(z[0],errors="coerce")+pd.to_numeric(z[1],errors="coerce")
    return out.fillna(pd.to_numeric(s,errors="coerce")).to_numpy(float)
def extract(pbp,boxes):
    need=["game_id","game_play_number","home_team_id","away_team_id","period_number","clock_display_value","home_score","away_score"]
    pbp=pbp[need].copy()
    pbp["clock_s"]=parse_clock(pbp.clock_display_value)
    for c in ("period_number","home_score","away_score","game_play_number"):
        pbp[c]=pd.to_numeric(pbp[c],errors="coerce")
    pbp=pbp.sort_values(["game_id","game_play_number"],kind="stable")
    result={};audit=Counter()
    # Normalize only exact numeric identifiers, never fuzzy names.
    lookup={(ident(g),ident(t)):v for (g,t),v in boxes.items()}
    for g,x in pbp.groupby("game_id",sort=False):
        audit["raw_games"]+=1
        gid=ident(g);h=ident(x.home_team_id.iloc[0]);a=ident(x.away_team_id.iloc[0])
        if not gid or not h or not a or h==a or x.home_team_id.nunique()!=1 or x.away_team_id.nunique()!=1:
            audit["bad_identity"]+=1;continue
        hb=lookup.get((gid,h));ab=lookup.get((gid,a))
        if hb is None or ab is None:audit["missing_independent_box"]+=1;continue
        q=x[["period_number","clock_s","home_score","away_score","game_play_number"]].to_numpy(float)
        if not np.isfinite(q).all():audit["missing_events"]+=1;continue
        period,sec,hs,aw,order=q.T
        if (period!=period.astype(int)).any() or period[0]!=1 or not {1.,2.}<=set(period) or (np.diff(period)<0).any() or (np.diff(period)>1).any():
            audit["period_invalid"]+=1;continue
        if (np.diff(order)<=0).any() or (sec<0).any() or (sec>np.where(period<=2,1200,300)+.01).any() or (np.diff(sec)[np.diff(period)==0]>.01).any():
            audit["clock_or_order_invalid"]+=1;continue
        score=np.column_stack([hs,aw])
        inc=np.diff(np.vstack([np.zeros((1,2)),score]),axis=0)
        if (inc<0).any() or (inc!=inc.astype(int)).any() or (inc.sum(axis=1)>4).any() or ((inc[:,0]>0)&(inc[:,1]>0)).any():
            audit["score_discontinuity"]+=1;continue
        if (hs[-1],aw[-1])!=(hb["score"],ab["score"]):
            audit["independent_final_mismatch"]+=1;continue
        reg=period<=2
        # End-inclusive intervals; all events at 0:00 belong to that half.
        idx=((period[reg]-1)*10+np.clip(np.ceil((1200-sec[reg])/120)-1,0,9)).astype(int)
        blocks=np.zeros((20,2),int)
        np.add.at(blocks,idx,inc[reg].astype(int))
        if not np.array_equal(blocks.sum(axis=0),score[reg][-1]):
            audit["regulation_reconciliation_failed"]+=1;continue
        if period[-1]>2 and blocks[:,0].sum()!=blocks[:,1].sum():
            audit["overtime_without_regulation_tie"]+=1;continue
        if period[-1]==2 and blocks[:,0].sum()==blocks[:,1].sum():
            audit["incomplete_tie"]+=1;continue
        delta=blocks[:,0]-blocks[:,1]
        if np.max(abs(delta))>D:audit["outside_declared_support"]+=1;continue
        result[gid]={"home":h,"away":a,"blocks":blocks}
        audit["validated_games"]+=1
    return result,dict(audit)
def strength(p):return int(np.clip(np.rint((p-.1)/.1),0,8))
def kernel(league,ph,st,p,conditioned):
    # Smooth across rating buckets. Symmetric pseudo-count prior keeps all
    # transitions possible; its scale is fixed in code before evaluating.
    w=np.exp(-.5*((CENTERS-p)/.13)**2)
    counts=w@league[ph,st] if conditioned else w@league[ph].sum(axis=0)
    mean=7*logit(np.clip(p,.02,.98))/20
    prior=np.exp(-.5*((SUP-mean)/(5.5 if ph<2 else 6.8))**2);prior/=prior.sum()
    v=counts+80*prior
    return v/v.sum()
def shift(p,delta):
    # Linear fractional-bin shift of an empirical PMF; preserve tail mass.
    dest=np.clip(SUP+float(np.clip(delta,-3,3)),-D,D)
    lo=np.floor(dest).astype(int);hi=np.minimum(D,lo+1)
    w=dest-lo
    out=np.zeros_like(p)
    np.add.at(out,lo+D,p*(1-w));np.add.at(out,hi+D,p*w)
    return out
def features_for_process(rows,blocks,elo,eval_ids):
    league=np.zeros((3,5,9,2*D+1));teams={};days=defaultdict(list)
    for r in rows:days[r["tip_utc"][:10]].append(r)
    out={};audit=Counter()
    def get(t,sy,today):
        if t not in teams:return np.zeros((3,5)),np.zeros((3,5))
        sums,counts,oldsy,last=teams[t]
        factor=.35**max(0,sy-oldsy)*.99**max(0,today-last)
        return sums*factor,counts*factor
    for day,group in sorted(days.items()):
        today=date.fromisoformat(day).toordinal();pending=[]
        # All league and team statistics below are strictly before this day.
        cache={}
        def base(p,cond):
            k=(round(p,10),cond)
            if k not in cache:cache[k]=np.array([[kernel(league,i,j,p,cond) for j in range(5)] for i in range(3)])
            return cache[k]
        for r in group:
            gid=str(r["game_id"]);h=r["home_team_id"];a=r["away_team_id"];sy=r["season"]
            p=float(elo[gid]);hs,hc=get(h,sy,today);as_,ac=get(a,sy,today)
            if gid in eval_ids:
                stateless=base(p,False);conditional=base(p,True)
                residual=.5*(hs/(hc+25)-(as_/(ac+25))[:,::-1])
                personalized=np.array([[shift(conditional[i,j],residual[i,j]) for j in range(5)] for i in range(3)])
                out[gid]=(np.stack([stateless,conditional,personalized]).astype(np.float32),p,float(hc.sum()),float(ac.sum()))
                audit["forecast_games"]+=1
                audit["both_prior_60blocks"]+=int(min(hc.sum(),ac.sum())>=60)
            q=blocks.get(ident(gid))
            if q is None:continue
            if (q["home"],q["away"])!=(ident(h),ident(a)):
                audit["orientation_rejected"]+=1;continue
            d=q["blocks"][:,0]-q["blocks"][:,1]
            starts=np.r_[0,np.cumsum(d)[:-1]]
            ph=np.array([phase(i) for i in range(20)])
            st=state(starts)
            b=base(p,True)
            expected=(b[ph,st]*SUP).sum(axis=1)
            pending.append((h,a,sy,p,ph,st,d,d-expected))
        for h,a,sy,p,ph,st,d,res in pending:
            # Mirror each observed transition to remove arbitrary home/away
            # encoding. Pregame Elo already incorporates venue advantage.
            k=strength(p)
            np.add.at(league,(ph,st,np.full(20,k),d+D),1.)
            np.add.at(league,(ph,4-st,np.full(20,8-k),-d+D),1.)
            for t,ss,rr in ((h,st,res),(a,4-st,-res)):
                sums,counts=get(t,sy,today)
                np.add.at(sums,(ph,ss),rr);np.add.at(counts,(ph,ss),1.)
                teams[t]=(sums,counts,sy,today)
            audit["historical_game_updates"]+=1
    return out,dict(audit)
def propagate(kernels,tie_strength):
    """Exact discrete propagation (up to explicit finite tail clipping).
    Each block's PMF depends on the margin at its start. FFT handles batched
    convolution efficiently. Tie resolution is a predeclared Elo proxy.
    """
    n=len(kernels);width=len(MARGINS);size=512
    assert width+len(SUP)-1<=size
    kfft=np.fft.rfft(kernels,n=size,axis=-1)
    states=(state(MARGINS)[None,:]==np.arange(5)[:,None])
    mass=np.zeros((n,width));mass[:,LIMIT]=1.
    overflow=np.zeros(n)
    for i in range(20):
        p=phase(i)
        f=np.fft.rfft(mass[:,None,:]*states[None,:,:],n=size,axis=-1)
        full=np.fft.irfft((f*kfft[:,p]).sum(axis=1),n=size,axis=-1)
        full=np.maximum(full,0)
        left=full[:,:D].sum(axis=1);right=full[:,D+width:width+2*D].sum(axis=1)
        overflow+=left+right
        mass=full[:,D:D+width];mass[:,0]+=left;mass[:,-1]+=right
        mass/=mass.sum(axis=1)[:,None]
    tie=mass[:,LIMIT];prob=mass[:,LIMIT+1:].sum(axis=1)+tie*tie_strength
    mean=mass@MARGINS
    sd=np.sqrt(np.maximum(0,mass@(MARGINS**2)-mean**2))
    return prob,mean,sd,tie,overflow
def evaluate(rows,boxes,players,blocks,source):
    tr=[r for r in rows if r["season"] in (2023,2024)]
    va=[r for r in rows if r["season"]==2025]
    te=[r for r in rows if r["season"]==2026]
    cu=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(tr,va,te,cu)))>=200
    elo=elo_predict_all(rows)
    ids={str(r["game_id"]) for r in va+te+cu}
    cache,audit=features_for_process(rows,blocks,elo,ids)
    print("PROCESS_HISTORY",json.dumps(audit,sort_keys=True),flush=True)
    result={"promotion_allowed":False,"source":source,"coverage":audit,"cohorts":{},
      "note":"Historical cohorts previously examined. Empirical 2-minute state-conditioned transitions; Elo proxy for overtime; not possession or causal effects."}
    if audit["both_prior_60blocks"]<.3*len(ids):
        result["state"]="BLOCKED_INSUFFICIENT_SEQUENCE_HISTORY";return result
    ext=features(rows,boxes);roster=roster_features(rows,players,ext);graph=schedule_graph_features(rows,boxes,roster)
    sd=scales(va,predict(challenger(tr,graph),va,graph))
    for name,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        gm=predict(challenger(fit,graph),ev,graph);gp=direct_predict(direct_model(fit,graph,elo),ev,graph,elo)
        gb=(gp+probabilities(ev,gm,sd))/2
        p={"incumbent":gb};margin={};qa={}
        keys=("phase_only","state_only","state_team")
        for j,k in enumerate(keys):
            chunks=[]
            for start in range(0,len(ev),128):
                rs=ev[start:start+128]
                items=[cache[str(r["game_id"])] for r in rs]
                chunks.append(np.column_stack(propagate(np.stack([x[0][j] for x in items]),np.array([x[1] for x in items]))))
            q=np.concatenate(chunks)
            p[k]=q[:,0];p[k+"_half_blend"]=(q[:,0]+gb)/2
            margin[k]=float(abs(q[:,1]-targets(ev)[:,0]).mean())
            qa[k]={"mean_regulation_tie_probability":float(q[:,3].mean()),"max_tail_mass":float(q[:,4].max()),"mean_margin_sd":float(q[:,2].mean())}
        fixed=fixed_comparison(ev,gm,p)
        y=targets(ev)[:,0]
        res={"scores":{k:scores(ev,v) for k,v in p.items()},"margin_mae":{"graph":float(abs(gm[:,0]-y).mean()),**margin},
             "equal_coverage":fixed["equal_coverage"],"moderate":fixed["incumbent_60_to_80"],"qa":qa,
             "paired_brier_ci":{k:{label:day_ci(ev,v,gb,m) for label,m in (("all",np.ones(len(ev),bool)),("competitive",abs(gm[:,0])<=10),("neutral",mask(ev)))} for k,v in p.items() if k!="incumbent"}}
        result["cohorts"][name]=res
        print("GAME_STATE_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
    return result
def self_test():
    assert np.array_equal(state(-MARGINS),4-state(MARGINS))
    league=np.zeros((3,5,9,len(SUP)))
    p=kernel(league,0,2,.5,True)
    assert np.allclose(p,p[::-1])
    assert np.isclose(shift(p,1.2).sum(),1)
    k=np.tile(p,(2,3,5,1));q,m,sd,tie,o=propagate(k,np.array([.5,.5]))
    assert np.allclose(q,.5,atol=1e-9) and np.allclose(m,0,atol=1e-7) and max(o)<1e-5
    # A deterministic +1 in every block must finish +20, independent of state.
    k=np.zeros((1,3,5,len(SUP)));k[:,:,:,D+1]=1
    q,m,sd,tie,o=propagate(k,np.array([.5]))
    assert np.allclose(q,1) and np.allclose(m,20,atol=1e-6)
    print("PASS score-state symmetry, probability conservation and deterministic path",flush=True)
def main():
    p=argparse.ArgumentParser()
    for name in ("team-box","player-box","schedule","pbp"):p.add_argument("--"+name,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box);sc=read_data(a.schedule)
    rows,_=build_rows(sc,t,pl);boxes,players=box_data(t,pl)
    blocks={};sources={}
    cols=["game_id","game_play_number","home_team_id","away_team_id","period_number","clock_display_value","home_score","away_score"]
    for f in a.pbp:
        b,audit=extract(pd.read_parquet(f,columns=cols),boxes)
        if set(blocks)&set(b):raise ValueError("duplicate source games")
        blocks.update(b);sources[Path(f).name]=audit
        print("SEQUENCE_QA",Path(f).name,json.dumps(audit,sort_keys=True),flush=True)
    result=evaluate(rows,boxes,players,blocks,sources)
    Path(a.out).write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
