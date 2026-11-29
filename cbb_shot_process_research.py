"""Shot-path matchup engine using actual historical play descriptions.
Shot families are text proxies, not tracked coordinates, contest or defender data.
Independent FGA/FGM/3PM reconciliation required before a game updates history.
"""
import argparse,json,re
from pathlib import Path
from collections import defaultdict,Counter
from datetime import date
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,mask,targets,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison
from cbb_dynamic_state_research import scores,day_ci
from cbb_game_state_process_research import ident

# Rim proxies, other jump shots, three-pointers, other two-pointers.
FAMILY=["rim","jumper","three","other_two"]
VALUE=np.array([2.,2.,3.,2.])
MIX=np.array([.36,.24,.35,.05])
RATE=np.array([.60,.37,.34,.40])
def parse_shot(text,typ):
    t=str(text).lower();k=str(typ).lower()
    if "free throw" in t or "free throw" in k:return None
    if re.search(r"\b(made|makes)\b",t):made=1
    elif re.search(r"\b(missed|misses)\b",t):made=0
    else:return None
    if not re.search(r"shot|jumper|layup|dunk|tip.?in|hook|three.point|3.point|putback",t+" "+k):return None
    if re.search(r"three.point|3.point|three point|3 point",t+" "+k):j=2
    elif re.search(r"layup|dunk|tip.?in|putback|tip shot",t+" "+k):j=0
    elif re.search(r"jump|jumper|pull.up|fadeaway",t+" "+k):j=1
    else:j=3
    return j,made

def extract(frame,boxes):
    lookup={(ident(g),ident(t)):v for (g,t),v in boxes.items()}
    counts=Counter();types=Counter();groups=defaultdict(lambda:np.zeros((4,2)))
    seen=set()
    for r in frame.itertuples(index=False):
        g,t=ident(r.game_id),ident(r.team_id)
        if g:seen.add(g)
        z=parse_shot(r.text,r.type_text)
        if z is None:continue
        counts["parsed_shot_events"]+=1
        if not g or not t or (g,t) not in lookup:continue
        j,m=z;groups[(g,t)][j,0]+=1;groups[(g,t)][j,1]+=m
        types[str(r.type_text)]+=1
    out={}
    bygame=defaultdict(list)
    for g,t in lookup:
        if g in seen:bygame[g].append(t)
    counts["source_games"]=len(seen)
    for g,ts in bygame.items():
        if len(ts)!=2:continue
        counts["box_joined_games"]+=1
        valid=True
        for t in ts:
            v=groups.get((g,t));b=lookup[(g,t)]
            if v is None or not np.allclose([v[:,0].sum(),v[:,1].sum(),v[2,1]],[b["fga"],b["fgm"],b["three"]],atol=.001):
                valid=False
        if not valid:counts["shot_reconciliation_failed"]+=1;continue
        for t in ts:out[(g,t)]=groups[(g,t)]
        counts["verified_games"]+=1
    return out,{"counts":dict(counts),"most_common_types":types.most_common(20)}

def shot_features(rows,base,shots):
    days=defaultdict(list);history={};league=np.zeros((4,2));out={};audit=Counter()
    for r in rows:days[r["tip_utc"][:10]].append(r)
    def get(t,sy,today):
        if t not in history:return np.zeros((2,4,2)),0.
        v,n,old,last=history[t];w=.4**max(0,sy-old)*.985**max(0,today-last)
        return v*w,n*w
    def estimates(v,lmix,lrate):
        attempts=v[:,0];made=v[:,1]
        mix=(attempts+100*lmix)/(attempts.sum()+100)
        rate=(made+45*lrate)/(attempts+45)
        return mix,rate
    def side(own,opp,lmix,lrate,n,opn):
        om,orate=estimates(own[0],lmix,lrate)
        dm,drate=estimates(opp[1],lmix,lrate)
        # Product-of-experts shot mix and log-odds adjustment relative to league.
        mix=om*dm/np.maximum(lmix,.01);mix/=mix.sum()
        rate=expit(logit(np.clip(orate,.05,.95))+logit(np.clip(drate,.05,.95))-logit(np.clip(lrate,.05,.95)))
        neutral_mix=np.sum(mix*rate*VALUE)
        attack_only=np.sum(om*orate*VALUE)
        allowed_only=np.sum(dm*drate*VALUE)
        return np.r_[om,orate,dm,drate,mix,rate,mix*rate*VALUE,neutral_mix,attack_only,allowed_only,n,opn]
    for day,rs in sorted(days.items()):
        today=date.fromisoformat(day).toordinal();pending=[]
        lmix,lrate=estimates(league,MIX,RATE)
        for r in rs:
            g=r["game_id"];h,a=r["home_team_id"],r["away_team_id"];sy=r["season"]
            x=base[g];half=(len(x)-22)//2
            hv,hn=get(h,sy,today);av,an=get(a,sy,today)
            out[g]=np.r_[x[:22],x[22:22+half],side(hv,av,lmix,lrate,hn,an),
                         x[22+half:],side(av,hv,lmix,lrate,an,hn)]
            audit["games"]+=1;audit["both_history_3plus"]+=int(min(hn,an)>=3)
            if "y" not in r:continue
            hs=shots.get((ident(g),ident(h)));as_=shots.get((ident(g),ident(a)))
            if hs is None or as_ is None:continue
            pending.append((h,a,sy,hs,as_))
        for h,a,sy,hs,as_ in pending:
            for t,o,d in ((h,hs,as_),(a,as_,hs)):
                v,n=get(t,sy,today);history[t]=(v+np.stack([o,d]),n+1,sy,today)
            league+=hs+as_;audit["historical_updates"]+=1
    return out,dict(audit)

def run(rows,boxes,players,shots,source):
    tr=[r for r in rows if r["season"] in (2023,2024)]
    va=[r for r in rows if r["season"]==2025]
    te=[r for r in rows if r["season"]==2026]
    cu=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(tr,va,te,cu)))>=200
    ext=features(rows,boxes);roster=roster_features(rows,players,ext);graph=schedule_graph_features(rows,boxes,roster)
    s,coverage=shot_features(rows,graph,shots);print("SHOT_HISTORY",json.dumps(coverage,sort_keys=True),flush=True)
    out={"promotion_allowed":False,"source":source,"coverage":coverage,"cohorts":{},"note":"Shot text families only. Previously examined cohorts."}
    if coverage["both_history_3plus"]<.3*coverage["games"]:
        out["state"]="BLOCKED_INSUFFICIENT_VALIDATED_SHOT_HISTORY";return out
    elo=elo_predict_all(rows);configs={"graph":graph,"shot":s}
    sd={k:scales(va,predict(challenger(tr,v),va,v)) for k,v in configs.items()}
    for name,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        ps={};ms={}
        for k,v in configs.items():
            m=predict(challenger(fit,v),ev,v);q=direct_predict(direct_model(fit,v,elo),ev,v,elo)
            ms[k]=m;ps[k+"_direct"]=q;ps[k+"_blend"]=(q+probabilities(ev,m,sd[k]))/2
        ps["incumbent"]=ps["graph_blend"];ps["shot_half_blend"]=(ps["graph_blend"]+ps["shot_blend"])/2
        fixed=fixed_comparison(ev,ms["graph"],ps)
        res={"scores":{k:scores(ev,p) for k,p in ps.items()},"score_mae":{k:abs(m-targets(ev)).mean(axis=0).tolist() for k,m in ms.items()},"equal_coverage":fixed["equal_coverage"],"moderate":fixed["incumbent_60_to_80"],
            "ci":{k:{label:day_ci(ev,p,ps["graph_blend"],m) for label,m in (("all",np.ones(len(ev),bool)),("competitive",abs(ms["graph"][:,0])<=10),("neutral",mask(ev)))} for k,p in ps.items() if k.startswith("shot")}}
        out["cohorts"][name]=res;print("SHOT_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
    return out
def self_test():
    assert parse_shot("X made Three Point Jumper","Jump Shot")== (2,1)
    assert parse_shot("X missed Layup","Layup Shot")== (0,0)
    assert parse_shot("X made Free Throw","Free Throw")==None
    assert parse_shot("X defensive rebound","Rebound")==None
    print("PASS shot taxonomy and free-throw exclusion",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule","pbp"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box);rows,_=build_rows(read_data(a.schedule),t,pl)
    b,ps=box_data(t,pl);shots={};source={}
    for f in a.pbp:
        q,audit=extract(pd.read_parquet(f,columns=["game_id","team_id","type_text","text"]),b)
        if set(shots)&set(q):raise ValueError("duplicate shot games")
        shots.update(q);source[Path(f).name]=audit
        print("SHOT_SOURCE",Path(f).name,json.dumps(audit,sort_keys=True),flush=True)
    result=run(rows,b,ps,shots,source);Path(a.out).write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
