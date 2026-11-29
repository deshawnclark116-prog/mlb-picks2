"""Matched-opponent contrasts: local identification instead of global rank.
Every comparison uses two historical games against the SAME opponent,
with venue correction, time proximity, and shrinkage. Descriptive, not causal.
"""
import argparse,json
from collections import defaultdict,Counter,deque
from datetime import date
from pathlib import Path
import numpy as np
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,mask,targets,reverse,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison
from cbb_dynamic_state_research import scores,day_ci

def contrast(h,a,sy,today):
    diffs=[];weights=[];opponents=0
    for opp in sorted(h.keys()&a.keys()):
        # Each common opponent contributes at most one effective observation.
        left=[q for q in h[opp] if q[0]>=sy-1]
        right=[q for q in a[opp] if q[0]>=sy-1]
        if not left or not right:continue
        local=[];w=[]
        for s,d,v in left:
            for ss,dd,vv in right:
                age=max(0,today-min(d,dd))
                ww=2**(-age/110-abs(d-dd)/45)*(.22 if s!=sy or ss!=sy else 1.)
                local.append(v-vv);w.append(ww)
        w=np.array(w)
        if w.sum()<1e-6:continue
        diffs.append(np.average(np.stack(local),axis=0,weights=w))
        weights.append(min(1.,w.sum()));opponents+=1
    if not diffs:return np.zeros(16)
    v=np.stack(diffs);w=np.array(weights);n=w.sum()
    # Quantify disagreement rather than declaring a single transitive rating.
    mean=w@v/(n+3);center=np.average(v,axis=0,weights=w)
    spread=np.sqrt(np.average((v-center)**2,axis=0,weights=w))
    robust=np.array([np.average(np.clip(v[:,i],-25,25),weights=w) for i in range(v.shape[1])])*n/(n+3)
    favor=np.average(v[:,0]>0,weights=w)-np.average(v[:,0]<0,weights=w)
    return np.r_[mean,spread,robust,favor*n/(n+3),n,opponents,1.]

def build(rows,boxes,base):
    byday=defaultdict(list);hist=defaultdict(lambda:defaultdict(lambda:deque(maxlen=4)));out={};audit=Counter()
    for r in rows:byday[r["tip_utc"][:10]].append(r)
    for day,rs in sorted(byday.items()):
        today=date.fromisoformat(day).toordinal();pending=[]
        for r in rs:
            h,a=r["home_team_id"],r["away_team_id"];g=r["game_id"];sy=r["season"];x=base[g];half=(len(x)-22)//2
            hv=contrast(hist[h],hist[a],sy,today);av=contrast(hist[a],hist[h],sy,today)
            out[g]=np.r_[x[:22],x[22:22+half],hv,x[22+half:],av]
            audit["games"]+=1;audit["common_opponent"]+=int(hv[-2]>0);audit["three_common"]+=int(hv[-2]>=3)
            if "y" not in r:continue
            hb,ab=boxes.get((g,h)),boxes.get((g,a))
            if hb is None or ab is None:continue
            pace=(hb["poss"]+ab["poss"])/2
            if not np.isfinite(pace) or not 35<=pace<=140:continue
            m,t=r["y"];adj=0 if r["neutral_site"] else 1.75*100/pace
            ho=(t+m)*50/pace-adj;ao=(t-m)*50/pace+adj
            # Net efficiency, offense, defensive suppression, effective FG differential.
            he=(hb["fgm"]+.5*hb["three"])/hb["fga"];ae=(ab["fgm"]+.5*ab["three"])/ab["fga"]
            pending.append((h,a,sy,np.array([ho-ao,ho,-ao,100*(he-ae)]),np.array([ao-ho,ao,-ho,100*(ae-he)])))
        for h,a,sy,hv,av in pending:
            hist[h][a].append((sy,today,hv));hist[a][h].append((sy,today,av))
    return out,dict(audit)

def run(rows,boxes,players):
    tr=[r for r in rows if r["season"] in (2023,2024)]
    va=[r for r in rows if r["season"]==2025]
    te=[r for r in rows if r["season"]==2026]
    cu=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(tr,va,te,cu)))>=200
    assert max(r["tip_utc"] for r in tr)<min(r["tip_utc"] for r in va)
    assert max(r["tip_utc"] for r in va)<min(r["tip_utc"] for r in te)
    assert max(r["tip_utc"] for r in te)<min(r["tip_utc"] for r in cu)
    ext=features(rows,boxes);roster=roster_features(rows,players,ext);graph=schedule_graph_features(rows,boxes,roster)
    local,audit=build(rows,boxes,graph);print("COMMON_OPPONENT_COVERAGE",json.dumps(audit,sort_keys=True),flush=True)
    elo=elo_predict_all(rows);configs={"graph":graph,"local":local}
    sd={k:scales(va,predict(challenger(tr,v),va,v)) for k,v in configs.items()}
    out={"promotion_allowed":False,"coverage":audit,"note":"Previously examined seasons. Matched opponent evidence not causal and not a confirmed lineup.","cohorts":{}}
    for name,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        ps={};ms={}
        for k,v in configs.items():
            m=predict(challenger(fit,v),ev,v);q=direct_predict(direct_model(fit,v,elo),ev,v,elo)
            ms[k]=m;ps[k+"_direct"]=q;ps[k+"_blend"]=(q+probabilities(ev,m,sd[k]))/2
        ps["incumbent"]=ps["graph_blend"];ps["local_half_blend"]=(ps["graph_blend"]+ps["local_blend"])/2
        common=np.array([local[r["game_id"]][-2] for r in ev])
        fixed=fixed_comparison(ev,ms["graph"],ps)
        res={"scores":{k:scores(ev,p) for k,p in ps.items()},"score_mae":{k:abs(m-targets(ev)).mean(axis=0).tolist() for k,m in ms.items()},"equal_coverage":fixed["equal_coverage"],"moderate":fixed["incumbent_60_to_80"],
           "coverage":{"any":int((common>0).sum()),"three_plus":int((common>=3).sum())},
           "ci":{k:{label:day_ci(ev,p,ps["graph_blend"],m) for label,m in (("all",np.ones(len(ev),bool)),("competitive",abs(ms["graph"][:,0])<=10),("neutral",mask(ev)),("three_common",common>=3))} for k,p in ps.items() if k.startswith("local")}}
        out["cohorts"][name]=res;print("COMMON_OPPONENT_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
    return out
def self_test():
    h={"x":[(2027,10,np.array([15.,110.,-95.,10.]))]};a={"x":[(2027,11,np.array([5.,105.,-100.,4.]))]}
    p=contrast(h,a,2027,12);q=contrast(a,h,2027,12)
    assert len(p)==16 and p[-2]==1 and np.allclose(p[:4],-q[:4]) and np.allclose(p[4:8],q[4:8])
    assert np.allclose(contrast(h,{},2027,12),0)
    print("PASS matched opponent symmetry, support and empty-history fallback",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box);rows,_=build_rows(read_data(a.schedule),t,pl)
    b,ps=box_data(t,pl);r=run(rows,b,ps);Path(a.out).write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
