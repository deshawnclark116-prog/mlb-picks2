"""As-of player skill/role composition, independently measured from raw player
box scores. Forecast minutes from prior appearances only. Research branch."""
import argparse,json
from pathlib import Path
from collections import defaultdict,Counter,deque
import numpy as np
import pandas as pd
from cbb_game_engine_v0 import read_data,build_rows,box_data
from cbb_probability_stress import elo_predict_all
from cbb_v2_opponent_rest_research import features,roster_features,schedule_graph_features,mask,targets,reverse,challenger,predict,scales,probabilities,direct_model,direct_predict,fixed_comparison
from cbb_player_availability_research import rotations
from cbb_style_matchup_research import scores,day_ci
from cbb_pbp_lineup_audit import ident

FIELDS={"fgm":["field_goals_made"],"fga":["field_goals_attempted"],"3pm":["three_point_field_goals_made"],"3pa":["three_point_field_goals_attempted"],
        "ftm":["free_throws_made"],"fta":["free_throws_attempted"],"ast":["assists"],"tov":["turnovers","total_turnovers"],
        "orb":["offensive_rebounds"],"drb":["defensive_rebounds"],"stl":["steals"],"blk":["blocks"],"pf":["fouls","personal_fouls"]}
# Per minute reference; only used as a shrinkage prior, not a fitted future statistic.
PRIOR=np.array([.115,.25,.035,.10,.055,.08,.065,.048,.04,.12,.027,.018,.065])
def parse(frame):
    cols={k:next((c for c in cs if c in frame.columns),None) for k,cs in FIELDS.items()}
    if any(v is None for v in cols.values()):
        raise ValueError("missing raw player field: "+json.dumps(cols))
    use=["game_id","team_id","athlete_id","minutes"]+list(cols.values())
    out=defaultdict(dict);audit=Counter()
    for row in frame[use].itertuples(index=False,name=None):
        g,t,p=map(ident,row[:3]);audit["raw_rows"]+=1
        try:m=float(row[3]);v=np.array(row[4:],float)
        except (TypeError,ValueError):continue
        if not g or not t or not p or not np.isfinite(m) or not 0<m<=65 or not np.isfinite(v).all() or (v<0).any():continue
        if v[0]>v[1] or v[2]>v[3] or v[4]>v[5] or v[2]>v[0] or v[3]>v[1]:continue
        if p in out[(g,t)]:continue
        out[(g,t)][p]=(m,v);audit["valid_rows"]+=1
    print("PLAYER_ROLE_SOURCE",json.dumps({"columns":cols,"counts":dict(audit)},sort_keys=True),flush=True)
    return out
def role_features(rows,base,detail,observations):
    history=defaultdict(lambda:deque(maxlen=40));career=defaultdict(lambda:[0.,np.zeros(len(PRIOR))])
    days=defaultdict(list);out={};audit=Counter()
    for r in rows:days[r["tip_utc"][:10]].append(r)
    def side(d,season):
        minutes=np.array([x["expected_minutes"] for x in d["players"]],float)
        ids=[ident(x["id"]) for x in d["players"]]
        profiles=[];short=[];known=[]
        for pid in ids:
            m,v=career[pid];long=(v+100*PRIOR)/(m+100)
            recent=[(mm,vv) for sy,mm,vv in history[pid] if sy==season][-8:]
            n=sum(mm for mm,vv in recent);q=sum((vv for mm,vv in recent),np.zeros(len(PRIOR)))
            profiles.append((q+120*long)/(n+120))
            short.append((q+50*long)/(n+50)-long);known.append(m>=100)
        if not ids:
            profiles=np.empty((0,len(PRIOR)));short=profiles.copy()
        profiles=np.asarray(profiles);short=np.asarray(short)
        remaining=max(0.,200-minutes.sum())
        rates=(minutes@profiles+remaining*PRIOR)/200
        trend=minutes@short/200
        known_share=float(minutes@np.asarray(known,float)/200)
        audit["sides"]+=1;audit["known_50plus"]+=int(known_share>=.5)
        # Distribution of creation, shot attempts, rebounding and rim defense
        # matters beyond the aggregate: concentration and bench depth.
        w=minutes/200
        concentration=[]
        for stat in (1,3,6,8,9,10,11):
            c=w*profiles[:,stat]
            concentration.append(float(np.max(c)/max(c.sum(),1e-9)) if len(c) else 0.)
        top=np.argsort(-minutes)[:5];bench=np.argsort(-minutes)[5:]
        def unit(idx):
            m=minutes[idx].sum()
            return (minutes[idx]@profiles[idx]+40*PRIOR)/(m+40)
        diff=unit(top)-unit(bench)
        # Team-wide per-minute rates and role-specific changes.
        fgm,fga,tpm,tpa,ftm,fta,ast,tov,orb,drb,stl,blk,pf=rates
        efg=(fgm+.5*tpm)/max(fga,1e-6)
        return np.r_[rates,trend,diff,concentration,known_share,remaining/200,efg,
                    tpa/max(fga,1e-6),fta/max(fga,1e-6),ast/max(tov,1e-6)]
    for day,group in sorted(days.items()):
        pending=[]
        for r in group:
            g=r["game_id"];x=base[g];half=(len(x)-22)//2
            out[g]=np.r_[x[:22],x[22:22+half],side(detail[g]["home"],r["season"]),
                         x[22+half:],side(detail[g]["away"],r["season"])]
            if "y" in r:
                for t in (r["home_team_id"],r["away_team_id"]):
                    for p,(m,v) in observations.get((ident(g),ident(t)),{}).items():pending.append((r["season"],p,m,v))
        for sy,p,m,v in pending:
            history[p].append((sy,m,v));career[p][0]+=m;career[p][1]+=v
    return out,dict(audit)
def run(rows,b,ps,obs):
    tr=[r for r in rows if r["season"] in (2023,2024)]
    va=[r for r in rows if r["season"]==2025]
    te=[r for r in rows if r["season"]==2026]
    cu=[r for r in rows if r["season"]==2027 and r["tip_utc"]<"2026-11-27"]
    assert min(map(len,(tr,va,te,cu)))>=200
    assert max(r["tip_utc"] for r in tr)<min(r["tip_utc"] for r in va)
    assert max(r["tip_utc"] for r in va)<min(r["tip_utc"] for r in te)
    assert max(r["tip_utc"] for r in te)<min(r["tip_utc"] for r in cu)
    ext=features(rows,b);roster=roster_features(rows,ps,ext);graph=schedule_graph_features(rows,b,roster)
    rot,d,_=rotations(rows,ps,graph)
    roles,audit=role_features(rows,graph,d,obs)
    print("PLAYER_ROLE_COVERAGE",json.dumps(audit,sort_keys=True),flush=True)
    out={"promotion_allowed":False,"coverage":audit,"note":"Historical cohorts inspected; expected minutes, not confirmed availability.","cohorts":{}}
    if audit["known_50plus"]<.3*audit["sides"]:out["state"]="BLOCKED_INSUFFICIENT_PLAYER_COVERAGE";return out
    elo=elo_predict_all(rows);configs={"graph":graph,"role":roles}
    sd={k:scales(va,predict(challenger(tr,v),va,v)) for k,v in configs.items()}
    for name,fit,ev in (("development_2025",tr,va),("historical_2026",tr+va,te),("reconstructed_2027_pre_nov27",tr+va+te,cu)):
        p={};m={}
        for k,v in configs.items():
            m[k]=predict(challenger(fit,v),ev,v);dp=direct_predict(direct_model(fit,v,elo),ev,v,elo)
            p[k+"_direct"]=dp;p[k+"_blend"]=(dp+probabilities(ev,m[k],sd[k]))/2
        p["incumbent"]=p["graph_blend"]
        res={"scores":{k:scores(ev,q) for k,q in p.items()},"fixed":fixed_comparison(ev,m["graph"],p),
             "score_mae":{k:np.mean(abs(v-targets(ev)),axis=0).tolist() for k,v in m.items()},
             "paired_brier_ci":{k:day_ci(ev,p["role_blend"],p["graph_blend"],z) for k,z in
               (("all",np.ones(len(ev),bool)),("neutral",mask(ev)),("competitive",abs(m["graph"][:,0])<=10))}}
        out["cohorts"][name]=res
        print("PLAYER_ROLE_RESULT",name,json.dumps(res,sort_keys=True),flush=True)
    return out
def self_test():
    rows=[{"game_id":str(i),"tip_utc":f"2026-11-{d:02d}T12:00:00+00:00","season":2027,"home_team_id":"10","away_team_id":"20","neutral_site":True,"y":np.array([1.,140.])} for i,d in enumerate((1,1,2))]
    base={r["game_id"]:np.r_[0.,140.,1.,70.,np.zeros(18)] for r in rows}
    d={r["game_id"]:{"home":{"players":[{"id":"11","expected_minutes":40}]},"away":{"players":[]}} for r in rows}
    o={("0","10"):{"11":(40.,PRIOR*80)},("2","10"):{"11":(40.,PRIOR*800)}}
    a,_=role_features(rows,base,d,o)
    assert np.array_equal(a["0"],a["1"]) and not np.array_equal(a["0"],a["2"])
    o[("2","10")]["11"]=(40.,PRIOR*1600);b,_=role_features(rows,base,d,o)
    assert all(np.array_equal(a[k],b[k]) for k in a)
    x=np.stack(list(a.values()));assert np.isfinite(x).all() and np.allclose(reverse(reverse(x)),x)
    print("PASS player role source timing, future box invariance, missing rotation and neutral symmetry",flush=True)
def main():
    p=argparse.ArgumentParser()
    for n in ("team-box","player-box","schedule"):p.add_argument("--"+n,action="append")
    p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args();self_test()
    if a.self_test:return
    t=read_data(a.team_box);pl=read_data(a.player_box)
    rows,_=build_rows(read_data(a.schedule),t,pl);b,ps=box_data(t,pl)
    r=run(rows,b,ps,parse(pl));Path(a.out).write_text(json.dumps(r,sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
