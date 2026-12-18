"""Three-point component audit. No winner probability changes.
Player shot totals must exactly match validated team boxes; no target-day data
in forecasts. Realized shooter allocation is a separately labeled oracle.
"""
import argparse,json,math
from pathlib import Path
from collections import defaultdict
from datetime import timedelta
import numpy as np
from sklearn.linear_model import Ridge
from cbb_shooting_diagnostic import read_games
from cbb_competitive_research import load,dt
from cbb_human_novelty_audit import ident

def read_players(path):
    import pandas as pd
    p=pd.read_parquet(path)
    choices=[("three_point_field_goals_attempted","three_point_field_goals_made"),("three_pointers_attempted","three_pointers_made")]
    cols=next((list(a) for a in choices if set(a)<=set(p.columns)),None)
    if cols is None:raise ValueError("No recognized player 3P columns: "+str(list(p.columns)))
    out=defaultdict(dict);bad=set()
    for gid,tid,pid,m,a,b in p[["game_id","team_id","athlete_id","minutes",*cols]].itertuples(index=False,name=None):
        try:m,a,b=float(m),float(a),float(b)
        except (ValueError,TypeError):continue
        if not all(math.isfinite(x) for x in (m,a,b)) or not 0<m<=60 or not 0<=b<=a<=35 or not a.is_integer() or not b.is_integer():continue
        k=ident(gid),ident(tid);i=ident(pid);v=(m,a,b)
        if i in out[k] and out[k][i]!=v:bad.add(k)
        out[k][i]=v
    return {k:v for k,v in out.items() if k not in bad}
def valid_box(box,counts):
    return bool(box and 180<=sum(v[0] for v in box.values())<=255 and sum(v[1] for v in box.values())==counts[2] and sum(v[2] for v in box.values())==counts[3])
def team_rate(rows,ix):
    # fixed 5-game pseudo-prior, trailing 12 game weighting.
    x=rows[-12:];w=.88**np.arange(len(x)-1,-1,-1)
    a=sum(v[ix][2]*z for v,z in zip(x,w));m=sum(v[ix][3]*z for v,z in zip(x,w))
    return (m+39.1)/(a+115)
def player_skill(history,season):
    # season and prior season, prior season downweighted. Individual rates
    # use actual past attempts (not raw recent percentages).
    valid=[r for r in history if r[0] in (season-1,season)][-40:]
    a=sum(v[1]*(1 if v[0]==season else .5) for v in valid)
    m=sum(v[2]*(1 if v[0]==season else .5) for v in valid)
    long=(m+20*.34)/(a+20)
    short=valid[-3:];older=valid[:-3]
    oa=sum(v[1]*(1 if v[0]==season else .5) for v in older);om=sum(v[2]*(1 if v[0]==season else .5) for v in older)
    old=(om+20*.34)/(oa+20)
    recent=(sum(v[2] for v in short)+35*old)/(sum(v[1] for v in short)+35)
    return long,recent
def weighted(weights,skills,index):
    n=sum(weights.values())
    return sum(v*skills.get(k,(.34,.34))[index] for k,v in weights.items())/n if n else .34
def forecast(history,players,season):
    # last 3 valid *consecutive* team games; never infer absence from missing box.
    if len(history)<5 or any(r[2] is None for r in history[-5:]):return None
    recent=history[-3:];long=history[-10:]
    longer=[r for r in long if r[2] is not None]
    def weights(rs):
        p=defaultdict(float)
        for r in rs:
            for k,v in r[2].items():p[k]+=v[1]/len(rs)
        return dict(p)
    rw,lw=weights(recent),weights(longer)
    ids=rw.keys()|lw.keys()
    skills={p:player_skill(players.get(p,[]),season) for p in ids}
    if min(sum(rw.values()),sum(lw.values()))<=0:return None
    return dict(team=team_rate(history,0),allowed=team_rate(history,1),player_stable=weighted(lw,skills,0),player_role=weighted(rw,skills,0),player_recent=weighted(rw,skills,1),volume_recent=sum(rw.values()),volume_long=sum(lw.values()),weights=rw,skills=skills)
def with_oracle(f,actual):
    # realized target attempts are deliberately excluded from genuine forecast().
    weights={p:v[1] for p,v in actual.items()}
    return weighted(weights,f["skills"],0)
def make(g,hist,players,boxes):
    h,a=g["h"],g["a"];hb,ab=boxes.get((g["id"],h)),boxes.get((g["id"],a))
    if not valid_box(hb,g["hc"]) or not valid_box(ab,g["ac"]):return None
    fs=[forecast(hist[t],players,g["season"]) for t in (h,a)]
    if any(f is None for f in fs) or min(g["hc"][2],g["ac"][2])<=0:return None
    sides=[]
    for i,(f,b,c) in enumerate(zip(fs,(hb,ab),(g["hc"],g["ac"]))):
        foe=fs[1-i];f=dict(f);f["opponent_allowed"]=foe["allowed"];f["oracle"]=with_oracle(f,b)
        act={p:v[1] for p,v in b.items()};n=sum(act.values());m=sum(f["weights"].values())
        f["allocation_error"]=.5*sum(abs(act.get(p,0)/n-f["weights"].get(p,0)/m) for p in act.keys()|f["weights"].keys())
        f["unforecast_attempt_share"]=sum(v for p,v in act.items() if f["weights"].get(p,0)==0)/n
        f.update(actual_a=float(c[2]),actual_m=float(c[3]),court=0 if g["neutral"] else 1-2*i)
        f.pop("weights");f.pop("skills");sides.append(f)
    return dict(id=g["id"],season=g["season"],margin=g["hs"]-g["as_"],sides=sides)
def build(games,boxes,receipts=()):
    byid={g["id"]:g for g in games};groups=defaultdict(list);req=defaultdict(list)
    for g in games:groups[g["season"],g["day"]].append(g)
    for r in receipts:
        g=byid.get(r["id"])
        if g and r["g"] and (g["h"],g["a"],g["hs"],g["as_"])==(r["h"],r["a"],r["g"][1],r["g"][2]):req[g["season"],dt(r["seen"]).date()].append((g,r))
    rows=[];exact=[];hist=defaultdict(list);players=defaultdict(list);pending=[];last=None
    for season,day in sorted(set(groups)|set(req)):
        if last!=season:
            # Finish last season's queued games before any new season starts.
            hist=defaultdict(list);last=season
        for d,group in pending[:]:
            if d>=day-timedelta(days=1):continue
            for g in group:
                for i,t in enumerate((g["h"],g["a"])):
                    own,other=(g["hc"],g["ac"]) if i==0 else (g["ac"],g["hc"])
                    b=boxes.get((g["id"],t));b=b if valid_box(b,own) else None
                    if g["season"]==season:hist[t].append((own,other,b))
                    if b is not None:
                        for p,v in b.items():players[p].append((g["season"],v[1],v[2]))
            pending.remove((d,group))
        for g,r in req.get((season,day),[]):
            v=make(g,hist,players,boxes)
            if v:exact.append(dict(v,p=r["p"],sha=r["sha"]))
        for g in groups.get((season,day),[]):
            v=make(g,hist,players,boxes)
            if v:rows.append(v)
        pending.append((day,groups.get((season,day),[])))
    return rows,exact
def evaluate(rows,exact):
    train=[s for g in rows if g["season"]==2025 for s in g["sides"]]
    keys=("team","player_stable","player_role","player_recent")
    def matrix(ss,k):return np.array([[100*s[k],100*s["opponent_allowed"],s["court"]] for s in ss])
    models={k:Ridge(alpha=100).fit(matrix(train,k),[100*s["actual_m"]/s["actual_a"] for s in train],sample_weight=[s["actual_a"] for s in train]) for k in keys}
    def report(rs):
        if not rs:return {}
        ss=[s for g in rs for s in g["sides"]];a=np.array([s["actual_a"] for s in ss]);m=np.array([s["actual_m"] for s in ss]);y=m/a
        va=np.array([s["volume_recent"] for s in ss]);vl=np.array([s["volume_long"] for s in ss])
        def stats(q):
            q=np.clip(q,.05,.95)
            pred_m=q*va;actual_delta=(m[::2]-m[1::2]);pred_delta=(pred_m[::2]-pred_m[1::2]);actual_pct=y[::2]-y[1::2];pct_delta=q[::2]-q[1::2]
            # conditional shot count: exact target attempts are a diagnostic oracle.
            z=(m-q*a)/np.sqrt(a*q*(1-q))
            return dict(team_pct_mae_pp=float(100*np.mean(abs(q-y))),pct_gap_mae_pp=float(100*np.mean(abs(actual_pct-pct_delta))),pct_gap_n=int((actual_pct!=0).sum()),pct_gap_correct=int(((pct_delta>0)==(actual_pct>0))[actual_pct!=0].sum()),
                made_mae_pregame=float(np.mean(abs(m-pred_m))),made_gap_mae_pregame=float(np.mean(abs(actual_delta-pred_delta))),made_mae_conditional_actual_attempts=float(np.mean(abs(m-q*a))),conditional_z_sd=float(np.std(z,ddof=1)))
        out={k:stats(models[k].predict(matrix(ss,k))/100) for k in keys}
        out["oracle_realized_allocation"]=stats(models["player_role"].predict(matrix(ss,"oracle"))/100)
        out["games"]=len(rs);out["volume_recent_mae"]=float(np.mean(abs(va-a)));out["volume_long_mae"]=float(np.mean(abs(vl-a)))
        out["mean_allocation_error"]=float(np.mean([s["allocation_error"] for s in ss]));out["mean_unforecast_attempt_share"]=float(np.mean([s["unforecast_attempt_share"] for s in ss]))
        return out
    comp=[g for g in exact if max(g["p"],1-g["p"])<.8]
    return dict(scope="component only; actual target allocation and shot count are labeled oracles, not pregame inputs; box-score variance not causal shot quality",train_sides=len(train),historical={str(y):report([g for g in rows if g["season"]==y]) for y in (2026,2027)},exact_all=report(exact),exact_competitive=report(comp),exact_competitive_losses=report([g for g in comp if (g["p"]>=.5)!=(g["margin"]>0)]))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    games=[];boxes={};coverage={}
    for y in (2024,2025,2026,2027):
        g=read_games(a.data,y);games+=g;bb=read_players(a.data/f"player_box_{y}.parquet");boxes.update(bb)
        coverage[y]=dict(official_games=len(g),complete_both=int(sum(valid_box(bb.get((v["id"],v["h"])),v["hc"]) and valid_box(bb.get((v["id"],v["a"])),v["ac"]) for v in g)))
    rows,exact=build(games,boxes,load(a.archive));out=evaluate(rows,exact);out["coverage"]=coverage;a.out.write_text(json.dumps(out,indent=2)+"\n")
