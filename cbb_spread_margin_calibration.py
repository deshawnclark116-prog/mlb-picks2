"""Market-independent margin calibration and additional historical odds join.
Frozen forecasts only. Model learns actual margins, never sportsbook lines.
No fuzzy name matching, posttip quote or ambiguous fixture accepted.
"""
import argparse,json,re,unicodedata
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import t
from cbb_historical_spread_audit import market,read_forecasts,stats,ident

def key(s):
    if pd.isna(s):return ""
    s=unicodedata.normalize("NFKD",str(s)).encode("ascii","ignore").decode().lower()
    return re.sub(r"[^a-z0-9]","",s)
def external_lines(path,schedules):
    df=pd.read_csv(path,low_memory=False)
    print("EXTERNAL_SCHEMA",list(df.columns),flush=True)
    required={"event_id","commence_time","home_team","away_team","bookmaker","spread","timestamp"}
    assert required<=set(df.columns),str(required-set(df.columns))
    df["tip"]=pd.to_datetime(df.commence_time,utc=True,errors="coerce")
    df["quote"]=pd.to_datetime(df.timestamp,utc=True,errors="coerce")
    df["spread"]=pd.to_numeric(df.spread,errors="coerce")
    df=df[df.tip.notna()&df.quote.notna()&(df.quote<df.tip)&df.spread.between(-80,80)&((df.tip-df.quote).dt.total_seconds()<=7*86400)]
    df=df[np.isclose(df.spread*2,np.round(df.spread*2))]
    audit=Counter();index=defaultdict(set);fixtures={}
    sc=pd.concat([pd.read_parquet(p) for p in schedules],ignore_index=True)
    print("SCHEDULE_NAME_SCHEMA",[c for c in sc.columns if "name" in c or "abbreviation" in c],flush=True)
    for r in sc.to_dict("records"):
        gid=ident(r.get("game_id"));h=ident(r.get("home_id"));a=ident(r.get("away_id"));tip=pd.to_datetime(r.get("game_date_time"),utc=True,errors="coerce")
        if not gid or not h or not a or h==a or pd.isna(tip):continue
        fixtures[gid]=(h,a,tip)
        ns=[]
        for side in ("home","away"):
            names={key(r.get(side+"_"+n)) for n in ("display_name","short_display_name","name","location")}
            names.discard("");ns.append(names)
        for hn in ns[0]:
            for an in ns[1]:
                if hn!=an:index[hn,an].add(gid)
    out={};blocked=set()
    for eid,g in df.groupby("event_id"):
        audit["pretip_events"]+=1
        head=g.iloc[0];candidate=set()
        hn={key(head.home_team),key(head.get("home_team_canonical"))}-{""}
        an={key(head.away_team),key(head.get("away_team_canonical"))}-{""}
        for h in hn:
            for a in an:
                for reverse in (False,True):
                    for gid in index[(a,h) if reverse else (h,a)]:
                        if abs((fixtures[gid][2]-head.tip).total_seconds())<=3*3600:candidate.add((gid,reverse))
        if len(candidate)!=1:audit["unmatched_or_ambiguous"]+=1;continue
        gid,rev=candidate.pop();h,a,tip=fixtures[gid]
        g=g[g.quote<tip].copy()
        # One consistent orientation and identity per external event.
        if g.empty or len(set(g.home_team))!=1 or len(set(g.away_team))!=1:
            audit["invalid_event"]+=1;continue
        g["book"]=g.bookmaker.astype(str).str.lower().str.replace(r"[^a-z0-9]","",regex=True)
        g=g.sort_values("quote")
        fan=g[g.book=="fanduel"]
        if not fan.empty:
            last=fan[fan.quote==fan.quote.max()]
            if last.spread.nunique()!=1:audit["conflicting_fanduel"]+=1;continue
            line=float(last.spread.iloc[0]);source="fanduel"
        else:
            # Consensus only when no FanDuel quote exists; retain provenance.
            last=g.groupby("book").tail(1)
            line=float(last.spread.median());source="consensus"
        line=line if rev else -line
        if gid in out and out[gid]!=(h,a,line,source):
            blocked.add(gid);audit["duplicate_conflicts"]+=1;continue
        out[gid]=(h,a,line,source)
    for gid in blocked:out.pop(gid,None)
    audit["matched_games"]=len(out);audit["fanduel"]=sum(v[3]=="fanduel" for v in out.values())
    print("EXTERNAL_ODDS_AUDIT",json.dumps(dict(audit),sort_keys=True),flush=True)
    return out,dict(audit)

def arrays(rows):
    m=np.array([[r[k]["margin"] for k in ("v3","joint","nonlinear","score_team","score_player")] for r in rows])
    base=[r["joint"] for r in rows];y=np.array([r["actual_margin"] for r in base]);neutral=np.array([r["neutral_site"] for r in base])
    sd=np.array([r["margin_sd"] for r in base]);games=np.array([r["prior_games"] for r in base]);cov=np.array([r["known_player_share"] for r in base])
    # Signed predictors reverse with team identities. No market line here.
    x=np.column_stack([m,m[:,0]*neutral,m[:,0]*(games<5),m[:,0]*(1-cov),m[:,0]*np.minimum(abs(m[:,0])/15,3),m[:,0]*(sd-15)/10])
    return x,y,m,neutral,sd
def run(rows,lines):
    previous=[];report={}
    for sy in (2025,2026,2027):
        r=[q for q in rows if q["joint"]["season"]==sy]
        x,y,m,neutral,sd=arrays(r)
        models={"v3":m[:,0],"joint":m[:,1],"nonlinear":m[:,2],"score_team":m[:,3],"score_player":m[:,4]}
        if previous:
            xx,yy,*_=arrays(previous)
            assert max(q["joint"]["tip_utc"] for q in previous)<min(q["joint"]["tip_utc"] for q in r)
            fit=make_pipeline(StandardScaler(with_mean=False),HuberRegressor(fit_intercept=False,alpha=10.,max_iter=500))
            fit.fit(np.vstack([xx,-xx]),np.r_[yy,-yy])
            models["spread_calibrated"]=fit.predict(x)
        scores={}
        for name,mp in models.items():
            sub=[]
            for q,margin,actual in zip(r,mp,y):
                a=q["joint"];g=str(a["game_id"]);l=lines.get(g)
                if not l or tuple(l[:2])!=(str(a["home_team_id"]),str(a["away_team_id"])):continue
                sub.append({"game_id":g,"actual":float(actual),"margin":float(margin),"line":float(l[2]),"source":l[3],"neutral":a["neutral_site"]})
            scores[name]={"all_margin_mae":float(np.mean(abs(y-mp))),"ats_all":stats(sub),"ats_fanduel":stats([a for a in sub if a["source"]=="fanduel"]),
                "ats_espn":stats([a for a in sub if a["source"]=="espn_unverified"]),"ats_consensus":stats([a for a in sub if a["source"]=="consensus"]),
                "edge_4":stats([a for a in sub if abs(a["margin"]-a["line"])>=4]),"edge_8":stats([a for a in sub if abs(a["margin"]-a["line"])>=8])}
        report[str(sy)]=scores;print("MARGIN_CALIBRATION_RESULT",sy,json.dumps(scores,sort_keys=True),flush=True)
        previous.extend(r)
    return report
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--forecast",action="append",required=True);p.add_argument("--schedule",action="append",required=True)
    p.add_argument("--external",required=True);p.add_argument("--pbp",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    maps={k:read_forecasts(v) for k,v in (s.split("=",1) for s in a.forecast)}
    ids=set.intersection(*(set(m) for m in maps.values()));rows=[]
    for gid in ids:
        q={k:v[gid] for k,v in maps.items()};base=q["joint"]
        assert all(all(v[z]==base[z] for z in ("season","home_team_id","away_team_id","actual_margin","tip_utc")) for v in q.values())
        rows.append(q)
    rows.sort(key=lambda r:(r["joint"]["tip_utc"],r["joint"]["game_id"]))
    lines,audit=external_lines(a.external,a.schedule);espn,qa=market(a.pbp)
    for gid,v in espn.items():
        if gid not in lines:lines[gid]=(*v,"espn_unverified")
    report={"promotion_allowed":False,"source_audit":audit,"espn_audit":qa,"matched_models":len(rows),"cohorts":run(rows,lines)}
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
