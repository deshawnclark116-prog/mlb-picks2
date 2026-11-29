"""Retrospective spread evaluation of frozen independent forecasts.
Market lines are evaluation targets, never model inputs. No threshold tuning.
"""
import argparse,json,math
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import norm

def ident(v):
    if pd.isna(v):return None
    s=str(v)
    if s.endswith(".0"):s=s[:-2]
    return s if s.isdigit() else None

def boolean(v):
    if pd.isna(v):return None
    s=str(v).lower()
    if s in ("true","1","1.0"):return True
    if s in ("false","0","0.0"):return False
    return None

def market(path):
    cols=["game_id","home_team_id","away_team_id","game_spread","home_favorite","game_spread_available","home_team_spread"]
    df=pd.read_parquet(path,columns=cols).drop_duplicates()
    results={};audit=Counter()
    for gid,rows in df.groupby("game_id"):
        gid=ident(gid)
        if not gid:continue
        audit["games"]+=1
        valid=[]
        for r in rows.itertuples(index=False):
            if boolean(r.game_spread_available) is not True:continue
            home=ident(r.home_team_id);away=ident(r.away_team_id)
            fav=boolean(r.home_favorite)
            try:s=float(r.game_spread);hs=float(r.home_team_spread)
            except (ValueError,TypeError):continue
            if not home or not away or home==away or fav is None or not math.isfinite(s) or not math.isfinite(hs):continue
            if abs(s)>80 or abs(abs(s)-abs(hs))>1e-6 or abs(s*2-round(s*2))>1e-6:continue
            # Use explicit favorite flag for orientation, not a guessed sign.
            line=abs(s)*(1 if fav else -1)
            valid.append((home,away,line))
        unique=set(valid)
        if len(unique)!=1:
            audit["missing_or_conflicting"]+=1;continue
        results[gid]=unique.pop();audit["usable"]+=1
    freq=Counter(v[2] for v in results.values())
    audit["distinct_lines"]=len(freq)
    audit["largest_line_frequency"]=max(freq.values(),default=0)
    if len(freq)<10 or max(freq.values(),default=0)>.45*max(1,len(results)):
        audit["source_blocked_placeholder_or_sparse"]=1
        return {},dict(audit)
    return results,dict(audit)

def read_forecasts(path):
    rows=json.loads(Path(path).read_text())["forecasts"]
    out={str(r["game_id"]):r for r in rows}
    assert len(out)==len(rows),"duplicate forecast identity"
    return out

def stats(rows):
    if not rows:return None
    a=np.array([r["actual"] for r in rows]);m=np.array([r["margin"] for r in rows]);l=np.array([r["line"] for r in rows])
    edge=m-l
    chosen=np.abs(edge)>1e-9
    push=np.isclose(a,l)&chosen
    win=((a-l)*edge>0)&chosen
    loss=((a-l)*edge<0)&chosen
    w=int(win.sum());n=int(loss.sum());p=int(push.sum())
    # At hypothetical -110; not actual historical prices or realized profit.
    return {"games":len(rows),"picks":int(chosen.sum()),"wins":w,"losses":n,"pushes":p,"no_direction":int((~chosen).sum()),
            "ats_accuracy":w/(w+n) if w+n else None,"model_margin_mae":float(abs(a-m).mean()),
            "market_margin_mae":float(abs(a-l).mean()),"model_margin_bias":float((m-a).mean()),
            "hypothetical_flat_risk_roi_minus110":(w/1.1-n)/(w+n+p) if w+n+p else None}

def evaluate(rows):
    report={}
    for label,mask in [("all",lambda r:True),("neutral",lambda r:r["neutral"]),("non_neutral",lambda r:not r["neutral"]),("market_close",lambda r:abs(r["line"])<=5),("favorite_10plus",lambda r:abs(r["line"])>=10),("model_favorite",lambda r:r["margin"]*(r["margin"]-r["line"])>0),("model_underdog",lambda r:r["margin"]*(r["margin"]-r["line"])<0)]:
        report[label]=stats([r for r in rows if mask(r)])
    # Fixed, predeclared thresholds, nested cohorts and mutually exclusive bins.
    for lo,hi in [(0,2),(2,4),(4,6),(6,8),(8,float("inf"))]:
        report[f"edge_{lo}_{hi}"]=stats([r for r in rows if lo<=abs(r["margin"]-r["line"])<hi])
    for t in (2,4,6,8,10):
        report[f"edge_ge_{t}"]=stats([r for r in rows if abs(r["margin"]-r["line"])>=t])
    return report

def self_test():
    r=[dict(actual=10,margin=12,line=7.5),dict(actual=4,margin=10,line=7.5),dict(actual=7,margin=12,line=7),dict(actual=-7,margin=-11,line=-5),dict(actual=10,margin=5,line=5)]
    q=stats(r)
    assert (q["wins"],q["losses"],q["pushes"],q["no_direction"])==(2,1,1,1)
    print("PASS favorite/underdog, loss, push and no-direction grading",flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--forecast",action="append",default=[],help="name=path")
    ap.add_argument("--pbp",action="append",default=[],help="season=path")
    ap.add_argument("--out",required=True)
    a=ap.parse_args();self_test()
    markets={};coverage={}
    for spec in a.pbp:
        sy,path=spec.split("=",1);markets[sy],coverage[sy]=market(path)
        print("SPREAD_SOURCE",sy,json.dumps(coverage[sy],sort_keys=True),flush=True)
    report={"source":"hoopR ESPN historical pickcenter line fields; provider and exact quote timestamp unverified","promotion_allowed":False,"source_audit":coverage,"models":{}}
    for spec in a.forecast:
        name,path=spec.split("=",1);pred=read_forecasts(path);result={}
        for sy,lines in markets.items():
            rows=[];counts=Counter()
            for gid,r in pred.items():
                if str(r["season"])!=sy:continue
                counts["forecasts"]+=1
                line=lines.get(gid)
                if not line:continue
                if (str(r["home_team_id"]),str(r["away_team_id"]))!=line[:2]:
                    counts["identity_mismatch"]+=1;continue
                counts["matched"]+=1
                rows.append(dict(game_id=gid,actual=float(r["actual_margin"]),margin=float(r["margin"]),line=line[2],neutral=bool(r["neutral_site"])))
            result[sy]={"coverage":dict(counts),"scores":evaluate(rows)}
            print("SPREAD_RESULT",name,sy,json.dumps(result[sy],sort_keys=True,allow_nan=False),flush=True)
        report["models"][name]=result
    report["status"]="RESEARCH_ONLY" if any(v.get("usable",0)>0 and not v.get("source_blocked_placeholder_or_sparse") for v in coverage.values()) else "BLOCKED_NO_VERIFIED_MARKET_LINES"
    Path(a.out).write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
