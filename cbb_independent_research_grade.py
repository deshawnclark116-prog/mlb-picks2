#!/usr/bin/env python3
"""Independent research ledger grader. Never rewrites a frozen prediction.
Only official completed schedule rows matching original teams are graded.
"""
import argparse,json,hashlib,math
from datetime import datetime,timezone
from pathlib import Path
from collections import defaultdict
import pandas as pd
def timestamp(v):
    x=datetime.fromisoformat(v.replace("Z","+00:00"))
    if x.tzinfo is None:raise ValueError("timezone required")
    return x.astimezone(timezone.utc)
def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def validate(r):
    x=dict(r);sha=x.pop("receipt_sha256")
    if digest(x)!=sha:raise ValueError("receipt hash mismatch")
    if not timestamp(r["source_asof_utc"])<=timestamp(r["generated_utc"])<=timestamp(r["persisted_utc"])<timestamp(r["tip_utc"]):
        raise ValueError("invalid temporal provenance")
    if not r["p_home_win"] or any(not math.isfinite(p) or not 0<=p<=1 for p in r["p_home_win"].values()):
        raise ValueError("invalid probabilities")
    return sha
def grade(r,final):
    sha=validate(r)
    if not final:return None
    if str(final["home_id"])!=str(r["home_team_id"]) or str(final["away_id"])!=str(r["away_team_id"]):
        raise ValueError("final identity mismatch")
    h,a=float(final["home_score"]),float(final["away_score"])
    if not (math.isfinite(h) and math.isfinite(a) and h>=0 and a>=0 and h!=a):
        raise ValueError("invalid final")
    y=int(h>a)
    return {"schema":"CBB_INDEPENDENT_RESEARCH_GRADE_V1","game_id":r["game_id"],"source_receipt_sha256":sha,
        "home_score":h,"away_score":a,"y_home_win":y,"neutral_site":r["neutral_site"],
        "graded_at_utc":datetime.now(timezone.utc).isoformat(),
        "models":{k:{"correct":bool((p>=.5)==y),"brier":(p-y)**2,
            "logloss":-math.log(max(1e-6,p if y else 1-p))} for k,p in r["p_home_win"].items()}}
def self_test():
    r={"game_id":"1","home_team_id":"2","away_team_id":"3","neutral_site":True,
       "tip_utc":"2026-12-01T20:00:00+00:00","source_asof_utc":"2026-12-01T18:00:00+00:00",
       "generated_utc":"2026-12-01T18:10:00+00:00","persisted_utc":"2026-12-01T18:11:00+00:00",
       "p_home_win":{"A":.8,"B":.4}}
    r["receipt_sha256"]=digest(r)
    f={"home_id":"2","away_id":"3","home_score":80,"away_score":70}
    g=grade(r,f)
    assert g["models"]["A"]["correct"] and not g["models"]["B"]["correct"]
    assert abs(g["models"]["A"]["brier"]-.04)<1e-12
    for bad in [{**r,"p_home_win":{"A":.5}}, {**r,"home_team_id":"4"}]:
        try:grade(bad,f)
        except ValueError:continue
        raise AssertionError("tampered receipt accepted")
    assert grade(r,None) is None
    print("PASS: receipt hash, final identity, pretip provenance, Brier and pending")
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--state");ap.add_argument("--schedule")
    ap.add_argument("--self-test",action="store_true");a=ap.parse_args();self_test()
    if a.self_test:return
    root=Path(a.state)/"cbb_independent_research";out=root/"grades";out.mkdir(parents=True,exist_ok=True)
    df=pd.read_parquet(a.schedule)
    finals={}
    for f in df.to_dict("records"):
        if str(f.get("status_type_completed")).lower() not in ("true","1"):continue
        gid=str(f["game_id"])
        if gid in finals and any(str(finals[gid][k])!=str(f[k]) for k in ("home_id","away_id","home_score","away_score")):
            raise ValueError("conflicting completed schedule rows")
        finals[gid]=f
    new=0;pending=0;rows=[]
    for path in sorted((root/"originals").glob("*.json")):
        r=json.loads(path.read_text());sha=validate(r)
        target=out/path.name
        if target.exists():
            g=json.loads(target.read_text())
            if g["source_receipt_sha256"]!=sha:raise ValueError("existing grade hash mismatch")
        else:
            g=grade(r,finals.get(str(r["game_id"])))
            if g is None:pending+=1;continue
            with target.open("x") as fp:json.dump(g,fp,indent=2,sort_keys=True)
            new+=1
        rows.append(g)
    groups=defaultdict(list)
    for g in rows:
        for k,v in g["models"].items():groups[k].append(v)
    scores={k:{"n":len(v),"accuracy":sum(x["correct"] for x in v)/len(v),
       "brier":sum(x["brier"] for x in v)/len(v),
       "logloss":sum(x["logloss"] for x in v)/len(v)} for k,v in groups.items()}
    print("FORWARD_GRADING",json.dumps({"new":new,"pending":pending,"graded_games":len(rows),"models":scores}))
if __name__=="__main__":main()
