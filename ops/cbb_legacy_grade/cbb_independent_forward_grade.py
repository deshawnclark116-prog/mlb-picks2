"""Independent immutable CBB challenger archive and final-only grading.
State directory must be on a dedicated research branch. Never modify live picks.
"""
import argparse, hashlib, json, math, re
from datetime import datetime, timezone, timedelta
from pathlib import Path
from collections import defaultdict
from zoneinfo import ZoneInfo
from cbb_exact_forward_audit import live_finals, final_key
import pandas as pd
from cbb_forward_receipts import finals_from_schedule
from cbb_legacy_final_identity import align_final, schedule_metadata, FinalIdentityError

FAMILY="v6_independent_event_models"
def stamp(s):
    t=datetime.fromisoformat(str(s).replace("Z","+00:00"))
    if t.tzinfo is None: raise ValueError("naive timestamp")
    return t.astimezone(timezone.utc)
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def save_new(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): return False
    with path.open("x") as f: json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
    return True
def archive(payload,root):
    if payload["schema"]!="cbb_challenger_pretip_v1" or not payload["research_only"]: raise ValueError("wrong schema")
    captured=stamp(payload["captured_utc"]); asof=stamp(payload["data_asof_utc"])
    if not asof<=captured<=datetime.now(timezone.utc):raise ValueError("invalid capture")
    n=0
    for g in payload["games"]:
        tip=stamp(g["tip_utc"]); gid=str(g["game_id"])
        if captured>=tip or not re.fullmatch(r"[0-9]+",gid):raise ValueError("invalid game identity or time")
        for p in g["models"].values():
            a,b=float(p["p_home_win"]),float(p["p_away_win"])
            if not (0<=a<=1 and 0<=b<=1 and abs(a+b-1)<1e-6):raise ValueError("invalid probability")
        row={"family":FAMILY,"captured_utc":captured.isoformat(),"data_asof_utc":asof.isoformat(),"model_commit":payload.get("model_commit","self_test"),"last_training_utc_day":payload.get("last_training_utc_day"),"game":g}
        row["sha256"]=digest(row)
        path=root/"receipts"/(gid+".json")
        if path.exists():
            old=json.loads(path.read_text())
            if any(str(old["game"][k])!=str(g[k]) for k in ("game_id","home_team_id","away_team_id","tip_utc")):raise ValueError("receipt identity conflict")
            continue
        n+=save_new(path,row)
    return n
def grade_one(row,final,metadata=None,summary=None):
    if digest({k:v for k,v in row.items() if k!="sha256"})!=row["sha256"]:raise ValueError("receipt hash mismatch")
    g=row["game"]
    if stamp(row["captured_utc"])>=stamp(g["tip_utc"]):raise ValueError("posttip receipt")
    if not final or not final.get("completed"):return None
    kwargs={} if summary is None else {"summary":summary}
    final,correction=align_final(g,final,metadata,**kwargs)
    h,a=float(final["home_score"]),float(final["away_score"])
    if not (math.isfinite(h) and math.isfinite(a) and h>=0 and a>=0 and h!=a):raise ValueError("invalid final")
    out={"game_id":str(g["game_id"]),"tip_utc":g["tip_utc"],"neutral_site":g["neutral_site"],
         "receipt_sha256":row["sha256"],"home_score":h,"away_score":a,"models":{}}
    if correction is not None:out["orientation_correction"]=correction
    for name,p in g["models"].items():
        p=float(p["p_home_win"])
        out["models"][name]={"correct":(p>=.5)==(h>a),"brier":(p-float(h>a))**2,"confidence":max(p,1-p)}
    out["score_models"]={name:{"margin_error":abs(float(pred["home_margin"])-(h-a)),
        "total_error":abs(float(pred["total"])-(h+a))} for name,pred in g["score_models"].items()}
    return out
def run_grade(root,finals,metadata=None,summary=None):
    grades=[]; pending=0; new=0; quarantine=[]
    for path in sorted((root/"receipts").glob("*.json")):
        row=json.loads(path.read_text()); dest=root/"grades"/path.name
        try:
            grade=grade_one(row,finals.get(row["game"]["game_id"]),metadata,summary)
        except FinalIdentityError as exc:
            quarantine.append({"game_id":str(row["game"]["game_id"]),"receipt_sha256":row["sha256"],"reason":str(exc)})
            continue
        if dest.exists():
            old=json.loads(dest.read_text())
            if old["receipt_sha256"]!=row["sha256"]:raise ValueError("grade receipt mismatch")
            if grade is not None and (old["home_score"],old["away_score"])!=(grade["home_score"],grade["away_score"]):raise ValueError("official final correction needs review")
            grades.append(old)
        elif grade is None:pending+=1
        else:
            grade["graded_utc"]=datetime.now(timezone.utc).isoformat()
            new+=save_new(dest,grade);grades.append(grade)
    cohorts={"all":grades,"neutral":[g for g in grades if g["neutral_site"]],
        "independent_v3_60_to_80":[g for g in grades if .6<=g["models"]["independent_v3"]["confidence"]<.8]}
    result={"family":FAMILY,"graded":len(grades),"pending":pending,"new_grades":new,"quarantined_identity":quarantine,"cohorts":{}}
    for label,gs in cohorts.items():
        if not gs: continue
        stats={}
        for name in gs[0]["models"]:
            for suffix,selected in (("all",gs),("60plus",[g for g in gs if g["models"][name]["confidence"]>=.6])):
                m=[g["models"][name] for g in selected]
                if not m: continue
                stats[name+"_"+suffix]={"n":len(m),"wins":sum(x["correct"] for x in m),
                    "accuracy":sum(x["correct"] for x in m)/len(m),"brier":sum(x["brier"] for x in m)/len(m),
                    "mean_confidence":sum(x["confidence"] for x in m)/len(m)}
                score_rows=[g["score_models"][name] for g in selected if name in g["score_models"]]
                if score_rows:
                    stats[name+"_"+suffix]["margin_mae"]=sum(x["margin_error"] for x in score_rows)/len(score_rows)
                    stats[name+"_"+suffix]["total_mae"]=sum(x["total_error"] for x in score_rows)/len(score_rows)
        result["cohorts"][label]=stats
    return result
def self_test():
    import tempfile
    now=datetime.now(timezone.utc)
    from datetime import timedelta
    tip=(now+timedelta(days=1)).isoformat()
    g={"game_id":"123","tip_utc":tip,"home_team_id":"1","away_team_id":"2","neutral_site":True,
       "models":{"independent_v3":{"p_home_win":.7,"p_away_win":.3},"candidate":{"p_home_win":.4,"p_away_win":.6}},
       "score_models":{"independent_v3":{"home_margin":5,"total":150}}}
    p={"schema":"cbb_challenger_pretip_v1","research_only":True,"captured_utc":now.isoformat(),"data_asof_utc":now.isoformat(),"games":[g]}
    with tempfile.TemporaryDirectory() as t:
        root=Path(t);assert archive(p,root)==1
        g["models"]["candidate"]={"p_home_win":.9,"p_away_win":.1}
        assert archive(p,root)==0
        final={"completed":True,"game_id":"123","home_team_id":"1","away_team_id":"2","home_score":70,"away_score":75}
        assert run_grade(root,{})["pending"]==1
        report=run_grade(root,{"123":final})
        assert report["new_grades"]==1
        assert report["cohorts"]["all"]["candidate_all"]["wins"]==1
        assert report["cohorts"]["all"]["independent_v3_all"]["wins"]==0
        assert run_grade(root,{"123":final})["new_grades"]==0
        bad=run_grade(root,{"123":dict(final,home_team_id="3")})
        assert bad["graded"]==0 and len(bad["quarantined_identity"])==1
    print("PASS: immutable receipt, pending, grading, identity, idempotence",flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root");p.add_argument("--forecast");p.add_argument("--schedule");p.add_argument("--out")
    p.add_argument("--self-test",action="store_true");p.add_argument("--live-finals",action="store_true")
    a=p.parse_args();self_test()
    if a.self_test:return
    root=Path(a.root)/FAMILY
    if a.forecast:print("new_receipts",archive(json.loads(Path(a.forecast).read_text()),root))
    schedule=pd.read_parquet(a.schedule)
    finals=finals_from_schedule(schedule)
    live_report={"enabled":a.live_finals,"dates":[],"errors":[],"conflicts":[],"finals":0}
    if a.live_finals:
        now=datetime.now(timezone.utc);est=ZoneInfo("America/New_York");dates=set()
        for path in (root/"receipts").glob("*.json"):
            row=json.loads(path.read_text());g=row["game"];tip=stamp(g["tip_utc"])
            if str(g["game_id"]) not in finals and not (root/"grades"/path.name).exists() and tip<now-timedelta(hours=2):
                dates.add(tip.astimezone(est).strftime("%Y%m%d"))
        live,errors=live_finals(dates)
        live_report.update(dates=sorted(dates),errors=errors,finals=len(live))
        for gid,v in live.items():
            if gid in finals and final_key(v)!=final_key(finals[gid]):
                live_report["conflicts"].append(gid);finals.pop(gid);continue
            finals[gid]=v
    report=run_grade(root,finals,schedule_metadata(schedule));report["live_final_source"]=live_report
    Path(a.out).write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print("FORWARD_REPORT",json.dumps(report,sort_keys=True),flush=True)
if __name__=="__main__":main()
