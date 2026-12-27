"""Read-only missingness profile, not a performance comparison."""
import argparse,collections,json,math,datetime
from pathlib import Path
def band(p):
    try:p=float(p)
    except (ValueError,TypeError):return "UNKNOWN"
    if not math.isfinite(p) or not 0<=p<=1:return "UNKNOWN"
    return next(b for limit,b in [(0.5,"<50%"),(0.6,"50–<60%"),(0.65,"60–<65%"),(0.7,"65–<70%"),(0.8,"70–<80%"),(0.9,"80–<90%"),(1.01,"90–100%")] if p<limit)
def profile(rows):
    groups=collections.defaultdict(list);seen=set()
    for r in rows:
        key=tuple(r["prediction_id"])
        if key in seen:raise ValueError("duplicate prediction")
        seen.add(key)
        if r["legacy_comparison"]=="AUDIT_ONLY_NOT_IN_REGULAR_RECORD":cohort="AUDIT_ONLY"
        elif r.get("historical_audit_grade") is not None and len(r.get("historical_legacy_records",[]))==1:cohort="SHARED"
        else:cohort="OTHER"
        groups[cohort].append(r)
    out={}
    for group,rr in groups.items():
        def counts(fn):return dict(collections.Counter(fn(r) for r in rr))
        def o(r):return r["original"]
        def month(r):return str(o(r).get("start_time_utc") or "UNKNOWN")[:7]
        def tier(r):return str(o(r).get("tournament_tier") or o(r).get("tour_level") or o(r).get("tier") or "NOT_RECORDED")
        out[group]={"count":len(rr),"tour":counts(lambda r:str(o(r).get("tour") or "UNKNOWN")),"tour_tier":counts(tier),"market":counts(lambda r:str(o(r).get("market") or "UNKNOWN")),"month":counts(month),"predicted_selection_probability_band":counts(lambda r:band(o(r).get("model_prob"))),"market_probability_band":counts(lambda r:str(o(r).get("market") or "UNKNOWN")+"|"+band(o(r).get("model_prob"))),"settlement_status":counts(lambda r:r["status"])}
    return {"shadow":True,"production_writes":False,"total":len(rows),"cohorts":out,"note":"Stored selected-side probability is not necessarily favorite/no-vig probability; tournament tier reported only when explicitly recorded. No accuracy or ROI comparison on incomplete cohorts."}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--rows",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    r=profile(json.loads(a.rows.read_text()))
    if r["total"]!=1577 or r["cohorts"]["SHARED"]["count"]!=413 or r["cohorts"]["AUDIT_ONLY"]["count"]!=1032:raise ValueError("expected population parity")
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"report.json").write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
