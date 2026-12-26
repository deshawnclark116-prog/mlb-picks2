"""Reconcile tennis regular record, first-seen audit and original ledger.

The historic audit is source-only, so no reconstructed row is certified
against independent official truth. Legacy outcomes and exclusions are
preserved instead of rewriting the old record. No training or forecast calls.
"""
import argparse
import collections
import concurrent.futures
import datetime as dt
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

from tennis_firstseen_production_backtest import finalized_by_id,grade,moment,GROUPING,RESULT_BASE

def sha(b):return hashlib.sha256(b).hexdigest()
def canon(o):return json.dumps(o,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def ident(r):return (r.get("tour"),str(r.get("competition_id")),r.get("market"))
def legacy_key(r):
    return tuple(r.get(k) for k in ("tour","market","player1","player2","pick","model_prob","start_time_utc"))
def audit_matches(p,r):
    return (ident(p)==ident(r) and all(p.get(k)==r.get(k) for k in ("player1","player2","pick","model_prob","logged_at"))
       and p.get("start_time_utc")==r.get("scheduled_start_original")
       and (p.get("market")!="total_games" or p.get("line")==r.get("line"))
       and moment(p.get("logged_at")) is not None and moment(p.get("start_time_utc")) is not None
       and moment(p["logged_at"])<moment(p["start_time_utc"]))
def join(ledger,audit,legacy):
    canonical={}
    for row in ledger:
        k=ident(row)
        if k in canonical:raise ValueError("DUPLICATE_ORIGINAL_FIRSTSEEN_KEY")
        canonical[k]=row
    scored={ident(r):r for r in audit["results"]}
    if len(scored)!=len(audit["results"]) or set(scored)-set(canonical):raise ValueError("AUDIT_KEY_PARITY_FAILURE")
    if len(ledger)!=audit["ledger_firstseen_entries"] or len(scored)!=audit["scored"] or len(ledger)-len(scored)!=sum(audit["excluded_by_reason"].values()):
        raise ValueError("AUDIT_POPULATION_PARITY_FAILURE")
    orig_by_legacy=collections.defaultdict(list)
    for k,r in canonical.items():orig_by_legacy[legacy_key(r)].append(k)
    old_by_key=collections.defaultdict(list);unmatched=[]
    for old in legacy["results"]:
        ks=orig_by_legacy[legacy_key(old)]
        if len(ks)==1:old_by_key[ks[0]].append(old)
        else:unmatched.append({"legacy_record":old,"reason":"LEGACY_EXACT_ORIGINAL_MATCH_NOT_UNIQUE"})
    result=[];comparisons=collections.Counter()
    for k,p in canonical.items():
        rec={"prediction_id":list(k),"original_sha256":sha(canon(p)),"original":p}
        old=old_by_key.get(k,[]);r=scored.get(k)
        rec["historical_legacy_records"]=old
        if len(old)>1:rec["legacy_comparison"]="MULTIPLE_HISTORICAL_LEGACY_ROWS"
        if r:
            if not audit_matches(p,r):raise ValueError("AUDIT_ORIGINAL_VALUE_MISMATCH "+str(k))
            rec.update(status="EXISTING_SINGLE_SOURCE_AUDIT",historical_audit_grade=r)
            if len(old)==1:
                prev={"hit":"WIN","miss":"LOSS","push":"PUSH"}.get(old[0].get("result"))
                rec["legacy_comparison"]="SAME_RESULT" if prev==r["result"] else "HISTORICAL_RESULT_DISAGREEMENT"
            elif not old:rec["legacy_comparison"]="AUDIT_ONLY_NOT_IN_REGULAR_RECORD"
        else:
            rec["status"]="AWAITING_SOURCE_RECHECK"
            if len(old)==1:rec["legacy_comparison"]="REGULAR_RECORD_ONLY_EXCLUDED_FROM_CURRENT_AUDIT"
            elif not old:rec["legacy_comparison"]="NEITHER_RECORD_HAS_ACCEPTED_GRADE"
        comparisons[rec["legacy_comparison"]]+=1
        result.append(rec)
    return result,unmatched,comparisons

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--repo",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    out=a.out;out.mkdir(parents=True,exist_ok=False);rawdir=out/"raw";rawdir.mkdir()
    root=a.repo/"docs";lp=root/"tennis_picks_log.jsonl";apath=root/"tennis_firstseen_production_backtest.json";rp=root/"tennis_record.json"
    ledger=[json.loads(x) for x in lp.read_bytes().splitlines() if x.strip()];audit=json.loads(apath.read_bytes());legacy=json.loads(rp.read_bytes())
    rows,orphans,compare=join(ledger,audit,legacy)
    groups=sorted({(r["original"]["tour"],str(r["original"]["espn_date"])) for r in rows if r["status"]=="AWAITING_SOURCE_RECHECK"})
    def fetch(tup):
        tour,day=tup
        try:
            if tour not in GROUPING or not day.isdigit():raise ValueError("ORIGINAL_SCOREBOARD_ID_INVALID")
            url=f"{RESULT_BASE}/{tour}/scoreboard?"+urllib.parse.urlencode({"dates":day})
            with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"PropEdgeTennisSettlement","Accept":"application/json"}),timeout=25) as r:b=r.read()
            with (rawdir/(tour+"_"+day+".json")).open("xb") as f:f.write(b)
            src=finalized_by_id(json.loads(b),tour)
            return tup,(src,sha(b),dt.datetime.now(dt.timezone.utc).isoformat()),None
        except Exception as e:return tup,None,str(e)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:sources={k:(v,e) for k,v,e in pool.map(fetch,groups)}
    for r in rows:
        if r["status"]!="AWAITING_SOURCE_RECHECK":continue
        p=r["original"];src,err=sources[(p["tour"],str(p["espn_date"]))]
        if src is None:r.update(status="PROVIDER_SOURCE_ERROR",reason=err);continue
        comps,h,at=src;r.update(outcome_sha256=h,retrieved_at_utc=at)
        comp=comps.get(str(p["competition_id"]))
        if comp is None:r.update(status="NO_UNAMBIGUOUS_FINAL_ESPN_COMPETITION");continue
        try:g,reason=grade(p,comp)
        except (ValueError,TypeError,KeyError) as e:r.update(status="PROVIDER_ROW_ERROR",reason=str(e));continue
        if reason:r["status"]=reason
        else:r.update(status="NEW_SINGLE_SOURCE_PROVISIONAL",candidate_grade=g)
    count=collections.Counter(r["status"] for r in rows)
    report={"dry_run":True,"production_writes":False,"original_ledger_rows":len(ledger),"historical_legacy_record_rows":len(legacy["results"]),
       "historical_audit_rows":len(audit["results"]),"legacy_record_updated_at":legacy.get("last_updated"),"audit_updated_at":audit.get("generated_at_utc"),
       "legacy_comparisons":dict(compare),"legacy_without_unique_original":len(orphans),"reconciled_status_counts":dict(count),
       "prior_audit_markets":audit["by_market"],"prior_audit_exclusions":audit["excluded_by_reason"],
       "raw_source_groups_rechecked":len(groups),"source_errors":{"/".join(k):err for k,(v,err) in sources.items() if err},
       "existing_rows_changed":0,"source_manifest":{p.name:sha(p.read_bytes()) for p in (lp,apath,rp)},
       "note":"Existing source-only audit is not an independent result quorum. Exact original tuple mapping only; no archival Git per-line timestamp proof added. Legacy conflicts and excluded records are preserved, not silently corrected."}
    assert sum(count.values())==len(ledger)
    for n,d in [("report.json",report),("reconciled_rows.json",rows),("unmatched_legacy_rows.json",orphans)]:
        with (out/n).open("x") as f:json.dump(d,f,indent=2,allow_nan=False)
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
