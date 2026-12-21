"""Frozen-input Phase 0 follow-up: no forecasting or publishing changes."""
import argparse,collections,csv,json,statistics as st,datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo
from nfl_v3_phase0_audit import read, usable, iscandidate, settled
from nfl_v3_phase0_diagnostics import rank, side_over, group
from nfl_v3_cluster_inference import cr2_intercept

def bucket(r):
    return "under_25" if r["original_line"]<25 else "25_to_under_45" if r["original_line"]<45 else "45_plus"
def mean(x): return st.mean(x) if x else None
def residual_stats(rows):
    a=[r for r in rows if settled(r) and r["direction_grade"]!="push"]
    d=[int(r["direction_grade"]=="win")-r["model_prob"] for r in a]
    return dict(n_candidates=len(rows),n=len(a),wins=sum(r["direction_grade"]=="win" for r in a),actual_rate=mean([int(r["direction_grade"]=="win") for r in a]),assigned_probability=mean([r["model_prob"] for r in a]),gap=mean(d),zero_yards=sum(r.get("actual")==0 for r in a),mean_line=mean([r["original_line"] for r in a]),week_cr2=cr2_intercept(d,[r["week"] for r in a]),game_cr2=cr2_intercept(d,[r["game_id"] for r in a]),market_counts=dict(collections.Counter(r["market"] for r in a)))
def line_audit(serving):
    a=[r for r in serving if iscandidate(r) and side_over(r)]
    floor=[r for r in a if r["model_prob"]>=.60]
    cohorts={"all_overs":a,"over_60":floor,"top2_all":[r for r in rank(a) if r["rank"]<=2],"top2_60":[r for r in rank(floor) if r["rank"]<=2]}
    return {k:{"overall":residual_stats(rows),"line_bucket":{j:residual_stats(b) for j,b in group(rows,bucket).items()},"line_market":{j:residual_stats(b) for j,b in group(rows,lambda r:bucket(r)+"|"+r["market"]).items()}} for k,rows in cohorts.items()}
def window(k):
    e=dt.datetime.fromisoformat(k.replace("Z","+00:00")).astimezone(ZoneInfo("America/New_York"))
    if e.weekday()!=6:return e.strftime("%a").upper()
    return "SUN_EARLY" if e.hour<12 else "SUN_13" if e.hour<16 else "SUN_LATE" if e.hour<19 else "SUN_NIGHT"
def coverage(serving,v2,ledger):
    s=group([r for r in serving if usable(r,"serving")],lambda r:r["game_id"])
    strict={r["game_id"] for r in v2 if r["horizon"]=="T90"}
    logs=group([r for r in ledger if r["horizon"]=="T90"],lambda r:r["game_id"])
    records=[]
    for g,a in sorted(s.items()):
        ks={r["independently_verified_kickoff_utc"] for r in a};assert len(ks)==1
        kick=next(iter(ks)); l=sorted(logs.get(g,[]),key=lambda r:r["at"])
        done=[r for r in l if r["state"]=="DONE"]
        last=l[-1] if l else {}
        reason="STRICT_T90" if g in strict else "NO_DISPATCH_RECORD" if not l else "DONE_NO_STRICT_T90" if done else last["state"]
        records.append(dict(game_id=g,week=a[0]["week"],window=window(kick),kickoff_utc=kick,rows=len(a),reason=reason,last_state=last.get("state"),last_at=last.get("at"),last_cutoff=last.get("cutoff")))
    def counts(a):
        yes=[r for r in a if r["reason"]=="STRICT_T90"]
        return dict(games=len(a),rows=sum(r["rows"] for r in a),strict_games=len(yes),strict_rows=sum(r["rows"] for r in yes),reason_games=dict(collections.Counter(r["reason"] for r in a)),reason_rows={k:sum(r["rows"] for r in b) for k,b in group(a,lambda r:r["reason"]).items()})
    return dict(total=counts(records),week={str(k):counts(a) for k,a in group(records,lambda r:r["week"]).items()},window_since_w4={k:counts(a) for k,a in group([r for r in records if r["week"]>=4],lambda r:r["window"]).items()}),records
def qb(rows):
    full=[r for r in rows if r["snap_share"]==1]
    def sm(a):
        return dict(n=len(a),team_games=len({(r["s"],r["w"],r["team"]) for r in a}),actual_q=mean([r["actual_q"] for r in a]),predicted_q=mean([r["predicted_q"] for r in a]),mean_residual=mean([r["residual"] for r in a]),median_residual=st.median([r["residual"] for r in a]),mean_attempts=mean([r["attempts"] for r in a]),mean_dropbacks=mean([r["team_dropbacks"] for r in a]))
    return {"all_2025":sm([r for r in rows if r["s"]==2025]),"reduced_2025":sm([r for r in rows if r["s"]==2025 and r["snap_share"] is not None and r["snap_share"]<.95]),"full_2025":sm([r for r in full if r["s"]==2025]),"full_2025_w1_3":sm([r for r in full if r["s"]==2025 and r["w"]<=3]),"full_2026_w1_3":sm([r for r in full if r["s"]==2026 and r["w"]<=3])}
def main():
    p=argparse.ArgumentParser()
    for f in ("serving","v2","ledger","qb","pairs","out"):p.add_argument("--"+f,required=True)
    a=p.parse_args();s=read(a.serving);v=read(a.v2);cov,records=coverage(s,v,read(a.ledger));pairs=read(a.pairs)
    paired={}
    for market,b in group(pairs,lambda r:r["market"]).items():
        ds=[abs(r["v2_median"]-r["actual"])-abs(r["serving_median"]-r["actual"]) for r in b]
        paired[market]=dict(n=len(b),serving_mae=mean([abs(r["serving_median"]-r["actual"]) for r in b]),v2_mae=mean([abs(r["v2_median"]-r["actual"]) for r in b]),week=cr2_intercept(ds,[(r["season"],r["week"]) for r in b]),game=cr2_intercept(ds,[r["game_id"] for r in b]))
    out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
    (out/"followup.json").write_text(json.dumps(dict(paired=paired,coverage=cov,line_calibration=line_audit(s),qb=qb(read(a.qb))),indent=2,allow_nan=False)+"\n")
    with (out/"coverage_games.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
if __name__=="__main__":main()
