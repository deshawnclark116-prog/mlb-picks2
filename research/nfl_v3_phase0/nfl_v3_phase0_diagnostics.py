"""Phase 0 only. Rank original rows before outcomes; quarantine nonexact joins.
Run: python nfl_v3_phase0_diagnostics.py --serving serving.jsonl --v2 v2_all.jsonl --out results
V2 input must include graded AND unverified rows from the original scorecard.
No name candidate is promoted to a matched player.
"""
import argparse, collections, json, math, statistics
from pathlib import Path
from nfl_v3_phase0_audit import identity, valid, pregame, iscandidate, settled, rank_stats, read, usable

def group(rows, fn):
    d=collections.defaultdict(list)
    for r in rows: d[fn(r)].append(r)
    return d

def side_over(r): return r["original_prediction"].startswith("OVER ")
def rank(rows):
    out=[]
    for samegame in group(rows, lambda r:r["game_id"]).values():
        for i,r in enumerate(sorted(samegame,key=lambda r:(-r["model_prob"],identity(r))),1):
            out.append(dict(r,rank=i,rankband="1-2" if i<=2 else "3-5" if i<=5 else "6-10" if i<=10 else "11+"))
    return out

def ranks(rows):
    c=[r for r in rows if iscandidate(r)]
    joint=rank(c)
    over=[r for r in c if side_over(r)]
    floor=[r for r in over if r["model_prob"]>=.60]
    def summary(a): return rank_stats({k:[(r,r["model_prob"]) for r in b] for k,b in group(a,lambda r:r["rankband"]).items()})
    out={"joint":summary(joint),"joint_overs":summary([r for r in joint if side_over(r)]),
         "over_only":summary(rank(over)),"over_only_60":summary(rank(floor)),
         "over_only_60_one_side_price_present":summary(rank([r for r in floor if r.get("book") and valid(r.get("odds"))])),
         "scope":"Archived directional yardage rows only, no proof of original UI rank; full board including projection-only/TD markets not reconstructable. One-side price subset is not certified two-way odds."}
    detail=[]
    def diff(a,b): return a-b if valid(a) and valid(b) else None
    for r in joint:
        if not side_over(r) or r["rankband"] not in ("1-2","6-10") or not settled(r) or r["direction_grade"]=="push": continue
        detail.append({k:r.get(k) for k in ("game_id","player_id","player","market","rank","rankband","original_line","model_prob","model_source","predicted_mean","predicted_median","direction_grade","book","odds")} |
            {"mean_minus_median":diff(r.get("predicted_mean"),r.get("predicted_median")),
             "model_mean_over_margin":diff(r.get("predicted_mean"),r.get("original_line")),
             "model_median_over_margin":diff(r.get("predicted_median"),r.get("original_line")),
             "actual_over_margin":diff(r.get("actual"),r.get("original_line")),
             "sigma":r.get("sigma"),"player_snap_share":r.get("player_snap_share"),"prior_vs_current_usage":r.get("prior_vs_current_usage")})
    out["autopsy"]={k:{"n":len(a),"market_counts":dict(collections.Counter(r["market"] for r in a)),
                      "mean_line":statistics.mean(r["original_line"] for r in a),
                      "field_counts":{f:sum(r.get(f) is not None for r in a) for f in a[0]}}
                    for k,a in group(detail,lambda r:r["rankband"]).items()}
    return out,detail

def name_key(r):
    # Evidence only, not canonical mapping. Require same game, team, market.
    return (r["game_id"],r.get("team"),"".join(c for c in (r.get("player") or "").lower() if c.isalnum()),identity(r)[2])

def matched_audit(serving,v2):
    assert any(r.get("status")=="UNVERIFIED" for r in v2), "need full V2 archive, not just graded rows"
    s=group([r for r in serving if usable(r,"serving")],identity)
    v=group(v2,identity); names=group(v2,name_key)
    games={r["game_id"] for r in v2 if r["horizon"]=="T90"}
    rows=[]
    for key,ar in s.items():
        for r in ar:
            allv=v.get(key,[]); t90=[x for x in allv if x["horizon"]=="T90"]
            graded=[x for x in t90 if valid(x.get("actual")) and x.get("status")!="UNVERIFIED"]
            nearby=names.get(name_key(r),[])
            cand=[x for x in nearby if x["horizon"]=="T90" and str(x["player_id"])!=str(r["player_id"])]
            ids=sorted({str(x["player_id"]) for x in cand})
            if len(ar)!=1: reason="DUPLICATE_SERVING"
            elif len(graded)>1: reason="DUPLICATE_V2_T90"
            elif graded:
                z=graded[0]
                if r["actual"]!=z["actual"] or r.get("team")!=z.get("team"): reason="TRUTH_OR_TEAM_CONFLICT"
                elif not valid(r.get("predicted_median")) or not valid(z.get("median")): reason="MISSING_MEDIAN"
                else: reason="MATCHED"
            elif t90:
                reason="MISSING_ZERO_STAT_CANDIDATE" if r["actual"]==0 and any(x.get("reason")=="NO_UNIQUE_PLAYER_ACTUAL_NOT_ZERO" for x in t90) else "EXACT_T90_UNVERIFIED"
            elif allv: reason="HORIZON_MISMATCH"
            elif len(ids)==1: reason="ID_MISMATCH_CANDIDATE"
            elif r["game_id"] not in games: reason="NO_T90_GAME_COVERAGE"
            elif nearby: reason="NAME_CANDIDATE_OTHER_HORIZON_OR_AMBIGUOUS"
            else: reason="NO_EXACT_OR_NAME_CANDIDATE"
            rows.append({k:r.get(k) for k in ("game_id","week","season","player_id","player","market","team","actual","original_line","predicted_median")} |
                        {"v2_median":graded[0].get("median") if graded else None,"reason":reason,"exact_v2_horizons":sorted({x["horizon"] for x in allv}),
                         "exact_T90_reasons":sorted({x.get("reason") or "GRADED" for x in t90}),"candidate_v2_ids":ids,
                         "candidate_v2_reasons":sorted({x.get("reason") or "GRADED" for x in cand})})
    def sm(a):
        lines=[r["original_line"] for r in a if valid(r.get("original_line"))]
        return {"n":len(a),"zeros":sum(r["actual"]==0 for r in a),"zero_rate":sum(r["actual"]==0 for r in a)/len(a) if a else None,
                "mean_actual":statistics.mean(r["actual"] for r in a) if a else None,
                "line_n":len(lines),"mean_line":statistics.mean(lines) if lines else None}
    def reasons(a): return {k:sm(b) for k,b in group(a,lambda r:r["reason"]).items()}
    report={"eligible":len(rows),"reasons":reasons(rows),"by_market":{k:reasons(a) for k,a in group(rows,lambda r:r["market"]).items()},
            "matched_vs_unmatched":{k:{"matched":sm([r for r in a if r["reason"]=="MATCHED"]),"unmatched":sm([r for r in a if r["reason"]!="MATCHED"])}
                                   for k,a in group(rows,lambda r:r["market"]).items()},
            "reason_scope":"Mutually exclusive ordered evidence, not inferred identity. ID_MISMATCH_CANDIDATE is same normalized name/team/game/market with one different T90 ID; no crosswalk. NO_EXACT_OR_NAME_CANDIDATE does not certify not offered. Missing zero statistic requires exact T90 unverified evidence; name candidates remain separate."}
    return report,rows

from nfl_v3_cluster_inference import cr2_intercept

def paired_inference(rows):
    out={}
    for market,a in group([r for r in rows if r["reason"]=="MATCHED"],lambda r:r["market"]).items():
        d=[abs(r["v2_median"]-r["actual"])-abs(r["predicted_median"]-r["actual"]) for r in a]
        out[market]={"week":cr2_intercept(d,[(r["season"],r["week"]) for r in a]),
                     "game":cr2_intercept(d,[r["game_id"] for r in a])}
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--serving",required=True);p.add_argument("--v2",required=True);p.add_argument("--out",required=True)
    a=p.parse_args(); s=read(a.serving);v=read(a.v2)
    ranking,autopsy=ranks(s);matched,rows=matched_audit(s,v)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    for name,data in (("diagnostics.json",{"ranking":ranking,"matched":matched,"paired_cr2":paired_inference(rows)}),("over_autopsy.json",autopsy),("unmatched_audit.json",rows)):
        (out/name).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
