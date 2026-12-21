"""Read-only Phase 0 audit of original serving and shadow grades.

No model predictions are generated. A partial quantile grid is not CRPS.
Exact identifiers only. No name-only aliasing, inferred odds, or zero-fill.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib, json, math, statistics, random
from pathlib import Path

MARKETS = {"rush_yds":"rushing_yards", "rec_yds":"receiving_yards", "pass_yds":"passing_yards"}
HORIZONS = ("T24","T90","T24_LATE","T90_LATE")
TARGETS = tuple(MARKETS.values())

def valid(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)
def avg(xs):
    return statistics.mean(xs) if xs else None
def timestamp(v):
    try:
        t=datetime.fromisoformat(v.replace("Z","+00:00"))
        return t if t.tzinfo else None
    except (TypeError,ValueError,AttributeError): return None
def pregame(r):
    t=timestamp(r.get("original_logged_at")); k=timestamp(r.get("independently_verified_kickoff_utc"))
    return t is not None and k is not None and t<k and r.get("status")!="ORIGINAL_GAME_KICKOFF_MISMATCH"
def identity(r):
    return (r["game_id"],str(r["player_id"]),MARKETS.get(r["market"],r["market"]))
def normalize(r,kind):
    s=kind=="serving"
    return dict(key=identity(r), actual=r.get("actual"), mean=r.get("predicted_mean" if s else "mean"),
                median=r.get("predicted_median" if s else "median"),p10=r.get("predicted_low" if s else "p10"),
                p90=r.get("predicted_high" if s else "p90"), raw=r)
def usable(r,kind):
    return valid(r.get("actual")) and (kind!="serving" or (r.get("status")=="GRADED" and pregame(r)))
def index(rows,kind):
    out={}; duplicates=Counter()
    for r in rows:
        k=identity(r)
        if k in out: duplicates[k]+=1
        out[k]=normalize(r,kind)
    for k in duplicates: out.pop(k,None)
    return out,sum(v+1 for v in duplicates.values())
def scores(rows):
    d={"n_actual":len(rows),"zero_n":sum(r["actual"]==0 for r in rows),
       "negative_n":sum(r["actual"]<0 for r in rows)}
    d["zero_rate"]=d["zero_n"]/len(rows) if rows else None
    d["negative_rate"]=d["negative_n"]/len(rows) if rows else None
    for k in ("mean","median"):
        err=[abs(r[k]-r["actual"]) for r in rows if valid(r[k])]
        d[k+"_n"]=len(err);d[k+"_mae"]=avg(err)
        d[k+"_median_absolute_error"]=statistics.median(err) if err else None
    interval=[r for r in rows if all(valid(r[k]) for k in ("p10","median","p90")) and r["p10"]<=r["median"]<=r["p90"]]
    d["n_three_quantiles"]=len(interval)
    d["coverage80_inclusive"]=avg([int(r["p10"]<=r["actual"]<=r["p90"]) for r in interval])
    d["interval80_width"]=avg([r["p90"]-r["p10"] for r in interval])
    d["pinball_mean_3_quantiles"]=avg([avg([max(q*(r["actual"]-r[k]),(q-1)*(r["actual"]-r[k])) for q,k in ((.1,"p10"),(.5,"median"),(.9,"p90"))]) for r in interval])
    d["crps"]=None;d["crps_status"]="NOT_IDENTIFIABLE_FROM_THREE_QUANTILES"
    return d
def clustered_delta(keys,a,b,field,cluster):
    """Bootstrap paired losses; V2 minus serving; resample whole clusters."""
    blocks=defaultdict(list)
    for k in keys:
        group=k[0] if cluster=="game" else "_".join(k[0].split("_")[:2])
        blocks[group].append(abs(b[k][field]-b[k]["actual"])-abs(a[k][field]-a[k]["actual"]))
    groups=[(sum(v),len(v)) for v in blocks.values()]
    if not groups:return {"n":0,"clusters":0,"delta":None,"ci95":None}
    if len(groups)<30:
        from nfl_v3_cluster_inference import cr2_intercept
        values=[x for arr in blocks.values() for x in arr]
        clusters=[g for g,arr in blocks.items() for _ in arr]
        return cr2_intercept(values,clusters)
    rng=random.Random(741);rep=[]
    for _ in range(2000):
        z=rng.choices(groups,k=len(groups));rep.append(sum(x[0] for x in z)/sum(x[1] for x in z))
    rep.sort()
    return {"n":len(keys),"clusters":len(groups),"delta":sum(x[0] for x in groups)/len(keys),"ci95":[rep[49],rep[1949]]}
def rank_raw(r):
    return float(r["model_prob"])
def iscandidate(r):
    return (pregame(r) and valid(r.get("model_prob")) and 0<=r["model_prob"]<=1
            and valid(r.get("original_line")) and str(r.get("original_prediction","")).startswith(("OVER ","UNDER ")))
def settled(r):
    return (r.get("status")=="GRADED" and r.get("direction_grade") in ("win","loss","push")
            and r.get("graded_line")==r.get("original_line")
            and str(r.get("original_prediction","")).startswith(str(r.get("graded_side"))+" "))
def win(r):
    return int(r["direction_grade"]=="win")
def prob_bin(p):return min(9,int(p*10))
def rank_stats(entries):
    result={}
    for bucket,ar in entries.items():
        settled_rows=[(r,p) for r,p in ar if settled(r)]
        binary=[(r,p) for r,p in settled_rows if r["direction_grade"]!="push"]
        result[bucket]={"candidates":len(ar),"settled":len(settled_rows),"push":sum(r["direction_grade"]=="push" for r,p in settled_rows),
                        "unresolved":len(ar)-len(settled_rows),"binary":len(binary),
                        "hit_rate":avg([win(r) for r,p in binary]),"mean_probability":avg([p for r,p in binary]),
                        "brier":avg([(p-win(r))**2 for r,p in binary])}
    return result
def rankings(rows):
    eligible=[r for r in rows if iscandidate(r)]
    weeks=sorted({(r["season"],r["week"]) for r in eligible})
    result={m:defaultdict(list) for m in ("raw","prior_week_binned_calibration")}
    bands=defaultdict(list)
    for week in weeks:
        previous=[r for r in eligible if (r["season"],r["week"])<week and settled(r) and r["direction_grade"]!="push"]
        bins=defaultdict(list)
        for r in previous:bins[(r["market"],prob_bin(rank_raw(r)))].append(win(r))
        current=[r for r in eligible if (r["season"],r["week"])==week]
        games=defaultdict(list)
        for r in current:
            games[r["game_id"]].append(r)
            bands[str(prob_bin(rank_raw(r))*10)+"-"+str(prob_bin(rank_raw(r))*10+10)].append((r,rank_raw(r)))
        def cal(r):
            a=bins[(r["market"],prob_bin(rank_raw(r)))]
            # 20 prior pseudo-observations at bin midpoint: fixed prior, no tuning.
            return (sum(a)+20*((prob_bin(rank_raw(r))+.5)/10))/(len(a)+20)
        for g in games.values():
            for label,f in (("raw",rank_raw),("prior_week_binned_calibration",cal)):
                if label!="raw" and not previous:continue
                for i,r in enumerate(sorted(g,key=lambda x:(-f(x),identity(x)))[:10],1):
                    b="1-2" if i<=2 else "3-5" if i<=5 else "6-10"
                    result[label][b].append((r,f(r)))
    return {"scope":"retrospective original directional yardage rows only; rank all candidates before grading; not published rank or prospective result",
            "candidate_n":len(eligible),"rankings":{k:rank_stats(v) for k,v in result.items()},
            "raw_probability_bands":rank_stats(bands),
            "complete_odds_quote_n":sum(all(r.get(k) is not None for k in ("book","paired_over_odds","paired_under_odds","quote_ts")) for r in eligible),
            "market_ev":None,"uncertainty_adjusted_ev":None,"clv":None,
            "market_status":"source ledger does not certify same-line two-way odds and quote time; do not substitute fair_prob or one-sided odds",
            "starter_verified_true":sum(r.get("starter_verified") is True for r in rows),
            "starter_verified_false":sum(r.get("starter_verified") is False for r in rows),
            "starter_status_missing":sum(r.get("starter_verified") is None for r in rows),
            "pulled_prop_flag_missing":sum(r.get("prop_pulled") is None for r in rows)}
def audit(serving,v2):
    out={"scope":"retrospective archived row analysis; no promotion; exact IDs, no name matching",
         "serving_input_rows":len(serving),"v2_graded_input_rows":len(v2),"native":{},"paired":{}}
    for m in TARGETS:
        ss=[r for r in serving if r["market"]==m]
        s,ds=index([r for r in ss if usable(r,"serving")],"serving")
        o={"archived_count":len(ss),"status_counts":dict(Counter(r["status"] for r in ss)),
           "capture_status_counts":dict(Counter(r.get("capture_status") or "MISSING" for r in ss)),
           "duplicates_quarantined":ds,"scores":scores(list(s.values()))}
        out["native"][m]={"serving":o,"v2":{}}
        out["paired"][m]={}
        for h in HORIZONS:
            vv,dv=index([r for r in v2 if MARKETS.get(r["market"])==m and r["horizon"]==h and usable(r,"v2")],"v2")
            out["native"][m]["v2"][h]={"graded_scores":scores(list(vv.values())),"duplicates_quarantined":dv,
                "exact_batch_timestamp_missing":sum(r["raw"].get("original_batch_generated_at_utc") is None for r in vv.values())}
            common=s.keys()&vv.keys()
            okay=[k for k in sorted(common) if s[k]["actual"]==vv[k]["actual"] and s[k]["raw"].get("team")==vv[k]["raw"].get("team")]
            shared_med=[k for k in okay if valid(s[k]["median"]) and valid(vv[k]["median"])]
            shared_mean=[k for k in okay if valid(s[k]["mean"]) and valid(vv[k]["mean"])]
            shared_quant=[k for k in shared_med if all(valid(z[k][q]) for z in (s,vv) for q in ("p10","p90")) and all(z[k]["p10"]<=z[k]["median"]<=z[k]["p90"] for z in (s,vv))]
            p={"joined_exact_id_n":len(common),"truth_or_team_conflict_n":len(common)-len(okay),
               "serving_only_n":len(s.keys()-vv.keys()),"v2_only_n":len(vv.keys()-s.keys()),
               "shared_median_n":len(shared_med),"shared_mean_n":len(shared_mean),"shared_three_quantile_n":len(shared_quant)}
            for label,z in (("serving",s),("v2",vv)):
                p[label]={"median_mae":scores([z[k] for k in shared_med])["median_mae"],
                          "mean_mae":scores([z[k] for k in shared_mean])["mean_mae"],
                          "three_quantiles":scores([z[k] for k in shared_quant])}
            p["median_delta_v2_minus_serving"]={c:clustered_delta(shared_med,s,vv,"median",c) for c in ("game","week")}
            out["paired"][m][h]=p
    out["ranking"]=rankings(serving)
    out["blockers"]=["Exact live forecast distributions unavailable: archived only mean and three quantiles; no exact CRPS.",
                     "Historical pregame snapshot and quote timestamps, canonical cross-provider identity mapping, injury-exit evidence and causal component forecast logs incomplete.",
                     "V2 input contains graded rows only; missing/unfinished V2 rows not inferred.",
                     "Timing parity is not exact: T24/T90 separated but serving first-seen time differs. Exact-ID intersection is descriptive.",
                     "No prospective forecasts generated by this audit; future freeze runner not yet deployed."]
    return out
def read(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
def main():
    p=argparse.ArgumentParser();p.add_argument("--serving",required=True);p.add_argument("--v2",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    d=audit(read(a.serving),read(a.v2));d["input_sha256"]={k:hashlib.sha256(Path(getattr(a,k)).read_bytes()).hexdigest() for k in ("serving","v2")}
    Path(a.out).write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()

