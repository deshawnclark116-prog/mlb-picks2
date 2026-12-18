"""Read-only grader for immutable rotation/schedule challenger snapshots."""
import argparse,json,math
from pathlib import Path
from cbb_competitive_research import load,dt,metrics,actual
from cbb_market_price_probe import implied,stats
def run(snapshot,receipts):
    byid={r["id"]:r for r in receipts};seen=set();pending=[];graded=[]
    freeze=dt(snapshot["frozen_at"])
    for a in snapshot["games"]:
        gid=a["game_id"]
        if gid in seen:raise ValueError("duplicate snapshot")
        seen.add(gid);r=byid.get(gid)
        if not r:raise ValueError("missing original")
        if (r["sha"],r["tip"],r["seen"],r["home"],r["away"])!=(a["receipt_sha"],a["tip"],a["baseline_observed"],a["home"],a["away"]):raise ValueError("receipt mismatch")
        if not dt(r["seen"])<=freeze<dt(r["tip"]):raise ValueError("late snapshot")
        p=a.get("probabilities")
        if p is None:
            f=a["forecast"];p={k:f[k] for k in ("champion","raw","schedule_adjusted","robust_schedule")}
        else:p=dict(p)
        if p["champion"]!=r["p"]:raise ValueError("original probability mismatch")
        if "additional_post_discovery_hypotheses" in a:
            if not freeze<=dt(snapshot["home_bias_hypothesis_frozen_at"])<dt(r["tip"]):raise ValueError("late additional hypothesis")
            p.update(a["additional_post_discovery_hypotheses"])
        if any(not math.isfinite(v) or not 0<=v<=1 for v in p.values()):raise ValueError("invalid probability")
        price=a.get("price_snapshot")
        if price and (price["receipt_sha"],price["game_id"],price["model_home"])!=(r["sha"],gid,r["p"]):raise ValueError("price snapshot mismatch")
        if not r["g"]:pending.append(gid);continue
        if dt(r["g"][0])<=freeze:raise ValueError("grade before freeze")
        graded.append(dict(id=gid,y=actual(r)>0,p=p,price=price))
    out=dict(scope="Prospective research, no actual bets; archived displayed prices not verified executable",captured=len(seen),graded=len(graded),pending=pending,cohorts={})
    for label,rows in [("all",graded),("both_sides_target",[r for r in graded if r["price"] and all(-300<=r["price"][k]<=300 for k in ("home_ml","away_ml"))])]:
        z={}
        for k in sorted({k for r in rows for k in r["p"]}):
            ev=[r for r in rows if k in r["p"]];y=[r["y"] for r in ev];p=[r["p"][k] for r in ev];old=[r["p"]["champion"] for r in ev]
            t=metrics(p,y);t.update(fixed=sum((a>=.5)!=v and (b>=.5)==v for a,b,v in zip(old,p,y)),broken=sum((a>=.5)==v and (b>=.5)!=v for a,b,v in zip(old,p,y)))
            if label=="both_sides_target":
                v=[]
                for r in ev:
                    prob=r["p"][k];h=prob>=.5;q=r["price"];od=q["home_ml" if h else "away_ml"];oo=q["away_ml" if h else "home_ml"]
                    v.append(dict(win=h==r["y"],odds=od,p=max(prob,1-prob),fair=implied(od)/(implied(od)+implied(oo))))
                t["paper"]=stats(v)
            z[k]=t
        out["cohorts"][label]=z
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--snapshot",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(json.loads(a.snapshot.read_text()),load(a.archive)),indent=2)+"\n")
