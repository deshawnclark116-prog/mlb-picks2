"""Execute the *original* development QB share model without refitting V3.
Requires historical NFL data used by nfl_player_outcome_error_budget_a.
Actual full-game snap share is a retrospective proxy, not starter/exit proof.
Only classify a causal exit bucket when separately verified evidence is provided.
"""
import argparse,json,math,sys,statistics,hashlib
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
# Source module from parent repo, with this research script in research/nfl_v3_phase0.
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import nfl_player_outcome_error_budget_a as orig

def summarize(a):
    d=[r["residual"] for r in a if r["residual"] is not None]
    if not d:return {"n":len(a),"n_valid":0}
    bins=[-1,-.5,-.25,-.1,-.05,0,.05,.1,.25,.5,1]
    return {"n":len(a),"n_valid":len(d),"mean":statistics.mean(d),"quantiles":dict(zip(("min","p10","p25","median","p75","p90","max"),np.quantile(d,[0,.1,.25,.5,.75,.9,1]).tolist())),
            "hist_edges":bins,"hist_counts":np.histogram(d,bins)[0].tolist(),
            "underflow":sum(x<bins[0] for x in d),"overflow":sum(x>bins[-1] for x in d),
            "predicted_q_quantiles":np.quantile([r["predicted_q"] for r in a if r["residual"] is not None],[.1,.5,.9]).tolist(),
            "actual_q_quantiles":np.quantile([r["actual_q"] for r in a if r["residual"] is not None],[.1,.5,.9]).tolist()}

def run(data_dir, out, evidence_path=None):
    orig.download(data_dir)
    fb=orig.Football(data_dir)
    rows,*_=orig.build_rows(fb)
    qrows=rows["passing"]
    pred=orig.share_model(qrows,lambda r:orig.ratio(r["A"]["att"],r["A"]["team_dropbacks"]),"qb_attempt_share")
    evidence=json.loads(Path(evidence_path).read_text()) if evidence_path else {}
    detail=[]
    # PBP player attempts from original universe; denominator is TEAM DROPBACKS, not all pass attempts.
    for r,q in zip(qrows,pred):
        k=r["key"]; A=r["A"]; s=k["s"]
        if s not in orig.EVAL_SEASONS or (s==2026 and k["w"]>3):continue
        share=orig.ratio(A["att"],A["team_dropbacks"])
        snap=fb.snap.get((s,k["w"],k["team"]),{}).get(orig.v3.norm_name(k["name"]))
        key=f"{s}|{k['w']}|{k['team']}|{k['pid']}"
        e=evidence.get(key,{})
        category=e.get("bucket") if e.get("verified") is True and e.get("source") else None
        allowed={"FULL_GAME_STARTER","IN_GAME_INJURY_EXIT","BENCHING","BLOWOUT_PULL","PREGAME_ROLE_CHANGE","OTHER_VERIFIED"}
        if category not in allowed:category="UNKNOWN_EXIT_EVIDENCE"
        if snap is None:proxy="SNAP_MISSING"
        elif snap>=.95:proxy="SNAP_SHARE_GE_95"
        else:proxy="SNAP_SHARE_LT_95"
        detail.append({**k,"actual_q":float(share) if math.isfinite(share) else None,"predicted_q":float(q),
                       "residual":float(share-q) if math.isfinite(share) else None,"attempts":A["att"],
                       "team_dropbacks":A["team_dropbacks"],"snap_share":snap,"snap_proxy":proxy,"verified_bucket":category,
                       "bucket_evidence":e if category!="UNKNOWN_EXIT_EVIDENCE" else None})
    rep={}
    for s in orig.EVAL_SEASONS:
        a=[r for r in detail if r["s"]==s]
        rep[str(s)]={"overall":summarize(a),"unique_team_games":len({(r["w"],r["team"]) for r in a}),
                     "snap_proxy":{k:summarize([r for r in a if r["snap_proxy"]==k]) for k in sorted({r["snap_proxy"] for r in a})},
                     "verified_buckets":{k:summarize([r for r in a if r["verified_bucket"]==k]) for k in sorted({r["verified_bucket"] for r in a})}}
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    manifest={}
    for f in sorted(Path(data_dir).iterdir()):
        if not f.is_file():continue
        h=hashlib.sha256()
        with f.open("rb") as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b""):h.update(chunk)
        manifest[f.name]={"bytes":f.stat().st_size,"sha256":h.hexdigest()}
    (out/"qb_source_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (out/"qb_share_residuals.json").write_text(json.dumps(detail,indent=2,allow_nan=False)+"\n")
    (out/"qb_share_summary.json").write_text(json.dumps({"status":"RETROSPECTIVE_ONLY","definition":"actual QB attempts / team dropbacks (includes sack/scramble dropbacks); not QB attempt allocation","results":rep},indent=2,allow_nan=False)+"\n")
    print(json.dumps(rep,indent=2,allow_nan=False))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data-dir",required=True);p.add_argument("--out",required=True);p.add_argument("--evidence")
    a=p.parse_args();run(a.data_dir,a.out,a.evidence)
