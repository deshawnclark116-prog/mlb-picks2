"""Strict prospective receipt writer. Not a scheduler or model launcher.
Records raw feature and prediction bytes with an append-only exclusive filename.
External immutable storage/Git commit is required for tamper-evident retention.
"""
import argparse,base64,hashlib,json,re
from datetime import datetime,timezone
from pathlib import Path

def dt(s):
    x=datetime.fromisoformat(s.replace("Z","+00:00"))
    if x.tzinfo is None: raise ValueError("naive timestamp")
    return x

def freeze(game_id,model,model_sha,kickoff,feature_asof,feature_file,prediction_file,root,now=None):
    now=now or datetime.now(timezone.utc)
    if not re.fullmatch(r"[A-Za-z0-9_-]+",game_id) or not re.fullmatch(r"[A-Za-z0-9_-]+",model):
        raise ValueError("invalid id")
    if not re.fullmatch(r"[0-9a-f]{40}",model_sha):raise ValueError("invalid model SHA")
    if not dt(feature_asof)<=now<dt(kickoff):raise ValueError("late or future input")
    f=Path(feature_file).read_bytes();p=Path(prediction_file).read_bytes()
    # The producer is responsible for source provenance; this gate additionally
    # rejects missing or uncertain source publication timestamps.
    j=json.loads(f)
    if not j.get("sources"):raise ValueError("missing source receipts")
    for s in j["sources"]:
        if s.get("timestamp_confidence")!="VERIFIED_EXACT" or not dt(s["published_at"])<=dt(s["captured_at"])<=dt(feature_asof):
            raise ValueError("source timestamp unverified or after feature cutoff")
    out=json.loads(p)
    if out.get("game_id")!=game_id or out.get("model_sha")!=model_sha or not dt(feature_asof)<=dt(out["generated_at"])<=now:
        raise ValueError("prediction metadata mismatch")
    rec={"game_id":game_id,"model":model,"model_sha":model_sha,
         "kickoff":kickoff,"feature_asof":feature_asof,"captured_at":now.isoformat(),
         "features_sha256":hashlib.sha256(f).hexdigest(),"output_sha256":hashlib.sha256(p).hexdigest(),
         "feature_bytes_b64":base64.b64encode(f).decode(),"output_bytes_b64":base64.b64encode(p).decode()}
    folder=Path(root)/"pregame"/model/game_id;folder.mkdir(parents=True,exist_ok=True)
    path=folder/(model_sha+".json")
    with path.open("x") as handle:json.dump(rec,handle,sort_keys=True,indent=2)
    return path

def main():
    p=argparse.ArgumentParser()
    for s in ("game-id","model","model-sha","kickoff","feature-asof","feature-file","prediction-file","root"):
        p.add_argument("--"+s,required=True)
    print(freeze(**vars(p.parse_args())))
if __name__=="__main__":main()
