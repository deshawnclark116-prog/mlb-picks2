"""Append-only Phase 0 receipt archive. Observer only; never invokes the model.
A receipt is certified only if the input explicitly proves all gates.
Incomplete captures are retained intact in uncertified_archive, never upserted.
"""
import argparse,base64,hashlib,json,os,re,tempfile
from datetime import datetime,timezone
from pathlib import Path

FLAGS=("MISSING_TWO_WAY_ODDS","MISSING_QUOTE_TS","UNVERIFIED_STARTER","POST_KICKOFF")
def dt(x):
    try:
        y=datetime.fromisoformat(x.replace("Z","+00:00"))
        return y if y.tzinfo else None
    except (ValueError,TypeError,AttributeError):return None
def valid_id(x):return isinstance(x,str) and re.fullmatch(r"[A-Za-z0-9_.-]+",x) and x not in (".","..")
def valid_sha(x):return isinstance(x,str) and re.fullmatch(r"[0-9a-f]{40}",x)
def digest(b):return hashlib.sha256(b).hexdigest()
def num(x):return isinstance(x,(float,int)) and not isinstance(x,bool) and __import__("math").isfinite(x)

def rejection_reasons(meta,rows,now):
    reasons=set(meta.get("observer_flags",[])); kickoff=dt(meta.get("kickoff")); generated=dt(meta.get("generated_at"))
    cutoff=dt(meta.get("cutoff")); asof=dt(meta.get("feature_asof"))
    if kickoff is None:reasons.add("MISSING_KICKOFF")
    elif now>=kickoff or (generated and generated>=kickoff):reasons.add("POST_KICKOFF")
    if not valid_sha(meta.get("model_commit_sha")):reasons.add("MISSING_MODEL_COMMIT_SHA")
    if not generated or generated>now:reasons.add("UNVERIFIED_GENERATION_TS")
    if not cutoff or now>cutoff:reasons.add("POST_HORIZON_CAPTURE")
    if cutoff and generated and generated>cutoff:reasons.add("GENERATED_AFTER_HORIZON")
    if not asof or not generated or asof>generated:reasons.add("UNVERIFIED_FEATURE_ASOF")
    sources=meta.get("sources") or []
    if not sources:reasons.add("UNVERIFIED_SOURCE_TS")
    for s in sources:
        p,c=dt(s.get("published_at")),dt(s.get("captured_at"))
        if not (s.get("timestamp_confidence")=="VERIFIED_EXACT" and p and c and asof and p<=c<=asof):reasons.add("UNVERIFIED_SOURCE_TS")
    if not rows:reasons.add("MISSING_FORECAST_ROWS")
    for r in rows:
        # Exact same-line pair must be explicitly certified, not inferred from a one-sided quote.
        if not (r.get("same_line_two_way_verified") is True and r.get("book") and num(r.get("line")) and num(r.get("over_odds")) and num(r.get("under_odds"))):
            reasons.add("MISSING_TWO_WAY_ODDS")
        q=dt(r.get("quote_timestamp"))
        if not q or not generated or q>generated or (kickoff and q>=kickoff):reasons.add("MISSING_QUOTE_TS")
        if r.get("starter_verified") is not True:reasons.add("UNVERIFIED_STARTER")
        if r.get("prop_pulled") is not False:reasons.add("UNVERIFIED_PULLED_STATUS")
    return sorted(reasons)

def write_receipt(root,meta,rows,raw,now=None):
    now=now or datetime.now(timezone.utc)
    if now.tzinfo is None:raise ValueError("naive clock")
    for field in ("game_id","model_name","horizon_bucket","run_id"):
        if not valid_id(meta.get(field)):raise ValueError("invalid "+field)
    sha=meta.get("model_commit_sha")
    if not valid_sha(sha):sha=None
    ident=(meta["game_id"],meta["model_name"],sha,meta["horizon_bucket"],meta["run_id"])
    key=digest(json.dumps(ident,separators=(",",":")).encode())
    reasons=rejection_reasons(meta,rows,now)
    root=Path(root); folders=["pregame","uncertified_archive"]
    # The same key may not appear in BOTH folders even if metadata later changes.
    lock=root/"keys"/key;lock.parent.mkdir(parents=True,exist_ok=True)
    # Reserve key with atomic directory creation; leave reservation on failures (fail closed).
    lock.mkdir()
    folder=root/(folders[1] if reasons else folders[0])/meta["model_name"]/meta["game_id"]/(sha or "UNKNOWN_MODEL_COMMIT")/meta["horizon_bucket"]
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(meta["run_id"]+".json")
    rec={"schema":"NFL_PHASE0_PROSPECTIVE_RECEIPT_V2","identity":list(ident),"identity_sha256":key,
         "captured_at_utc":now.isoformat(),"certified":not reasons,"rejection_reason":reasons,
         "metadata":meta,"rows":rows,"raw_sha256":digest(raw),"raw_bytes_b64":base64.b64encode(raw).decode()}
    # Atomic no-overwrite publication, even with concurrent processes.
    with tempfile.NamedTemporaryFile(dir=folder,mode="w",delete=False) as f:
        temp=Path(f.name);json.dump(rec,f,separators=(",",":"),allow_nan=False);f.flush();os.fsync(f.fileno())
    try:os.link(temp,path)
    finally:temp.unlink()
    # Persist the reservation in Git (empty directories are not tracked).
    with (lock/"receipt.json").open("x") as f:json.dump({"identity":list(ident),"path":str(path.relative_to(root))},f)
    return path

def parse_observer(raw,model,game,kickoff,cutoff,run_id,horizon,archive_sha):
    meta={"model_name":model,"game_id":game,"kickoff":kickoff,"cutoff":cutoff,"horizon_bucket":horizon,
          "run_id":run_id,"archive_commit_sha":archive_sha,"model_commit_sha":None,"generated_at":None,"feature_asof":None,
          "sources":[],"observer_flags":[]}
    rows=[]
    if not raw:meta["observer_flags"].append("SOURCE_NOT_AVAILABLE");return meta,rows
    try:
        if model=="serving":
            doc=json.loads(raw); meta["generated_at"]=doc.get("generated_at_utc");meta["model_commit_sha"]=doc.get("model_commit_sha")
            meta["feature_asof"]=doc.get("feature_asof");meta["sources"]=doc.get("sources") or []
            match=[g for g in doc.get("scheduled_games",[]) if set((g.get("away_team"),g.get("home_team")))=={"NE","KC"}]
            if len(match)!=1 or dt(match[0].get("kickoff_utc"))!=dt(kickoff):meta["observer_flags"].append("SCHEDULE_MISMATCH")
            rows=[r for r in doc.get("picks",[]) if set((r.get("team"),r.get("opponent")))=={"NE","KC"} and dt(r.get("kickoff_utc"))==dt(kickoff)]
        else:
            lines=raw.split(b"\n")
            if lines and lines[-1]==b"":lines=lines[:-1]
            if len(lines)<2:raise ValueError("missing batch footer")
            h=json.loads(lines[0]);footer=json.loads(lines[-1])
            rows=[json.loads(x) for x in lines[1:-1]]
            if footer.get("_footer") is not True or footer.get("n")!=len(rows) or footer.get("sha256")!=digest(b"\n".join(lines[:-1])+b"\n"):
                meta["observer_flags"].append("BATCH_CHECKSUM_INVALID")
            else:meta["batch_footer_sha256_verified"]=True
            meta["generated_at"]=h.get("generated_at");meta["model_commit_sha"]=h.get("code_sha");meta["original_run_id"]=h.get("run_id")
            meta["original_horizon"]=h.get("horizon")
            if h.get("game_id")!=game or h.get("n")!=len(rows):meta["observer_flags"].append("BATCH_IDENTITY_MISMATCH")
            if any(r.get("game_id")!=game or dt(r.get("kickoff"))!=dt(kickoff) for r in rows):meta["observer_flags"].append("BATCH_IDENTITY_MISMATCH")
            retrievals={r.get("input_snapshots",{}).get("retrieval_ts") for r in rows}
            if len(retrievals)==1:meta["feature_asof"]=next(iter(retrievals))
            # Retrieval timestamps do not establish exact original source publication.
            if h.get("horizon")!=horizon:meta["observer_flags"].append("SOURCE_HORIZON_MISMATCH")
    except (ValueError,TypeError,AttributeError,KeyError):meta["observer_flags"].append("SOURCE_PARSE_FAILED");rows=[]
    return meta,rows

def main():
    p=argparse.ArgumentParser()
    for field in ("root","model","game","kickoff","cutoff","run-id","horizon","archive-sha","source"):p.add_argument("--"+field,required=True)
    a=p.parse_args();raw=Path(a.source).read_bytes() if Path(a.source).is_file() else b""
    meta,rows=parse_observer(raw,a.model,a.game,a.kickoff,a.cutoff,a.run_id,a.horizon,a.archive_sha)
    print(write_receipt(a.root,meta,rows,raw))
if __name__=="__main__":main()
