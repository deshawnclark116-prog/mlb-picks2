"""Validated, timestamped pregame evidence receipts. No automatic claims or model weights."""
from datetime import datetime
from pathlib import Path
import argparse, hashlib, json, math
from urllib.parse import urlparse

FACTS={"qb_practice","qb_health_report","confirmed_starter","coordinator_change",
       "qb_hits","opponent_adjusted_form","roster_change","competitive_context"}
HYPOTHESES={"letdown","motivation","scheme_adaptation","upset_mechanism"}
def utc(x):
    d=datetime.fromisoformat(x.replace("Z","+00:00"))
    if d.tzinfo is None: raise ValueError("timestamp missing timezone")
    return d

def validate(record):
    kickoff=utc(record["kickoff_utc"]); captured=utc(record["captured_at_utc"])
    if captured>=kickoff: raise ValueError("postkickoff evidence capture")
    teams={record["home"],record["away"]}
    if len(teams)!=2 or not str(record["game_id"]).strip(): raise ValueError("invalid game identity")
    evidence=record["evidence"]
    if not isinstance(evidence,list): raise ValueError("evidence must be a list")
    ids=set()
    for e in evidence:
        if e["id"] in ids: raise ValueError("duplicate evidence id")
        ids.add(e["id"])
        if e["team"] not in teams: raise ValueError("wrong team")
        if e["kind"] not in FACTS|HYPOTHESES: raise ValueError("unknown evidence kind")
        if e["kind"] in HYPOTHESES and e["status"]!="hypothesis": raise ValueError("subjective claim mislabeled")
        if e["kind"] in FACTS and e["status"] not in {"reported","verified","unknown"}: raise ValueError("invalid factual status")
        if not str(e["claim"]).strip(): raise ValueError("empty claim")
        if e["status"]!="unknown":
            if utc(e["published_at_utc"])>captured: raise ValueError("future source")
            url=urlparse(e["source_url"])
            if url.scheme!="https" or not url.hostname: raise ValueError("invalid source URL")
        if e["kind"] in HYPOTHESES:
            if not e.get("support") or not e.get("counterevidence"): raise ValueError("hypothesis requires opposing explanation")
    coverage={t:sorted({e["kind"] for e in evidence if e["team"]==t and e["status"] in {"reported","verified"}}) for t in sorted(teams)}
    canon=json.dumps(record,sort_keys=True,separators=(",",":"),allow_nan=False)
    return {"schema":"NFL_UPSET_RESEARCH_EVIDENCE_V1","research_only":True,
        "note":"Validation checks structure and timestamps, not truth of a source or reliability of its claims.",
        "record":record,"coverage":coverage,"sha256":hashlib.sha256(canon.encode()).hexdigest()}

def freeze(record,root):
    result=validate(record)
    # Exclusive creation protects first captured receipt against replacement.
    # The timestamp is supplied by upstream; deployment must attest server time.
    name=str(record["game_id"])
    if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
        raise ValueError("unsafe game ID")
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with (root/(name+".json")).open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--out-dir",required=True);a=p.parse_args()
    freeze(json.loads(Path(a.input).read_text()),a.out_dir)
