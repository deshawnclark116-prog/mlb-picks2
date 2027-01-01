"""Git-backed, hash-chained watchdog journal prototype: no email or prod writes.
Persist with a compare-and-swap Git blob SHA. Rebuild SQLite on any runner.
Only synthetic shadow events accepted until authorized production rollout.
"""
import hashlib,json,tempfile
from pathlib import Path
from settlement_watchdog_state import BreakerStore
from settlement_quality_gate import utc
GENESIS="0"*64
def stable(v):return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def digest(v):return hashlib.sha256(stable(v)).hexdigest()
def verify(raw):
    before=GENESIS;seen={};rows=[]
    for index,line in enumerate(raw.splitlines()):
        r=json.loads(line);e=r["observation"]
        if r["seq"]!=index or r["previous_sha256"]!=before or r["sha256"]!=digest({k:v for k,v in r.items() if k!="sha256"}):raise ValueError("journal integrity failure")
        k=(e["provider"],e["observation_id"])
        if k in seen:raise ValueError("duplicate journal observation")
        if not e["provider"].startswith("SYNTHETIC_") or e["status"] not in ("CONTRACT_ERROR","SUCCESS","TRANSIENT"):raise ValueError("non-shadow or invalid observation")
        utc(e["observed_at"]);before=r["sha256"];seen[k]=e;rows.append(r)
    return rows,seen
def append(raw,event):
    rows,seen=verify(raw);k=(event["provider"],event["observation_id"])
    if k in seen:
        if seen[k]!=event:raise ValueError("conflicting observation ID")
        return raw
    r={"seq":len(rows),"previous_sha256":rows[-1]["sha256"] if rows else GENESIS,"observation":event}
    r["sha256"]=digest(r);new=raw+stable(r).decode()+"\n"
    replay(new) # validate state machine before allowing persistence
    return new
def replay(raw):
    rows,_=verify(raw)
    with tempfile.TemporaryDirectory() as root:
        s=BreakerStore(Path(root)/"state.sqlite")
        for r in rows:
            e=r["observation"]
            s.observe(e["provider"],e["observation_id"],e["observed_at"],contract_error=e["status"]=="CONTRACT_ERROR",success=e["status"]=="SUCCESS")
        breakers=s.db.execute("SELECT provider,streak,opened_at,last_observed FROM breaker ORDER BY provider").fetchall()
        pending=s.pending();s.close()
    return {"journal_rows":len(rows),"head_sha256":rows[-1]["sha256"] if rows else GENESIS,"breakers":breakers,"pending":pending,"production_writes":False,"delivery_verified":False}
