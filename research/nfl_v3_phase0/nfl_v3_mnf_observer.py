"""One-game read-only observation. No model invocation, no fabricated odds.
Checks actual archived producer output on GitHub; archive commit is not model commit.
"""
import argparse,datetime as d,json,os,subprocess,time
from pathlib import Path
from nfl_v3_receipt import parse_observer, write_receipt
from nfl_v3_mnf_evidence import counts, pool_sidecar, official_capture

GAME="2026_15_NE_KC"; KICK="2026-12-22T01:15:00Z"
CUTOFFS={"T24":"2026-12-21T01:15:00Z","T90":"2026-12-21T23:45:00Z","T30":"2026-12-22T00:45:00Z","T10":"2026-12-22T01:05:00Z"}
def fetch(repo,branch,path):
    def gh(*args):
        return subprocess.run(["gh","api",*args],capture_output=True,check=True,timeout=45).stdout
    try:
        sha=json.loads(gh(f"repos/{repo}/git/ref/heads/{branch}"))["object"]["sha"]
        data=gh("-H","Accept: application/vnd.github.raw+json",f"repos/{repo}/contents/{path}?ref={sha}")
        return sha,data
    except (subprocess.SubprocessError,ValueError,KeyError) as e:
        print("Source unavailable:",branch,path,type(e).__name__,flush=True);return None,b""

def run(repo,root,horizon,runid):
    cutoff=d.datetime.fromisoformat(CUTOFFS[horizon].replace("Z","+00:00"))
    kick=d.datetime.fromisoformat(KICK.replace("Z","+00:00"))
    now=d.datetime.now(d.timezone.utc)
    if now<cutoff-d.timedelta(minutes=25) or now>kick+d.timedelta(hours=6):
        print("Outside bounded one-game observer window; no backfill.");return
    # Wait until 90 seconds before the nominal cutoff. No claim a late
    # scheduled runner was on time; actual clock in receipt controls validity.
    delay=(cutoff-d.timedelta(seconds=90)-now).total_seconds()
    if delay>0:time.sleep(min(delay,25*60))
    pools={}
    for model,branch,path in (("serving","main","docs/nfl_predictions.json"),
        ("v2_joint","nfl-shadow-state",f"forecasts/batches/2026_wk15_{'T24' if horizon=='T24' else 'T90'}_{GAME}.jsonl")):
        sha,raw=fetch(repo,branch,path)
        meta,rows=parse_observer(raw,model,GAME,KICK,CUTOFFS[horizon],runid,horizon,sha)
        print(write_receipt(root,meta,rows,raw),flush=True)
        pools[model]=counts(rows,model)|{"capture_archive_sha":sha,"source_horizon":meta.get("original_horizon"),"generated_at":meta.get("generated_at"),"observer_flags":meta.get("observer_flags")}
    pool_sidecar(root,horizon,runid,pools)
    official_capture(root,horizon,runid,cutoff)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--repo",required=True);p.add_argument("--root",required=True);p.add_argument("--horizon",choices=CUTOFFS,required=True);p.add_argument("--run-id",required=True)
    a=p.parse_args();run(a.repo,a.root,a.horizon,a.run_id)
