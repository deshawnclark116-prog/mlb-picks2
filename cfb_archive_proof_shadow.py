"""Read-only proof of historical CFB candidate existence, not a canonical backfill.

Uses only exact rows and pinned historical Git ancestry. Never recreates a forecast.
"""
import argparse,collections,datetime,hashlib,json,os,urllib.parse,urllib.request
from pathlib import Path

REPO="deshawnclark116-prog/mlb-picks2"
BASE="1f7daf19cf7df4f6e6bf8914bf072ea9faca8cce"
LEDGER="docs/cfb_picks_log.jsonl"
QUALIFIED={"EXACT_FINAL_SCORE_AVAILABLE","EXACT_PLAYER_STAT_AVAILABLE"}
def sha(data):return hashlib.sha256(data).hexdigest()
def row_hash(row):return sha(json.dumps(row,sort_keys=True,separators=(",",":")).encode())
def utc(v):
    t=datetime.datetime.fromisoformat(v.replace("Z","+00:00"))
    if t.tzinfo is None:raise ValueError("timezone absent")
    return t.astimezone(datetime.timezone.utc)
def request(url,api=False):
    headers={"User-Agent":"PropEdge-CFB-Shadow"}
    if api:headers.update(Authorization="Bearer "+os.environ["GITHUB_TOKEN"],Accept="application/vnd.github+json")
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=40) as r:
        data=r.read(20_000_001)
    if len(data)>20_000_000:raise ValueError("archive bytes too large")
    return data

def main():
    p=argparse.ArgumentParser();p.add_argument("--diag",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    rows=json.loads((a.diag/"rows.json").read_text());cache={};seen={};result=[]
    for x in rows:
        if x["status"] not in QUALIFIED:continue
        o=x["original"];r={"raw_unmatched_index":x["raw_unmatched_index"],"prediction_sha256":x["prediction_sha256"],"game_id":o.get("game_id"),"source_diagnostic":x["status"]}
        try:
            if row_hash(o)!=x["prediction_sha256"]:raise ValueError("original row hash mismatch")
            raw=(a.diag/"raw"/(str(o["game_id"])+".json")).read_bytes()
            if sha(raw)!=x["source_sha256"]:raise ValueError("outcome bytes mismatch")
            comp=json.loads(raw)["header"]["competitions"][0]
            if str(comp["id"])!=str(o["game_id"]) or not comp["status"]["type"]["completed"]:raise ValueError("event identity/finality")
            cutoff=min(utc(o["kickoff_utc"]),utc(comp["date"]))
            if utc(o["logged_at"])>=cutoff:raise ValueError("logged_at not pregame")
            until=(cutoff-datetime.timedelta(seconds=1)).isoformat()
            if until not in cache:
                query=urllib.parse.urlencode({"sha":BASE,"path":LEDGER,"until":until,"per_page":1})
                data=request(f"https://api.github.com/repos/{REPO}/commits?{query}",True)
                (a.out/("lookup-"+sha(data)+".json")).write_bytes(data)
                commits=json.loads(data)
                if not commits:cache[until]=None
                else:
                    commit=commits[0];cs=commit["sha"];ct=commit["commit"]["committer"]["date"]
                    if utc(ct)>=cutoff:raise ValueError("commit not before cutoff")
                    if cs not in seen:
                        blob=request(f"https://raw.githubusercontent.com/{REPO}/{cs}/{LEDGER}")
                        (a.out/(cs+"-ledger.jsonl")).write_bytes(blob)
                        seen[cs]=(sha(blob),{row_hash(json.loads(line)) for line in blob.splitlines() if line.strip()})
                    cache[until]=(cs,ct,*seen[cs])
            found=cache[until]
            if found is None:r["status"]="NO_PREGAME_ARCHIVE"
            else:
                cs,ct,hs,hashes=found
                r.update(commit=cs,commit_time_utc=ct,ledger_sha256=hs,conservative_cutoff_utc=cutoff.isoformat())
                r["status"]="EXACT_ARCHIVED_PREGAME_ROW" if x["prediction_sha256"] in hashes else "ROW_NOT_IN_LATEST_PREGAME_ARCHIVE"
        except Exception as e:r.update(status="PROOF_OR_SOURCE_ERROR",detail=str(e))
        result.append(r)
    report={"shadow":True,"production_writes":False,"pinned_ancestry":BASE,"candidate_rows":len(result),"status_counts":dict(collections.Counter(r["status"] for r in result)),"canonical_membership":"NOT_ESTABLISHED","independent_outcome_quorum":"NOT_ESTABLISHED","rows":result}
    (a.out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},indent=2))
if __name__=="__main__":main()
