"""Read-only archival NFL player-ID bridge. Never settles or infers zero/DNP."""
import argparse,base64,csv,gzip,io,json,collections,datetime,time,urllib.error,urllib.parse
from pathlib import Path
from cfb_archive_proof_shadow import REPO,request,sha,utc,row_hash
from settlement_live_participation import compact,club

STATE="83dc67983f1fd39809d5b64126b6be45fb27f382"
GAMES={"2026_16_GB_CHI":"2026-12-25T18:00:00Z","2026_16_BUF_DEN":"2026-12-25T21:30:00Z","2026_16_LA_SEA":"2026-12-26T01:15:00Z"}
HORIZONS={"2026_16_GB_CHI":{"T24"},"2026_16_BUF_DEN":{"T24"},"2026_16_LA_SEA":{"T24","T90"}}
TARGETS={"UNIQUE_NAME_SNAP_CANDIDATE_NEEDS_ARCHIVED_ID","NO_SNAP_MATCH_NOT_DNP","AWAITING_SNAP_SOURCE_FOR_GAME"}
NAMES=("full_name","player_name","display_name","football_name","name")
def records(raw):return [json.loads(x) for x in raw.splitlines() if x.strip()]
def csvrows(raw,required):
    rows=list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    if not rows or not set(required)<=set(rows[0]):raise ValueError("required CSV columns missing")
    return rows
def names(r):
    return {compact(v) for v in [*(r.get(k) for k in NAMES), " ".join([r.get("first_name") or "",r.get("last_name") or ""])] if v and compact(v)}
TREE_CACHE={}
def retry_get(url,api=False):
    for attempt in range(3):
        try:return request(url,api)
        except (urllib.error.HTTPError,urllib.error.URLError) as exc:
            if isinstance(exc,urllib.error.HTTPError) and exc.code not in (429,500,502,503,504):raise
            if attempt==2:raise
            time.sleep(2**attempt)
def rawfile(commit,path):
    # Binary CAS chunks may be unavailable through the raw CDN. Resolve the
    # exact pinned Git tree and Git blob, never a moving branch or new data.
    if not path.endswith(".gz"):
        try:return retry_get(f"https://raw.githubusercontent.com/{REPO}/{commit}/{path}")
        except (urllib.error.HTTPError,urllib.error.URLError):pass
    if commit not in TREE_CACHE:
        tree=json.loads(retry_get(f"https://api.github.com/repos/{REPO}/git/trees/{commit}?recursive=1",True))
        if tree.get("truncated"):raise ValueError("historical Git tree truncated")
        TREE_CACHE[commit]={e["path"]:e["sha"] for e in tree["tree"] if e["type"]=="blob"}
    blobsha=TREE_CACHE[commit].get(path)
    if not blobsha:raise ValueError("file absent from pinned tree: "+path)
    data=json.loads(retry_get(f"https://api.github.com/repos/{REPO}/git/blobs/{blobsha}",True))
    if data["encoding"]!="base64" or data["sha"]!=blobsha:raise ValueError("Git blob receipt mismatch")
    raw=base64.b64decode(data["content"])
    if len(raw)!=data["size"]:raise ValueError("Git blob byte size mismatch")
    return raw
def archived_blob(commit,receipt,out):
    key=receipt["sha256"];path=f"durable_blobs/cas/{key}"
    manifest=json.loads(rawfile(commit,path+"/manifest.json"))
    if manifest["sha256"]!=key:raise ValueError("manifest hash mismatch")
    raw=b""
    for c in manifest["chunks"]:
        if "/" in c["name"] or ".." in c["name"]:raise ValueError("unsafe chunk path")
        chunk=rawfile(commit,path+"/"+c["name"])
        if sha(chunk)!=c["sha256"]:raise ValueError("chunk hash mismatch")
        raw+=gzip.decompress(chunk)
    if sha(raw)!=key or len(raw)!=int(receipt["bytes"]) or len(raw)!=int(manifest["bytes"]):raise ValueError("archive byte verification failed")
    (out/(key+".csv")).write_bytes(raw)
    return raw

def snapshots(game,out):
    kickoff=utc(GAMES[game])
    query=urllib.parse.urlencode({"sha":STATE,"path":"dispatch_ledger.jsonl","until":(kickoff-datetime.timedelta(seconds=1)).isoformat(),"per_page":1})
    raw=retry_get(f"https://api.github.com/repos/{REPO}/commits?{query}",True)
    (out/(game+"-commit-proof.json")).write_bytes(raw)
    commits=json.loads(raw)
    if not commits:raise ValueError("no pregame dispatch commit")
    commit=commits[0]["sha"];ct=commits[0]["commit"]["committer"]["date"]
    if utc(ct)>=kickoff:raise ValueError("dispatch commit after kickoff")
    dispatch=rawfile(commit,"dispatch_ledger.jsonl");manifest=rawfile(commit,"cas/manifest.jsonl")
    (out/(game+"-dispatch.jsonl")).write_bytes(dispatch);(out/(game+"-manifest.jsonl")).write_bytes(manifest)
    result={}
    for horizon in HORIZONS[game]:
        ds=[d for d in records(dispatch) if d.get("game_id")==game and d.get("horizon")==horizon and d.get("state")=="DONE" and d.get("status")=="FORECAST_SUCCESS"]
        if len(ds)!=1:raise ValueError("dispatch not unique")
        d=ds[0]
        if not utc(d["retrieval_ts"])<=utc(d["cutoff"])<utc(d["at"])<kickoff or utc(d["kickoff"])!=kickoff:raise ValueError("dispatch timestamps")
        files={}
        for name,required in [("players.csv",["gsis_id","pfr_id"]),("roster_weekly_2026.csv",["season","week","team","gsis_id","status"])]:
            matches=[m for m in records(manifest) if m.get("set_id")==d["snapshot_set_id"] and m.get("logical_name")==name]
            if len(matches)!=1:raise ValueError("archive receipt not unique")
            m=matches[0]
            if m["time_travel"] or m["cutoff"]!=d["cutoff"] or utc(m["retrieval_ts"])>utc(d["cutoff"]):raise ValueError("archive timestamp")
            files[name]=(csvrows(archived_blob(commit,m,out),required),m["sha256"])
        result[horizon]=(d,commit,ct,files)
    return result

def identity(o,players,roster,snaps):
    tm=club(o["team"]);opp=club(o.get("opp") or o.get("opponent"));name=compact(o["player"])
    pindex=collections.defaultdict(list)
    for p in players:
        if p["gsis_id"]:pindex[p["gsis_id"]].append(p)
    matches=collections.defaultdict(set)
    for r in roster:
        if r["season"]!="2026" or r["week"]!="16" or club(r["team"])!=tm or not r["gsis_id"]:continue
        gid=r["gsis_id"]
        if name in names(r) or any(name in names(p) for p in pindex[gid]):matches[gid].add(r["status"])
    if len(matches)!=1:return {"diagnostic":"ARCHIVED_ROSTER_NAME_AMBIGUOUS" if matches else "NO_ARCHIVED_ROSTER_NAME_MATCH"}
    gid=next(iter(matches));pfr={p["pfr_id"] for p in pindex[gid] if p["pfr_id"]}
    e={"candidate_gsis_id":gid,"roster_statuses":sorted(matches[gid])}
    if len(pfr)!=1:return dict(e,diagnostic="NO_UNIQUE_ARCHIVED_PFR_ID")
    pid=next(iter(pfr));e["candidate_pfr_id"]=pid
    if any(p["pfr_id"]==pid and p["gsis_id"] not in (gid,"") for p in players):return dict(e,diagnostic="ARCHIVED_PFR_ID_COLLISION")
    exact=[s for s in snaps if s["season"]=="2026" and s["week"]=="16" and club(s["team"])==tm and club(s["opponent"])==opp and s["pfr_player_id"]==pid]
    if len(exact)!=1:return dict(e,diagnostic="ARCHIVED_ID_NO_UNIQUE_SNAP_ROW")
    s=exact[0];e["snap_evidence"]={k:s.get(k) for k in ("pfr_game_id","game_id","offense_snaps","defense_snaps","st_snaps")}
    if any(s[k]=="" for k in ("offense_snaps","defense_snaps","st_snaps")):return dict(e,diagnostic="SNAP_COUNTS_MISSING")
    count=sum(int(float(s[k])) for k in ("offense_snaps","defense_snaps","st_snaps"))
    return dict(e,diagnostic="ARCHIVED_UNIQUE_ROSTER_ID_POSITIVE_SNAPS_CANDIDATE" if count>0 else "ARCHIVED_ID_ZERO_SNAPS_REVIEW_NOT_DNP")

def main():
    p=argparse.ArgumentParser();p.add_argument("--grades",type=Path,required=True);p.add_argument("--participation",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    prev=json.loads((a.participation/"report.json").read_text())["nfl"]["rows"]
    targets={r["prediction_id"]:r for r in prev if r["status"] in TARGETS}
    receipts=json.loads((a.participation/"receipts.json").read_text())
    ss=[r for r in receipts if r.get("sha256") and r["url"].endswith("snap_counts_2026.csv.gz")]
    if len(ss)!=1:raise ValueError("snap receipt not unique")
    compressed=(a.participation/ss[0]["sha256"]).read_bytes()
    if sha(compressed)!=ss[0]["sha256"]:raise ValueError("snap receipt mismatch")
    snaps=csvrows(gzip.decompress(compressed),["season","week","team","opponent","pfr_player_id","offense_snaps","defense_snaps","st_snaps"])
    arch={};errors={}
    for game in GAMES:
        try:arch[game]=snapshots(game,a.out)
        except Exception as e:errors[game]=str(e)
    result=[]
    for row in records(a.grades.read_bytes()):
        if row["prediction_id"] not in targets:continue
        o=row["original_prediction"];game=row["game_id"];horizon=row["model_version"].split(":")[-1]
        info={"prediction_id":row["prediction_id"],"game_id":game,"model_version":row["model_version"],"prior_diagnostic":targets[row["prediction_id"]]["status"],"prior_status":row["settlement_status"]}
        try:
            if row_hash(o)!=row["prediction_sha256"]:raise ValueError("forecast hash mismatch")
            if not row["model_version"].startswith("NEW_ENGINE:"):info["diagnostic"]="NO_LINKED_ENGINE_SNAPSHOT"
            elif game not in arch or horizon not in arch[game]:info["diagnostic"]="ARCHIVE_PROOF_UNAVAILABLE"
            else:
                d,commit,ct,files=arch[game][horizon]
                if {club(o["team"]),club(o.get("opp"))}!=set(game.split("_")[-2:]):raise ValueError("forecast teams mismatch")
                if utc(row["pregame_receipt"]["commit_time_utc"])>=utc(GAMES[game]):raise ValueError("forecast receipt not pregame")
                info.update(identity(o,files["players.csv"][0],files["roster_weekly_2026.csv"][0],snaps))
                info.update(snapshot_set_id=d["snapshot_set_id"],archive_commit=commit,archive_commit_utc=ct,archive_sha256={k:v[1] for k,v in files.items()})
        except Exception as e:info.update(diagnostic="ROW_PROOF_ERROR",error=str(e))
        result.append(info)
    if len(result)!=len(targets):raise ValueError("target count mismatch")
    report={"shadow":True,"production_writes":False,"grade_changes":0,"snap_source_sha256":ss[0]["sha256"],"archive_errors":errors,"target_rows":len(result),"counts":dict(collections.Counter(r["diagnostic"] for r in result)),"by_prior":dict(collections.Counter(r["prior_status"]+"|"+r["diagnostic"] for r in result)),"rows":result}
    (a.out/"report.json").write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!="rows"},indent=2))
    if errors:raise SystemExit(1)
if __name__=="__main__":main()
