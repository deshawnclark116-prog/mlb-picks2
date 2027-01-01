"""Second-pass identity gate: CI push receipts, position parity, explicit snap absence.
No canonical identity writes, no grade changes, no inferred participation or zeros.
"""
import argparse,collections,gzip,json,re,os,urllib.request
from pathlib import Path
from nfl_archived_identity_shadow import GAMES,REPO,rawfile,retry_get,records,csvrows,sha,utc,row_hash,club,compact,names

CHECKPOINTS={
 ("2026_16_GB_CHI","T24"):("694c395f055e4a0031648e162f0dfb6c2a08afe6",51628291362,159580989028),
 ("2026_16_BUF_DEN","T24"):("2399d670043ffa1c5d62794f57bbf4670795b934",51654970056,159669983819),
 ("2026_16_LA_SEA","T24"):("522e8f997c2b697b803bd8e0912a378f3911282d",51697189152,159809643446),
 ("2026_16_LA_SEA","T90"):("3c2f9eec76db041e385a72fa9b2933ed657434bb",51855077232,160316697293)
}
RULE="nfl_identity_gate_v2"
GROUPS={**{x:"RB" for x in ("RB","HB","FB","TB")},**{x:"DL" for x in ("DL","DE","DT","NT","DEFENSIVE LINE")},**{x:"LB" for x in ("LB","ILB","OLB","MLB")},**{x:"DB" for x in ("DB","CB","S","FS","SS","SAF","NB")},**{x:"OL" for x in ("OL","OT","OG","C","G","T","LT","RT","LG","RG")}}
def pos(x):
    x=str(x or "").strip().upper()
    return GROUPS.get(x,x if x in ("QB","WR","TE","K","P","LS") else None)
def position_groups(r):
    return {p for k in ("position","pos","position_group") if (p:=pos(r.get(k)))}
def log_receipt(raw,commit,kickoff):
    pattern=re.compile(r"^(\S+) checkpoint rc=0 "+re.escape(commit)+r" To https://github\.com/"+re.escape(REPO)+r"\s*$")
    lines=raw.decode("utf-8",errors="replace").splitlines()
    hits=[]
    for i,line in enumerate(lines[:-1]):
        m=pattern.match(line)
        if not m:continue
        if re.search(r"\.\."+commit[:7]+r"\s+HEAD -> nfl-shadow-state\s*$",lines[i+1]) and utc(m.group(1))<utc(kickoff):
            hits.append((m.group(1),line,lines[i+1]))
    if len(hits)!=1:raise ValueError("exact pregame CI successful-push evidence not unique")
    return {"ci_push_utc":hits[0][0],"ci_push_lines":list(hits[0][1:]),"log_sha256":sha(raw)}
def fetch_ci_log(job):
    # GitHub redirects job logs to a presigned storage URL. Never forward the
    # GitHub bearer token to storage; the URL itself authorizes that download.
    url=f"https://api.github.com/repos/{REPO}/actions/jobs/{job}/logs"
    req=urllib.request.Request(url,headers={"User-Agent":"PropEdge-Identity-Shadow","Accept":"application/vnd.github+json"})
    req.add_unredirected_header("Authorization","Bearer "+os.environ["GITHUB_TOKEN"])
    with urllib.request.urlopen(req,timeout=45) as response:
        raw=response.read(20_000_001)
    if len(raw)>20_000_000:raise ValueError("CI log too large")
    return raw

def checkpoint(game,horizon,arch,out):
    commit,run,job=CHECKPOINTS[(game,horizon)]
    raw=fetch_ci_log(job)
    proof=log_receipt(raw,commit,GAMES[game])
    proof.update(commit=commit,run_id=run,job_id=job)
    dispatch=rawfile(commit,"dispatch_ledger.jsonl")
    manifest=rawfile(commit,"cas/manifest.jsonl")
    ds=[d for d in records(dispatch) if d.get("game_id")==game and d.get("horizon")==horizon and d.get("state")=="DONE" and d.get("status")=="FORECAST_SUCCESS"]
    if len(ds)!=1:raise ValueError("dispatch not unique in exact CI checkpoint")
    d=ds[0]
    if not utc(d["retrieval_ts"])<=utc(d["cutoff"])<=utc(d["at"])<=utc(proof["ci_push_utc"])<utc(GAMES[game]):raise ValueError("snapshot/dispatch/push timing")
    if utc(d["kickoff"])!=utc(GAMES[game]):raise ValueError("kickoff mismatch")
    files={};hashes={}
    for name,required in [("players.csv",["gsis_id","pfr_id"]),("roster_weekly_2026.csv",["season","week","team","gsis_id","status"])]:
        ms=[m for m in records(manifest) if m.get("set_id")==d["snapshot_set_id"] and m.get("logical_name")==name]
        if len(ms)!=1:raise ValueError("checkpoint receipt not unique")
        m=ms[0];key=m["sha256"]
        if m.get("time_travel") or m["cutoff"]!=d["cutoff"] or utc(m["retrieval_ts"])>utc(d["cutoff"]):raise ValueError("snapshot receipt timing")
        b=(arch/(key+".csv")).read_bytes()
        if sha(b)!=key or len(b)!=int(m["bytes"]):raise ValueError("snapshot bytes mismatch")
        # Exact historical checkpoint contains the content-addressed manifest.
        pinned=json.loads(rawfile(commit,"durable_blobs/cas/"+key+"/manifest.json"))
        if pinned["sha256"]!=key or int(pinned["bytes"])!=len(b):raise ValueError("checkpoint blob manifest mismatch")
        files[name]=csvrows(b,required);hashes[name]=key
    proof.update(snapshot_set_id=d["snapshot_set_id"],cutoff_utc=d["cutoff"],retrieval_utc=d["retrieval_ts"],archive_sha256=hashes,dispatch_sha256=sha(dispatch),manifest_sha256=sha(manifest))
    (out/(game+"-"+horizon+"-proof.json")).write_text(json.dumps(proof,indent=2))
    return proof,files

def snap_bucket(o,pid,snaps):
    tm=club(o["team"]);opp=club(o.get("opp") or o.get("opponent"))
    event=[s for s in snaps if s["season"]=="2026" and s["week"]=="16" and {club(s["team"]),club(s["opponent"])}=={tm,opp}]
    team=[s for s in event if club(s["team"])==tm and club(s["opponent"])==opp]
    gameids={s.get("game_id") or s.get("pfr_game_id") for s in event}
    matches=[s for s in team if s["pfr_player_id"]==pid]
    info={"snap_event_rows":len(event),"snap_team_rows":len(team),"snap_match_count":len(matches),"snap_game_ids":sorted(str(x) for x in gameids)}
    if not team or len({club(s["team"]) for s in event})!=2:return dict(info,snap_status="SNAP_GAME_MISSING_OR_LAGGED")
    if len(gameids)!=1 or None in gameids or "" in gameids:return dict(info,snap_status="SNAP_EVENT_ID_AMBIGUOUS")
    if len(matches)>1:return dict(info,snap_status="SNAP_AMBIGUOUS_MULTI")
    if not matches:return dict(info,snap_status="SNAP_ABSENT_GAME_PRESENT_COMPLETENESS_UNPROVEN")
    s=matches[0];vals=[]
    for k in ("offense_snaps","defense_snaps","st_snaps"):
        try:
            v=float(s[k]);assert v>=0 and v.is_integer();vals.append(int(v))
        except (KeyError,ValueError,TypeError,AssertionError):return dict(info,snap_status="SNAP_COUNTS_MISSING_OR_INVALID")
    return dict(info,snap_status="SNAP_POSITIVE" if sum(vals)>0 else "SNAP_ZERO_REVIEW_NOT_DNP",snap_counts=vals)

def check_identity(o,candidate,files,snaps):
    pid=candidate.get("candidate_pfr_id");gid=candidate.get("candidate_gsis_id")
    if not gid or not pid:return {"identity_status":"NO_CANDIDATE_ID","snap_status":"NOT_TESTED"}
    rr=[r for r in files["roster_weekly_2026.csv"] if r["season"]=="2026" and r["week"]=="16" and club(r["team"])==club(o["team"]) and r["gsis_id"]==gid]
    pp=[r for r in files["players.csv"] if r["gsis_id"]==gid]
    # Retain suffix; compare exact ASCII-normalized aliases only; name variants are
    # never a substitute for exact team, week, explicitly compatible position.
    name=compact(o["player"]);roster_match=any(name in names(r) for r in rr)
    player_match=any(name in names(p) for p in pp)
    fp=pos(o.get("pos") or o.get("position"));rp=set().union(*(position_groups(r) for r in rr))
    e=dict(candidate_gsis_id=gid,candidate_pfr_id=pid,forecast_position_group=fp,archived_roster_position_groups=sorted(rp),roster_name_match=roster_match,players_name_match=player_match)
    e.update(snap_bucket(o,pid,snaps))
    if not rr or not pp or {p["pfr_id"] for p in pp if p["pfr_id"]}!={pid}:status="ARCHIVED_ID_REVALIDATION_FAILED"
    elif not roster_match or not player_match:status="DUAL_ARCHIVED_NAME_AGREEMENT_UNPROVEN"
    elif not fp or not rp:status="POSITION_MISSING"
    elif rp!={fp}:status="POSITION_CONFLICT_OR_AMBIGUOUS"
    else:status="TEAM_WEEK_NAME_POSITION_MATCH_CANDIDATE"
    return dict(e,identity_status=status)

def main():
    p=argparse.ArgumentParser();p.add_argument("--grades",type=Path,required=True);p.add_argument("--participation",type=Path,required=True);p.add_argument("--archive",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    prior=json.loads((a.archive/"report.json").read_text());targets={r["prediction_id"]:r for r in prior["rows"]}
    if len(targets)!=713:raise ValueError("target parity")
    raw=(a.participation/prior["snap_source_sha256"]).read_bytes()
    if sha(raw)!=prior["snap_source_sha256"]:raise ValueError("snap source mismatch")
    snaps=csvrows(gzip.decompress(raw),["season","week","team","opponent","pfr_player_id","offense_snaps","defense_snaps","st_snaps"])
    data={};errors={}
    for k in CHECKPOINTS:
        try:data[k]=checkpoint(*k,a.archive,a.out)
        except Exception as exc:errors["|".join(k)]=str(exc)
    rows=[]
    for g in records(a.grades.read_bytes()):
        c=targets.get(g["prediction_id"])
        if not c:continue
        o=g["original_prediction"];k=(g["game_id"],g["model_version"].split(":")[-1])
        r={"prediction_id":g["prediction_id"],"prediction_sha256":g["prediction_sha256"],"game_id":g["game_id"],"model_version":g["model_version"],"prior_diagnostic":c["diagnostic"],"prior_status":g["settlement_status"],"rule_version":RULE,"canonical_mapping_written":False}
        if row_hash(o)!=g["prediction_sha256"]:raise ValueError("original forecast hash mismatch")
        if k not in CHECKPOINTS:r.update(identity_status="NO_LINKED_ENGINE_SNAPSHOT",snap_status="NOT_TESTED")
        elif k not in data:r.update(identity_status="CI_TIMESTAMP_OR_ARCHIVE_PROOF_UNAVAILABLE",snap_status="NOT_TESTED")
        else:
            proof,files=data[k]
            if c.get("snapshot_set_id")!=proof["snapshot_set_id"] or c.get("archive_sha256")!=proof["archive_sha256"]:raise ValueError("prior candidate snapshot mismatch")
            r.update(check_identity(o,c,files,snaps));r.update(ci_push_utc=proof["ci_push_utc"],ci_checkpoint=proof["commit"],source_blob_sha256=proof["archive_sha256"],confidence_tier="SHADOW_CANDIDATE_ONLY")
        rows.append(r)
    if len(rows)!=713:raise ValueError("output row parity")
    def counts(seq,key):return dict(collections.Counter(r[key] for r in seq))
    missing=[r for r in rows if r["prior_diagnostic"]=="ARCHIVED_ID_NO_UNIQUE_SNAP_ROW"]
    positive=[r for r in rows if r["prior_diagnostic"]=="ARCHIVED_UNIQUE_ROSTER_ID_POSITIVE_SNAPS_CANDIDATE"]
    report=dict(shadow=True,production_writes=False,grade_changes=0,canonical_mappings_written=0,rule=RULE,rows=rows,target_rows=len(rows),ci_checkpoint_proofs=len(data),ci_checkpoint_errors=errors,identity_counts=counts(rows,"identity_status"),snap_counts=counts(rows,"snap_status"),prior_331_breakdown=counts(missing,"snap_status"),prior_376_identity_gate=counts(positive,"identity_status"),prior_376_snap=counts(positive,"snap_status"),qualified_positive_candidates=sum(r["identity_status"]=="TEAM_WEEK_NAME_POSITION_MATCH_CANDIDATE" and r["snap_status"]=="SNAP_POSITIVE" for r in rows),note="No complete-game absence classification without independent official snap/play completeness proof; no zero or DNP inferred.")
    (a.out/"report.json").write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!="rows"},indent=2))
    if errors:raise SystemExit(1)
if __name__=="__main__":main()
