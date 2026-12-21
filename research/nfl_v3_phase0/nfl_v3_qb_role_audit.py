"""Retrospective play-by-play opportunity-role evidence, not causal exit labels."""
import argparse,collections,csv,gzip,hashlib,json,statistics,urllib.request
from pathlib import Path
BASE="https://github.com/nflverse/nflverse-data/releases/download/"
FILES={"pbp_2025.csv.gz":"pbp/play_by_play_2025.csv.gz","injuries_2025.csv":"injuries/injuries_2025.csv","stats_player_week_2025.csv":"stats_player/stats_player_week_2025.csv"}
def main():
    p=argparse.ArgumentParser();p.add_argument("--input",required=True);p.add_argument("--manifest",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    rows=json.loads(Path(a.input).read_text());manifest=json.loads(Path(a.manifest).read_text())
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    cache=Path("/tmp/nfl-role-audit");cache.mkdir(exist_ok=True)
    hashes={}
    for f,path in FILES.items():
        q=cache/f
        if not q.exists():
            with urllib.request.urlopen(urllib.request.Request(BASE+path,headers={"User-Agent":"nfl-phase0-research"}),timeout=180) as res:q.write_bytes(res.read())
        hashes[f]=hashlib.sha256(q.read_bytes()).hexdigest()
    if any(hashes[f]!=manifest[f]["sha256"] for f in FILES):
        (out/"source_mismatch.json").write_text(json.dumps({"status":"SOURCE_SNAPSHOT_MISMATCH","hashes":hashes},indent=2));return
    qbplayers=collections.defaultdict(set)
    for r in csv.DictReader((cache/"stats_player_week_2025.csv").open()):
        if r.get("season_type")=="REG" and r.get("position")=="QB":qbplayers[(int(r["week"]),r["team"])].add(r["player_id"])
    injuries=collections.defaultdict(list)
    for r in csv.DictReader((cache/"injuries_2025.csv").open()):
        if r.get("game_type","REG")!="REG":continue
        try:k=(int(r["week"]),r.get("team"),r.get("gsis_id") or r.get("player_id"))
        except (ValueError,TypeError):continue
        injuries[k].append({f:r.get(f) for f in ("report_status","practice_status","report_primary_injury","report_secondary_injury","date_modified")})
    plays=collections.defaultdict(list);db=collections.Counter();attempts=collections.Counter()
    with gzip.open(cache/"pbp_2025.csv.gz","rt") as f:
        for r in csv.DictReader(f):
            if r["season_type"]!="REG" or not r["posteam"] or r["play_type"] not in ("pass","run") or r.get("two_point_attempt")=="1" or r.get("qb_kneel")=="1" or r.get("qb_spike")=="1":continue
            w,t=int(r["week"]),r["posteam"];k=(w,t);pid=r["passer_player_id"]
            if r["pass_attempt"]=="1" and r["sack"]!="1" and pid:attempts[(w,pid)]+=1
            if r["qb_dropback"]!="1":continue
            db[k]+=1
            if r.get("qb_scramble")=="1" and not pid:pid=r["rusher_player_id"]
            if pid not in qbplayers[k]:continue
            try:margin=float(r["score_differential"])
            except (ValueError,TypeError):margin=None
            try:quarter=int(float(r["qtr"]))
            except (ValueError,TypeError):quarter=None
            plays[k].append(dict(pid=pid,play_id=float(r["play_id"]),quarter=quarter,margin=margin))
    result=[]
    for r in rows:
        if r["s"]!=2025 or r.get("snap_share") is None or r["snap_share"]>=.95:continue
        k=(r["w"],r["team"]);pid=r["pid"];seq=sorted(plays[k],key=lambda p:p["play_id"]); own=[i for i,x in enumerate(seq) if x["pid"]==pid]; flags=injuries[(k[0],k[1],pid)]
        report_flag=any(str(x.get("report_status")).lower() in ("questionable","doubtful","out") for x in flags)
        agreement=db[k]==r["team_dropbacks"] and attempts[(k[0],pid)]==r["attempts"]
        first=seq[0]["pid"] if seq else None; after=next((x for x in seq[own[-1]+1:] if x["pid"]!=pid),None) if own else None
        if not agreement or not own:role="UNRESOLVED_RECONCILIATION"
        elif first!=pid:role="NONFIRST_QB_OPPORTUNITIES"
        elif any(seq[i]["pid"]!=pid for i in range(own[0],own[-1])):role="ALTERNATING_QB_OPPORTUNITIES"
        elif after and after["quarter"] is not None and after["quarter"]>=4 and after["margin"] is not None and abs(after["margin"])>=17:role="LATE_LARGE_MARGIN_REPLACEMENT_PROXY"
        elif after and report_flag:role="WEEKLY_REPORT_FLAG_REPLACEMENT_PROXY"
        elif after:role="OTHER_REPLACEMENT_CAUSE_UNKNOWN"
        else:role="NO_OBSERVED_QB_REPLACEMENT"
        result.append(dict(r,role_proxy=role,first_observed_qb_id=first,first_alternate_after_last=after,weekly_injury_report_flags=flags,report_flag=report_flag,pbp_denominator_reconciled=agreement))
    assert len(result)==124,len(result)
    groups=collections.defaultdict(list)
    for r in result:groups[r["role_proxy"]].append(r)
    summary={k:{"rows":len(v),"distinct_team_games":len({(r["w"],r["team"]) for r in v}),"mean_residual":statistics.mean(r["residual"] for r in v),"weekly_report_flag_rows":sum(r["report_flag"] for r in v)} for k,v in groups.items()}
    (out/"qb_role_audit.json").write_text(json.dumps({"status":"OBSERVATIONAL_PROXIES_ONLY","source_hashes":hashes,"rows":len(result),"distinct_team_games":len({(r["w"],r["team"]) for r in result}),"summary":summary,"limitations":"First QB opportunity is not verified starter. Weekly injury report is not exact as-of or proven cause. Late margin, alternating and relief are proxies. Benchings and acute exits require separate contemporaneous evidence."},indent=2)+"\n")
    (out/"qb_role_rows.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
