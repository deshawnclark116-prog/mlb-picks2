"""Build discovery manifest from immutable CBB receipts and reviewed team source registry.
Known source team IDs are exact joins; uncovered teams remain explicit.
"""
import argparse,json
from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo
from urllib.parse import urlsplit
from cbb_human_x_discovery import dt

def build(receipts, prior_manifest, asof, local_date=None):
    registry={}
    for row in prior_manifest:
        key=row["team_id"]
        if key not in registry or len(row["source_urls"])>len(registry[key]["source_urls"]):registry[key]=row
    out=[]
    for r in receipts:
        if dt(r["seen"])>asof or dt(r["tip"])<=asof or r.get("g") is not None:continue
        if max(r["p"],1-r["p"])>=.8:continue
        if local_date and dt(r["tip"]).astimezone(ZoneInfo("America/New_York")).date().isoformat()!=local_date: continue
        for side,name in (("h","home"),("a","away")):
            team_id=r[side];source=registry.get(team_id,{})
            urls=[]
            for u in source.get("source_urls",[]):
                p=urlsplit(u);root=f"{p.scheme}://{p.netloc}/sports/mens-basketball"
                if root not in urls:urls.append(root)
            out.append(dict(game_id=r["id"],side=side,team_id=team_id,team=r[name],tip=r["tip"],receipt_sha=r["sha"],
                source_urls=urls,verified_accounts=source.get("verified_accounts",[]),
                notes=None if urls else "No reviewed official source for exact team ID"))
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--registry",type=Path,required=True);p.add_argument("--output",type=Path,required=True);p.add_argument("--date");p.add_argument("--asof")
    a=p.parse_args();at=dt(a.asof) if a.asof else datetime.now(timezone.utc)
    rows=[json.loads(l) for l in a.archive.read_text().splitlines()]
    result=build(rows,json.loads(a.registry.read_text())["teams"],at,a.date)
    a.output.write_text(json.dumps(dict(schema=1,scope="current pretip competitive receipts",built_at=at.isoformat(),teams=result),indent=2))
    print(json.dumps(dict(games=len(result)//2,teams=len(result),source_mapped=sum(bool(r["source_urls"]) for r in result),source_missing=sum(not r["source_urls"] for r in result))))
