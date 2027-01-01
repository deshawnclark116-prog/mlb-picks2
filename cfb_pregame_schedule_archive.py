"""Capture immutable ESPN FBS pregame schedule input receipts independently
of regular-season model training, projections, and the grading ledger.
This captures source schedule/event inputs only, not complete model inputs.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request

BASE="https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard"
def utc(s):
    try:
        dt=datetime.fromisoformat(s.replace("Z","+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo else None
    except (AttributeError,ValueError,TypeError):
        return None

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()
def capture(payload, received_at, source_url):
    if not isinstance(payload.get("events"),list):
        raise ValueError("Invalid scoreboard response; no false empty receipt")
    receipts=[]
    for event in payload["events"]:
        for c in event.get("competitions",[]):
            state=c.get("status",{}).get("type",{})
            start=utc(c.get("date"))
            if state.get("state")!="pre" or state.get("completed") is not False or start is None or not received_at < start:
                continue
            eid=str(event.get("id") or "")
            cid=str(c.get("id") or "")
            teams=c.get("competitors",[])
            if not eid or not cid or len(teams)!=2 or {x.get("homeAway") for x in teams}!={"home","away"}:
                continue
            if any(not (x.get("team") or {}).get("id") for x in teams):
                continue
            receipts.append({"schema":"CFB_PREGAME_SCHEDULE_INPUT_V1","event_id":eid,
                "competition_id":cid,"captured_at_utc":received_at.isoformat(),
                "original_scheduled_kickoff_utc":start.isoformat(),
                "source_url":source_url,"event_sha256":hashlib.sha256(canonical(event)).hexdigest(),
                "source_event":event,"not_a_model_prediction":True})
    return receipts

def preserve(receipts,dest):
    dest.mkdir(parents=True,exist_ok=True)
    n=0
    for r in receipts:
        if not (r["event_id"].isdigit() and r["competition_id"].isdigit()):
            raise ValueError("unexpected event identity")
        # Each immutable observation is keyed by its capture time and source
        # hash; never replace an observation, even if schedule changes.
        stamp=r["captured_at_utc"].replace(":","").replace("+","p")
        name=f'{r["event_id"]}-{r["competition_id"]}-{stamp}-{r["event_sha256"][:12]}.json'
        fp=dest/name
        content=canonical(r)+b"\n"
        try:
            with fp.open("xb") as f:f.write(content)
            n+=1
        except FileExistsError:
            if fp.read_bytes()!=content:raise ValueError("immutable receipt collision")
    return n

def schedule_revisions(archive,dest):
    # Exact event/competition only. Never infer replacements from team names.
    groups={}
    for f in sorted(archive.glob("*.json")):
        raw=f.read_bytes();r=json.loads(raw)
        if r.get("schema")!="CFB_PREGAME_SCHEDULE_INPUT_V1":raise ValueError("invalid source receipt")
        if hashlib.sha256(canonical(r["source_event"])).hexdigest()!=r["event_sha256"]:raise ValueError("source hash mismatch")
        matches=[c for c in r["source_event"]["competitions"] if str(c["id"])==r["competition_id"]]
        if len(matches)!=1:raise ValueError("competition mismatch")
        teams={x["homeAway"]:str(x["team"]["id"]) for x in matches[0]["competitors"]}
        key=(r["event_id"],r["competition_id"])
        groups.setdefault(key,[]).append((r,hashlib.sha256(raw).hexdigest(),teams))
    dest.mkdir(parents=True,exist_ok=True);saved=[]
    for (eid,cid),rs in groups.items():
        rs.sort(key=lambda x:utc(x[0]["captured_at_utc"]))
        for (old,oldsha,ot),(new,newsha,nt) in zip(rs,rs[1:]):
            if ot!=nt:raise ValueError("stable event team identity changed")
            before=old["original_scheduled_kickoff_utc"];after=new["original_scheduled_kickoff_utc"]
            if before==after:continue
            observed=utc(new["captured_at_utc"])
            if observed is None or utc(after) is None or observed>=utc(after):raise ValueError("invalid revision capture")
            doc={"schema":"CFB_SCHEDULE_REVISION_V1","event_id":eid,"competition_id":cid,"old_scheduled_kickoff_utc":before,"revised_scheduled_kickoff_utc":after,
                 "observed_at_utc":new["captured_at_utc"],"old_receipt_sha256":oldsha,"new_receipt_sha256":newsha,
                 "old_event_sha256":old["event_sha256"],"new_event_sha256":new["event_sha256"],"source_url":new["source_url"],
                 "not_a_prediction":True,"requires_new_pregame_model_snapshot":True,"do_not_grade_at_old_kickoff":True}
            fp=dest/(eid+"-"+cid+"-"+oldsha[:12]+"-"+newsha[:12]+".json");data=canonical(doc)+b"\\n"
            try:
                with fp.open("xb") as f:f.write(data)
                saved.append(doc)
            except FileExistsError:
                if fp.read_bytes()!=data:raise ValueError("immutable revision collision")
    return saved

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("docs/cfb_pregame_schedule_archive"));p.add_argument("--revisions",type=Path,default=Path("docs/cfb_pregame_schedule_revisions"));a=p.parse_args()
    now=datetime.now(timezone.utc)
    n=0
    for d in [now.date(),(now+timedelta(days=1)).date()]:
        url=BASE+"?"+urllib.parse.urlencode({"dates":d.strftime("%Y%m%d"),"groups":80,"limit":300})
        req=urllib.request.Request(url,headers={"User-Agent":"PropEdgePregameScheduleArchive/1.0"})
        with urllib.request.urlopen(req,timeout=30) as resp: payload=json.load(resp)
        received=datetime.now(timezone.utc)
        n+=preserve(capture(payload,received,url),a.out)
    revised=schedule_revisions(a.out,a.revisions)
    print("CFB_SCHEDULE_REVISIONS",json.dumps(revised,sort_keys=True))
    print(f"CFB verified pregame schedule observations saved: {n}; not predictions or complete model input snapshots")
if __name__=="__main__":main()
