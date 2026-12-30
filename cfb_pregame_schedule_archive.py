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

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("docs/cfb_pregame_schedule_archive"));a=p.parse_args()
    now=datetime.now(timezone.utc)
    n=0
    for d in [now.date(),(now+timedelta(days=1)).date()]:
        url=BASE+"?"+urllib.parse.urlencode({"dates":d.strftime("%Y%m%d"),"groups":80,"limit":300})
        req=urllib.request.Request(url,headers={"User-Agent":"PropEdgePregameScheduleArchive/1.0"})
        with urllib.request.urlopen(req,timeout=30) as resp: payload=json.load(resp)
        received=datetime.now(timezone.utc)
        n+=preserve(capture(payload,received,url),a.out)
    print(f"CFB verified pregame schedule observations saved: {n}; not predictions or complete model input snapshots")
if __name__=="__main__":main()
