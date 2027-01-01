"""Exercise regular writer and versioned, immutable shadow fan-out, not production grading."""
import argparse,collections,hashlib,importlib.util,json,sys,tempfile,types
from datetime import datetime,timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from tennis_firstseen_production_backtest import grade,finalized_by_id,moment,GROUPING
RULE="tennis_regular_fanout_shadow_v1"
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def fixture():
    picks=[];boards={}
    for tour in ("atp","wta"):
        comp={"id":tour+"-1","date":"2027-01-01T02:00:00Z","status":{"type":{"state":"post","completed":True,"description":"Final"}},"competitors":[{"athlete":{"displayName":"Fixture Alpha","id":"1"},"winner":True,"linescores":[{"value":6,"winner":True},{"value":6,"winner":True}]},{"athlete":{"displayName":"Fixture Beta","id":"2"},"winner":False,"linescores":[{"value":3},{"value":4}]}]}
        boards[tour]={"events":[{"groupings":[{"grouping":{"displayName":GROUPING[tour]},"competitions":[comp]}]}]}
        for market,pick in [("moneyline","Fixture Alpha ML"),("set_betting","Fixture Alpha 2-0")]:
            picks.append({"tour":tour,"espn_date":"20270101","competition_id":comp["id"],"market":market,"pick":pick,"player1":"Fixture Alpha","player2":"Fixture Beta","model_prob":.67,"logged_at":"2027-01-01T01:00:00Z","start_time_utc":"2027-01-01T02:00:00Z"})
    return picks,boards

def legacy_probe(path):
    # Real unmodified writer. Only the provider call and filesystem paths are
    # replaced; actual grouping, market dispatch, and record output execute.
    picks,boards=fixture()
    stub=types.ModuleType("tennis_serving_builder_a")
    stub.SINGLES_GROUPING=GROUPING
    stub.fetch_espn_schedule=lambda tour,day:boards[tour]
    previous=sys.modules.get(stub.__name__);sys.modules[stub.__name__]=stub
    try:
        spec=importlib.util.spec_from_file_location("original_regular_writer",path)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as root:
            mod.LOG_DEFAULT=Path(root)/"picks.jsonl";mod.OUT_DEFAULT=Path(root)/"record.json"
            mod.LOG_DEFAULT.write_text("".join(json.dumps(p)+"\n" for p in picks))
            mod.main();rows=json.loads(mod.OUT_DEFAULT.read_text())["results"]
    finally:
        if previous is None:sys.modules.pop(stub.__name__,None)
        else:sys.modules[stub.__name__]=previous
    actual={(r["tour"],r["market"]) for r in rows};old={p["tour"]+"|"+p["market"]:("EMITTED" if (p["tour"],p["market"]) in actual else "DROPPED") for p in picks}
    new={}
    for p in picks:
        comp=finalized_by_id(boards[p["tour"]],p["tour"])[p["competition_id"]]
        outcome,reason=grade(p,comp)
        new[p["tour"]+"|"+p["market"]]="SHADOW_CANDIDATE" if outcome else reason
    return {"legacy_writer_sha256":sha(path.read_bytes()),"legacy":old,"proposed":new}
def archived_candidate(r):
    p=r["original"];ph=sha(canon(p))
    if ph!=r["original_sha256"]:raise ValueError("original forecast hash mismatch")
    key=[p.get("tour"),str(p.get("competition_id")),p.get("market")]
    if key!=r["prediction_id"]:raise ValueError("original forecast identity mismatch")
    if r.get("status")=="EXISTING_SINGLE_SOURCE_AUDIT":
        a=r["historical_audit_grade"]
        if [a.get("tour"),str(a.get("competition_id")),a.get("market")]!=key or any(a.get(k)!=p.get(k) for k in ("player1","player2","pick","model_prob","logged_at")) or a.get("scheduled_start_original")!=p.get("start_time_utc"):raise ValueError("archived audit/forecast mismatch")
        if p["market"]=="total_games" and a.get("line")!=p.get("line"):raise ValueError("historical totals line mismatch")
        start=moment(p["start_time_utc"]);logged=moment(p["logged_at"])
        if start is None or logged is None or logged>=start:raise ValueError("original temporal identity invalid")
        status="SINGLE_SOURCE_PROVISIONAL_CANDIDATE";outcome=a
    else:
        status="QUARANTINED";outcome=None
    e={"prediction_key":key,"prediction_sha256":ph,"fanout_rule_version":RULE,"status":status,"historical_legacy_comparison":r["legacy_comparison"],"retirement_policy_status":"NOT_ESTABLISHED" if r["status"]=="FINAL_INCOMPLETE_RETIREMENT_OR_WALKOVER" else "NOT_APPLICABLE_OR_UNVERIFIED","source_status":r["status"],"source_audit_sha256":sha(canon(outcome)) if outcome else None,"source_outcome":outcome,"canonical_grade_written":False,"pregame_timestamp_proof":"ORIGINAL_TIMESTAMP_ONLY_NOT_CI_PROVEN"}
    return {"event_id":sha(canon(e)),**e}
def append_events(path,events):
    prior={}
    if path.exists():
        for line in path.read_bytes().splitlines():
            r=json.loads(line);eid=r.pop("event_id")
            if sha(canon(r))!=eid or eid in prior:raise ValueError("prior event ledger integrity failure")
            prior[eid]=r
    unseen=[]
    for e in events:
        r=dict(e);eid=r.pop("event_id")
        if sha(canon(r))!=eid:raise ValueError("event identity invalid")
        if eid not in prior:unseen.append(e);prior[eid]=r
        elif prior[eid]!=r:raise ValueError("event collision")
    with path.open("ab") as f:
        for e in unseen:f.write(canon(e)+b"\n")
    return len(unseen)
def main():
    a=argparse.ArgumentParser();a.add_argument("--legacy",type=Path,required=True);a.add_argument("--rows",type=Path,required=True);a.add_argument("--out",type=Path,required=True);p=a.parse_args()
    p.out.mkdir(parents=True,exist_ok=False)
    probe=legacy_probe(p.legacy)
    rows=json.loads(p.rows.read_text());events=[archived_candidate(r) for r in rows]
    if len({tuple(e["prediction_key"]) for e in events})!=len(events):raise ValueError("duplicate forecast key")
    path=p.out/"shadow_fanout_events.jsonl";first=append_events(path,events);digest=sha(path.read_bytes());second=append_events(path,events)
    if second or sha(path.read_bytes())!=digest:raise ValueError("append idempotency failure")
    counts=collections.Counter(e["status"]+"|"+e["prediction_key"][0]+"|"+e["prediction_key"][2] for e in events)
    accepted=collections.Counter(e["historical_legacy_comparison"] for e in events if e["status"]=="SINGLE_SOURCE_PROVISIONAL_CANDIDATE")
    tz=datetime(2027,1,1,10,tzinfo=ZoneInfo("Australia/Perth"))
    report={"shadow":True,"production_writes":False,"rule":RULE,"probe":probe,"rows":len(rows),"first_append":first,"repeat_append":second,"event_ledger_sha256":digest,"status_counts":dict(counts),"candidate_cohort_counts":dict(accepted),"perth_fixture_utc":tz.astimezone(timezone.utc).isoformat(),"perth_fixture_et":tz.astimezone(ZoneInfo("America/New_York")).isoformat(),"canonical_mappings_written":0}
    (p.out/"report.json").write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=="__main__":main()
