"""Research-only availability contract. No model calls, probabilities or odds."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import math

SOURCES = {
    "ACC": {
        "page": "https://theacc.com/sports/2025/12/29/availability-reporting-mbb.aspx",
        "embed": "https://app.hdintelligence.com/?conf=ACC&source=ACC&sport=Men%27s+Basketball&type=report",
        "statuses": ("available","probable","questionable","doubtful","out","game_time_decision"),
    },
    "BIG12": {
        "page": "https://big12sports.com/sports/2026/1/1/MBBreporting.aspx",
        "embed": "https://app.hdintelligence.com/?conf=B12&source=B12&sport=Men%27s+Basketball&type=report",
        "statuses": ("available","game_time_decision","out"),
    },
    "SEC": {
        "page": "https://www.secsports.com/mbbreports",
        "embed": "https://par.hdintelligence-app.com/?source=SECreportsMBB",
        "statuses": ("available","probable","questionable","doubtful","out","game_time_decision"),
    },
}
SCOPES = ("official_conference_report","nonconference","non_report_league","scope_unverified")
REPORT_STATES = ("submitted","not_submitted","no_report","fetch_failed","unparsed","not_applicable")

def utc(value):
    d=datetime.fromisoformat(str(value).replace("Z","+00:00"))
    if d.tzinfo is None:
        raise ValueError("naive timestamp")
    return d.astimezone(timezone.utc)

def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def key(event):
    """Immutable ESPN event identity; conference reports require separate crosswalk."""
    ids=tuple(str(event[k]).strip() for k in ("game_id","home_id","away_id"))
    if not all(x.isdigit() for x in ids) or ids[1]==ids[2]:
        raise ValueError("invalid event identity")
    return (*ids,utc(event["tip_utc"]),int(event["season"]))

def source_receipt(event, cutoff, raw, report, parent_receipt_sha256):
    """Validate normalized adapter output; raw documents must be archived separately.
    The adapter's verified match and submitted flag must be established outside this contract.
    An omitted athlete remains unknown, never implicitly available.
    """
    eid,home,away,tip,season=key(event)
    cutoff=utc(cutoff)
    if not cutoff < tip:
        raise ValueError("posttip cutoff")
    if len(parent_receipt_sha256)!=64 or any(c not in "0123456789abcdef" for c in parent_receipt_sha256):
        raise ValueError("parent hash invalid")
    retrieved,seen=utc(report["retrieved_utc"]),utc(report["first_seen_utc"])
    if not retrieved<=seen<=cutoff:
        raise ValueError("late or inverted receipt")
    published=report.get("published_utc")
    if published is not None and utc(published)>retrieved:
        raise ValueError("publication after retrieval")
    scope,state=report["scope"],report["state"]
    if scope not in SCOPES or state not in REPORT_STATES:
        raise ValueError("unknown scope or report state")
    rows=report.get("players",[])
    source=report.get("conference")
    team=str(report.get("team_id",""))
    if team not in (home,away):
        raise ValueError("team not in event")
    if not isinstance(raw,bytes):
        raise ValueError("raw document bytes required")
    if state=="submitted":
        if (scope!="official_conference_report" or event.get("conference_game") is not True
            or source!=event.get("conference") or source not in SOURCES):
            raise ValueError("unverified reporting scope")
        if report.get("source_url") not in (SOURCES[source]["page"],SOURCES[source]["embed"]):
            raise ValueError("unapproved source")
        if not raw or report.get("identity_verified") is not True or key(report["matched_event"])!=key(event):
            raise ValueError("unverified source/event match")
    elif rows:
        raise ValueError("non-submitted report cannot certify players")
    ids=set();normalized=[]
    for r in rows:
        pid=str(r["player_id"])
        if not pid.isdigit() or pid in ids or r.get("team_id")!=team or r.get("identity_verified") is not True:
            raise ValueError("duplicate or unverified player identity")
        statuses=SOURCES[source]["statuses"]
        if r["status"] not in statuses:
            raise ValueError("unsupported source-specific status")
        if r.get("season_out_explicit") is True and r["status"]!="out":
            raise ValueError("invalid season-out evidence")
        if r.get("season_return_explicit") is True and r["status"]!="available":
            raise ValueError("invalid release evidence")
        ids.add(pid)
        normalized.append({"player_id":pid,"team_id":team,"status":r["status"],
                           "season_out_explicit":r.get("season_out_explicit") is True,
                           "season_return_explicit":r.get("season_return_explicit") is True})
    out={"schema":"cbb_availability_observer_v0","research_only":True,
         "game_id":eid,"home_id":home,"away_id":away,"team_id":team,"season":season,
         "tip_utc":tip.isoformat(),"cutoff_utc":cutoff.isoformat(),
         "parent_receipt_sha256":parent_receipt_sha256,"scope":scope,"state":state,
         "conference":source,"source_url":report.get("source_url"),
         "retrieved_utc":retrieved.isoformat(),"first_seen_utc":seen.isoformat(),
         "published_utc":utc(published).isoformat() if published else None,
         "raw_sha256":sha256(raw).hexdigest(),"raw_bytes":len(raw),"players":sorted(normalized,key=lambda x:x["player_id"]),
         "consumed_by_frozen_model":False}
    out["receipt_sha256"]=digest(out)
    return out

def validate_receipt(receipt):
    if receipt.get("schema")!="cbb_availability_observer_v0" or receipt.get("research_only") is not True:
        raise ValueError("wrong receipt schema")
    if digest({k:v for k,v in receipt.items() if k!="receipt_sha256"})!=receipt["receipt_sha256"]:
        raise ValueError("receipt hash mismatch")

def observed_status(receipt,player_id):
    validate_receipt(receipt)
    if receipt["state"]!="submitted":
        return "unknown_report_"+receipt["state"]
    for p in receipt["players"]:
        if p["player_id"]==str(player_id):
            return p["status"]
    return "unknown_not_listed"

def season_out_locks(receipts, cutoff):
    """Only explicit season-out / explicit release, no inference from disappearance.
    Caller supplies the verified source receipts and exact season/team/athlete IDs.
    """
    cutoff=utc(cutoff)
    events={}
    for r in receipts:
        validate_receipt(r)
        if utc(r["first_seen_utc"])>cutoff or r["state"]!="submitted":
            continue
        for p in r["players"]:
            if not (p["season_out_explicit"] or p["season_return_explicit"]):
                continue
            k=(r["season"],r["team_id"],p["player_id"])
            t=utc(r["first_seen_utc"])
            value=p["season_out_explicit"]
            old=events.get(k)
            if old is not None and t==old[0] and old[1]!=value:
                raise ValueError("conflicting season-lock evidence")
            if old is None or t>old[0]:
                events[k]=(t,value,r["receipt_sha256"])
    return {k:v[2] for k,v in events.items() if v[1]}

def rotation_exposure(history, cutoff, team_id, player_id, season, window, half_life_days=None):
    """Weighted historical minutes per eligible team game, not a fitted impact.
    Only complete eligible game ledger rows with independently certified final
    first-seen before cutoff. Unknown coverage stays unknown, not zero minutes.
    """
    if not isinstance(window,int) or window<1:
        raise ValueError("invalid window")
    if half_life_days is not None and (not math.isfinite(half_life_days) or half_life_days<=0):
        raise ValueError("invalid half life")
    cutoff=utc(cutoff)
    if any(str(r["team_id"])!=str(team_id) or str(r["player_id"])!=str(player_id) or int(r["season"])!=int(season) for r in history):
        raise ValueError("mixed player/team/season")
    prior=[r for r in history if utc(r["game_tip_utc"])<cutoff]
    if len({str(r["game_id"]) for r in prior})!=len(prior):
        raise ValueError("duplicate game ledger row")
    ordered=sorted(prior,key=lambda r:utc(r["game_tip_utc"]),reverse=True)[:window]
    # Windows count team games, including gaps. Eligibility before arrival is
    # not an absence; unknown eligibility/box coverage stays explicit.
    def final_known(r):
        return r.get("final_verified") is True and r.get("final_first_seen_utc") is not None and utc(r["game_tip_utc"])<=utc(r["final_first_seen_utc"])<=cutoff
    known=[]
    for r in ordered:
        if not final_known(r) or r.get("eligible") is not True or r.get("minutes_verified") is not True:
            continue
        m=float(r["minutes"])
        if not math.isfinite(m) or m<0:
            raise ValueError("invalid minutes")
        # Convert actual minutes to regulation equivalent if team played OT.
        duration=float(r["duration_minutes"])
        if not math.isfinite(duration) or duration<40 or m>duration:
            raise ValueError("invalid game duration/minutes")
        m*=40/duration
        age=(cutoff-utc(r["game_tip_utc"])).total_seconds()/86400
        w=1.0 if half_life_days is None else 2**(-age/half_life_days)
        known.append((m,w,r))
    total_w=sum(w for _,w,_ in known)
    active_w=sum(w for m,w,_ in known if m>0)
    sum_wm=sum(m*w for m,w,_ in known)
    # No point adjustment; a confirmed OUT displacement diagnostic equals
    # observed weighted minutes per eligible team game, not per appearance.
    return {"window_requested":window,"team_games_in_window":len(ordered),
            "eligible_verified_games":len(known),"unknown_or_ineligible_games":len(ordered)-len(known),
            "played_games":sum(m>0 for m,_,_ in known),
            "weighted_played_fraction":active_w/total_w if total_w else None,
            "mean_minutes_when_played":sum_wm/active_w if active_w else None,
            "weighted_minutes_per_team_game":sum_wm/total_w if total_w else None,
            "out_displacement_minutes_proxy":sum_wm/total_w if total_w else None,
            "complete_window":len(known)==len(ordered)==window,
            "return_candidate":return_candidate([dict(r,minutes_verified=False) if not final_known(r) else r for r in ordered]),
            "half_life_days":half_life_days}

def return_candidate(rows):
    """Only a verified prior absence can trigger return candidate.
    No minutes restriction inference. For first game back, report status must
    be separately AVAILABLE and prior consecutive absence must be confirmed.
    """
    n=0
    for r in rows:
        if r.get("eligible") is not True or r.get("minutes_verified") is not True:
            return None
        if float(r["minutes"])>0:
            n+=1
            if n>1:
                return None
        elif r.get("confirmed_absence") is True:
            return "potential_first_game_back" if n==0 else "one_played_game_since_absence"
        else:
            return None
    return None
