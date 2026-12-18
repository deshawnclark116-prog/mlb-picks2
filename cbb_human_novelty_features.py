"""Prospective research features only: event novelty and unresolved exposure.
No fabricated probability effect, no default assumption that uncovered teams are healthy.
"""
from collections import defaultdict
import math
from cbb_human_intelligence import dt

ALREADY_VISIBLE={"absence_already_visible_in_recent_boxes","observed_minutes_increase_already_in_boxes","return_already_visible_in_recent_boxes"}
def features(audit):
    sides=defaultdict(list)
    keys=set()
    for e in audit["events"]:
        key=(e["game_id"],e["team_id"],e["athlete_id"] or e["player"].casefold())
        if key in keys:raise ValueError("Duplicate player evidence: reconcile before aggregation")
        keys.add(key);sides[(e["game_id"],e["side"])].append(e)
    out=[]
    for (gid,side),events in sorted(sides.items()):
        if len({e["receipt_sha"] for e in events})!=1:raise ValueError("Receipt conflict")
        confirmed=0.;uncertain=0.;unknown=0;resolved=0
        for e in events:
            state=e["classification"];entry=e["receipt_top_six_entry"]
            if entry:
                share=float(entry[2])
                if not math.isfinite(share) or not 0<=share<=1:raise ValueError("Invalid observed sample share")
            else:share=None
            if state=="active_receipt_exposure_now_out":
                if share is None:raise ValueError("Novel absence requires receipt exposure")
                confirmed+=share
            elif state=="unresolved_no_adjustment":
                if share is None:unknown+=1
                else:uncertain+=share
            elif state=="role_change_not_resolved_by_minutes":resolved+=1
        if confirmed+uncertain>1.0001:raise ValueError("Impossible team share")
        out.append(dict(game_id=gid,side=side,receipt_sha=events[0]["receipt_sha"],
            latest_reviewed_at=max((e["reviewed_at"] for e in events),key=dt),reviewed_events=len(events),
            previously_visible_events=sum(e["classification"] in ALREADY_VISIBLE for e in events),
            known_receipt_rotation_share_confirmed_out=round(confirmed,4),
            known_receipt_rotation_share_uncertain=round(uncertain,4),
            uncertain_events_without_top_six_share=unknown,
            role_events_not_resolved_by_minutes=resolved,
            completeness="partial_review_not_full_roster",probability_adjustment=None))
    return out

if __name__=="__main__":
    import argparse,json
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument("audit",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    from datetime import datetime,timezone
    result=dict(feature_generated_at=datetime.now(timezone.utc).isoformat(),scope="research only; not a prediction",teams=features(json.loads(a.audit.read_text())));a.output.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
