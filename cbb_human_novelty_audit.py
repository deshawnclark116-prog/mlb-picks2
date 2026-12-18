"""Research diagnostic: compare reviewed player news with pre-receipt rotations.
No probability changes. Retrospectively retrieved boxes have no publication timestamps;
the prior complete UTC day is excluded to reduce leakage. Missing data is unknown.
"""
import argparse, json, re, unicodedata, math
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from cbb_human_intelligence import dt, https

def ident(x):
    return re.sub(r"\.0$", "", str(x))
def namekey(x):
    return "".join(c for c in unicodedata.normalize("NFKD",str(x).casefold()) if c.isalnum())
def canonical_receipt(r,e):
    if (r["sha"]!=e["receipt_sha"] or ident(r[e["side"]])!=e["team_id"] or
        not dt(r["seen"])<=dt(e["reviewed_at"])<dt(r["tip"]) or not https(e["source_url"])):
        raise ValueError("Evidence receipt, team, or time mismatch")
    if e["status"] not in {"confirmed_out","not_yet_eligible","uncertain","established_return","observed_role_change"}:
        raise ValueError("Unrecognized reviewed event")
    if not e["player"].strip(): raise ValueError("Player required")
def classify(status,recent,older,receipt_entry):
    if status=="uncertain": return "unresolved_no_adjustment"
    if status=="not_yet_eligible":
        return "receipt_roster_conflict" if receipt_entry and receipt_entry[1]>0 else "future_addition_not_todays_rotation"
    if recent is None or len(recent)<3: return "insufficient_rotation_history"
    if status=="confirmed_out":
        if receipt_entry and receipt_entry[1]>0: return "active_receipt_exposure_now_out"
        if all(m==0 for m in recent): return "absence_already_visible_in_recent_boxes"
        return "recent_exposure_not_in_receipt_top_six"
    if status=="established_return":
        return "return_already_visible_in_recent_boxes" if all(m>0 for m in recent) else "return_requires_further_review"
    if status=="observed_role_change":
        if len(older)>=3 and sum(recent)/3-sum(older)/len(older)>=4:
            return "observed_minutes_increase_already_in_boxes"
        return "role_change_not_resolved_by_minutes"
    raise ValueError("Invalid status")

def audit(events,receipts,schedules,players):
    out=[]
    for e in events:
        r=receipts[e["game_id"]];canonical_receipt(r,e)
        cutoff=dt(r["seen"]).date()-timedelta(days=1)
        team=e["team_id"]
        all_games=sorted([g for g in schedules if g["day"]<cutoff and team in g["teams"] and g["completed"] and g["id"]!=e["game_id"]],key=lambda g:(g["day"],g["id"]),reverse=True)
        # Do not silently skip a recent missing box, since that could turn unknown into zero.
        chosen=all_games[:6]
        boxes=[players.get((g["id"],team),{}) for g in chosen]
        names={pid for box in boxes for pid,p in box.items() if namekey(p[1])==namekey(e["player"])}
        # Search older same-season team games to resolve a player who has been out for a while.
        if not names:
            names={pid for g in all_games for pid,p in players.get((g["id"],team),{}).items() if namekey(p[1])==namekey(e["player"])}
        pid=next(iter(names)) if len(names)==1 else None
        valid=lambda b:180<=sum(p[0] for p in b.values())<=255
        coverage=[valid(b) for b in boxes]
        recent=None; older=[]
        if pid and len(boxes)>=3 and all(coverage[:3]):
            recent=[b.get(pid,(0,""))[0] for b in boxes[:3]]
            if len(boxes)>=6 and all(coverage[3:6]):older=[b.get(pid,(0,""))[0] for b in boxes[3:6]]
        entries=r["hs" if e["side"]=="h" else "as"][-1]
        record=next((p for p in entries if pid and ident(p[0])==pid),None)
        state=classify(e["status"],recent,older,record)
        if len(names)>1:state="ambiguous_player_identity"
        out.append(dict(**e,athlete_id=pid,identity_matches=len(names),box_cutoff_exclusive=str(cutoff),
            prior_game_ids=[g["id"] for g in chosen],complete_boxes=coverage,recent_three_minutes=recent,previous_three_minutes=older or None,
            receipt_top_six_entry=record,classification=state))
    return dict(scope="research only; prior boxes retrospectively retrieved; not known to have been published at original timestamp",
                counts=dict(Counter(r["classification"] for r in out)),events=out,probability_adjustments=0)

def load_data(schedule,player):
    import pandas as pd
    s=pd.read_parquet(schedule);p=pd.read_parquet(player)
    need={"game_id","team_id","athlete_id","athlete_display_name","minutes"}
    if not need<=set(p.columns):raise ValueError(f"Missing player columns: {need-set(p.columns)}")
    s=s.drop_duplicates("game_id",keep="last")
    games=[]
    for g in s.to_dict("records"):
        t=pd.to_datetime(g["game_date_time"],utc=True,errors="coerce")
        if pd.isna(t):continue
        games.append(dict(id=ident(g["game_id"]),day=t.date(),teams=[ident(g["home_id"]),ident(g["away_id"])],completed=str(g["status_type_completed"]).lower() in {"true","1","1.0"}))
    boxes=defaultdict(dict)
    for gid,tid,pid,name,m in p[["game_id","team_id","athlete_id","athlete_display_name","minutes"]].itertuples(index=False,name=None):
        try:m=float(m)
        except (ValueError,TypeError):continue
        if not math.isfinite(m) or not 0<m<=60:continue
        boxes[(ident(gid),ident(tid))][ident(pid)]=(m,str(name))
    return games,boxes
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--review",type=Path,required=True);p.add_argument("--schedule",required=True);p.add_argument("--player",required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    d=json.loads(a.review.read_text());s,b=load_data(a.schedule,a.player);r=audit(d["events"],{v["id"]:v for v in d["receipts"]},s,b)
    a.out.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
