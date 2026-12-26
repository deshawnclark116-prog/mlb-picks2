"""Fail-closed, final-only neutral orientation correction. Never mutate receipts."""
import hashlib
import json
from datetime import datetime, timezone
from functools import lru_cache
from urllib.request import Request, urlopen

class FinalIdentityError(ValueError):
    pass

def utc(value):
    d=datetime.fromisoformat(str(value).replace("Z","+00:00"))
    if d.tzinfo is None:
        raise ValueError("naive timestamp")
    return d.astimezone(timezone.utc)

def true(value):
    return str(value).lower() in ("true","1")

def schedule_metadata(schedule):
    """Keep all candidate rows; ambiguous duplicates cannot certify a reversal."""
    out={}
    for r in schedule.to_dict("records"):
        if not true(r.get("status_type_completed")):
            continue
        gid=str(r["game_id"])
        out.setdefault(gid,[]).append({
            "game_id":gid,"home_team_id":str(r["home_id"]),
            "away_team_id":str(r["away_id"]),"home_score":r["home_score"],
            "away_score":r["away_score"],"neutral_site":true(r.get("neutral_site")),
            "tip_utc":str(r.get("game_date_time"))})
    return out

@lru_cache(maxsize=256)
def official_summary(gid):
    url="https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/summary?event="+gid
    with urlopen(Request(url,headers={"User-Agent":"CBBFinalIdentityAudit/1.0"}),timeout=12) as response:
        raw=response.read()
    header=json.loads(raw)["header"]
    comp=header["competitions"][0]
    teams=comp["competitors"]
    scores={str(t["team"]["id"]):float(t["score"]) for t in teams}
    return {"game_id":str(header["id"]),"competition_id":str(comp["id"]),
            "tip_utc":comp["date"],"neutral_site":comp["neutralSite"] is True,
            "completed":comp["status"]["type"]["completed"] is True,
            "scores":scores,"source_url":url,"source_sha256":hashlib.sha256(raw).hexdigest()}

def align_final(game,final,metadata=None,summary=official_summary):
    """Return a fresh aligned final and explicit evidence, or fail closed."""
    gid=str(game["game_id"])
    old=[str(game[k]) for k in ("home_team_id","away_team_id")]
    new=[str(final[k]) for k in ("home_team_id","away_team_id")]
    if gid != str(final["game_id"]) or len(set(old))!=2:
        raise FinalIdentityError("final_identity_mismatch")
    if old==new:
        return final,None
    if old!=new[::-1] or game.get("neutral_site") is not True or not final.get("completed"):
        raise FinalIdentityError("final_identity_mismatch")
    try:
        rows=(metadata or {}).get(gid,[])
        if not rows:
            raise ValueError("no schedule metadata")
        tip=utc(game["tip_utc"])
        final_scores={new[0]:float(final["home_score"]),new[1]:float(final["away_score"])}
        for r in rows:
            rs={r["home_team_id"]:float(r["home_score"]),r["away_team_id"]:float(r["away_score"])}
            if not r["neutral_site"] or utc(r["tip_utc"])!=tip or rs!=final_scores:
                raise ValueError("schedule mismatch")
        official=summary(gid)
        if not (official["game_id"]==gid==official["competition_id"] and official["completed"]
                and official["neutral_site"] and utc(official["tip_utc"])==tip
                and official["scores"]==final_scores):
            raise ValueError("official identity mismatch")
    except Exception as exc:
        raise FinalIdentityError("neutral_reversal_unverified:"+type(exc).__name__) from exc
    corrected=dict(final,home_team_id=old[0],away_team_id=old[1],
                   home_score=final_scores[old[0]],away_score=final_scores[old[1]])
    evidence={"type":"verified_neutral_orientation_reversal",
              "receipt_team_ids":old,"provider_team_ids":new,"tip_utc":game["tip_utc"],
              "official_source":official["source_url"],"official_sha256":official["source_sha256"]}
    return corrected,evidence
