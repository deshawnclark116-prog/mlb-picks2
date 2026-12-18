"""Research-only pregame evidence challenger. Missing evidence never implies absence.
No sportsbook inputs; no production predictions or updates.
"""
import argparse,json,math
from collections import Counter, defaultdict
from datetime import datetime
from urllib.parse import urlsplit
from pathlib import Path

FIELDS = ("finals_break","rest_days","road_swing","new_coach",
          "neutral_travel_asymmetry","first_ranked_opponent",
          "documented_practice_change","coach_identified_issue",
          "confirmed_rotation_change","confirmed_player_absence","unusual_start")
NEWS = {"official_team_news","independent_news"}
SOCIAL = {"official_team_social","verified_player_social"}
MIN_TRAIN = 100

def dt(s):
    r=datetime.fromisoformat(s.replace("Z","+00:00"))
    if r.tzinfo is None: raise ValueError("Timezone required")
    return r

def https(u):
    p=urlsplit(u)
    return p.scheme=="https" and bool(p.netloc) and not p.username and not p.password

def canonical(u):
    p=urlsplit(u)
    return (p.netloc.lower(),p.path.rstrip("/"),p.query if "youtube" in p.netloc else "")

def validate(game):
    tip, capture=dt(game["tip"]), dt(game["snapshot_observed"])
    if not dt(game["baseline_observed"])<=capture<tip: raise ValueError("Snapshot must precede tip")
    if not 0<game["prob_home"]<1 or len(game["receipt_sha"])!=64 or game["home_id"]==game["away_id"]:
        raise ValueError("Invalid receipt")
    for item in game["sources"]+game.get("social_attempts",[]):
        side=item["side"]
        if side not in ("h","a") or item["team_id"]!=game["home_id" if side=="h" else "away_id"]:
            raise ValueError("Wrong team")
        obs=dt(item["observed_at"])
        if not obs<=capture or not obs<tip or not https(item["url"]): raise ValueError("Invalid source timestamp/URL")
        kind=item["kind"]
        if item["status"]!="reviewed":
            if item["facts"]: raise ValueError("Unreviewed source cannot supply facts")
            continue
        if kind not in NEWS|SOCIAL: raise ValueError("Unverified source kind")
        date=datetime.fromisoformat(item["published_date"]).date()
        if date>obs.date(): raise ValueError("Future publication")
        if kind in SOCIAL:
            if not https(item.get("account_verification_url","")) or not item.get("published_at"):
                raise ValueError("Social requires provenance and exact publication time")
            if dt(item["published_at"])>obs: raise ValueError("Future social publication")
            # Profile URLs are not posts. Supported exact post/video identifiers.
            p=urlsplit(item["url"])
            host=p.netloc.lower()
            path=p.path.lower()
            is_post=(host in ("x.com","www.x.com","twitter.com","www.twitter.com") and "/status/" in path
                     or host in ("instagram.com","www.instagram.com") and path.startswith(("/p/","/reel/"))
                     or host in ("youtube.com","www.youtube.com") and path=="/watch" and "v=" in p.query
                     or host in ("facebook.com","www.facebook.com") and ("/posts/" in path or "/videos/" in path))
            if not is_post: raise ValueError("Specific social post required")
        if not item.get("note","").strip(): raise ValueError("Evidence paraphrase required")
        for f,v in item["facts"].items():
            if f not in FIELDS or type(v) not in (int,float) or not math.isfinite(v):
                raise ValueError("Invalid fact")
            if f=="rest_days":
                if not (0<=v<=60 and int(v)==v): raise ValueError("Invalid rest days")
            elif v not in (0,1): raise ValueError("Boolean fact only")

def evidence_vector(game):
    validate(game)
    values=defaultdict(set); coverage=set()
    for item in game["sources"]+game.get("social_attempts",[]):
        if item["status"]!="reviewed": continue
        side=item["side"]
        coverage.add((side,"news" if item["kind"] in NEWS else "social"))
        for k,v in item["facts"].items():
            # Multiple reports of the same fact cannot increase its weight.
            values[(side,k)].add(v)
    vec=[]
    for k in FIELDS:
        h,a=values["h",k],values["a",k]
        hk,ak=len(h)==1,len(a)==1
        hv=next(iter(h)) if hk else 0
        av=next(iter(a)) if ak else 0
        scale=10 if k=="rest_days" else 1
        vec.extend([((hv-av)/scale if hk and ak else 0),float(hk and ak),
                    hv/scale if hk else 0,av/scale if ak else 0,float(hk),float(ak)])
    vec.extend(float((s,k) in coverage) for s in ("h","a") for k in ("news","social"))
    return vec,coverage

def report(games):
    counts=Counter(); sources=set()
    for g in games:
        _,coverage=evidence_vector(g)
        counts["games"]+=1
        counts["with_news"]+=any(c[1]=="news" for c in coverage)
        counts["both_teams_news"]+=all((s,"news") in coverage for s in ("h","a"))
        counts["with_reviewed_social"]+=any(c[1]=="social" for c in coverage)
        counts["games_with_coded_facts"]+=any(i["facts"] for i in g["sources"]+g.get("social_attempts",[]))
        counts["social_attempts_or_metadata_links"]+=len(g.get("social_attempts",[]))
        for i in g["sources"]:
            if i["status"]=="reviewed": sources.add((g["game_id"],i["side"],canonical(i["url"])))
    counts["distinct_reviewed_sources"]=len(sources)
    return dict(counts)

def walk_forward(graded, min_train=MIN_TRAIN):
    """Frozen snapshots with externally audited outcomes. Score only held-out time
    blocks. Training grades must have been available before each evaluation snapshot.
    Compare raw champion, intercept-only calibration, and evidence-offset fit.
    """
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import expit,logit
    rows=[]; receipts=set()
    for r in graded:
        g=r["snapshot"]; x,_=evidence_vector(g)
        tip,grade=dt(g["tip"]),dt(r["grade_observed"])
        if grade<=tip or r["home_win"] not in (0,1): raise ValueError("Invalid grade")
        if g["game_id"] in receipts: raise ValueError("Duplicate game")
        receipts.add(g["game_id"])
        if not .2<g["prob_home"]<.8: continue
        rows.append((dt(g["snapshot_observed"]),grade,g["prob_home"],x,r["home_win"]))
    rows.sort()
    preds=[]
    def fit(train,full):
        p=np.array([t[2] for t in train]); y=np.array([t[4] for t in train])
        X=np.column_stack([np.ones(len(train)),np.array([t[3] for t in train])]) if full else np.ones((len(train),1))
        offset=logit(p); penalty=np.ones(X.shape[1])*10.; penalty[0]=1.
        def objective(w):
            z=offset+X@w
            return np.logaddexp(0,z).sum()-y@z+.5*np.sum(penalty*w*w),X.T@(expit(z)-y)+penalty*w
        result=minimize(objective,np.zeros(X.shape[1]),jac=True,method="L-BFGS-B")
        if not result.success: raise RuntimeError(result.message)
        return result.x
    blocks=defaultdict(list)
    for r in rows: blocks[r[0].date()].append(r)
    for block,test in sorted(blocks.items()):
        cutoff=min(t[0] for t in test)
        train=[t for t in rows if t[0]<cutoff and t[1]<cutoff]
        if len(train)<min_train or len({t[4] for t in train})<2: continue
        a,b=fit(train,False),fit(train,True)
        for r in test:
            z=logit(r[2])
            preds.append((r[4],r[2],float(expit(z+a[0])),float(expit(z+np.r_[1,r[3]]@b))))
    if not preds: return {"status":"insufficient_prior_graded_evidence","eligible_games":len(rows),"minimum_prior_games":min_train,"evaluated":0}
    def score(i):
        y=np.array([r[0] for r in preds]); p=np.array([r[i] for r in preds]); p=np.clip(p,1e-8,1-1e-8)
        return dict(accuracy=float(np.mean((p>=.5)==y)),brier=float(np.mean((p-y)**2)),
                    log_loss=float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))))
    return dict(status="research_only_no_promotion",evaluated=len(preds),
                champion=score(1),intercept_only=score(2),news_social_challenger=score(3))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("snapshot",type=Path)
    p.add_argument("--graded",type=Path)
    args=p.parse_args()
    result=report(json.loads(args.snapshot.read_text())["games"])
    result["evaluation"]=walk_forward([json.loads(x) for x in args.graded.read_text().splitlines()]) if args.graded else {"status":"awaiting_graded_evidence","evaluated":0}
    print(json.dumps(result,indent=2))
