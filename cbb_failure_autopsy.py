"""Diagnostic only: immutable forecasts + final boxscores. No production or probability changes."""
import argparse,json,math
from collections import Counter
from pathlib import Path
import numpy as np
from cbb_competitive_research import load
from cbb_human_novelty_audit import ident

def record(r):
    s=1 if r["p"]>=.5 else -1
    act=r["g"][1]-r["g"][2]
    mech=(sum(r["hs"][:2])-sum(r["as"][:2]))*r["pace"]/100+(0 if r["neutral"] else 3.5)
    return dict(id=r["id"],name=r["away"]+" @ "+r["home"],p=max(r["p"],1-r["p"]),side=s,neutral=r["neutral"],
        margin=s*r["m"],actual=s*act,error=s*(act-r["m"]),win=s*act>0,mechanical=s*mech,
        recent=s*(r["hs"][7]-r["as"][7]),sd=r["sd"])

def summary(rows):
    if not rows:return {"n":0}
    lose=[r for r in rows if not r["win"]]
    return dict(n=len(rows),wins=sum(r["win"] for r in rows),expected_wins=sum(r["p"] for r in rows),
        margin_mae=float(np.mean([abs(r["error"]) for r in rows])),residual_sd=float(np.std([r["error"] for r in rows],ddof=1)) if len(rows)>1 else None,
        actual_close_5=sum(abs(r["actual"])<=5 for r in rows),loss_close_5=sum(r["actual"]>=-5 for r in lose),
        loss_6_to_9=sum(-9<=r["actual"]<=-6 for r in lose),loss_10_plus=sum(r["actual"]<=-10 for r in lose),
        loss_20_plus=sum(r["actual"]<=-20 for r in lose),mean_favorite_error=float(np.mean([r["error"] for r in rows])),
        mean_abs_projected_margin=float(np.mean([r["margin"] for r in rows])))

def decompose(b,o):
    # Exact algebra: points = 2 * attempts * eFG + FTM.
    # Split attempt volume into approximate possessions, ORB, TO, FTA terms.
    e=lambda x:(x["fgm"]+.5*x["tpm"])/x["fga"]
    p=lambda x:x["fga"]-x["or"]+x["to"]+.475*x["fta"]
    avg=e(b)+e(o)
    parts=dict(shot_accuracy=(b["fga"]+o["fga"])*(e(b)-e(o)),
        possessions=avg*(p(b)-p(o)),offensive_rebounds=avg*(b["or"]-o["or"]),
        turnovers=-avg*(b["to"]-o["to"]),free_throw_tradeoff=(b["ftm"]-o["ftm"])-.475*avg*(b["fta"]-o["fta"]))
    if not math.isclose(sum(parts.values()),b["score"]-o["score"],abs_tol=1e-7):raise ValueError("Score decomposition mismatch")
    return parts

def read_boxes(path):
    import pandas as pd
    p=pd.read_parquet(path)
    fields=dict(score="team_score",fga="field_goals_attempted",fgm="field_goals_made",tpa="three_point_field_goals_attempted",tpm="three_point_field_goals_made",fta="free_throws_attempted",ftm="free_throws_made",**{"or":"offensive_rebounds","to":"total_turnovers"})
    boxes={};dups=set()
    for gid,tid,*v in p[["game_id","team_id",*fields.values()]].itertuples(index=False,name=None):
        try:b=dict(zip(fields,map(float,v)))
        except (TypeError,ValueError):continue
        if not all(math.isfinite(x) and x>=0 and x.is_integer() for x in b.values()):continue
        if not 20<=b["fga"] or not 0<=b["tpm"]<=min(b["fgm"],b["tpa"]) or b["fgm"]>b["fga"] or b["tpa"]>b["fga"] or b["fgm"]-b["tpm"]>b["fga"]-b["tpa"] or b["ftm"]>b["fta"]:continue
        if b["score"]!=2*b["fgm"]+b["tpm"]+b["ftm"]:continue
        k=(ident(gid),ident(tid))
        if k in boxes and boxes[k]!=b:dups.add(k)
        boxes[k]=b
    return {k:v for k,v in boxes.items() if k not in dups}

def audit(receipts,boxes=None):
    rows=[record(r) for r in receipts if r["g"]];c=[r for r in rows if r["p"]<.8];strong=[r for r in rows if r["p"]>=.8]
    bands={f"{lo:.1f}-{hi:.1f}":summary([r for r in rows if lo<=r["p"]<hi or hi==1 and r["p"]==1]) for lo,hi in [(.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,1)]}
    out=dict(scope="retrospective first-seen archive diagnosis; final boxscore decomposition describes outcomes, not causal or pregame predictors",bands=bands,competitive=summary(c),strong=summary(strong),
        groups={key:summary([r for r in c if f(r)]) for key,f in {"home_favorite":lambda r:r["side"]==1 and not r["neutral"],"away_favorite":lambda r:r["side"]==-1 and not r["neutral"],"neutral":lambda r:r["neutral"],"mechanical_agree":lambda r:r["mechanical"]>0,"mechanical_disagree":lambda r:r["mechanical"]<=0,"recent_agree":lambda r:r["recent"]>0,"recent_disagree":lambda r:r["recent"]<=0}.items()},
        worst=sorted(c,key=lambda r:r["error"])[:20])
    if boxes is not None:
        byid={r["id"]:r for r in receipts};matched=[]
        for v in rows:
            r=byid[v["id"]];h,a=boxes.get((r["id"],r["h"])),boxes.get((r["id"],r["a"]))
            if not h or not a or (h["score"],a["score"])!=tuple(r["g"][1:3]):continue
            b,o=(h,a) if v["side"]==1 else (a,h)
            parts=decompose(b,o)
            matched.append(dict(v,parts=parts,dominant_negative=min(parts,key=parts.get),favorite_efg=(b["fgm"]+.5*b["tpm"])/b["fga"],opp_efg=(o["fgm"]+.5*o["tpm"])/o["fga"]))
        def detail(rs):
            if not rs:return {"n":0}
            return dict(n=len(rs),dominant_negative=dict(Counter(r["dominant_negative"] for r in rs)),mean_components={k:float(np.mean([r["parts"][k] for r in rs])) for k in rs[0]["parts"]},
                favorite_lost_efg=sum(r["favorite_efg"]<r["opp_efg"] for r in rs))
        out["box_audit"]=dict(matched=len(matched),competitive_losses=detail([r for r in matched if r["p"]<.8 and not r["win"]]),
            competitive_blowout_losses=detail([r for r in matched if r["p"]<.8 and r["actual"]<=-10]),
            competitive_wins=detail([r for r in matched if r["p"]<.8 and r["win"]]),
            strong_losses=detail([r for r in matched if r["p"]>=.8 and not r["win"]]),
            worst=sorted(matched,key=lambda r:r["error"])[:20])
    return out
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,required=True);p.add_argument("--team-box",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    d=audit(load(a.archive),read_boxes(a.team_box) if a.team_box else None);a.out.write_text(json.dumps(d,indent=2)+"\n")
