"""Audit raw substitution evidence before attempting possession-level player impact.
Historical reconstruction only. No sportsbook columns or model-generated inputs.
"""
import argparse,json,re
from collections import Counter,defaultdict
from pathlib import Path
import pandas as pd
import numpy as np

def ident(x):
    m=re.fullmatch(r"(\d+)(?:\.0+)?",str(x))
    return m.group(1) if m else None
def yes(v):return str(v).lower() in ("true","1")
def audit(pbp,box):
    required={"game_id","game_play_number","type_text","text","athlete_id_1","athlete_id_2","team_id","home_team_id","away_team_id","period_number","clock_display_value"}
    assert required<=set(pbp.columns),str(required-set(pbp.columns))
    assert {"game_id","team_id","athlete_id","starter","minutes"}<=set(box.columns)
    counts=Counter(); examples=defaultdict(list);per={}
    pbp=pbp.sort_values(["game_id","game_play_number"])
    boxgroups={ident(g):q for g,q in box.groupby("game_id")}
    for game,plays in pbp.groupby("game_id",sort=False):
        gid=ident(game); counts["pbp_games"]+=1
        b=boxgroups.get(gid)
        if b is None:continue
        counts["box_joined_games"]+=1
        teams={ident(x) for x in b.team_id if ident(x)}
        if len(teams)!=2:continue
        starters={t:{ident(r.athlete_id) for r in b.itertuples() if ident(r.team_id)==t and yes(r.starter) and ident(r.athlete_id)} for t in teams}
        if any(len(v)!=5 for v in starters.values()):continue
        counts["ten_starters_known"]+=1
        types=plays.type_text.fillna("").astype(str)
        subs=plays[types.str.contains(r"substitution|enters|leaves",case=False,regex=True)|plays.text.fillna("").astype(str).str.contains(r"enters the game|leaves the game",case=False,regex=True)]
        if len(subs):counts["games_with_subs"]+=1
        roster={t:{ident(r.athlete_id) for r in b.itertuples() if ident(r.team_id)==t and ident(r.athlete_id)} for t in teams}
        counts["sub_events"]+=len(subs)
        typ=Counter()
        for r in subs.itertuples():
            t=ident(r.team_id); a=ident(r.athlete_id_1);c=ident(r.athlete_id_2)
            label=str(r.type_text);typ[label]+=1
            if a and t in roster and a in roster[t]:counts["sub_primary_matched"]+=1
            if a and c and a!=c and t in roster and a in roster[t] and c in roster[t]:counts["sub_both_matched"]+=1
            if len(examples[label])<5:
                examples[label].append({"text":str(r.text),"primary":a,"secondary":c,"team":t})
        per[gid]={"subs":len(subs),"types":dict(typ)}
    return {"counts":dict(counts),"example_substitution_types":dict(examples),"by_game":per,
        "note":"This is a source audit only. Starter flags from final boxes are historical observations and cannot be used as future lineup evidence."}
def self_test():
    plays=pd.DataFrame([{"game_id":1,"game_play_number":1,"type_text":"Substitution","text":"P enters the game","athlete_id_1":7,"athlete_id_2":1,"team_id":10,"home_team_id":10,"away_team_id":20,"period_number":1,"clock_display_value":"10:00"}])
    box=pd.DataFrame([{"game_id":1,"team_id":t,"athlete_id":i,"starter":j<5,"minutes":20} for t,ids in ((10,[1,2,3,4,5,7]),(20,[11,12,13,14,15,17])) for j,i in enumerate(ids)])
    r=audit(plays,box);assert r["counts"]["ten_starters_known"]==1 and r["counts"]["sub_both_matched"]==1
    print("PASS substitution identity and starter coverage audit",flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--pbp");p.add_argument("--players");p.add_argument("--out");p.add_argument("--self-test",action="store_true");a=p.parse_args()
    self_test()
    if a.self_test:return
    cols=["game_id","game_play_number","type_text","text","athlete_id_1","athlete_id_2","team_id","home_team_id","away_team_id","period_number","clock_display_value"]
    out=audit(pd.read_parquet(a.pbp,columns=cols),pd.read_parquet(a.players,columns=["game_id","team_id","athlete_id","starter","minutes"]))
    Path(a.out).write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
    print("PBP_AUDIT",json.dumps({"counts":out["counts"],"examples":out["example_substitution_types"]},sort_keys=True),flush=True)
if __name__=="__main__":main()
