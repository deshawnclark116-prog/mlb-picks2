"""Patch frozen CBB graders, never model code. Refuse unknown source versions."""
from pathlib import Path
import sys

def replace_once(s,old,new):
    if s.count(old)!=1:raise ValueError("unexpected frozen grader layout")
    return s.replace(old,new,1)

def patch(path):
    s=path.read_text()
    s=replace_once(s,'    grades=[]; pending=0; new=0','    grades=[]; pending=0; new=0; quarantined=[]')
    s=replace_once(s,'        grade=grade_one(row,finals.get(row["game"]["game_id"]))','''        g=row["game"];final=finals.get(str(g["game_id"]))
        # Authenticate all receipts, even quarantined ones.
        grade_one(row,None)
        if final and final.get("completed") and any(str(g[k])!=str(final[k]) for k in ("game_id","home_team_id","away_team_id")):
            q={"reason":"FINAL_IDENTITY_MISMATCH","receipt_sha256":row["sha256"],
               "receipt":{k:g[k] for k in ("game_id","home_team_id","away_team_id","tip_utc")},
               "final":{k:final[k] for k in ("game_id","home_team_id","away_team_id","home_score","away_score")}}
            save_new(root/"quarantine"/(path.stem+"-"+digest(q)+".json"),q)
            quarantined.append(q)
            continue
        grade=grade_one(row,final)''')
    s=replace_once(s,'"new_grades":new,"cohorts":{}','"new_grades":new,"quarantined":quarantined,"cohorts":{}')
    s=replace_once(s,'        try:run_grade(root,{"123":dict(final,home_team_id="3")})','''        bad=dict(final,home_team_id="3")
        report=run_grade(root,{"123":bad})
        assert report["graded"]==0 and len(report["quarantined"])==1
        assert (root/"grades"/"123.json").exists()
        assert len(list((root/"quarantine").glob("*.json")))==1
        assert run_grade(root,{"123":final})["graded"]==1
        try:grade_one(json.loads((root/"receipts"/"123.json").read_text()),bad)''')
    s=replace_once(s,'            if any(str(old["game"][k])!=str(g[k]) for k in ("game_id","home_team_id","away_team_id","tip_utc")):raise ValueError("receipt identity conflict")','''            if any(str(old["game"][k])!=str(g[k]) for k in ("game_id","home_team_id","away_team_id","tip_utc")):
                q={"reason":"RECEIPT_IDENTITY_CONFLICT","receipt_sha256":old["sha256"],
                   "old":{k:old["game"][k] for k in ("game_id","home_team_id","away_team_id","tip_utc")},
                   "new":{k:g[k] for k in ("game_id","home_team_id","away_team_id","tip_utc")}}
                save_new(root/"quarantine"/(gid+"-"+digest(q)+".json"),q)''')
    # A scoreboard/schedule disagreement must not silently re-admit a previously graded row.
    if 'finals.pop(gid);continue' in s:
        s=replace_once(s,'live_report["conflicts"].append(gid);finals.pop(gid);continue','live_report["conflicts"].append(gid);finals[gid]={"source_conflict":True};continue')
        s=replace_once(s,'        if final and final.get("completed") and any','''        if final and final.get("source_conflict"):
            q={"reason":"FINAL_SOURCE_CONFLICT","game_id":str(g["game_id"]),"receipt_sha256":row["sha256"]}
            save_new(root/"quarantine"/(path.stem+"-"+digest(q)+".json"),q)
            quarantined.append(q)
            continue
        if final and final.get("completed") and any''')
    path.write_text(s)
if __name__=="__main__":
    for p in sys.argv[1:]:patch(Path(p))
