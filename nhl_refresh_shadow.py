"""Recheck completed and current slate; no forecasts or grades written."""
import argparse,json
from pathlib import Path
from settlement_cross_source_shadow import nhl_cross
from settlement_live_participation import Vault
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--dates",nargs="+",required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);vault=Vault(a.out)
    result={"shadow":True,"production_writes":False,"days":{}}
    for date in a.dates:
        try:result["days"][date]=nhl_cross(vault,date)
        except Exception as e:result["days"][date]={"error":str(e)}
    (a.out/"report.json").write_text(json.dumps(result,indent=2));(a.out/"receipts.json").write_text(json.dumps(vault.receipts,indent=2))
    for date,day in result["days"].items():
        print(date,json.dumps({k:v for k,v in day.items() if k not in ("score_rows","roster_diagnostics")}))
        for row in day.get("score_rows",[]):
            if row["status"]=="IDENTITY_UNRESOLVED":print("IDENTITY_DIAGNOSTIC",date,json.dumps(row))
        from collections import Counter
        print("PERIOD_TYPES",date,json.dumps(dict(Counter(str(row.get("nhl_last_period_type")) for row in day.get("score_rows",[])))))
    if any("error" in day for day in result["days"].values()):raise SystemExit(1)
