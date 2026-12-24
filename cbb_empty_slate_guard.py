"""Allow empty forecast output only with positively bounded schedule coverage."""
import argparse
import json
from pathlib import Path
import pandas as pd

def verify(forecast,schedule,horizon_days=2):
    if forecast.get("primary_model")!="CBB_HYBRID_V1":
        raise ValueError("wrong primary model")
    games=forecast["game_predictions"]
    if games:
        if not all(p.get("model_version")=="CBB_HYBRID_V1" and "full_slate_shadow_challengers" not in p for p in games):
            raise ValueError("unexpected model route")
        return {"status":"FORECASTS_OK","count":len(games)}
    required={"game_id","game_date_time","season","status_type_completed"}
    if not required.issubset(schedule.columns) or schedule.empty:
        raise ValueError("EMPTY_FORECAST_WITH_INVALID_SCHEDULE")
    tab=schedule.loc[pd.to_numeric(schedule["season"],errors="coerce")==2027].copy()
    tips=pd.to_datetime(tab["game_date_time"],utc=True,errors="coerce")
    start=pd.Timestamp(forecast["generated_utc"])
    if start.tzinfo is None or tab.empty or tips.isna().any() or tab["game_id"].isna().any():
        raise ValueError("EMPTY_FORECAST_WITH_UNVERIFIED_SCHEDULE")
    start=start.tz_convert("UTC")
    end=start+pd.Timedelta(days=horizon_days)
    count=int(tab.loc[(tips>start)&(tips<=end),"game_id"].nunique())
    if count:
        raise ValueError(f"EMPTY_FORECAST_WITH_{count}_SCHEDULED_EVENTS")
    completed=tab["status_type_completed"].astype(str).str.lower().isin(("true","1"))
    if not ((tips<start)&(tips>=start-pd.Timedelta(days=7))&completed).any() or not (tips>end).any():
        raise ValueError("EMPTY_FORECAST_WITH_UNBOUNDED_SCHEDULE")
    return {"status":"EMPTY_SLATE_OK","count":count,"window_start":start.isoformat(),"window_end":end.isoformat(),
            "last_completed_tip":tips[(tips<start)&completed].max().isoformat(),
            "next_scheduled_tip":tips[tips>end].min().isoformat()}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--forecast",required=True);p.add_argument("--schedule",required=True)
    a=p.parse_args()
    print(json.dumps(verify(json.loads(Path(a.forecast).read_text()),pd.read_parquet(a.schedule)),sort_keys=True))
