"""Independent NFL weather observer. Research only. No odds/model IO."""
import argparse
import hashlib
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

UTC=timezone.utc
ET=ZoneInfo("America/New_York")
VENUES={
    # Public stadium location metadata; not an on-field sensor or actual field condition.
    ("soldier field","chicago","IL"): (41.8623,-87.6167,"open_air","natural_grass",None,"https://en.wikipedia.org/wiki/Soldier_Field"),
    ("empower field at mile high","denver","CO"): (39.74389,-105.02000,"open_air","natural_grass",5280,"https://www.empowerfieldatmilehigh.com/stadium-information/about-us"),
    ("lumen field","seattle","WA"): (47.5952,-122.3316,"open_air","synthetic_turf",None,"https://en.wikipedia.org/wiki/Lumen_Field"),
}
HOSTS={"site.api.espn.com","api.weather.gov","api.open-meteo.com"}
ALIASES={"LAR":"LA","WSH":"WAS"}
HOURS=("temperature_2m","dew_point_2m","relative_humidity_2m","wind_speed_10m","wind_gusts_10m","wind_direction_10m","precipitation_probability","precipitation","rain","snowfall")

def now(): return datetime.now(UTC)
def iso(t): return t.astimezone(UTC).isoformat()
def parse(v):
    t=datetime.fromisoformat(v.replace("Z","+00:00"))
    if t.tzinfo is None: raise ValueError("timezone missing")
    return t.astimezone(UTC)
def finite(v): return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
def val(v): return v if finite(v) else None
def sha(b): return hashlib.sha256(b).hexdigest()
def safe_host(url):
    u=urlparse(url)
    if u.scheme!="https" or u.hostname not in HOSTS or u.username or u.password:
        raise ValueError("unexpected source URL")
    return url

def read(url, root, tag, fetch=None, clock=now):
    start=clock()
    try:
        if fetch is None:
            req=Request(safe_host(url),headers={"User-Agent":"PropEdge-NFL-weather-research/1.0 (public evidence observer)","Accept":"application/geo+json, application/json"})
            with urlopen(req, timeout=12) as response:
                safe_host(response.geturl())
                raw=response.read(8_000_001)
                headers={k:response.headers.get(k) for k in ("Date","Last-Modified","Content-Type")}
        else:
            raw,headers=fetch(url)
        received=clock()
        if len(raw)>8_000_000: raise ValueError("response too large")
        h=sha(raw)
        file=root/(tag+"_"+h[:12]+".json")
        file.write_bytes(raw)
        data=json.loads(raw)
        if not isinstance(data,dict): raise ValueError("unexpected non-object payload")
        return data,{"url":url,"request_started_utc":iso(start),"retrieved_at_utc":iso(received),"raw_sha256":h,"raw_file":file.name,"headers":headers,"status":"OK"}
    except Exception as e:
        return None,{"url":url,"request_started_utc":iso(start),"retrieved_at_utc":iso(clock()),"status":"UNAVAILABLE","error":str(e)[:240]}

def phases(kick, received, status):
    """Never certify a late retrieval; 'near' windows are not exact cutoffs."""
    if received<kick:
        for label,delta in (("T6",6*60),("T90",90)):
            cutoff=kick-timedelta(minutes=delta)
            if cutoff-timedelta(minutes=40)<=received<=cutoff:
                return label
        return "PRETIP_OTHER"
    if status=="STATUS_HALFTIME": return "HALFTIME_OBSERVED"
    if status=="STATUS_FINAL": return "FINAL_SEEN_NOT_FINAL_PLUS_30"
    if received<=kick+timedelta(minutes=20): return "KICKOFF_WINDOW_POSTTIP"
    return "IN_GAME_OR_POSTTIP"

def eligible_events(doc):
    for event in doc.get("events",[]):
        comp=event.get("competitions",[])
        if len(comp)!=1: continue
        c=comp[0]
        parts=c.get("competitors",[])
        teams={p.get("homeAway"):ALIASES.get(p.get("team",{}).get("abbreviation"),p.get("team",{}).get("abbreviation")) for p in parts}
        if len(parts)!=2 or not teams.get("home") or not teams.get("away"):continue
        k=parse(c["date"])
        venue=c.get("venue") or {}
        address=venue.get("address") or {}
        key=(str(venue.get("fullName","")).casefold(),str(address.get("city","")).casefold(),str(address.get("state","")))
        spec=VENUES.get(key)
        # ESPN exact game/venue match, and a reviewed coordinate registry. Unlisted is not extrapolated.
        status=(c.get("status") or event.get("status") or {}).get("type",{}).get("name")
        yield {"game_id":str(event["id"]),"game_id_source":"ESPN event id (not nflverse id)","kickoff_utc":iso(k),
            "home":teams["home"],"away":teams["away"],"game_status":status,"venue":venue,
            "venue_spec":spec}

def overlap(start,end,k):
    return end>k and start<k+timedelta(hours=3.5)
def open_meteo(doc,k):
    if doc.get("utc_offset_seconds")!=0: raise ValueError("non UTC response")
    h=doc["hourly"];units=doc["hourly_units"]; rows=[]
    for j,t in enumerate(h["time"]):
        start=parse(t+"+00:00") if not re.search(r"Z|[+-][0-9]{2}:[0-9]{2}$",t) else parse(t)
        # Precipitation at t is the preceding-hour accumulation; instantaneous fields at t.
        if not (k.replace(minute=0,second=0,microsecond=0)<=start<=k+timedelta(hours=4.5)): continue
        v={f:val(h[f][j]) for f in HOURS}
        rows.append({"valid_hour_utc":iso(start),"values":v,"units":{f:units.get(f) for f in HOURS},
            "precip_accumulation_window":"preceding_hour","precip_interval_start_utc":iso(start-timedelta(hours=1)),
            "precip_interval_end_utc":iso(start),"precip_rate_in_hr":v["precipitation"] if units.get("precipitation")=="inch" else None,
            "gust_missing":v["wind_gusts_10m"] is None})
    if not rows: raise ValueError("game-hour coverage missing")
    return rows

def period_bounds(v):
    s,d=v.split("/")
    start=parse(s)
    match=re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?)?",d)
    if not match or not any(match.groups()): raise ValueError("unknown interval")
    days,hours,mins=(int(x or 0) for x in match.groups())
    return start,start+timedelta(days=days,hours=hours,minutes=mins)

def grid_intervals(doc,k):
    props=doc["properties"]; out={}
    for name in ("windGust","windSpeed","windDirection","quantitativePrecipitation","temperature","dewpoint","relativeHumidity","probabilityOfPrecipitation","weather"):
        block=props.get(name) or {}; rows=[]
        for item in block.get("values",[]):
            try: a,b=period_bounds(item["validTime"])
            except (ValueError,KeyError): continue
            if not overlap(a,b,k): continue
            x=item.get("value"); hours=(b-a).total_seconds()/3600
            r={"start_utc":iso(a),"end_utc":iso(b),"unit":block.get("uom"),"value":x,"interval_hours":hours}
            if name=="quantitativePrecipitation":
                # Never pretend a multi-hour amount is an hourly peak or rate.
                r["precip_rate_in_hr"]=(x/25.4 if block.get("uom")=="wmoUnit:mm" else x if block.get("uom")=="wmoUnit:in" else None) if finite(x) and hours==1 else None
            rows.append(r)
        out[name]=rows
    return out

def nws_hourly(doc,k):
    p=doc["properties"]
    result=[]
    for item in p.get("periods",[]):
        if not overlap(parse(item["startTime"]),parse(item["endTime"]),k):continue
        g=item.get("windGust")
        result.append({"valid_hour_utc":iso(parse(item["startTime"])),"end_utc":iso(parse(item["endTime"])),
            "temperature":item.get("temperature"),"temperature_unit":item.get("temperatureUnit"),
            "wind_sustained_raw":item.get("windSpeed"),"wind_direction_raw":item.get("windDirection"),
            "wind_gust_raw":g,"gust_missing":g is None,"precip_prob_pct":(item.get("probabilityOfPrecipitation") or {}).get("value"),
            "dewpoint":item.get("dewpoint"),"rh":item.get("relativeHumidity"),"conditions":item.get("shortForecast")})
    if not result:raise ValueError("game-hour coverage missing")
    return result

def source(root,tag,url,parser,k,fetch,clock):
    doc,md=read(url,root,tag,fetch,clock)
    if doc is None:return md
    try:
        md["forecast_issued_at_utc"]=None
        issued=(doc.get("properties") or {}).get("updateTime")
        if issued:
            if parse(issued)>parse(md["retrieved_at_utc"]): raise ValueError("future issuance")
            md["forecast_issued_at_utc"]=iso(parse(issued))
        md["issue_time_basis"]="NWS product updateTime" if issued else "NOT_EXPOSED"
        md["rows"]=parser(doc,k)
    except (ValueError,KeyError,TypeError,IndexError) as e:
        md["status"]="PARSE_REJECTED";md["error"]=str(e)[:240]
    return md

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--out",required=True);ap.add_argument("--all-today",action="store_true");args=ap.parse_args()
    clock=now; start=clock();root=Path(args.out);root.mkdir(parents=True,exist_ok=False)
    day=start.astimezone(ET).date()
    # Include prior date to see late games/finals; next date unnecessary before 6h.
    rows=[]; boards=[]
    for date in (day-timedelta(days=1),day):
        b,m=read("https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard?"+urlencode({"dates":date.strftime("%Y%m%d")}),root,f"schedule_{date}")
        boards.append(m)
        if not b:continue
        for e in eligible_events(b):
            k=parse(e["kickoff_utc"])
            if k<start-timedelta(hours=5) or k>start+timedelta(hours=24):continue
            if not args.all_today and phases(k,start,e["game_status"])=="PRETIP_OTHER":continue
            spec=e.pop("venue_spec")
            e["schedule_source_sha256"]=m.get("raw_sha256")
            rec=e
            rec["field_condition_obs"]=None
            rec["sources"]=[]
            if not spec:
                rec["status"]="VENUE_NOT_IN_REVIEWED_REGISTRY";rows.append(rec);continue
            lat,lon,roof,surface,elev,venue_src=spec
            rec.update({"latitude":lat,"longitude":lon,"location_precision":"STADIUM_APPROXIMATE_COORDINATES_NOT_SENSOR","roof_type":roof,"roof_status_verified":roof=="open_air" and e["venue"].get("indoor") is False,"roof_status_source":venue_src,"surface_type":surface,"elevation_ft":elev,"venue_metadata_source":venue_src})
            prefix=e["game_id"]
            point,pointmd=read(f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}",root,prefix+"_nws_point")
            rec["sources"].append(pointmd)
            if point:
                pp=point.get("properties") or {}
                for label,key,parser in (("NWS_HOURLY","forecastHourly",nws_hourly),("NWS_GRID","forecastGridData",grid_intervals)):
                    url=pp.get(key)
                    if url:
                        rec["sources"].append({"source_name":label,**source(root,prefix+"_"+label,url,parser,k,None,clock)})
            url="https://api.open-meteo.com/v1/forecast?"+urlencode({"latitude":lat,"longitude":lon,"hourly":",".join(HOURS),"timezone":"UTC","temperature_unit":"fahrenheit","wind_speed_unit":"mph","precipitation_unit":"inch","start_date":k.date().isoformat(),"end_date":(k+timedelta(days=1)).date().isoformat()})
            rec["sources"].append({"source_name":"OPEN_METEO_HOURLY",**source(root,prefix+"_open_meteo",url,open_meteo,k,None,clock)})
            rec["status"]="SOURCE_RESULTS_RECORDED"
            for src in rec["sources"]:
                if "rows" in src:
                    src["snapshot_phase"]=phases(k,parse(src["retrieved_at_utc"]),e["game_status"])
                    src["pretip_observed"]=parse(src["retrieved_at_utc"])<k
                    src["forecast_not_realized_weather"]=True
                    src["known_issuance_timestamp"]=src.get("forecast_issued_at_utc") is not None
            rows.append(rec)
    summary={"schema":"NFL_WEATHER_OBSERVER_RESEARCH_V2","started_utc":iso(start),"finished_utc":iso(now()),"model_changes":False,"odds_api_calls":0,"schedule":boards,"games":rows}
    (root/"receipt.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print("WEATHER_OBSERVER",json.dumps({"games":[{"game":r["away"]+"@"+r["home"],"status":r["status"],"roof_confirmed":r.get("roof_status_verified"),"sources":[{k:s.get(k) for k in ("source_name","status","retrieved_at_utc","snapshot_phase","forecast_issued_at_utc","error","raw_sha256")} for s in r["sources"]]} for r in rows],"model_changes":False,"odds_api_calls":0}))

if __name__=="__main__":main()
