"""One fail-closed The Odds API ledger for managed NFL/CBB consumers.
CAS on a dedicated GitHub branch serializes only odds transactions, not forecasts.
No secret in ledger/logs. A stranded reservation never expires automatically.
"""
import base64, copy, gzip, hashlib, json, os, re, uuid
from datetime import datetime, timezone, timedelta
from urllib.request import Request, urlopen
from urllib.parse import urlencode, urlsplit
from urllib.error import HTTPError

REPO="deshawnclark116-prog/mlb-picks2"
BRANCH="odds-quota-state"
PATH="quota_ledger.json"
BASE="https://api.the-odds-api.com/v4"
FLOOR=195
LIMITS={"NFL":180,"CBB":125}
NFL_MARKETS="player_reception_yds,player_rush_yds"
UTC=timezone.utc

def clock(): return datetime.now(UTC)
def month(t): return t.astimezone(UTC).strftime("%Y-%m")
def parse_time(s): return datetime.fromisoformat(s.replace("Z","+00:00")).astimezone(UTC)
def initial(t,used=500,remaining=0):
    return dict(schema=1,ledger_month=month(t),used=used,remaining=remaining,
                spent={"NFL":0,"CBB":0},hold="verified_exhausted",pending=None,
                event_cache={},history=[],updated=t.isoformat(),last_probe_month=month(t))

class Blocked(Exception): pass

def _json_request(url,headers,method="GET",data=None,timeout=6):
    try:
        with urlopen(Request(url,headers=headers,method=method,data=data),timeout=timeout) as r:
            return r.status,r.read(),dict(r.headers.items())
    except HTTPError as e:
        return e.code,e.read(),dict(e.headers.items())

class Store:
    def __init__(self,token=None):
        self.token=token or os.getenv("ODDS_BROKER_TOKEN","")
        if not self.token: raise Blocked("broker_token_missing")
        self.url=f"https://api.github.com/repos/{REPO}/contents/{PATH}"
    def load(self):
        status,raw,_=_json_request(self.url+"?"+urlencode({"ref":BRANCH}),
            {"Authorization":"Bearer "+self.token,"Accept":"application/vnd.github+json"})
        if status!=200: raise Blocked("ledger_unavailable")
        try:
            obj=json.loads(raw); state=json.loads(base64.b64decode(obj["content"]))
            if state["schema"]!=1 or not isinstance(state["spent"],dict) or state["remaining"]<0: raise ValueError()
            for k in ("ledger_month","pending","hold","event_cache","history","used","last_probe_month"): state[k]
            return obj["sha"],state
        except Exception: raise Blocked("ledger_invalid") from None
    def save(self,sha,state):
        data=json.dumps(state,separators=(",",":"),sort_keys=True).encode()
        if len(data)>850000: raise Blocked("ledger_size_limit")
        status,raw,_=_json_request(self.url,{"Authorization":"Bearer "+self.token,
            "Accept":"application/vnd.github+json","Content-Type":"application/json"},
            method="PUT",data=json.dumps({"message":"Odds quota transaction",
                      "content":base64.b64encode(data).decode(),"sha":sha,"branch":BRANCH}).encode())
        if status in (409,422): raise Blocked("ledger_conflict")
        if status!=200: raise Blocked("ledger_write_failed")
        return json.loads(raw)["content"]["sha"]

def provider(path,params,key,timeout=5):
    # Header auth; no credential-bearing URLs.
    return _json_request(BASE+path+("?" + urlencode(params) if params else ""),
                         {"x-api-key":key,"User-Agent":"Managed odds quota broker"},timeout=timeout)

def headers3(headers):
    h={str(k).lower():v for k,v in headers.items()}
    try:
        u,r,c=(int(h["x-requests-"+name]) for name in ("used","remaining","last"))
        if min(u,r,c)<0 or u+r!=500 or c>u: raise ValueError()
        return u,r,c
    except (KeyError,ValueError,TypeError): raise Blocked("quota_headers_invalid") from None

def error_details(raw,key):
    try:
        d=json.loads(raw)
        # Only documented error fields, never request URL/body or credential.
        return {k:re.sub(r"https?://\S+","[redacted-url]",str(d.get(k,"")).replace(key,"[redacted]"))[:400] for k in ("error_code","message")}
    except Exception: return {"error_code":"unparseable","message":""}

def cache_id(event_id):
    if not re.fullmatch("[a-zA-Z0-9_-]{1,100}",event_id): raise Blocked("invalid_event_id")
    return hashlib.sha256(("americanfootball_nfl|"+event_id+"|"+NFL_MARKETS+"|fanduel|american").encode()).hexdigest()

def encode_payload(raw): return base64.b64encode(gzip.compress(raw)).decode()
def decode_payload(entry): return gzip.decompress(base64.b64decode(entry["payload"]))

class Broker:
    def __init__(self,key,store=None,transport=provider,now=clock):
        if not key: raise Blocked("missing_configured_secret")
        self.key=key; self.store=store or Store(); self.transport=transport;self.now=now
    def _record(self,s,kind,**kw):
        s["history"].append(dict(at=self.now().isoformat(),kind=kind,**kw))
        s["updated"]=self.now().isoformat()
    def _finish(self,sha,s,kind,**kw):
        s["pending"]=None;self._record(s,kind,**kw);self.store.save(sha,s)
    def _stop(self,sha,s,reason,**kw):
        s["hold"]=reason
        self._finish(sha,s,"held",reason=reason,**kw)
        raise Blocked(reason)
    def _read_response(self,sha,s,path,params,timeout):
        try: return self.transport(path,params,self.key,timeout)
        except Exception: self._stop(sha,s,"uncertain_transport")
    def _probe(self,sha,s,roll):
        status,raw,h=self._read_response(sha,s,"/sports",{},5)
        if status!=200: self._stop(sha,s,"provider_probe_rejected",status=status,**error_details(raw,self.key))
        try:
            u,r,c=headers3(h)
            if c!=0 or not isinstance(json.loads(raw),list): raise Blocked("probe_invalid")
        except Exception: self._stop(sha,s,"probe_invalid")
        if roll:
            s["ledger_month"]=month(self.now());s["spent"]={"NFL":0,"CBB":0}
            s["event_cache"]={};s["history"]=[]
            s["last_probe_month"]=s["ledger_month"]
            s["hold"]=None
            # Nonzero spend after reset is external/unattributed, not free budget.
            if u:
                s.update(used=u,remaining=r)
                self._stop(sha,s,"external_spend_after_reset",used=u,remaining=r)
        elif u!=s["used"] or r!=s["remaining"]:
            gap=u-s["used"]
            s.update(used=u,remaining=r)
            self._stop(sha,s,"external_spend_or_counter_change",gap=gap,used=u,remaining=r)
        s.update(used=u,remaining=r)
        if r<=FLOOR: self._stop(sha,s,"reserve_floor",used=u,remaining=r)
        return s
    def _acquire(self,sha,s,consumer,**extra):
        if s["pending"]: raise Blocked("broker_busy_or_unreconciled")
        s["pending"]=dict(id=uuid.uuid4().hex,consumer=consumer,at=self.now().isoformat(),**extra)
        return self.store.save(sha,s),s
    def reset_probe(self):
        """Explicit zero-credit reset. Never clears an in-month safety latch."""
        sha,s=self.store.load();current=month(self.now())
        if s["pending"]:raise Blocked("broker_busy_or_unreconciled")
        if s["ledger_month"]==current:return {"month":current,"hold":s["hold"],"remaining":s["remaining"],"used":s["used"]}
        if s["last_probe_month"]==current:raise Blocked("reset_probe_already_attempted")
        sha,s=self._acquire(sha,s,"reset",operation="zero_credit_probe")
        s["last_probe_month"]=current;sha=self.store.save(sha,s)
        self._probe(sha,s,True)
        self._finish(sha,s,"reset_verified",used=s["used"],remaining=s["remaining"],cost=0)
        return {"month":s["ledger_month"],"hold":s["hold"],"remaining":s["remaining"],"used":s["used"]}

    def discover_nfl(self):
        """Free event discovery, same hold and reconciliation as paid calls."""
        sha,s=self.store.load();t=self.now();roll=s["ledger_month"]!=month(t)
        if s["pending"]:raise Blocked("broker_busy_or_unreconciled")
        if s["hold"] and not roll:raise Blocked(s["hold"])
        if roll and s["last_probe_month"]==month(t):raise Blocked("reset_probe_already_attempted")
        sha,s=self._acquire(sha,s,"NFL",operation="free_discovery")
        if roll:
            s["last_probe_month"]=month(t);sha=self.store.save(sha,s)
            self._probe(sha,s,True);sha=self.store.save(sha,s)
        status,raw,h=self._read_response(sha,s,"/sports/americanfootball_nfl/events",{},8)
        if status!=200:self._stop(sha,s,"provider_http_"+str(status),status=status,**error_details(raw,self.key))
        try:u,r,c=headers3(h);events=json.loads(raw)
        except Exception:self._stop(sha,s,"discovery_invalid")
        if c!=0 or u!=s["used"] or r!=s["remaining"]:
            gap=u-s["used"];s.update(used=u,remaining=r)
            self._stop(sha,s,"external_spend_or_counter_change",gap=gap,used=u,remaining=r,cost=c)
        if not isinstance(events,list):self._stop(sha,s,"discovery_invalid")
        self._finish(sha,s,"free_discovery",consumer="NFL",used=u,remaining=r,cost=0)
        return events

    def call(self,consumer,event_id=None,tip=None,deadline=None):
        """Return raw bytes, headers/cost, original retrieval time, cache flag.
        Reserve and reconcile each billed call, no automatic retry.
        NFL: one early and one final (<=90m) fetch per event.
        CBB: one DK h2h slate request, unchanged call timing; no cache reuse.
        """
        if consumer not in LIMITS: raise Blocked("unallocated_consumer")
        if deadline and self.now()+timedelta(seconds=35)>=deadline:raise Blocked("insufficient_time")
        t=self.now(); sha,s=self.store.load()
        if s["pending"]: raise Blocked("broker_busy_or_unreconciled")
        # Do not cross the UTC boundary in-flight.
        if t.day>=28 and t.hour==23 and t.minute==59: raise Blocked("utc_boundary")
        roll=s["ledger_month"]!=month(t)
        if s["hold"] and not roll: raise Blocked(s["hold"])
        # A failed new-month probe must be reviewed, rather than retried every cron.
        if roll and s["last_probe_month"]==month(t): raise Blocked("reset_probe_already_attempted")
        event_key=slot=None
        if consumer=="NFL":
            tip=parse_time(tip) if isinstance(tip,str) else tip
            if tip is None or tip<=t: raise Blocked("not_pregame")
            if tip-t>timedelta(hours=12): raise Blocked("outside_early_window")
            event_key=cache_id(str(event_id));slot="final" if tip-t<=timedelta(minutes=90) else "early"
            if not roll:
                entry=s["event_cache"].get(event_key,{}).get(slot)
                if entry:
                    age=t-parse_time(entry["retrieved"])
                    ttl=timedelta(minutes=90) if slot=="final" else timedelta(hours=12)
                    if timedelta(0)<=age<=ttl:
                        return decode_payload(entry),dict(used=s["used"],remaining=s["remaining"],cost=0),entry["retrieved"],True
                    raise Blocked("event_refresh_cap")
            path=f"/sports/americanfootball_nfl/events/{event_id}/odds"
            params=dict(bookmakers="fanduel",markets=NFL_MARKETS,oddsFormat="american");allowed=2
        else:
            path="/sports/basketball_ncaab/odds"
            params=dict(bookmakers="draftkings",markets="h2h",oddsFormat="decimal",dateFormat="iso");allowed=1
        if not roll and (s["spent"][consumer]+allowed>LIMITS[consumer] or s["remaining"]-allowed<FLOOR):
            raise Blocked("consumer_cap_or_reserve")
        sha,s=self._acquire(sha,s,consumer,event_key=event_key,slot=slot)
        if roll: s["last_probe_month"]=month(t);sha=self.store.save(sha,s)
        self._probe(sha,s,roll)
        # Persist verified baseline before any paid call.
        sha=self.store.save(sha,s)
        if s["spent"][consumer]+allowed>LIMITS[consumer] or s["remaining"]-allowed<FLOOR:
            self._finish(sha,s,"cap_skip",consumer=consumer);raise Blocked("consumer_cap_or_reserve")
        if deadline and self.now()+timedelta(seconds=12)>=deadline:
            self._finish(sha,s,"deadline_skip",consumer=consumer);raise Blocked("insufficient_time")
        if consumer=="NFL" and tip<=self.now():
            self._finish(sha,s,"past_tip_skip",consumer=consumer);raise Blocked("not_pregame")
        previous=s["used"]
        status,raw,h=self._read_response(sha,s,path,params,5 if consumer=="CBB" else 12)
        retrieved=self.now().isoformat()
        if status!=200:
            meta={}
            try:
                u,r,c=headers3(h);s.update(used=u,remaining=r)
                meta=dict(used=u,remaining=r,cost=c,external_gap=u-previous-c)
                s["spent"][consumer]+=c
            except Blocked:pass
            self._stop(sha,s,"provider_http_"+str(status),status=status,**meta,**error_details(raw,self.key))
        try:
            u,r,c=headers3(h); payload=json.loads(raw)
            if c>allowed or u-previous!=c or r!=500-u: raise Blocked("external_drain_or_unexpected_charge")
            if not isinstance(payload,list if consumer=="CBB" else dict): raise Blocked("invalid_payload")
            if consumer=="NFL" and str(payload.get("id"))!=str(event_id): raise Blocked("event_identity_mismatch")
        except Exception as e:
            data={}
            try: data=dict(zip(("used","remaining","cost"),headers3(h)));s.update(used=data["used"],remaining=data["remaining"]);s["spent"][consumer]+=data["cost"];data["external_gap"]=data["used"]-previous-data["cost"]
            except Exception: pass
            self._stop(sha,s,str(e) if isinstance(e,Blocked) else "response_invalid",**data)
        s.update(used=u,remaining=r)
        s["spent"][consumer]+=c
        if consumer=="NFL":
            s["event_cache"].setdefault(event_key,{})[slot]=dict(retrieved=retrieved,payload=encode_payload(raw),event_id=str(event_id),cost=c)
        self._finish(sha,s,"provider_response",consumer=consumer,used=u,remaining=r,cost=c,event_key=event_key,slot=slot)
        return raw,dict(used=u,remaining=r,cost=c),retrieved,False
