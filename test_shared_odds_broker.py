import copy,json,unittest
from datetime import datetime,timedelta,timezone
from shared_odds_broker import Broker,Blocked,initial,headers3,FLOOR
UTC=timezone.utc
class MemoryStore:
    def __init__(self,state):self.s=copy.deepcopy(state);self.sha=0
    def load(self):return str(self.sha),copy.deepcopy(self.s)
    def save(self,sha,state):
        if sha!=str(self.sha):raise Blocked("ledger_conflict")
        self.sha+=1;self.s=copy.deepcopy(state);return str(self.sha)
class Provider:
    def __init__(self):self.used=0;self.calls=[];self.fail=None;self.external=0
    def __call__(self,path,params,key,timeout):
        self.calls.append((path,params))
        if self.fail and path.endswith("/odds"):
            return self.fail,b'{"error_code":"OUT_OF_USAGE_CREDITS","message":"secret absent"}',{}
        cost=0
        if path.endswith("/odds"):cost=2 if "/events/" in path else 1
        self.used+=cost+self.external;self.external=0
        body={"id":path.split("/")[-2],"bookmakers":[]} if cost==2 else []
        return 200,json.dumps(body).encode(),{"x-requests-used":str(self.used),"x-requests-remaining":str(500-self.used),"x-requests-last":str(cost)}
class Test(unittest.TestCase):
    def setUp(self):
        self.t=datetime(2026,12,22,23,tzinfo=UTC);self.store=MemoryStore(initial(self.t));self.p=Provider()
        self.b=Broker("private-key",self.store,self.p,lambda:self.t)
    def jan(self):self.t=datetime(2027,1,1,10,tzinfo=UTC)
    def assert_block(self,reason,fn):
        with self.assertRaisesRegex(Blocked,reason):fn()
    def test_dec_hold_no_requests(self):
        self.assert_block("verified_exhausted",lambda:self.b.call("CBB"))
        self.assert_block("verified_exhausted",self.b.discover_nfl);self.assertEqual(self.p.calls,[])
    def test_jan_probe_before_bill(self):
        self.jan();self.b.call("CBB");self.assertEqual([x[0] for x in self.p.calls],["/sports","/sports/basketball_ncaab/odds"])
        self.assertEqual(self.store.s["spent"],{"NFL":0,"CBB":1});self.assertEqual(self.store.s["remaining"],499)
        self.assertEqual(self.store.s["ledger_month"],"2027-01")
    def test_reset_external_spend_keeps_hold(self):
        self.jan();self.p.used=3;self.assert_block("external_spend_after_reset",lambda:self.b.call("CBB"))
        self.assertEqual(len(self.p.calls),1);self.assert_block("external_spend_after_reset",lambda:self.b.call("CBB"))
    def test_reset_not_yet(self):
        self.jan();self.p.used=500;self.assert_block("external_spend_after_reset",lambda:self.b.call("CBB"))
        self.assertEqual(len(self.p.calls),1)
    def test_nfl_slot_dedupe(self):
        self.jan();tip=self.t+timedelta(hours=2)
        a,_,tm,cache=self.b.call("NFL","abc",tip);self.assertFalse(cache)
        a2,quota,tm2,cache=self.b.call("NFL","abc",tip);self.assertTrue(cache);self.assertEqual(a,a2);self.assertEqual(tm,tm2);self.assertEqual(quota["cost"],0)
        self.t+=timedelta(minutes=40);self.b.call("NFL","abc",tip)
        self.b.call("NFL","abc",tip);self.assertEqual(sum(x[0].endswith("/odds") for x in self.p.calls),2)
        self.assertEqual(self.store.s["spent"]["NFL"],4)
        self.assertTrue(all(x[1].get("bookmakers","fanduel")=="fanduel" for x in self.p.calls))
        self.t=tip;self.assert_block("not_pregame",lambda:self.b.call("NFL","abc",tip))
    def test_external_drain(self):
        self.jan();self.b.call("CBB");self.p.used+=5
        self.assert_block("external_spend_or_counter_change",lambda:self.b.call("CBB"))
        self.assertEqual(sum(x[0].endswith("/odds") for x in self.p.calls),1)
        self.assertEqual(self.store.s["hold"],"external_spend_or_counter_change")
    def test_provider_401_latches(self):
        self.jan();self.p.fail=401
        self.assert_block("provider_http_401",lambda:self.b.call("CBB"));n=len(self.p.calls)
        self.assert_block("provider_http_401",lambda:self.b.call("CBB"));self.assertEqual(n,len(self.p.calls))
        self.assertEqual(self.store.s["history"][-1]["error_code"],"OUT_OF_USAGE_CREDITS")
    def test_429_latches(self):
        self.jan();self.p.fail=429;self.assert_block("provider_http_429",lambda:self.b.call("CBB"))
        self.assertEqual(self.store.s["hold"],"provider_http_429")
    def test_inflight_blocks(self):
        self.jan();self.store.s["pending"]={"id":"stranded"};self.assert_block("broker_busy",lambda:self.b.call("CBB"));self.assertEqual(self.p.calls,[])
    def test_consumer_cap(self):
        self.jan();self.b.call("CBB");self.store.s["spent"]["CBB"]=125
        self.assert_block("consumer_cap_or_reserve",lambda:self.b.call("CBB"));self.assertEqual(len(self.p.calls),2)
    def test_reserve(self):
        self.jan();self.b.call("CBB");self.store.s.update(used=305,remaining=195)
        self.assert_block("consumer_cap_or_reserve",lambda:self.b.call("CBB"));self.assertEqual(len(self.p.calls),2)
    def test_free_discovery(self):
        self.jan();self.assertEqual(self.b.discover_nfl(),[])
        self.assertEqual(self.store.s["spent"],{"NFL":0,"CBB":0});self.assertEqual(self.p.used,0)
    def test_cas_race(self):
        self.jan();sha,s=self.store.load();self.store.save(sha,s)
        self.assert_block("ledger_conflict",lambda:self.b._acquire(sha,s,"CBB"));self.assertEqual(self.p.calls,[])
    def test_missing_headers(self):
        self.assert_block("quota_headers_invalid",lambda:headers3({}))
    def test_deadline(self):
        self.jan();self.assert_block("insufficient_time",lambda:self.b.call("CBB",deadline=self.t+timedelta(seconds=10)));self.assertEqual(self.p.calls,[])
    def test_cutouts(self):
        self.jan();self.assert_block("unallocated_consumer",lambda:self.b.call("MLB"));self.assert_block("outside_early_window",lambda:self.b.call("NFL","abc",self.t+timedelta(hours=13)))
        self.assertEqual(self.p.calls,[])
if __name__=="__main__":unittest.main()
