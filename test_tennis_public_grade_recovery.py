import unittest
import sys
import types
from unittest.mock import patch
# The public grader retains legacy helper imports, which are not needed by
# these source-only fixture tests.
try:
    import tennis_serving_builder_a
except ModuleNotFoundError as exc:
    if exc.name != "tennis_serving_builder_a":
        raise
    stub = types.ModuleType("tennis_serving_builder_a")
    stub.fetch_espn_schedule = lambda *a: None
    stub.SINGLES_GROUPING = {"atp": "men's singles", "wta": "women's singles"}
    sys.modules["tennis_serving_builder_a"] = stub
import tennis_grade_record_a as public
import tennis_firstseen_production_backtest as strict


def original(market, pick, **extra):
    return dict(tour="atp", competition_id="123", espn_date="20261230",
                player1="Player One", player2="Player Two",
                market=market, pick=pick, model_prob=.7,
                start_time_utc="2026-12-30T15:00:00Z",
                logged_at="2026-12-30T14:00:00Z", **extra)


def final():
    return {"date":"2026-12-30T15:00:00Z",
            "competitors":[
               {"athlete":{"displayName":"Player One"}, "winner":True,
                "linescores":[{"value":6,"winner":True},{"value":6,"winner":True}]},
               {"athlete":{"displayName":"Player Two"}, "winner":False,
                "linescores":[{"value":4},{"value":4}]}]}


def grade(ledger, comp=None):
    return strict.audit(ledger, {("atp","20261230"):{"123":comp or final()}})


class PublicRecoveryTest(unittest.TestCase):
    def test_legacy_markets_and_missing_ml_and_push(self):
        ledger = [original("moneyline","Player One ML"),
                  original("set_betting","Player One 2-0"),
                  original("total_games","OVER 20",line=20)]
        r = public.build_verified_record(grade(ledger),ledger)
        self.assertEqual(r["summary"],dict(total=3,hits=2,misses=0,pushes=1,settled=2,hit_rate=100.0))
        self.assertEqual(r["by_market"]["moneyline"]["hits"],1)
        self.assertEqual(r["ungraded"],0)
        self.assertTrue(r["results"][0]["unagraded"])
        self.assertEqual(len({public._key(x) for x in r["results"]}),3)

    def test_wrong_players_quarantined(self):
        ledger = [original("moneyline","Player One ML")]
        c = final()
        c["competitors"][1]["athlete"]["displayName"]="Substitute"
        r = public.build_verified_record(grade(ledger,c),ledger)
        self.assertEqual(r["summary"]["total"],0)
        self.assertEqual(r["excluded_by_reason"],{"ESPN_FINAL_PLAYERS_NOT_ORIGINAL_PICK_PLAYERS":1})

    def test_retirement_quarantined(self):
        ledger = [original("moneyline","Player One ML")]
        c=final(); c["status"]={"detail":"Retirement"}
        r=public.build_verified_record(grade(ledger,c),ledger)
        self.assertEqual(r["ungraded"],1)
        self.assertEqual(r["excluded_by_reason"],{"FINAL_INCOMPLETE_RETIREMENT_OR_WALKOVER":1})

    def test_duplicate_does_not_become_second_grade(self):
        p=original("moneyline","Player One ML"); ledger=[p,p.copy()]
        r=public.build_verified_record(grade(ledger),ledger)
        self.assertEqual(r["summary"]["total"],1)
        self.assertEqual(r["excluded_by_reason"],{"DUPLICATE_FIRST_SEEN_PICK_KEY":1})

    def test_poststart_not_scored(self):
        p=original("moneyline","Player One ML"); p["logged_at"]=p["start_time_utc"]
        r=public.build_verified_record(grade([p]),[p])
        self.assertEqual(r["ungraded"],1)

    def test_perth_and_sydney_offset_and_strict_actual_start(self):
        # Same absolute instants, independently expressed in host-local offsets.
        for local, utc, past, late in [
            ("2027-01-01T10:00:00+08:00", "2027-01-01T02:00:00Z",
             "2026-12-31T20:59:59-05:00", "2026-12-31T21:00:00-05:00"),
            ("2027-01-02T10:30:00+11:00", "2027-01-01T23:30:00Z",
             "2027-01-01T18:29:59-05:00", "2027-01-01T18:30:00-05:00"),
        ]:
            with self.subTest(local=local):
                self.assertEqual(strict.moment(local), strict.moment(utc))
                p=original("moneyline","Player One ML")
                p["start_time_utc"]=utc
                p["logged_at"]=past
                c=final(); c["date"]=local
                self.assertEqual(grade([p],c)["scored"],1)
                p["logged_at"]=late
                self.assertEqual(grade([p],c)["scored"],0)
                # A later original timestamp cannot rescue a provider-poststart row.
                p["start_time_utc"]="2027-01-03T00:00:00Z"
                self.assertEqual(grade([p],c)["scored"],0)

    def test_failed_source_blocks_publication(self):
        p=original("moneyline","Player One ML")
        a=grade([p]); a["unavailable_scoreboard_groups"]=[("atp","20261230")]
        with self.assertRaises(ValueError): public.build_verified_record(a,[p])

    def test_regression_blocks_changed_or_lost_grade(self):
        p=original("moneyline","Player One ML")
        a=grade([p]); record=public.build_verified_record(a,[p])
        public.verify_no_regression(record,a["results"])
        for changed in ({"results":[]},{"results":[{**record["results"][0],"result":"miss"}]}):
            with self.assertRaises(ValueError): public.verify_no_regression(changed,a["results"])

    def test_unknown_market_fails_even_if_not_final(self):
        p = original("aces", "OVER 4")
        with self.assertRaisesRegex(ValueError, "unhandled_market"):
            public.build_verified_record(grade([p]), [p])

    def test_legacy_migration_retains_every_row_and_is_immutable(self):
        p=original("moneyline","Player One ML")
        r=public.build_verified_record(grade([p]),[p])
        matched={**r["results"][0]}
        absent={**matched,"pick":"Player Two ML","result":"miss"}
        prior={"results":[matched,absent],"last_updated":"previous"}
        m=public.migrate_legacy(prior,r)
        self.assertEqual(m["counts"],{"SUPERSEDED_BY_VERIFIED_SAME_OUTCOME":1,
                         "QUARANTINED_NO_STRICT_VERIFIED_MATCH":1})
        self.assertEqual(m["rows"][1]["original_legacy_row"],absent)
        r["legacy_migration"]=m
        self.assertEqual(public.migrate_legacy(r,{"results":[]}),m)

    def test_reconciliation_blocks_inconsistent_count(self):
        p=original("moneyline","Player One ML"); a=grade([p]); a["scored"]=2
        with self.assertRaises(ValueError): public.build_verified_record(a,[p])

if __name__=="__main__": unittest.main()
