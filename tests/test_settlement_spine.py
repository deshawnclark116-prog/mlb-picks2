from datetime import datetime, timezone
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from settlement_spine import pregame_proof, quorum, grade_event, coverage, write_new
from nfl_christmas_settlement import board_rows, board_actual, matching_final, settle


def test_pregame_proof_strict_and_timezone():
    assert pregame_proof("2026-12-25T16:00:00Z","2026-12-25T17:59:59Z","2026-12-25T18:00:00Z")
    assert not pregame_proof("2026-12-25T16:00:00Z","2026-12-25T18:00:00Z","2026-12-25T18:00:00Z")
    with unittest.TestCase().assertRaises(ValueError):
        pregame_proof("2026-12-25T16:00:00","2026-12-25T17:59:59Z","2026-12-25T18:00:00Z")


def test_quorum_and_missing_zero():
    assert quorum({}) == ("AWAITING_OFFICIAL", None)
    assert quorum({"ESPN":0.0}) == ("SINGLE_SOURCE_PROVISIONAL", 0.0)
    assert quorum({"ESPN":0.0,"NFLVERSE":0}) == ("VERIFIED_FINAL",0.0)
    assert quorum({"ESPN":0.0,"NFLVERSE":1}) == ("SOURCE_DISAGREEMENT",None)
    assert quorum({"ESPN":1},True) == ("SOURCE_DISAGREEMENT",None)
    assert settle({"ESPN":1,"NFLVERSE":1},None,False,False) == ("SOURCE_DISAGREEMENT",None)
    assert settle({"ESPN":1},"UNVERIFIED_PREGAME_TIMESTAMP",False,True) == ("UNVERIFIED_PREGAME_TIMESTAMP",None)


def test_append_revision_and_noop():
    a = grade_event("p","SINGLE_SOURCE_PROVISIONAL",2,{"ESPN":2},"t1")
    assert grade_event("p","SINGLE_SOURCE_PROVISIONAL",2,{"ESPN":2},"t2",prior=a) is None
    b = grade_event("p","VERIFIED_FINAL",2,{"ESPN":2,"NFLVERSE":2},"t2",prior=a)
    assert b["supersedes_grade_id"] == a["grade_id"]
    assert b["grade_revision"] == 2 and a["grade_revision"] == 1
    with unittest.TestCase().assertRaises(ValueError):
        grade_event("p","SOURCE_DISAGREEMENT",0,{},"t2")


def test_create_only():
    with TemporaryDirectory() as tmp_path:
        p=Path(tmp_path)/"snapshot"
        write_new(p,b"first")
        with unittest.TestCase().assertRaises(FileExistsError):
            write_new(p,b"changed")
        assert p.read_bytes()==b"first"


def test_coverage_keeps_unsettled():
    rows=[{"model_version":"v2","game_id":"g","settlement_status":s}
        for s in ("VERIFIED_FINAL","SINGLE_SOURCE_PROVISIONAL","IDENTITY_UNRESOLVED")]
    report=coverage(rows)[0]
    assert report["eligible_recovery_predictions"]==3
    assert report["coverage_ratio"]==1/3


def test_publication_board_original_only():
    gid="2026_16_GB_CHI"; kickoff="2026-12-25T18:00:00Z"
    board={"games":[{"game_id":gid,"kickoff_utc":kickoff,
        "horizons":{"T24":{"n_records":1,"model_version":"locked","cutoff":"2026-12-24T18:00:00Z"}}}],
        "row_fields":["game_id","id","player","team","outcome","median"],
        "forecasts":{"T24":[[gid,"original","Smith","GB","rush_yds",44]]}}
    rows=board_rows(board,gid,{"commit_time_utc":"2026-12-25T15:00:00Z"},kickoff)
    assert rows[0][0]=="NEW_ENGINE:locked:T24" and rows[0][2]["median"]==44 and rows[0][3] is None
    assert board_rows(board,gid,{"commit_time_utc":kickoff},kickoff)[0][3]=="UNVERIFIED_PREGAME_TIMESTAMP"


def test_no_missing_player_zero_or_wrong_team_and_ambiguity():
    row={"team":"GB","player":"Alex Smith","outcome":"rush_yds"}
    ep={"team":"GB","name_key":"alex smith","offense_appeared":True,"stats":{"rush_yds":0}}
    assert board_actual(row,None,[],"g")==({},None)
    assert board_actual(row,{"players":[ep]},[],"g")==({"ESPN":0},None)
    assert board_actual(row,{"players":[ep,ep]},[],"g")==({},"IDENTITY_UNRESOLVED")
    assert board_actual(row,{"players":[{**ep,"team":"CHI"}]},[],"g")==({},None)
    assert board_actual(row,{"players":[{**ep,"team":"CHI"}]},[{"game_id":"g","team":"CHI","player_name":"Alex Smith"}],"g")==({},"PARTICIPATION_UNVERIFIED")


def test_final_score_conflict():
    gid="2026_16_GB_CHI"; kickoff="2026-12-25T18:00:00Z"
    es={"kickoff_utc":kickoff,"home_score":3,"away_score":7}
    nv={"kickoff_utc":kickoff,"game_id":gid,"home_team":"CHI","away_team":"GB","home_score":3,"away_score":7}
    assert matching_final(es,nv,gid,kickoff)==(True,False)
    assert matching_final(es,{**nv,"home_score":9},gid,kickoff)==(False,True)
    assert matching_final(es,None,gid,kickoff)==(False,False)


if __name__ == "__main__":
    suite = unittest.TestSuite(unittest.FunctionTestCase(fn) for name, fn in list(globals().items()) if name.startswith("test_"))
    raise SystemExit(0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1)
