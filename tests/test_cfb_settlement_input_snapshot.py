import json,sqlite3,tempfile,unittest
from pathlib import Path
import cfb_grade_record_a as grader
from cfb_settlement_input_snapshot import capture, verify, digest
class T(unittest.TestCase):
    def setup_fixture(self,root,stale=False):
        db=root/"input.sqlite"; ledger=root/"picks.jsonl"; record=root/"record.json"
        with sqlite3.connect(db) as c:
            c.executescript("""CREATE TABLE games(game_id TEXT,season INTEGER,week INTEGER,kickoff_utc TEXT,home_team TEXT,away_team TEXT,home_points INTEGER,away_points INTEGER);
            CREATE TABLE schedule_snapshot(game_id TEXT,espn_status TEXT);
            CREATE TABLE player_games(player_id TEXT,game_id TEXT,season INTEGER,week INTEGER,rushing_yards INTEGER);
            INSERT INTO games VALUES('42',2026,1,'2026-09-01T19:00:00Z','A','B',24,14);
            INSERT INTO schedule_snapshot VALUES('42','STATUS_FINAL');
            INSERT INTO player_games VALUES('10','42',2026,1,68);""")
        base={"season":2026,"week":1,"game_id":"42","team":"A","opponent":"B","logged_at":"2026-09-01T17:00:00Z","kickoff_utc":"2026-09-01T19:00:00Z","model_prob":0.6}
        entries=[dict(base,market="moneyline",pick="A ML",line=None,player_id=None),dict(base,market="rushing_yards",pick="OVER 50.5",line=50.5,player_id="10"),dict(base,market="rushing_yards",pick="OVER 20.5",line=20.5,player_id="11")]
        ledger.write_text("".join(json.dumps(e)+"\n" for e in entries))
        with sqlite3.connect(db) as c:
            c.row_factory=sqlite3.Row
            games,snap=grader.load_games(c);rows=grader.load_player_rows(c,entries)
        grades,u,e,a=grader.evaluate(entries,games,rows,snap)
        if stale:grades=grades[:-1]
        record.write_text(json.dumps({"results":grades,"forward_evaluation":{"ungraded":u,"excluded":e,"audit":a},"last_updated":grader.now_utc()}))
        return db,ledger,record
    def test_roundtrip_and_nonmutation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);db,l,r=self.setup_fixture(root)
            before=[digest(x) for x in (db,l,r)]
            x=capture(db,l,r,root/"snapshot","fixture")
            self.assertTrue(x["reproducible"]);self.assertEqual(x["canonical_rows"],3);self.assertEqual(x["ungraded"],{"player_no_stat_line_after_final":1})
            self.assertTrue(verify(root/"snapshot")["pass"])
            self.assertEqual(before,[digest(x) for x in (db,l,r)])
            # Existing snapshot may never be overwritten.
            with self.assertRaises(FileExistsError):capture(db,l,r,root/"snapshot","fixture")
    def test_stale_record_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);db,l,r=self.setup_fixture(root,True)
            x=capture(db,l,r,root/"snapshot","fixture")
            self.assertFalse(x["reproducible"]);self.assertFalse(verify(root/"snapshot")["pass"])
    def test_changed_receipt_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);db,l,r=self.setup_fixture(root)
            capture(db,l,r,root/"snapshot","fixture")
            (root/"snapshot"/"predictions.jsonl").write_text("incorrect")
            with self.assertRaisesRegex(ValueError,"HASH_MISMATCH"):verify(root/"snapshot")
if __name__=="__main__":unittest.main(verbosity=2)
