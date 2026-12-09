import hashlib
import json

import nhl_v2_ledger_segments as S
from nhl_v2_independent_schedule_sla import verify_ledger


def _row(prev, seq):
    r = {"record_type": "NOTE", "seq": seq, "prev_hash": prev}
    r["row_hash"] = hashlib.sha256(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    return r


def test_segments_read_in_order_and_chain_verifies_across_them(tmp_path):
    prev, rows = "0" * 64, []
    for i in range(5):
        r = _row(prev, i); rows.append(r); prev = r["row_hash"]
    line = lambda r: json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    base = tmp_path / "ledger.jsonl"
    base.write_text("".join(line(r) for r in rows[:2]))
    (tmp_path / "ledger.part-0002.jsonl").write_text("".join(line(r) for r in rows[2:4]))
    (tmp_path / "ledger.part-0003.jsonl").write_text(line(rows[4]))
    (tmp_path / "graded.jsonl").write_text("unrelated\n")
    assert [p.name for p in S.segment_paths(base)] == ["ledger.jsonl", "ledger.part-0002.jsonl", "ledger.part-0003.jsonl"]
    got, _ = verify_ledger(base)
    assert [r["seq"] for r in got] == [0, 1, 2, 3, 4]


def test_single_file_is_unchanged(tmp_path):
    base = tmp_path / "ledger.jsonl"
    base.write_bytes(b'{"a":1}\n')
    assert S.read_bytes(base) == b'{"a":1}\n' and S.segment_paths(base) == [base]
