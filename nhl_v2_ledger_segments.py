"""Read an NHL V2 hash-chained ledger that may be split into continuation segments.

GitHub refuses files over 100 MiB, so since engine lock v1.2 the research ledger is stored as its
original file (e.g. ledger.jsonl, never rewritten) plus numbered continuation segments
(ledger.part-0002.jsonl, ...). The hash chain runs unbroken across them, so the concatenation of the
segments in order is exactly the ledger. With no continuation segments this is the original file."""
from pathlib import Path


def segment_paths(path):
    base = Path(path)
    parts = sorted(base.parent.glob(base.stem + ".part-*" + base.suffix)) if base.parent.exists() else []
    return ([base] if base.exists() else []) + parts


def read_bytes(path):
    paths = segment_paths(path)
    if not paths:
        raise FileNotFoundError(str(path))
    return b"".join(p.read_bytes() for p in paths)


def read_text(path):
    return read_bytes(path).decode("utf-8")
