"""Persistence for FieldSlot results.

Layout: state/slots/{doc_id}.jsonl — one slot per line. The slot is a
reference (block IDs only); verbatim quotes are derived on demand from the
DocGraph at export time.
"""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Iterable

from layout_extract.slot import FieldSlot
from layout_extract.format_mapper import normalize_field


def _slot_from_record(d: dict) -> FieldSlot:
    d = dict(d)
    d["evidence_block_ids"] = tuple(d.get("evidence_block_ids", ()))
    d.setdefault("precision", 1.0)
    d.setdefault("recall", 1.0)
    d.setdefault("policy_hop_radius", 0)
    d.setdefault("wonder_triggered_post_round0", False)
    d.setdefault("mesh_final_role", "contributor")
    allowed = {f.name for f in fields(FieldSlot)}
    kwargs = {name: d[name] for name in allowed if name in d}
    return FieldSlot(**kwargs)


def slots_dir(state_root: str | Path) -> Path:
    return Path(state_root) / "slots"


def slots_path(state_root: str | Path, doc_id: str) -> Path:
    return slots_dir(state_root) / f"{doc_id}.jsonl"


def write_slots(state_root: str | Path, doc_id: str, slots: Iterable[FieldSlot]) -> Path:
    p = slots_path(state_root, doc_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for s in slots:
            d = asdict(s)
            d["evidence_block_ids"] = list(d["evidence_block_ids"])
            fh.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")
    return p


def read_slots(state_root: str | Path, doc_id: str) -> list[FieldSlot]:
    p = slots_path(state_root, doc_id)
    if not p.exists():
        return []
    out: list[FieldSlot] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.append(_slot_from_record(json.loads(line)))
    return out


def read_all_slots(state_root: str | Path) -> list[FieldSlot]:
    out: list[FieldSlot] = []
    sd = slots_dir(state_root)
    if not sd.exists():
        return out
    for jsonl in sorted(sd.glob("*.jsonl")):
        with jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                out.append(_slot_from_record(json.loads(line)))
    return out
