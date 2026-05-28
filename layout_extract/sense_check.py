"""Post-hoc sense checks as graph aggregates.

Per the design discussion, sense checking is NEVER an in-context LLM
verification of the agent's own output (that path collapses into
confirmation bias). It is always a graph-aggregate operation:

  - **Cheap (enums/booleans)**: a slot whose value is a minority across
    the corpus for the same field gets a `MINORITY_VALUE` flag. The
    population distribution itself is the sense check.
  - **Expensive (text with provenance)**: a slot whose evidence section
    differs from the dominant section for that field across other
    `CORROBORATES` peers gets a `SECTION_OUTLIER` flag.

These flags are written as node attributes on the slot node, not as
mutations of the FieldSlot value. They feed the policy reward function
(via contradiction_rate) and the diagnostic dashboards.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from layout_extract.corpus_graph import CorpusGraph
from layout_extract.doc_graph import DocGraph
from layout_extract.slot import FieldSlot


def write_minority_value_flags(corpus: CorpusGraph) -> int:
    """Tag enum/bool slots whose value is not in the top-2 most common values.

    Top-2 is a structural definition of "majority bloc" — for a binary
    enum (yes/no) it includes both options; for a 5-way enum it includes
    the two dominant categories and flags everything outside that bloc.
    Requires no numeric decision boundary, so the AST threshold guard
    has nothing to challenge.
    """
    written = 0
    for fid in corpus.field_ids():
        try:
            sf = corpus.schema.by_name(fid)
        except KeyError:
            continue
        if not (sf.has_enum() or sf.physical_type == "bool"):
            continue
        slots = [s for s in corpus.slots_for(fid) if s.is_filled()]
        if len(slots) < 3:
            continue
        counts = Counter(str(s.value).strip().lower() for s in slots)
        top_values = {v for v, _ in counts.most_common(2)}
        for s in slots:
            key = str(s.value).strip().lower()
            if key in top_values:
                continue
            node_id = f"slot::{s.doc_id}::{s.field_id}"
            if node_id in corpus.graph:
                flags = corpus.graph.nodes[node_id].setdefault("sense_flags", [])
                if "MINORITY_VALUE" not in flags:
                    flags.append("MINORITY_VALUE")
                    written += 1
    return written


def write_section_context_flags(
    corpus: CorpusGraph,
    *,
    doc_graphs: dict[str, DocGraph],
) -> int:
    """Tag text-with-provenance slots whose evidence section is an outlier
    relative to the dominant section across `CORROBORATES`-linked peers.
    """
    written = 0
    for fid in corpus.field_ids():
        try:
            sf = corpus.schema.by_name(fid)
        except KeyError:
            continue
        if not (sf.physical_type == "text" and sf.provenance_required):
            continue
        slots = [s for s in corpus.slots_for(fid) if s.is_filled() and s.evidence_block_ids]
        if len(slots) < 3:
            continue

        def first_section(slot: FieldSlot) -> str:
            dg = doc_graphs.get(slot.doc_id)
            if dg is None:
                return ""
            for bid in slot.evidence_block_ids:
                blk = dg.block(bid)
                if blk and blk.section_path:
                    return blk.section_path.lower()
            return ""

        sections = [first_section(s) for s in slots]
        counter = Counter(s for s in sections if s)
        if not counter:
            continue
        dominant, _ = counter.most_common(1)[0]
        for slot, sec in zip(slots, sections):
            if not sec:
                continue
            if sec == dominant:
                continue
            node_id = f"slot::{slot.doc_id}::{slot.field_id}"
            if node_id in corpus.graph:
                flags = corpus.graph.nodes[node_id].setdefault("sense_flags", [])
                if "SECTION_OUTLIER" not in flags:
                    flags.append("SECTION_OUTLIER")
                    written += 1
    return written
