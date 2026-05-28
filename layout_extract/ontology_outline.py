"""Generate ontology outline markdown from filled slots."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from field_schema.contract import SchemaContract
from layout_extract.corpus_graph import CorpusGraph


def export_ontology_outline(
    corpus: CorpusGraph,
    *,
    schema: SchemaContract,
    output_path: str | Path,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Ontology Outline\n",
        f"Project `{schema.project_name}` — {len(corpus.doc_ids())} documents observed.\n",
    ]

    for field in schema.fields:
        vals = []
        if field.has_enum() or field.physical_type == "category" or field.type == "category":
            for slot in corpus.slots_for(field.name):
                if slot.status == "filled" and slot.value is not None:
                    vals.append(slot.value)

        if not vals:
            continue

        ctr = Counter(str(v) for v in vals if v is not None)
        lines.append(f"\n## `{field.name}`")
        if field.description:
            lines.append(f"\n_{field.description}_")
        lines.append(f"\nObserved {len(vals)} occurrences ({len(ctr)} unique).\n")

        total = len(vals)
        for val, count in ctr.most_common():
            pct = 100.0 * count / max(1, total)
            lines.append(f"- `{val}` — {count}x ({pct:.1f}%)\n")

    out.write_text("\n".join(lines), encoding="utf-8")
    return out
