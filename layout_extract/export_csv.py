"""Legacy-compatible CSV export.

Per-field columns group an extracted value with provenance:

  Machine headers (parity / programmatic):

    ``<field>``, ``<field>_evidence_quote``, ``<field>_evidence_pages``,
    ``<field>_evidence_section``, ``<field>_status``

  Schema-oriented headers (default for terminal artifacts):

    Titles come from optional JSON ``label`` / ``title`` /
    ``display_name``. Otherwise Title Case ``name``, plus ``(unit)``
    when ``unit`` is set. Auxiliary columns use `` | evidence quote``,
    `` | evidence pages``, etc.

Extended ``to_results_csv`` adds per-slot metrics plus ``source_file`` /
``ingest_kind``.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Literal, Mapping

from field_schema.contract import SchemaContract, SchemaField
from layout_extract.corpus_graph import CorpusGraph
from layout_extract.doc_graph import DocGraph
from layout_extract.quote import derive_pages, derive_quote, derive_section

_IDENTITY_COLUMNS = (
    "filing_id",
    "entity_id",
    "ticker",
    "issuer_name",
    "profile_number",
    "filing_date",
    "filing_type",
    "naics_sector",
    "mechanism",
    "doc_id",
)

_METRIC_SUFFIXES = (
    "precision",
    "recall",
    "policy_hop_radius",
    "geometric_confidence",
    "mesh_final_role",
    "wonder_triggered_post_round0",
    "wonder_round",
)

_KIND_ORDER: tuple[
    Literal["value", "evidence_quote", "evidence_pages", "evidence_section", "status"], ...
] = ("value", "evidence_quote", "evidence_pages", "evidence_section", "status")

_MACHINE_KIND_SUFFIX: dict[str, str] = {
    "value": "",
    "evidence_quote": "_evidence_quote",
    "evidence_pages": "_evidence_pages",
    "evidence_section": "_evidence_section",
    "status": "_status",
}

_LABELED_KIND_SUFFIX: dict[str, str] = {
    "value": "",
    "evidence_quote": " | evidence quote",
    "evidence_pages": " | evidence pages",
    "evidence_section": " | evidence section",
    "status": " | status",
}


def field_csv_base(field: SchemaField) -> str:
    """Human-readable CSV column base before collision handling."""
    lb = (field.label or "").strip()
    if lb:
        return lb
    words = field.name.replace("_", " ").strip().title()
    unit = (field.unit or "").strip()
    if unit:
        return f"{words} ({unit})"
    return words


def _assigned_csv_bases(fields: tuple[SchemaField, ...]) -> dict[str, str]:
    """Map field ``name`` -> unique CSV header base string."""
    bases = [field_csv_base(f) for f in fields]
    ctr = Counter(b.strip().lower() for b in bases)
    taken: set[str] = set()
    out: dict[str, str] = {}
    for f, b in zip(fields, bases):
        candidate = b if ctr[b.strip().lower()] == 1 else f"{b} [{f.name}]"
        while candidate in taken:
            candidate = f"{b} [{f.name}]"
        taken.add(candidate)
        out[f.name] = candidate
    return out


def _metric_suffix_words(suffix: str) -> str:
    return suffix.replace("_", " ")


def _hdr_by_field(schema: SchemaContract, labeled_headers: bool) -> dict[str, dict[str, str]]:
    bases = _assigned_csv_bases(schema.fields) if labeled_headers else {}
    hdr_by_field: dict[str, dict[str, str]] = {}
    for f in schema.fields:
        base = bases.get(f.name, "")
        per_field: dict[str, str] = {}
        for kind in _KIND_ORDER:
            if labeled_headers:
                per_field[kind] = base + _LABELED_KIND_SUFFIX[kind]
            else:
                per_field[kind] = f.name + _MACHINE_KIND_SUFFIX[kind]
        hdr_by_field[f.name] = per_field
    return hdr_by_field


def _legacy_ordered_headers(schema: SchemaContract, hdr_by_field: dict[str, dict[str, str]]) -> list[str]:
    ordered: list[str] = []
    for f in schema.fields:
        h = hdr_by_field[f.name]
        ordered.extend(h[k] for k in _KIND_ORDER)
    return ordered


def _metric_ordered_headers(
    schema: SchemaContract,
    hdr_by_field: dict[str, dict[str, str]],
    labeled_headers: bool,
) -> tuple[list[str], dict[tuple[str, str], str]]:
    cols: list[str] = []
    metric_headers: dict[tuple[str, str], str] = {}
    for f in schema.fields:
        for suf in _METRIC_SUFFIXES:
            if labeled_headers:
                mh = f"{hdr_by_field[f.name]['value']} | {_metric_suffix_words(suf)}"
            else:
                mh = f"{f.name}_{suf}"
            metric_headers[(f.name, suf)] = mh
            cols.append(mh)
    return cols, metric_headers


def to_researcher_csv(
    *,
    corpus: CorpusGraph,
    doc_graphs: Mapping[str, DocGraph],
    out_path: str | Path,
) -> Path:
    """Human-readable CSV for analyst review.

    One row per company. For each field: one value column and one page
    citation column. Nulls are blank. Flags shown as YES/NO. Long quotes
    truncated to 120 chars. No internal pipeline metrics.

    Layout: doc_id | company_name | ticker | <field> | <field> pg | ...
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Build ordered field list — skip pure-calculated and external-lookup
    # fields since they have no LLM-extracted values to show.
    fields = [
        f for f in corpus.schema.fields
        if not f.calculated and not f.external_lookup_enabled
    ]

    # Header: identity cols + (value, pg) per field
    header = ["doc_id", "company_name", "ticker"]
    for f in fields:
        if f.name in ("company_name", "ticker"):
            continue
        label = (f.label or "").strip() or f.name.replace("_", " ").title()
        unit = (f.unit or "").strip()
        col = f"{label} ({unit})" if unit else label
        header.append(col)
        # Only add a page citation column for fields that require provenance
        if f.provenance_required:
            header.append(f"{col} pg")

    def _fmt_value(field: "SchemaField", slot) -> str:
        if slot is None or slot.value is None:
            return ""
        v = slot.value
        if field.physical_type == "text":
            s = str(v).strip().replace("\n", " ")
            return s[:120] + "…" if len(s) > 120 else s
        return str(v)

    def _fmt_pages(slot, dg) -> str:
        if slot is None or not slot.evidence_block_ids or dg is None:
            return ""
        pages = derive_pages(dg, slot.evidence_block_ids)
        if not pages:
            return ""
        return "p." + ",".join(str(p) for p in sorted(set(pages)))

    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        for doc_id in corpus.doc_ids():
            row: dict[str, object] = {c: "" for c in header}
            row["doc_id"] = doc_id
            dg = doc_graphs.get(doc_id)
            # Populate identity shortcuts (header keys are lowercase)
            for id_field in ("company_name", "ticker"):
                slot = corpus.slot(doc_id, id_field)
                if slot and slot.value is not None:
                    row[id_field] = slot.value
            # Populate all other fields
            for f in fields:
                if f.name in ("company_name", "ticker"):
                    continue
                label = (f.label or "").strip() or f.name.replace("_", " ").title()
                unit = (f.unit or "").strip()
                col = f"{label} ({unit})" if unit else label
                slot = corpus.slot(doc_id, f.name)
                row[col] = _fmt_value(f, slot)
                if f.provenance_required:
                    row[f"{col} pg"] = _fmt_pages(slot, dg)
            writer.writerow(row)
    return out


def to_academic_csv(
    *,
    schema: SchemaContract,
    slots: list,  # list[FieldSlot]
    out_path: str | Path,
    year: str = "",
    labeled_headers: bool = True,
    include_text_fields: bool = False,
) -> Path:
    """Academic-grade tabular export. One row per company, one column per field.

    Design constraints:
    - Column names default to human-readable labels from ``field.label`` (falling
      back to title-case ``name`` + unit). Pass ``labeled_headers=False`` to use
      raw snake_case ``name`` keys (machine-readable / legacy behaviour).
    - By default, ``physical_type=text`` fields (exact quotes) are omitted because
      they make the sheet unwieldy. Pass ``include_text_fields=True`` to include
      them — this produces output that matches the golden-label CSV format.
    - Calculated fields are always omitted (no extractable value).
    - Confidence is omitted from the main sheet; a companion ``*_quality.csv``
      is written alongside with per-field fill rates and mean confidence.
    - ``year`` is written as the second column when provided.
    - Binary integer flags (int64, enum [0,1]) are written as ``0`` / ``1`` /
      blank — NOT ``True``/``False`` or ``yes``/``no``.
    """
    include_fields = [
        f for f in schema.fields
        if not f.calculated
        and (include_text_fields or f.physical_type != "text")
    ]

    # Precompute human-readable header bases (collision-free)
    bases = _assigned_csv_bases(tuple(include_fields)) if labeled_headers else {}

    def _col(f: "SchemaField") -> str:
        """Column header for a field — labeled or snake_case."""
        if not labeled_headers:
            return f.name
        # field_csv_base already incorporates the unit when no label is set,
        # and returns the label verbatim (which may already carry the unit).
        return field_csv_base(f)

    # Build slot index
    slot_map: dict[tuple[str, str], object] = {}
    doc_ids_seen: list[str] = []
    doc_id_set: set[str] = set()
    for slot in slots:
        slot_map[(slot.doc_id, slot.field_id)] = slot
        if slot.doc_id not in doc_id_set:
            doc_id_set.add(slot.doc_id)
            doc_ids_seen.append(slot.doc_id)

    # Identity column names — labeled or raw
    id_company = "Company" if labeled_headers else "company"
    id_ticker  = "Ticker"  if labeled_headers else "ticker"
    id_year    = "Year"    if labeled_headers else "year"

    # Header: identity + optional year + one value col per included field
    header = [id_company, id_ticker]
    if year:
        header.append(id_year)
    col_by_name: dict[str, str] = {}  # field.name → header string
    for f in include_fields:
        if f.name in ("company_name", "ticker"):
            continue
        col = _col(f)
        col_by_name[f.name] = col
        header.append(col)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    def _fmt(field: "SchemaField", slot) -> str:
        if slot is None or slot.status not in ("filled",) or slot.value is None:
            return ""
        v = slot.value
        if isinstance(v, bool):
            return "1" if v else "0"
        if isinstance(v, float):
            return str(int(v)) if v == int(v) else f"{v:g}"
        return str(v).strip()

    rows_out = []
    for doc_id in doc_ids_seen:
        row: dict[str, str] = {c: "" for c in header}
        co_slot = slot_map.get((doc_id, "company_name"))
        tk_slot = slot_map.get((doc_id, "ticker"))
        row[id_company] = _fmt(schema.by_name("company_name"), co_slot) if co_slot else ""
        row[id_ticker]  = _fmt(schema.by_name("ticker"), tk_slot) if tk_slot else ""
        if year:
            row[id_year] = year
        for f in include_fields:
            if f.name in ("company_name", "ticker"):
                continue
            slot = slot_map.get((doc_id, f.name))
            row[col_by_name[f.name]] = _fmt(f, slot)
        rows_out.append(row)

    # Sort by company name for readability
    rows_out.sort(key=lambda r: r.get(id_company, "").lower())

    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows_out)

    # Companion quality sheet: fill rate + mean confidence + description per field
    quality_path = out.with_name(out.stem + "_quality.csv")
    q_header = ["field", "physical_type", "required", "n_filled", "n_total",
                "fill_pct", "mean_conf", "description"]
    n_docs = len(doc_ids_seen)
    with quality_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=q_header)
        writer.writeheader()
        for f in schema.fields:
            field_slots = [
                slot_map[(d, f.name)]
                for d in doc_ids_seen
                if (d, f.name) in slot_map
            ]
            n_filled = sum(1 for s in field_slots if s.status == "filled")
            confs = [float(s.confidence) for s in field_slots if s.status == "filled"]
            writer.writerow({
                "field": f.name,
                "physical_type": f.physical_type,
                "required": "Y" if f.required else "",
                "n_filled": n_filled,
                "n_total": n_docs,
                "fill_pct": f"{100 * n_filled / n_docs:.1f}" if n_docs else "0",
                "mean_conf": f"{sum(confs)/len(confs):.3f}" if confs else "",
                "description": getattr(f, "description", "") or "",
            })

    # Field dictionary: one row per column, human-readable reference sheet.
    # This is the companion that answers "what does esg_report_flag mean?"
    dict_path = out.with_name(out.stem + "_field_dict.csv")
    dict_header = ["column", "type", "unit", "required", "encoding", "description"]
    with dict_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=dict_header)
        writer.writeheader()
        for f in schema.fields:
            # Encoding hint: flags are 0/1; enums list allowed values; numeric show unit
            if f.physical_type == "bool" or (f.has_enum() and set(f.enum or []) <= {"0", "1", 0, 1}):
                encoding = "0 = no, 1 = yes"
            elif f.has_enum():
                encoding = "enum: " + " | ".join(str(v) for v in (f.enum or [])[:8])
            elif f.physical_type in ("float64", "decimal", "int64"):
                encoding = f"numeric ({getattr(f, 'unit', '') or 'no unit'})"
            else:
                encoding = f.physical_type
            writer.writerow({
                "column": f.name,
                "type": f.physical_type,
                "unit": getattr(f, "unit", "") or "",
                "required": "Y" if f.required else "",
                "encoding": encoding,
                "description": getattr(f, "description", "") or "",
            })

    return out


def to_schema_csv(
    *,
    schema: SchemaContract,
    slots: list,  # list[FieldSlot]
    out_path: str | Path,
    header_source: Literal["label", "name"] = "label",
    include_calculated_fields: bool = True,
) -> Path:
    """Export one column per schema field in schema order.

    This is the strict, domain-agnostic contract export:
    - Output shape is defined by the input schema.
    - Column order follows schema field order.
    - Column names come directly from schema ``label`` (or ``name`` when
      ``header_source='name'``). No inferred unit suffixes are added.
    - No extra identity/quality/provenance columns are appended.
    """
    include_fields = [
        f for f in schema.fields
        if include_calculated_fields or not f.calculated
    ]

    # Header names are direct schema labels/names, with deterministic
    # disambiguation only when duplicates exist.
    raw_headers: list[str] = []
    for f in include_fields:
        if header_source == "name":
            raw_headers.append(f.name)
        else:
            label = (f.label or "").strip()
            raw_headers.append(label if label else f.name)

    seen: Counter[str] = Counter()
    headers: list[str] = []
    for f, h in zip(include_fields, raw_headers):
        seen[h] += 1
        if raw_headers.count(h) > 1:
            headers.append(f"{h} [{f.name}]")
        else:
            headers.append(h)
    col_by_name = {f.name: h for f, h in zip(include_fields, headers)}

    # Build slot index and document order
    slot_map: dict[tuple[str, str], object] = {}
    doc_ids_seen: list[str] = []
    doc_id_set: set[str] = set()
    for slot in slots:
        slot_map[(slot.doc_id, slot.field_id)] = slot
        if slot.doc_id not in doc_id_set:
            doc_id_set.add(slot.doc_id)
            doc_ids_seen.append(slot.doc_id)

    def _fmt(slot) -> str:
        if slot is None or slot.status != "filled" or slot.value is None:
            return ""
        v = slot.value
        if isinstance(v, bool):
            return "1" if v else "0"
        if isinstance(v, float):
            return str(int(v)) if v == int(v) else f"{v:g}"
        return str(v).strip()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        for doc_id in doc_ids_seen:
            row: dict[str, str] = {h: "" for h in headers}
            for f in include_fields:
                slot = slot_map.get((doc_id, f.name))
                row[col_by_name[f.name]] = _fmt(slot)
            writer.writerow(row)
    return out


def to_slots_csv(
    *,
    schema: SchemaContract,
    slots: list,  # list[FieldSlot] — late import to avoid cycle
    out_path: str | Path,
    labeled_headers: bool = True,
) -> Path:
    """Fast CSV export directly from a slot list — no DocGraph, no congruency.

    Suitable for partial-run inspection and streaming export. Evidence quotes
    and page citations are omitted (block IDs are not resolved without DocGraph).
    One row per doc_id; columns are value + status per field.

    Called by ``scripts/fast_export.py`` against the live slot store.
    """
    bases = _assigned_csv_bases(schema.fields) if labeled_headers else {}

    # Collect slots into a dict keyed by (doc_id, field_id)
    slot_map: dict[tuple[str, str], object] = {}
    doc_ids_seen: list[str] = []
    doc_id_set: set[str] = set()
    for slot in slots:
        key = (slot.doc_id, slot.field_id)
        slot_map[key] = slot
        if slot.doc_id not in doc_id_set:
            doc_id_set.add(slot.doc_id)
            doc_ids_seen.append(slot.doc_id)

    # Build header
    header: list[str] = ["doc_id"]
    col_by_field: dict[str, str] = {}
    status_col_by_field: dict[str, str] = {}
    for f in schema.fields:
        if labeled_headers:
            base = bases.get(f.name, f.name.replace("_", " ").title())
            unit = (f.unit or "").strip()
            col = f"{base} ({unit})" if unit else base
        else:
            col = f.name
        col_by_field[f.name] = col
        status_col = f"{col} | status" if labeled_headers else f"{f.name}_status"
        status_col_by_field[f.name] = status_col
        header.append(col)
        header.append(status_col)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        for doc_id in doc_ids_seen:
            row: dict[str, object] = {c: "" for c in header}
            row["doc_id"] = doc_id
            for f in schema.fields:
                slot = slot_map.get((doc_id, f.name))
                col = col_by_field[f.name]
                sc = status_col_by_field[f.name]
                if slot is None:
                    continue
                row[col] = slot.value if slot.value is not None else ""
                row[sc] = slot.status
            writer.writerow(row)
    return out


def _ingest_kind(path: Path) -> Literal["pdf", "artifact"]:
    return "pdf" if path.suffix.lower() == ".pdf" else "artifact"


def to_legacy_csv(
    *,
    corpus: CorpusGraph,
    doc_graphs: Mapping[str, DocGraph],
    out_path: str | Path,
    labeled_headers: bool = True,
) -> Path:
    """Write the corpus to a legacy-shaped CSV. Returns the resolved path."""
    hdr_by_field = _hdr_by_field(corpus.schema, labeled_headers)
    cols = list(_IDENTITY_COLUMNS) + _legacy_ordered_headers(corpus.schema, hdr_by_field)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for doc_id in corpus.doc_ids():
            row: dict[str, object] = {c: "" for c in cols}
            row["doc_id"] = doc_id
            doc_graph = doc_graphs.get(doc_id)
            for f in corpus.schema.fields:
                h = hdr_by_field[f.name]
                slot = corpus.slot(doc_id, f.name)
                if slot is None:
                    row[h["value"]] = ""
                    row[h["status"]] = ""
                    continue
                row[h["value"]] = slot.value if slot.value is not None else ""
                row[h["status"]] = slot.status
                if doc_graph and slot.evidence_block_ids:
                    row[h["evidence_quote"]] = derive_quote(doc_graph, slot.evidence_block_ids)
                    row[h["evidence_pages"]] = ",".join(
                        str(p) for p in derive_pages(doc_graph, slot.evidence_block_ids)
                    )
                    row[h["evidence_section"]] = derive_section(
                        doc_graph, slot.evidence_block_ids
                    )
            writer.writerow(row)
    return out


def to_results_csv(
    *,
    corpus: CorpusGraph,
    doc_graphs: Mapping[str, DocGraph],
    source_paths_by_doc: Mapping[str, str | Path],
    out_path: str | Path,
    labeled_headers: bool = True,
) -> Path:
    """CSV with legacy parity columns plus per-field metrics and source path."""
    hdr_by_field = _hdr_by_field(corpus.schema, labeled_headers)
    metric_cols, metric_headers = _metric_ordered_headers(
        corpus.schema, hdr_by_field, labeled_headers
    )
    cols = (
        list(_IDENTITY_COLUMNS)
        + _legacy_ordered_headers(corpus.schema, hdr_by_field)
        + metric_cols
        + ["source_file", "ingest_kind"]
    )
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for doc_id in corpus.doc_ids():
            row: dict[str, object] = {c: "" for c in cols}
            row["doc_id"] = doc_id
            doc_graph = doc_graphs.get(doc_id)
            raw_path = source_paths_by_doc.get(doc_id)
            if raw_path:
                src = Path(str(raw_path))
                row["source_file"] = str(src)
                row["ingest_kind"] = _ingest_kind(src)
            for f in corpus.schema.fields:
                h = hdr_by_field[f.name]
                slot = corpus.slot(doc_id, f.name)
                if slot is None:
                    row[h["value"]] = ""
                    row[h["status"]] = ""
                    for suf in _METRIC_SUFFIXES:
                        row[metric_headers[(f.name, suf)]] = ""
                    continue
                row[h["value"]] = slot.value if slot.value is not None else ""
                row[h["status"]] = slot.status
                row[metric_headers[(f.name, "precision")]] = slot.precision
                row[metric_headers[(f.name, "recall")]] = slot.recall
                row[metric_headers[(f.name, "policy_hop_radius")]] = slot.policy_hop_radius
                row[metric_headers[(f.name, "geometric_confidence")]] = slot.confidence_geometric()
                row[metric_headers[(f.name, "mesh_final_role")]] = slot.mesh_final_role
                row[metric_headers[(f.name, "wonder_triggered_post_round0")]] = int(
                    slot.wonder_triggered_post_round0
                )
                row[metric_headers[(f.name, "wonder_round")]] = slot.wonder_round
                if doc_graph and slot.evidence_block_ids:
                    row[h["evidence_quote"]] = derive_quote(doc_graph, slot.evidence_block_ids)
                    row[h["evidence_pages"]] = ",".join(
                        str(p) for p in derive_pages(doc_graph, slot.evidence_block_ids)
                    )
                    row[h["evidence_section"]] = derive_section(
                        doc_graph, slot.evidence_block_ids
                    )
            writer.writerow(row)
    return out
