"""Post-run artifact bundle + manifest for Hermes and downstream tools."""

from __future__ import annotations

import datetime as dt
import json
from collections import defaultdict
from collections.abc import Mapping as AbcMapping
from dataclasses import asdict
from pathlib import Path

from extract_policy.policy_store import PolicyStore
from field_schema.contract import SchemaContract
from layout_extract.export_csv import to_results_csv
from layout_extract.graph_report import build_graph_report_json, write_graph_report
from layout_extract.ontology_outline import export_ontology_outline
from layout_extract.runner import CorpusRunResult
from layout_extract.token_usage import current_tracker, write_token_usage_json
from layout_extract.wonder import iter_queue


def _bare_path(path: Path, root: Path) -> str:
    rp = path.resolve()
    rr = root.resolve()
    try:
        return str(rp.relative_to(rr))
    except ValueError:
        return str(rp)


def wonder_queue_summary(state_root: Path, run_id: str) -> dict[str, object]:
    """Rough queue stats for observability (non-fatal if queue is absent)."""
    per_field: dict[str, int] = defaultdict(int)
    total = 0
    for req in iter_queue(state_root, run_id):
        total += 1
        fid = getattr(req, "origin_field_id", "") or getattr(req, "schema_field_name", "")
        if isinstance(fid, str) and fid:
            per_field[fid] += 1

    serialized: list[dict[str, object]] = []
    wq_root = state_root / "wonder_queue" / run_id
    if wq_root.is_dir():
        for p in sorted(wq_root.glob("*.jsonl")):
            doc_id = p.stem
            n = 0
            try:
                with p.open("r", encoding="utf-8") as fh:
                    n = sum(1 for line in fh if line.strip())
            except OSError:
                n = 0
            serialized.append({"doc_id": doc_id, "pending_requests": n})
    return {
        "total_requests_emitted": total,
        "per_field": dict(per_field),
        "files": serialized,
    }


def write_policy_snapshot(path: Path, policy_store: PolicyStore) -> Path:
    data = {
        "exported_at": dt.datetime.utcnow().isoformat() + "Z",
        "fields": {fid: asdict(policy_store.get(fid)) for fid in sorted(policy_store.all_field_ids())},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def write_artifact_bundle(
    *,
    result: CorpusRunResult,
    schema: SchemaContract,
    policy_store: PolicyStore,
    schema_sha: str | None = None,
    supplementary_paths: AbcMapping[str, Path | str] | None = None,
    print_manifest_line: bool = True,
) -> Path:
    """Write graph report, ontology, token usage, policy snapshot, extended CSV, manifest."""
    root = Path(result.state_root)
    corpus = result.corpus_graph
    if corpus is None:
        raise ValueError("cannot write artifacts without corpus_graph")

    doc_graphs = {doc_id: dr.doc_graph for doc_id, dr in result.docs.items()}
    bindings = {doc_id: dr.binding for doc_id, dr in result.docs.items()}
    source_paths = {doc_id: dr.pdf_path for doc_id, dr in result.docs.items()}

    paths: dict[str, str] = {}

    results_csv = to_results_csv(
        corpus=corpus,
        doc_graphs=doc_graphs,
        source_paths_by_doc=source_paths,
        out_path=root / "results.csv",
    )
    paths["results_csv"] = _bare_path(results_csv, root)

    ont_path = export_ontology_outline(corpus, schema=schema, output_path=root / "ontology_outline.md")
    paths["ontology_outline_md"] = _bare_path(Path(ont_path), root)

    gr = build_graph_report_json(
        doc_graphs=doc_graphs,
        bindings=bindings,
        state_root=root,
        run_id=result.run_id,
        schema=schema,
    )
    gr_path = write_graph_report(root / "graph_report.json", gr)
    paths["graph_report_json"] = _bare_path(gr_path, root)

    tu_path = write_token_usage_json(root / "token_usage.json", current_tracker())
    if tu_path is not None:
        paths["token_usage_json"] = _bare_path(tu_path, root)

    ps_path = write_policy_snapshot(root / "policy_snapshot.json", policy_store)
    paths["policy_snapshot_json"] = _bare_path(ps_path, root)

    if supplementary_paths:
        for key, val in supplementary_paths.items():
            paths[key] = _bare_path(Path(val), root)

    manifest_payload: dict[str, object] = {
        "run_id": result.run_id,
        "written_at": dt.datetime.utcnow().isoformat() + "Z",
        "schema_project": schema.project_name,
        "schema_sha256": schema_sha or "",
        "artifacts": paths,
        "summaries": {
            "document_count": len(result.docs),
            "failed_documents": len(result.failed_docs),
            "wonder_findings_count": result.wonder_findings_count,
            "rescued_by_wonder_count": result.rescued_by_wonder_count,
            "soft_filled_count": result.soft_filled_count,
            "finalize_downgrade_count": result.finalize_downgrade_count,
            "null_inferred_promoted_to_wonder_count": result.null_inferred_promoted_to_wonder_count,
            "wonder_queue": wonder_queue_summary(root, result.run_id),
            "population_reports": [
                {
                    "field_id": r.field_id,
                    "nullable": r.nullable,
                    "required": r.required,
                    "n_total": r.n_total,
                    "n_filled": r.n_filled,
                    "fill_rate": r.fill_rate,
                }
                for r in result.population_reports
            ],
        },
    }
    mf = root / "artifacts_manifest.json"
    mf.parent.mkdir(parents=True, exist_ok=True)
    mf.write_text(json.dumps(manifest_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if print_manifest_line:
        print(f"ARTIFACT_MANIFEST:{mf.resolve()}")
    return mf
