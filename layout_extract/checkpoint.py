"""Crash recovery: MinIO checkpoint snapshots after each PDF."""
from __future__ import annotations
import json, subprocess, logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

def mc_cp(src: str, dst: str) -> bool:
    """Upload to MinIO via mc client. Returns True on success."""
    try:
        subprocess.run(
            ["mc", "cp", src, dst],
            check=True, capture_output=True, text=True, timeout=30,
        )
        return True
    except subprocess.CalledProcessError as e:
        logger.error("mc cp %s -> %s failed: %s", src, dst, e.stderr)
        return False

def write_checkpoint(
    *,
    state_root: Path,
    run_id: str,
    doc_id: str,
    pdf_idx: int,
    total_pdfs: int,
    slots_json_path: str | None = None,
    bucket: str = "local/evidence-vault",
) -> dict | None:
    """Snapshot current progress to MinIO after each PDF completes."""
    checkpoint = {
        "run_id": run_id,
        "last_completed_doc_id": doc_id,
        "last_completed_pdf_idx": pdf_idx,
        "total_pdfs": total_pdfs,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "state_root": str(state_root),
        "slots_path": slots_json_path,
    }
    # Write locally first
    cp_path = state_root / f"checkpoint_{run_id}.json"
    cp_path.write_text(json.dumps(checkpoint, indent=2))
    # Upload to MinIO
    dst = f"{bucket}/{run_id}/checkpoint/checkpoint_{run_id}.json"
    ok = mc_cp(str(cp_path), dst)
    if ok:
        logger.info("checkpoint written: %s (pdf %d/%d)", doc_id, pdf_idx + 1, total_pdfs)
    else:
        logger.warning("checkpoint upload failed for %s", doc_id)
    return checkpoint if ok else None

def read_checkpoint(
    run_id: str,
    bucket: str = "local/evidence-vault",
) -> dict | None:
    """Read latest checkpoint from MinIO. Returns None if not found."""
    cp_key = f"{bucket}/{run_id}/checkpoint/checkpoint_{run_id}.json"
    try:
        result = subprocess.run(
            ["mc", "cat", cp_key],
            check=True, capture_output=True, text=True, timeout=15,
        )
        return json.loads(result.stdout)
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        return None

def get_resume_index(
    pdfs: list[Path],
    run_id: str,
    bucket: str = "local/evidence-vault",
) -> int:
    """Check MinIO for checkpoint → return index of NEXT PDF to process."""
    cp = read_checkpoint(run_id, bucket)
    if cp is None:
        return 0
    last_idx = cp.get("last_completed_pdf_idx", -1)
    return last_idx + 1

