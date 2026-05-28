"""Tier 0 worker — httpx direct JSON/REST endpoint drainer.

Consumes ExternalLookupRequests whose recipe has a confirmed Tier 0 endpoint
(a direct JSON API call, no browser required).  This is the cheapest execution
path: pure HTTP, no LLM, no browser.

Usage (standalone):
    python -m layout_extract.tier0_worker --state state --run-id <id>
    python -m layout_extract.tier0_worker --state state --run-id <id> --concurrency 8

The worker is also importable for use by wren_run_mandate.py and other scripts.

Environment:
    WEBSHARE_PROXY_LIST   Comma-separated proxy URLs for rotation
                          e.g. http://user:pass@host:port,http://...
    TIER0_CONCURRENCY     Default concurrency (default 4)
    TIER0_RATE_LIMIT_RPS  Default requests/sec per domain (default 2.0)
    TIER0_TIMEOUT_SEC     httpx timeout (default 20)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import time
from itertools import cycle
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from layout_extract.external_lookup import (
    ExternalLookupFinding,
    ExternalLookupRequest,
    enqueue_request,
    iter_requests,
    queue_dir,
)
from layout_extract.recipe_registry import Recipe, RecipeRegistry, get_registry
from layout_extract.scrape_router import Tier, route

log = logging.getLogger(__name__)

_DEFAULT_CONCURRENCY = int(os.getenv("TIER0_CONCURRENCY", "4"))
_DEFAULT_RPS = float(os.getenv("TIER0_RATE_LIMIT_RPS", "2.0"))
_DEFAULT_TIMEOUT = float(os.getenv("TIER0_TIMEOUT_SEC", "20"))


# ── proxy helpers ─────────────────────────────────────────────────────────────

def _build_proxy_cycle() -> cycle | None:
    raw = os.getenv("WEBSHARE_PROXY_LIST", "").strip()
    if not raw:
        return None
    proxies = [p.strip() for p in raw.split(",") if p.strip()]
    return cycle(proxies) if proxies else None


_PROXY_CYCLE: cycle | None = _build_proxy_cycle()


def _next_proxy() -> dict | None:
    if _PROXY_CYCLE is None:
        return None
    url = next(_PROXY_CYCLE)
    return {"http://": url, "https://": url}


# ── template rendering ────────────────────────────────────────────────────────

def _render_url(template: str, inputs: list[dict], source_url: str) -> str | None:
    """Fill {var} placeholders in url_template from recipe inputs."""
    params: dict[str, str] = {}
    for inp in inputs:
        name = inp.get("name", "")
        source = inp.get("source", "")
        if source == "derive_from_url":
            pattern = inp.get("regex")
            if pattern:
                m = re.search(pattern, source_url)
                if m:
                    params[name] = m.group(1) if m.lastindex else m.group(0)
        elif source == "query":
            params[name] = inp.get("value", "")
    try:
        return template.format(**params)
    except KeyError as exc:
        log.warning("_render_url: missing param %s for template %r", exc, template)
        return None


# ── JSON path extraction ──────────────────────────────────────────────────────

def _extract_json_path(data: Any, path: str) -> Any:
    """Minimal JSONPath subset: $.a.b[0].c and $.a[?(@.flag)].field."""
    if not path.startswith("$"):
        return None
    parts = path[2:].split(".")  # strip "$."
    cur: Any = data
    for part in parts:
        if cur is None:
            return None
        # array index
        if part.endswith("]") and "[" in part:
            key, idx_str = part.split("[", 1)
            idx_str = idx_str.rstrip("]")
            if key:
                cur = cur.get(key) if isinstance(cur, dict) else None
            if isinstance(cur, list):
                # filter expression ?(@.field)
                if idx_str.startswith("?("):
                    expr = idx_str[2:-1]  # @.field
                    field_name = expr.lstrip("@.").split(")")[0]
                    cur = [item for item in cur if item.get(field_name)]
                else:
                    try:
                        cur = cur[int(idx_str)]
                    except (IndexError, ValueError):
                        return None
        else:
            cur = cur.get(part) if isinstance(cur, dict) else None
    return cur


# ── findings writer ──────────────────────────────────────────────────────────

def _findings_path(state_root: Path, run_id: str, doc_id: str) -> Path:
    p = state_root / "external_findings" / run_id / f"{doc_id}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _write_finding(state_root: Path, finding: ExternalLookupFinding) -> None:
    p = _findings_path(state_root, finding.run_id, finding.doc_id)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(finding.__dict__, ensure_ascii=False) + "\n")


# ── core fetcher ──────────────────────────────────────────────────────────────

async def _fetch_one(
    req: ExternalLookupRequest,
    endpoint: dict,
    client: httpx.AsyncClient,
    state_root: Path,
) -> ExternalLookupFinding:
    """Fetch one request via the Tier 0 endpoint spec and write a finding."""
    inputs = endpoint.get("inputs") or []
    url = _render_url(endpoint["url_template"], inputs, req.query)
    if url is None:
        return ExternalLookupFinding(
            run_id=req.run_id,
            doc_id=req.doc_id,
            field_id=req.field_id,
            value=None,
            confidence=0.0,
        )

    headers = {k: str(v) for k, v in (endpoint.get("headers") or {}).items()}
    method = (endpoint.get("method") or "GET").upper()

    t0 = time.monotonic()
    try:
        if method == "GET":
            resp = await client.get(url, headers=headers)
        else:
            resp = await client.request(method, url, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        elapsed = time.monotonic() - t0
        log.debug("tier0: %s %s → %d (%.2fs)", method, url, resp.status_code, elapsed)
    except Exception as exc:
        log.warning("tier0: fetch failed %s: %s", url, exc)
        return ExternalLookupFinding(
            run_id=req.run_id,
            doc_id=req.doc_id,
            field_id=req.field_id,
            value=None,
            source_url=url,
            confidence=0.0,
        )

    # Extract fields from JSON response
    outputs = endpoint.get("outputs") or []
    values: dict[str, Any] = {}
    for out in outputs:
        jp = out.get("json_path")
        if jp:
            values[out.get("field", jp)] = _extract_json_path(data, jp)

    # Return the field that matches req.field_id; fall back to first value
    value = values.get(req.field_id) or (next(iter(values.values()), None) if values else None)
    if value is not None:
        value = str(value)

    finding = ExternalLookupFinding(
        run_id=req.run_id,
        doc_id=req.doc_id,
        field_id=req.field_id,
        value=value,
        source_url=url,
        confidence=0.9 if value else 0.0,
    )
    _write_finding(state_root, finding)
    return finding


# ── queue drainer ─────────────────────────────────────────────────────────────

async def drain_queue(
    run_id: str,
    state_root: str | Path = "state",
    concurrency: int = _DEFAULT_CONCURRENCY,
    registry: RecipeRegistry | None = None,
) -> dict[str, int]:
    """Drain all Tier-0 eligible requests for *run_id*.

    Returns a summary dict ``{"processed": N, "skipped": N, "failed": N}``.
    """
    state_root = Path(state_root)
    reg = registry or get_registry(state_root)
    sem = asyncio.Semaphore(concurrency)
    summary = {"processed": 0, "skipped": 0, "failed": 0}

    proxies = _next_proxy()
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    transport = httpx.AsyncHTTPTransport(retries=2)

    async with httpx.AsyncClient(
        timeout=_DEFAULT_TIMEOUT,
        limits=limits,
        transport=transport,
        proxy=list(proxies.values())[0] if proxies else None,
        follow_redirects=True,
    ) as client:
        tasks = []
        for req in iter_requests(state_root, run_id):
            tier = route(req.query, registry=reg, state_root=str(state_root))
            if tier != Tier.ZERO_HTTPX:
                log.debug("tier0_worker: skipping %s (routed to Tier %d)", req.doc_id, tier)
                summary["skipped"] += 1
                continue

            domain = urlparse(req.query).hostname or req.query
            recipe = reg.get_for_domain(domain)
            if recipe is None:
                summary["skipped"] += 1
                continue
            endpoint = recipe.endpoint_for_tier(0)
            if endpoint is None:
                summary["skipped"] += 1
                continue

            async def _task(r=req, ep=endpoint):
                async with sem:
                    try:
                        await _fetch_one(r, ep, client, state_root)
                        summary["processed"] += 1
                    except Exception as exc:
                        log.error("tier0_worker: unhandled error for %s: %s", r.doc_id, exc)
                        summary["failed"] += 1

            tasks.append(asyncio.create_task(_task()))

        if tasks:
            await asyncio.gather(*tasks)

    log.info("tier0_worker: run %s done — %s", run_id, summary)
    return summary


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    p = argparse.ArgumentParser(description="Tier 0 httpx queue drainer")
    p.add_argument("--state", default="state", help="State root directory")
    p.add_argument("--run-id", required=True, help="Run ID to drain")
    p.add_argument("--concurrency", type=int, default=_DEFAULT_CONCURRENCY)
    args = p.parse_args()
    result = asyncio.run(drain_queue(args.run_id, args.state, args.concurrency))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
