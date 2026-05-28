"""Tier 2 worker — camofox-browser scripted REST client.

Drives the camofox-browser Node server (default :9377) via its REST API to
execute scripted multi-step browsing flows.  No LLM is involved; the recipe
defines the navigation steps and extraction targets.

Recipe schema extension for Tier 2 (under ``selectors`` or a dedicated
``scripts`` key):

    scripts:
      - id: article_page
        tier: 2
        steps:
          - action: navigate
            url_template: "{url}"       # filled from request
          - action: wait
            selector: ".article-body"
          - action: extract
            schema:
              title:
                type: string
                x-ref: ".article-title"
              abstract:
                type: string
                x-ref: ".article-abstract"

Environment:
    CAMOFOX_BROWSER_URL     Base URL of camofox-browser (default http://127.0.0.1:9377)
    CAMOFOX_ACCESS_KEY      Access key if auth is enabled (optional)
    TIER2_CONCURRENCY       Default concurrency (default 2 — browser tabs are heavy)
    TIER2_TIMEOUT_SEC       Per-step timeout (default 30)
    TIER2_SESSION_ID        Session ID for cookie/storage isolation (default "tier2")
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from layout_extract.external_lookup import (
    ExternalLookupFinding,
    ExternalLookupRequest,
    iter_requests,
)
from layout_extract.recipe_registry import Recipe, RecipeRegistry, get_registry
from layout_extract.scrape_router import Tier, route

log = logging.getLogger(__name__)

_BASE_URL = os.getenv("CAMOFOX_BROWSER_URL", "http://127.0.0.1:9377").rstrip("/")
_ACCESS_KEY = os.getenv("CAMOFOX_ACCESS_KEY", "")
_DEFAULT_CONCURRENCY = int(os.getenv("TIER2_CONCURRENCY", "2"))
_DEFAULT_TIMEOUT = float(os.getenv("TIER2_TIMEOUT_SEC", "30"))
_SESSION_ID = os.getenv("TIER2_SESSION_ID", "tier2")


def _headers() -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if _ACCESS_KEY:
        h["Authorization"] = f"Bearer {_ACCESS_KEY}"
    return h


# ── findings writer ───────────────────────────────────────────────────────────

def _write_finding(state_root: Path, finding: ExternalLookupFinding) -> None:
    p = state_root / "external_findings" / finding.run_id / f"{finding.doc_id}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(finding.__dict__, ensure_ascii=False) + "\n")


# ── camofox REST helpers ──────────────────────────────────────────────────────

async def _open_tab(client: httpx.AsyncClient, session_id: str, url: str = "about:blank") -> str:
    """Open a new tab and return its tabId.

    camofox-browser POST /tabs requires userId + sessionKey.
    sessionKey is any opaque string that namespaces storage; we use session_id.
    """
    resp = await client.post(
        f"{_BASE_URL}/tabs",
        json={"userId": session_id, "sessionKey": session_id, "url": url},
        headers=_headers(),
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["tabId"]


async def _close_tab(client: httpx.AsyncClient, tab_id: str) -> None:
    try:
        await client.delete(
            f"{_BASE_URL}/tabs/{tab_id}",
            headers=_headers(),
            timeout=10,
        )
    except Exception as exc:
        log.debug("_close_tab: %s", exc)


async def _navigate(client: httpx.AsyncClient, tab_id: str, url: str, session_id: str = _SESSION_ID) -> dict:
    resp = await client.post(
        f"{_BASE_URL}/tabs/{tab_id}/navigate",
        json={"userId": session_id, "url": url},
        headers=_headers(),
        timeout=_DEFAULT_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


async def _snapshot(client: httpx.AsyncClient, tab_id: str, session_id: str = _SESSION_ID) -> str:
    resp = await client.get(
        f"{_BASE_URL}/tabs/{tab_id}/snapshot",
        params={"userId": session_id},
        headers=_headers(),
        timeout=_DEFAULT_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json().get("snapshot", "")


async def _extract(client: httpx.AsyncClient, tab_id: str, schema: dict, session_id: str = _SESSION_ID) -> dict:
    """Use camofox's structured extract endpoint."""
    resp = await client.post(
        f"{_BASE_URL}/tabs/{tab_id}/extract",
        json={"userId": session_id, "schema": schema},
        headers=_headers(),
        timeout=_DEFAULT_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()


async def _wait_for(client: httpx.AsyncClient, tab_id: str, selector: str, session_id: str = _SESSION_ID) -> None:
    resp = await client.post(
        f"{_BASE_URL}/tabs/{tab_id}/wait",
        json={"userId": session_id, "selector": selector},
        headers=_headers(),
        timeout=_DEFAULT_TIMEOUT,
    )
    resp.raise_for_status()


# ── script runner ─────────────────────────────────────────────────────────────

async def _run_script(
    client: httpx.AsyncClient,
    req: ExternalLookupRequest,
    script: dict,
    state_root: Path,
) -> ExternalLookupFinding:
    """Execute a script spec against a fresh camofox tab."""
    tab_id: str | None = None
    try:
        tab_id = await _open_tab(client, _SESSION_ID)
        extracted: dict[str, Any] = {}

        for step in script.get("steps") or []:
            action = step.get("action")

            if action == "navigate":
                url = str(step.get("url_template", req.query)).format(url=req.query)
                await _navigate(client, tab_id, url)

            elif action == "wait":
                sel = step.get("selector", "body")
                await _wait_for(client, tab_id, sel)

            elif action == "extract":
                schema = step.get("schema", {})
                result = await _extract(client, tab_id, schema)
                extracted.update(result.get("data") or {})

            elif action == "snapshot":
                snap = await _snapshot(client, tab_id)
                extracted["__snapshot__"] = snap[:2000]

            else:
                log.warning("tier2: unknown step action %r, skipping", action)

        value = extracted.get(req.field_id)
        if value is None and extracted:
            value = next(iter(v for v in extracted.values() if isinstance(v, str)), None)

        finding = ExternalLookupFinding(
            run_id=req.run_id,
            doc_id=req.doc_id,
            field_id=req.field_id,
            value=str(value) if value is not None else None,
            source_url=req.query,
            confidence=0.75 if value else 0.0,
        )
    except Exception as exc:
        log.warning("tier2: script failed for %s: %s", req.query, exc)
        finding = ExternalLookupFinding(
            run_id=req.run_id,
            doc_id=req.doc_id,
            field_id=req.field_id,
            value=None,
            source_url=req.query,
            confidence=0.0,
        )
    finally:
        if tab_id:
            await _close_tab(client, tab_id)

    _write_finding(state_root, finding)
    return finding


# ── queue drainer ─────────────────────────────────────────────────────────────

async def drain_queue(
    run_id: str,
    state_root: str | Path = "state",
    concurrency: int = _DEFAULT_CONCURRENCY,
    registry: RecipeRegistry | None = None,
) -> dict[str, int]:
    """Drain all Tier-2 eligible requests for *run_id*."""
    state_root = Path(state_root)
    reg = registry or get_registry(state_root)
    sem = asyncio.Semaphore(concurrency)
    summary = {"processed": 0, "skipped": 0, "failed": 0}

    async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT + 10) as client:
        # Verify camofox is reachable
        try:
            await client.get(f"{_BASE_URL}/health", timeout=5)
        except Exception as exc:
            log.error("tier2_worker: camofox-browser unreachable at %s: %s", _BASE_URL, exc)
            return {"processed": 0, "skipped": 0, "failed": 0, "error": str(exc)}

        tasks = []
        for req in iter_requests(state_root, run_id):
            tier = route(req.query, registry=reg, state_root=str(state_root))
            if tier != Tier.TWO_CAMOFOX_SCRIPTED:
                summary["skipped"] += 1
                continue

            domain = urlparse(req.query).hostname or req.query
            recipe = reg.get_for_domain(domain)
            if recipe is None:
                summary["skipped"] += 1
                continue

            # Look for a tier-2 script in the recipe
            scripts = recipe._d.get("scripts") or []
            script = next((s for s in scripts if int(s.get("tier", -1)) == 2), None)
            if script is None:
                log.debug("tier2_worker: no Tier 2 script for %r, falling back to navigate+snapshot", domain)
                script = {"steps": [{"action": "navigate", "url_template": "{url}"}, {"action": "snapshot"}]}

            async def _task(r=req, sc=script):
                async with sem:
                    try:
                        await _run_script(client, r, sc, state_root)
                        summary["processed"] += 1
                    except Exception as exc:
                        log.error("tier2_worker: unhandled error for %s: %s", r.doc_id, exc)
                        summary["failed"] += 1

            tasks.append(asyncio.create_task(_task()))

        if tasks:
            await asyncio.gather(*tasks)

    log.info("tier2_worker: run %s done — %s", run_id, summary)
    return summary


# ── one-shot helpers (used by Hermes recon and tests) ─────────────────────────

async def navigate_and_snapshot(url: str) -> tuple[str, str]:
    """Open a tab, navigate, return (tab_id, snapshot). Caller must close tab."""
    async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT + 10) as client:
        tab_id = await _open_tab(client, _SESSION_ID)
        await _navigate(client, tab_id, url)
        snap = await _snapshot(client, tab_id)
        return tab_id, snap


async def quick_extract(url: str, schema: dict) -> dict:
    """Navigate to *url* and run structured extract; returns data dict."""
    async with httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT + 10) as client:
        tab_id = await _open_tab(client, _SESSION_ID)
        try:
            await _navigate(client, tab_id, url)
            result = await _extract(client, tab_id, schema)
            return result.get("data") or {}
        finally:
            await _close_tab(client, tab_id)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    p = argparse.ArgumentParser(description="Tier 2 camofox-browser queue drainer")
    p.add_argument("--state", default="state", help="State root directory")
    p.add_argument("--run-id", required=True)
    p.add_argument("--concurrency", type=int, default=_DEFAULT_CONCURRENCY)

    sub = p.add_subparsers(dest="cmd")
    snap_p = sub.add_parser("snapshot", help="Quick navigate+snapshot of a URL")
    snap_p.add_argument("url")

    args = p.parse_args()
    if args.cmd == "snapshot":
        tab_id, snap = asyncio.run(navigate_and_snapshot(args.url))
        print(f"tab_id: {tab_id}\n\n{snap[:3000]}")
    else:
        result = asyncio.run(drain_queue(args.run_id, args.state, args.concurrency))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
