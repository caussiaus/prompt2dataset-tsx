"""Tier 1 worker — Scrapling HTML scraper queue drainer.

Uses Scrapling's adaptive selector engine with TLS fingerprint impersonation
(via curl_cffi) for the cheap path, and falls back to StealthyFetcher
(Playwright-backed, Cloudflare Turnstile bypass) when the recipe requests it.

Selectors are loaded from recipe.yaml under the ``selectors`` key.  If
``adaptive: true`` is set on a selector, Scrapling auto-saves element
locations and relocates them if the DOM changes (no re-recon needed for
minor layout drift).

Environment:
    WEBSHARE_PROXY_LIST     Comma-separated proxy URLs for rotation
    TIER1_CONCURRENCY       Default concurrency (default 3)
    TIER1_TIMEOUT_SEC       Request timeout seconds (default 25)
    TIER1_STEALTHY          "1" to use StealthyFetcher for all Tier 1 requests
                            (slower but more robust against Cloudflare et al.)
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

from layout_extract.external_lookup import (
    ExternalLookupFinding,
    ExternalLookupRequest,
    iter_requests,
)
from layout_extract.recipe_registry import Recipe, RecipeRegistry, get_registry
from layout_extract.scrape_router import Tier, route

log = logging.getLogger(__name__)

_DEFAULT_CONCURRENCY = int(os.getenv("TIER1_CONCURRENCY", "3"))
_DEFAULT_TIMEOUT = float(os.getenv("TIER1_TIMEOUT_SEC", "25"))
_FORCE_STEALTHY = os.getenv("TIER1_STEALTHY", "0").strip() in ("1", "true", "yes")


# ── proxy helpers ─────────────────────────────────────────────────────────────

def _build_proxy_cycle() -> "cycle | None":
    raw = os.getenv("WEBSHARE_PROXY_LIST", "").strip()
    if not raw:
        return None
    proxies = [p.strip() for p in raw.split(",") if p.strip()]
    return cycle(proxies) if proxies else None


_PROXY_CYCLE = _build_proxy_cycle()


def _next_proxy() -> str | None:
    if _PROXY_CYCLE is None:
        return None
    return next(_PROXY_CYCLE)


# ── Scrapling import (lazy, avoids import-time browser launch) ─────────────────

def _get_fetcher(use_stealthy: bool = False):
    if use_stealthy or _FORCE_STEALTHY:
        from scrapling.fetchers import StealthyFetcher
        return StealthyFetcher
    from scrapling.fetchers import Fetcher
    return Fetcher


# ── findings writer ───────────────────────────────────────────────────────────

def _write_finding(state_root: Path, finding: ExternalLookupFinding) -> None:
    p = state_root / "external_findings" / finding.run_id / f"{finding.doc_id}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(finding.__dict__, ensure_ascii=False) + "\n")


# ── selector application ──────────────────────────────────────────────────────

def _apply_selector(page: Any, sel_spec: dict, field_id: str) -> str | None:
    """Run a selector spec against a Scrapling page and return the field value."""
    adaptive = sel_spec.get("adaptive", False)
    auto_save = sel_spec.get("auto_save", True)

    outputs = sel_spec.get("outputs") or []
    for out in outputs:
        if out.get("field") != field_id:
            continue
        css = out.get("css") or sel_spec.get("css")
        xpath = out.get("xpath") or sel_spec.get("xpath")
        attr = out.get("attr")
        use_text = out.get("text", True)
        try:
            if css:
                elements = page.css(css, adaptive=adaptive, auto_save=auto_save)
            elif xpath:
                elements = page.xpath(xpath, adaptive=adaptive, auto_save=auto_save)
            else:
                continue

            if not elements:
                continue

            el = elements[0] if hasattr(elements, "__getitem__") else elements
            if attr:
                return el.get_attribute(attr) or None
            text = getattr(el, "text", None) or str(el)
            return text.strip() if text else None
        except Exception as exc:
            log.debug("_apply_selector: selector error for %r: %s", field_id, exc)
    return None


# ── core scrape ───────────────────────────────────────────────────────────────

def _scrape_one(
    req: ExternalLookupRequest,
    sel_spec: dict,
    recipe: Recipe,
    state_root: Path,
) -> ExternalLookupFinding:
    """Fetch *req.query* (a URL) and apply the selector spec."""
    use_stealthy = _FORCE_STEALTHY or recipe._d.get("anti_bot", False)
    proxy = _next_proxy()

    try:
        FetcherClass = _get_fetcher(use_stealthy)
        kwargs: dict[str, Any] = {
            "timeout": _DEFAULT_TIMEOUT,
            "stealthy_headers": True,
        }
        if proxy:
            kwargs["proxy"] = proxy
        if use_stealthy:
            kwargs["headless"] = True
            kwargs["network_idle"] = True

        t0 = time.monotonic()
        page = FetcherClass.get(req.query, **kwargs)
        elapsed = time.monotonic() - t0
        log.debug("tier1: fetched %s (%.2fs, status=%s)", req.query, elapsed, getattr(page, "status_code", "?"))

        value = _apply_selector(page, sel_spec, req.field_id)
        finding = ExternalLookupFinding(
            run_id=req.run_id,
            doc_id=req.doc_id,
            field_id=req.field_id,
            value=value,
            source_url=req.query,
            confidence=0.8 if value else 0.0,
        )
    except Exception as exc:
        log.warning("tier1: scrape failed for %s: %s", req.query, exc)
        finding = ExternalLookupFinding(
            run_id=req.run_id,
            doc_id=req.doc_id,
            field_id=req.field_id,
            value=None,
            source_url=req.query,
            confidence=0.0,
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
    """Drain all Tier-1 eligible requests for *run_id*.

    Scrapling's fetchers are synchronous; we run them in a thread pool via
    ``asyncio.to_thread`` so the queue drainer stays async-compatible with
    the rest of the pipeline.
    """
    state_root = Path(state_root)
    reg = registry or get_registry(state_root)
    sem = asyncio.Semaphore(concurrency)
    summary = {"processed": 0, "skipped": 0, "failed": 0}
    tasks = []

    for req in iter_requests(state_root, run_id):
        tier = route(req.query, registry=reg, state_root=str(state_root))
        if tier != Tier.ONE_SCRAPLING:
            summary["skipped"] += 1
            continue

        domain = urlparse(req.query).hostname or req.query
        recipe = reg.get_for_domain(domain)
        if recipe is None:
            summary["skipped"] += 1
            continue

        sel_spec = recipe.selector_for_tier(1)
        if sel_spec is None:
            log.debug("tier1_worker: no Tier 1 selector for %r, skipping", domain)
            summary["skipped"] += 1
            continue

        async def _task(r=req, s=sel_spec, rec=recipe):
            async with sem:
                try:
                    await asyncio.to_thread(_scrape_one, r, s, rec, state_root)
                    summary["processed"] += 1
                except Exception as exc:
                    log.error("tier1_worker: unhandled error for %s: %s", r.doc_id, exc)
                    summary["failed"] += 1

        tasks.append(asyncio.create_task(_task()))

    if tasks:
        await asyncio.gather(*tasks)

    log.info("tier1_worker: run %s done — %s", run_id, summary)
    return summary


# ── quick one-shot scrape (used by Hermes recon and tests) ────────────────────

def scrape_url(url: str, css: str | None = None, xpath: str | None = None,
               adaptive: bool = False, stealthy: bool = False) -> Any:
    """Fetch a URL and return a Scrapling page object (or element list)."""
    FetcherClass = _get_fetcher(stealthy)
    kwargs: dict[str, Any] = {"stealthy_headers": True, "timeout": _DEFAULT_TIMEOUT}
    if stealthy:
        kwargs.update(headless=True, network_idle=True)
    page = FetcherClass.get(url, **kwargs)
    if css:
        return page.css(css, adaptive=adaptive)
    if xpath:
        return page.xpath(xpath, adaptive=adaptive)
    return page


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    p = argparse.ArgumentParser(description="Tier 1 Scrapling queue drainer")
    p.add_argument("--state", default="state", help="State root directory")
    p.add_argument("--run-id", required=True)
    p.add_argument("--concurrency", type=int, default=_DEFAULT_CONCURRENCY)
    p.add_argument("--stealthy", action="store_true", help="Force StealthyFetcher for all requests")
    args = p.parse_args()
    if args.stealthy:
        os.environ["TIER1_STEALTHY"] = "1"
    result = asyncio.run(drain_queue(args.run_id, args.state, args.concurrency))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
