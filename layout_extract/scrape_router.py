"""Scrape router — picks the cheapest viable tier for an ExternalLookupRequest.

The router is stateless: it reads a recipe from the registry, applies the
decision table, and returns an integer tier.  Workers import ``route`` and
call it before dispatching work.

Decision table (ordered, first match wins):
  1. No recipe → Tier 4 (recon)
  2. Recipe is stale → Tier 4 (re-recon)
  3. Recipe has confirmed Tier 0 endpoint → Tier 0
  4. Recipe requires JS execution → Tier 2
  5. Recipe has Tier 1 selectors → Tier 1
  6. Preferred tier from recipe
  7. Fallback → Tier 4

Workers call ``promote_tier`` when a lower tier fails to record the escalation
and optionally trigger re-recon.
"""
from __future__ import annotations

import logging
from enum import IntEnum
from urllib.parse import urlparse

from layout_extract.recipe_registry import Recipe, RecipeRegistry, get_registry

log = logging.getLogger(__name__)


class Tier(IntEnum):
    ZERO_HTTPX = 0         # direct JSON/REST endpoint, no browser
    ONE_SCRAPLING = 1      # HTML scrape, adaptive selectors, no browser
    TWO_CAMOFOX_SCRIPTED = 2  # camofox REST API, scripted, no LLM
    THREE_CAMOFOX_AGENT = 3   # camofox + LLM autonomous agent
    FOUR_RECON = 4         # Hermes + camofox + devtools, recon + recipe authoring


def _extract_domain(url: str) -> str:
    try:
        host = urlparse(url).hostname or url
        return host.removeprefix("www.")
    except Exception:
        return url


def route(
    url: str,
    *,
    registry: RecipeRegistry | None = None,
    state_root: str = "state",
    force_tier: int | None = None,
) -> Tier:
    """Return the cheapest viable tier for *url*.

    Args:
        url: Target URL or domain.
        registry: Recipe registry; if None, uses module default.
        state_root: Passed to ``get_registry`` when creating default.
        force_tier: Override the decision (useful for testing/mandate yaml).

    Returns:
        A :class:`Tier` value.
    """
    if force_tier is not None:
        return Tier(force_tier)

    reg = registry or get_registry(state_root)
    domain = _extract_domain(url)
    recipe = reg.get_for_domain(domain)

    if recipe is None:
        log.info("route: no recipe for %r → Tier 4 recon", domain)
        return Tier.FOUR_RECON

    if recipe.is_stale():
        log.info("route: recipe for %r is stale → Tier 4 re-recon", domain)
        return Tier.FOUR_RECON

    # Try to use the cheapest available, non-blocked tier.
    for tier in (Tier.ZERO_HTTPX, Tier.ONE_SCRAPLING, Tier.TWO_CAMOFOX_SCRIPTED):
        if not recipe.is_tier_available(int(tier)):
            continue
        if tier == Tier.ZERO_HTTPX and recipe.has_json_endpoint:
            log.debug("route: %r → Tier 0 (JSON endpoint)", domain)
            return Tier.ZERO_HTTPX
        if tier == Tier.ONE_SCRAPLING and not recipe.requires_js and recipe.selector_for_tier(1):
            log.debug("route: %r → Tier 1 (Scrapling selector)", domain)
            return Tier.ONE_SCRAPLING
        if tier == Tier.TWO_CAMOFOX_SCRIPTED and recipe.requires_js:
            log.debug("route: %r → Tier 2 (camofox scripted)", domain)
            return Tier.TWO_CAMOFOX_SCRIPTED

    # Fall back to what the recipe says it prefers.
    preferred = recipe.preferred_tier
    if recipe.is_tier_available(preferred):
        log.debug("route: %r → Tier %d (recipe preferred)", domain, preferred)
        return Tier(preferred)

    log.warning("route: no viable tier for %r → Tier 4", domain)
    return Tier.FOUR_RECON


def promote_tier(current: Tier, reason: str = "") -> Tier:
    """Return the next escalation tier above *current*.

    Workers call this when a tier fails and they want to escalate rather than
    raise.  Tier 4 is the ceiling.
    """
    next_tier = min(int(current) + 1, int(Tier.FOUR_RECON))
    log.warning(
        "promote_tier: %s → Tier %d%s",
        current.name,
        next_tier,
        f" ({reason})" if reason else "",
    )
    return Tier(next_tier)


def tier_name(tier: int | Tier) -> str:
    return Tier(tier).name.replace("_", " ").title()
