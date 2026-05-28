"""Recipe registry — loads and caches per-domain recipe.yaml files.

Recipes live in ``state/recipes/<domain>.yaml``.  Each recipe declares which
tier to use, what endpoints/selectors to apply, and when the recipe was last
validated.  The registry is the single source of truth for the scrape router.

Schema (YAML):
    domain: str
    version: int
    status: partial | validated | stale
    last_validated_at: ISO datetime | null
    last_validated_by: str
    discovered_by: str
    tiers:
        preferred: int
        available: [int, ...]
        blocked: [int, ...]
    endpoints:
      - id: str
        tier: int
        status: hypothesis | confirmed | broken
        method: GET | POST
        url_template: str        # {var} → from inputs
        inputs: [{name, source, regex?}]
        outputs: [{field, json_path?, css_selector?, target_csv_column}]
        headers: {k: v}
        rate_limit_rps: float
        proxy_strategy: webshare | none
    selectors:
      - id: str
        tier: int
        css?: str
        xpath?: str
        adaptive: bool
        outputs: [{field, attr?, text?, target_csv_column}]
"""
from __future__ import annotations

import datetime
import threading
from pathlib import Path
from typing import Any

try:
    from ruamel.yaml import YAML as _YAML
    _yaml = _YAML()
    _yaml.preserve_quotes = True

    def _load_yaml(path: Path) -> dict:
        with path.open("r", encoding="utf-8") as fh:
            return _yaml.load(fh) or {}

except ImportError:
    import yaml as _pyyaml  # type: ignore

    def _load_yaml(path: Path) -> dict:  # type: ignore[misc]
        with path.open("r", encoding="utf-8") as fh:
            return _pyyaml.safe_load(fh) or {}


_STALE_DAYS = 14  # re-recon if recipe not validated in N days


class Recipe:
    """Thin wrapper around a raw recipe dict."""

    def __init__(self, data: dict, path: Path) -> None:
        self._d = data
        self.path = path

    # ── identity ──────────────────────────────────────────────────────────────

    @property
    def domain(self) -> str:
        return self._d.get("domain", self.path.stem)

    @property
    def status(self) -> str:
        return self._d.get("status", "unknown")

    # ── tier helpers ──────────────────────────────────────────────────────────

    @property
    def preferred_tier(self) -> int:
        return int(self._d.get("tiers", {}).get("preferred", 1))

    @property
    def available_tiers(self) -> list[int]:
        raw = self._d.get("tiers", {}).get("available", [self.preferred_tier])
        return [int(t) for t in raw]

    @property
    def blocked_tiers(self) -> list[int]:
        raw = self._d.get("tiers", {}).get("blocked", [])
        return [int(t) for t in raw]

    def is_tier_available(self, tier: int) -> bool:
        return tier in self.available_tiers and tier not in self.blocked_tiers

    # ── endpoints & selectors ─────────────────────────────────────────────────

    @property
    def endpoints(self) -> list[dict]:
        return self._d.get("endpoints") or []

    @property
    def selectors(self) -> list[dict]:
        return self._d.get("selectors") or []

    def endpoint_for_tier(self, tier: int) -> dict | None:
        for ep in self.endpoints:
            if int(ep.get("tier", -1)) == tier and ep.get("status") != "broken":
                return ep
        return None

    def selector_for_tier(self, tier: int) -> dict | None:
        for sel in self.selectors:
            if int(sel.get("tier", -1)) == tier:
                return sel
        return None

    # ── staleness ─────────────────────────────────────────────────────────────

    def is_stale(self, stale_days: int = _STALE_DAYS) -> bool:
        raw = self._d.get("last_validated_at")
        if not raw:
            return True
        try:
            ts = datetime.datetime.fromisoformat(str(raw).rstrip("Z"))
            age = datetime.datetime.utcnow() - ts
            return age.days >= stale_days
        except ValueError:
            return True

    @property
    def requires_js(self) -> bool:
        return bool(self._d.get("requires_js_execution", False))

    @property
    def has_json_endpoint(self) -> bool:
        return any(
            ep.get("status") != "broken"
            for ep in self.endpoints
            if int(ep.get("tier", -1)) == 0
        )

    # ── raw access ────────────────────────────────────────────────────────────

    def raw(self) -> dict:
        return self._d

    def __repr__(self) -> str:
        return f"<Recipe domain={self.domain!r} status={self.status!r} preferred_tier={self.preferred_tier}>"


class RecipeRegistry:
    """Thread-safe registry that loads recipes from a directory on first access.

    Usage::

        registry = RecipeRegistry(state_root="state")
        recipe = registry.get_for_domain("sciencedirect.com")
        if recipe is None:
            # → route to Tier 4 recon
    """

    def __init__(self, state_root: str | Path = "state") -> None:
        self._root = Path(state_root) / "recipes"
        self._cache: dict[str, Recipe] = {}
        self._lock = threading.Lock()

    def _recipe_path(self, domain: str) -> Path:
        safe = domain.replace("/", "_")
        return self._root / f"{safe}.yaml"

    def get_for_domain(self, domain: str) -> Recipe | None:
        """Return recipe for *domain* (e.g. ``"sciencedirect.com"``), or None."""
        # strip www. prefix for lookup
        domain = domain.removeprefix("www.")
        with self._lock:
            if domain in self._cache:
                return self._cache[domain]
            path = self._recipe_path(domain)
            if not path.exists():
                return None
            data = _load_yaml(path)
            recipe = Recipe(data, path)
            self._cache[domain] = recipe
            return recipe

    def all_domains(self) -> list[str]:
        if not self._root.exists():
            return []
        return [p.stem for p in self._root.glob("*.yaml")]

    def reload(self, domain: str | None = None) -> None:
        """Evict domain (or all) from cache so next access re-reads disk."""
        with self._lock:
            if domain:
                self._cache.pop(domain.removeprefix("www."), None)
            else:
                self._cache.clear()

    def save_recipe(self, data: dict, domain: str | None = None) -> Path:
        """Write a recipe dict to disk (Hermes recon output path)."""
        target_domain = domain or data.get("domain", "unknown")
        path = self._recipe_path(target_domain)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from ruamel.yaml import YAML
            y = YAML()
            y.default_flow_style = False
            with path.open("w", encoding="utf-8") as fh:
                y.dump(data, fh)
        except ImportError:
            import yaml as _pyyaml  # type: ignore
            with path.open("w", encoding="utf-8") as fh:
                _pyyaml.dump(data, fh, default_flow_style=False, allow_unicode=True)
        self.reload(target_domain)
        return path

    def __repr__(self) -> str:
        return f"<RecipeRegistry root={self._root!r} domains={self.all_domains()}>"


# Module-level default — import and use directly
_default_registry: RecipeRegistry | None = None
_registry_lock = threading.Lock()


def get_registry(state_root: str | Path = "state") -> RecipeRegistry:
    """Return (and lazily create) the module-level default registry."""
    global _default_registry
    with _registry_lock:
        if _default_registry is None:
            _default_registry = RecipeRegistry(state_root)
        return _default_registry
