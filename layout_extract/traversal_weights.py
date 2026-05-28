"""Traversal weight bundle — substrate exploration hyperparameters driven by FieldPolicy.

The key design contract: this module is the ONLY place where FieldPolicy values
are translated into edge-cost multipliers.  field_overlay.py never reads FieldPolicy
directly — it only sees TraversalHyperParams.  This keeps the traversal substrate
topology-agnostic (it knows nothing about fields or schemas) while still being
per-field tunable.

Edge-type attention weights
----------------------------
The two new weights (same_row, adj_below) generalise the table-navigation problem
into the existing Dijkstra without adding a separate extraction layer.

  same_row_weight   — multiplier on SAME_ROW edges (horizontal table hops).
                      High for fields whose value is to the RIGHT of a row label
                      (e.g. scope_1_tco2e: "Scope 1" → rightward to year column).

  adj_below_weight  — multiplier on ADJACENT_BELOW edges (vertical table hops).
                      High for fields whose value is BELOW a column header
                      (e.g. board_size: "Board Members" header → downward to count).

Both start at 1.0 (neutral; does not change cold-start behaviour).  The golden
features training loop ratchets them based on which edge types appear on the
shortest path from the anchor to the correct block.
"""

from __future__ import annotations

from dataclasses import dataclass

from extract_policy.field_policy import FieldPolicy


@dataclass(frozen=True)
class TraversalHyperParams:
    """Edge-preference weights for geometric hop expansion (policy-owned, no schema leakage).

    field_overlay.py consumes this struct without naming any specific edge type.
    Edge-type-specific bonuses are carried in edge_type_bonus_map, which is built
    by traversal_hyperparams() from the policy's named weights.  The overlay
    just does: bonus = hp.edge_type_bonus_map.get(edge_type_upper, 1.0)
    """

    drawing_rect_boost: float = 2.0
    proximity_decay_rate: float = 1.0
    font_same: float = 1.0
    font_same_diff_size: float = 0.7  # policy-param: traversal default prior
    font_diff_bold: float = 0.5       # policy-param: traversal default prior
    font_diff_normal: float = 0.3     # policy-param: traversal default prior

    # Generic per-edge-type bonus map (field_overlay.py reads this without naming edge types).
    # Populated by traversal_hyperparams() from FieldPolicy.edge_same_row_weight etc.
    # Keys are upper-cased edge type strings; values are bonus multipliers (≥0.1).
    # An absent key defaults to 1.0 in the overlay (neutral — no effect on traversal cost).
    edge_type_bonus_map: dict = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        # frozen=True requires object.__setattr__
        if self.edge_type_bonus_map is None:
            object.__setattr__(self, "edge_type_bonus_map", {})


def traversal_hyperparams(policy: FieldPolicy | None = None) -> TraversalHyperParams:
    """Build TraversalHyperParams from a persisted FieldPolicy.

    This is the only place that knows about specific edge-type names from the
    policy's named weight attributes.  field_overlay.py only sees the resulting
    edge_type_bonus_map dict and never names edge types by string.
    """
    from layout_extract.substrate_edge_costs import (
        ADJACENT_BELOW_TYPE,
        DRAWING_RECT_EDGE_TYPES,
        SAME_ROW_TYPE,
    )

    if policy is None:
        return TraversalHyperParams()

    same_row_w = max(0.1, float(getattr(policy, "edge_same_row_weight", 1.0)))
    adj_below_w = max(0.1, float(getattr(policy, "edge_adj_below_weight", 1.0)))

    # Build the bonus map: only entries that differ from neutral (1.0) need inclusion,
    # but we include all known types for transparency.
    bonus_map: dict[str, float] = {
        SAME_ROW_TYPE: same_row_w,
        ADJACENT_BELOW_TYPE: adj_below_w,
    }
    # Drawing rect types share the drawing_rect_boost value
    drawing_boost = max(0.1, float(policy.drawing_rect_boost))
    for et in DRAWING_RECT_EDGE_TYPES:
        bonus_map[et] = drawing_boost

    return TraversalHyperParams(
        drawing_rect_boost=drawing_boost,
        proximity_decay_rate=max(0.1, float(policy.proximity_decay_rate)),
        font_same=max(0.05, float(policy.font_weight_same)),
        font_same_diff_size=max(0.05, float(policy.font_weight_diff_size)),
        font_diff_bold=max(0.05, float(policy.font_weight_diff_bold)),
        font_diff_normal=max(0.05, float(policy.font_weight_diff_normal)),
        edge_type_bonus_map=bonus_map,
    )
