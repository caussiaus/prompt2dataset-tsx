"""Field overlay — bind a field's relevant subgraph from anchors.

Topology-agnostic: traverse every edge type. Edge **costs** (not exclusions)
implement drawing-rect preference + font-relative priors from extract_policy-backed
:class:`TraversalHyperParams` without naming domain semantics in overlay logic.

`hop_radius` is sampled as an **effective traversal budget**: accumulated path
cost may not exceed the integer radius (fractional hops allowed via weighted
movement).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Callable, Iterable, Protocol

import networkx as nx

from extract_policy.field_policy import FieldPolicy
from layout_extract.doc_graph import DocGraph
from layout_extract.nodes import BlockNode
from layout_extract.substrate_edge_costs import READING_ORDER_TYPE
from layout_extract.traversal_weights import TraversalHyperParams, traversal_hyperparams


class HopRadiusSampler(Protocol):
    """Anything that returns an integer radius from sample()."""

    def sample(self) -> int: ...


# structural-const: cap the breadth of expansion so degenerate graphs cannot blow budget.
_MAX_RELEVANT_BLOCKS: int = 256


@dataclass(frozen=True)
class FieldSubgraph:
    field_id: str
    anchor_block_ids: tuple[str, ...]
    relevant_block_ids: tuple[str, ...]  # anchors + weighted neighbors sorted by reading order
    hop_radius_used: int
    edge_types_traversed: tuple[str, ...]


@dataclass(frozen=True)
class FieldBinding:
    doc_id: str
    bindings: tuple[FieldSubgraph, ...]

    def by_field(self, field_id: str) -> FieldSubgraph | None:
        for fs in self.bindings:
            if fs.field_id == field_id:
                return fs
        return None


def _block(g: nx.DiGraph, nid: str) -> BlockNode | None:
    data = g.nodes.get(nid) or {}
    atom = data.get("atom")
    return atom if isinstance(atom, BlockNode) else None


def _spatial_edge_bonus(edge_type: str, hp: TraversalHyperParams) -> float:
    """Multiplicative traversal preference (≥1 lowers effective hop cost).

    Topology-agnostic: does not name any specific structural edge type.
    Per-edge-type learned multipliers arrive via hp.edge_type_bonus_map,
    which is populated by traversal_weights.traversal_hyperparams() from
    FieldPolicy parameters.  Adding a new learnable edge type requires only
    a new FieldPolicy param + an entry in traversal_hyperparams(); this
    function stays unchanged.

    READING_ORDER_TYPE is the sole named constant here — it is a cross-page
    continuity edge, not a structural layout type, and its mild bias (×1.05)
    is intentionally fixed rather than per-field learnable.
    """
    et = edge_type.upper() if edge_type else ""
    bonus = hp.edge_type_bonus_map.get(et, 1.0)
    if et == READING_ORDER_TYPE:
        bonus *= 1.05
    return bonus


def _font_bonus(anchor: BlockNode | None, target: BlockNode, hp: TraversalHyperParams) -> float:
    if anchor is None or anchor.id == target.id:
        return max(1e-6, hp.font_same)  # structural-const: font bonus floor
    size_tol = 0.12  # structural-const: relative font size match tolerance
    a_bold = bool(anchor.font_weight & 16)
    b_bold = bool(target.font_weight & 16)
    same_family_proxy = anchor.font_weight == target.font_weight
    similar_size = abs(float(anchor.font_size) - float(target.font_size)) <= size_tol
    if same_family_proxy and similar_size:
        return max(1e-6, hp.font_same)  # structural-const: font bonus floor
    if same_family_proxy and not similar_size:
        return max(1e-6, hp.font_same_diff_size)  # structural-const: font bonus floor
    if b_bold and not a_bold:
        return max(1e-6, hp.font_diff_bold)  # structural-const: font bonus floor
    return max(1e-6, hp.font_diff_normal)  # structural-const: font bonus floor


def _weighted_expand(
    g: nx.DiGraph,
    anchor_ids: Iterable[str],
    hop_budget: float,
    *,
    hp: TraversalHyperParams,
    max_blocks: int = _MAX_RELEVANT_BLOCKS,
) -> tuple[set[str], set[str]]:
    """Dijkstra-style expansion with fractional hop accumulation."""
    anchors = [str(a) for a in anchor_ids if a in g]
    anchor_block = _block(g, anchors[0]) if anchors else None

    heap: list[tuple[float, str]] = []
    best_cost: dict[str, float] = {}
    visited: set[str] = set()
    edge_types: set[str] = set()

    for a in anchors:
        best_cost[a] = 0.0
        heapq.heappush(heap, (0.0, a))
        visited.add(a)

    while heap:
        cost_u, u = heapq.heappop(heap)
        if cost_u > hop_budget + 1e-9:  # structural-const: hop budget float tolerance
            continue
        block_count = sum(1 for nid in visited if _block(g, nid) is not None)
        if block_count >= max_blocks:
            break

        blk_u = _block(g, u)
        neighbors = sorted(set(list(g.successors(u)) + list(g.predecessors(u))))
        for v in neighbors:
            if u == v:
                continue
            ed = g.get_edge_data(u, v) or {}
            rev = g.get_edge_data(v, u) or {}
            et_raw = str(ed.get("type") or rev.get("type") or "")
            edge_types.add(et_raw)

            blk_v = _block(g, v)

            if blk_u is not None and blk_v is not None:
                spatial_b = _spatial_edge_bonus(et_raw, hp)
                font_b = _font_bonus(anchor_block, blk_v, hp)
                step = (1.0 / hp.proximity_decay_rate) / (spatial_b * font_b)
            else:
                step = 1e-3  # structural-const: bridge non-block hop cost

            nc = cost_u + step
            if nc > hop_budget + 1e-9:  # structural-const: hop budget float tolerance
                continue
            prev = best_cost.get(v)
            if prev is None or nc < prev:
                best_cost[v] = nc
                heapq.heappush(heap, (nc, v))
                visited.add(v)

    reachable = [
        nid
        for nid in visited
        if _block(g, nid) is not None
        and best_cost.get(nid, 1e9) <= hop_budget + 1e-9  # structural-const: hop budget float tolerance
    ]
    usable = set(reachable[:max_blocks]) if len(reachable) > max_blocks else set(reachable)
    if usable:
        return usable, edge_types

    usable = {_a for _a in anchors if _block(g, _a)}
    return usable, edge_types


def _filter_to_blocks(g: nx.DiGraph, ids: Iterable[str]) -> list[BlockNode]:
    out: list[BlockNode] = []
    for nid in ids:
        data = g.nodes.get(nid) or {}
        atom = data.get("atom")
        if isinstance(atom, BlockNode):
            out.append(atom)
    out.sort(key=lambda b: (b.page, b.bbox[1], b.bbox[0]))
    return out


def bind_fields(
    doc_graph: DocGraph,
    field_anchor_map: dict[str, list[str]],
    *,
    radius_sampler: HopRadiusSampler | None = None,
    explicit_radius: int | None = None,
    max_blocks: int = _MAX_RELEVANT_BLOCKS,
    policy_lookup: Callable[[str], FieldPolicy | None] | None = None,
) -> FieldBinding:
    """Return one ``FieldSubgraph`` per *(field_id → anchors)*."""

    if (radius_sampler is None) == (explicit_radius is None):
        raise ValueError("provide exactly one of radius_sampler or explicit_radius")

    bindings: list[FieldSubgraph] = []
    for field_id, anchors in field_anchor_map.items():
        radius = explicit_radius if explicit_radius is not None else int(radius_sampler.sample())

        hp = traversal_hyperparams(
            policy_lookup(field_id) if policy_lookup is not None else None,
        )

        visited, edge_types = _weighted_expand(
            doc_graph.graph,
            anchors,
            float(radius),
            hp=hp,
            max_blocks=max_blocks,
        )
        blocks = _filter_to_blocks(doc_graph.graph, visited)
        bindings.append(
            FieldSubgraph(
                field_id=field_id,
                anchor_block_ids=tuple(anchors),
                relevant_block_ids=tuple(b.id for b in blocks),
                hop_radius_used=radius,
                edge_types_traversed=tuple(sorted(t for t in edge_types if t)),
            )
        )

    return FieldBinding(doc_id=doc_graph.doc_id, bindings=tuple(bindings))
