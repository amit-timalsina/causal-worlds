"""Causal-effect identifiability on the answer-key ADMG — the complete ID verdict (F3-large).

:func:`causal_worlds.control.backdoor_identifiability` decides *backdoor-adjustability*, which is
strictly narrower than identifiability: the front-door graph (Pearl §3.5.2, smoking→tar→cancer
with a hidden smoking↔cancer confounder) admits no backdoor set yet **is** identifiable. The
complete decision procedure is the ID algorithm (Tian-Pearl c-component factorization;
Shpitser-Pearl 2006, sound and complete): recursively decompose the query over the ADMG's
c-components and fail exactly on a *hedge* (e.g. the bow — a cause confounded with its own
effect).

This module implements ID in **verdict form**: it tracks identifiable-or-not (what the harness
needs to split worlds into observationally-solvable vs interventions-required), not the estimand
expression. The ADMG is the answer-key itself — directed edges plus the bidirected pairs that
:func:`causal_worlds.schema.answer_key` derives (bows included since F1b).

Cross-sectional only, like the backdoor check: lagged confounding is invisible to the lag-0
projection, so temporal specs are refused rather than silently mis-judged.
"""

from dataclasses import dataclass

from causal_worlds.control import TemporalBackdoorError
from causal_worlds.schema import WorldSpec, answer_key

Edge = tuple[str, str]
Pair = frozenset[str]


@dataclass(frozen=True, slots=True)
class _Admg:
    """An acyclic directed mixed graph over the observed variables."""

    nodes: frozenset[str]
    directed: frozenset[Edge]
    bidirected: frozenset[Pair]

    def induced(self, keep: frozenset[str]) -> "_Admg":
        """The subgraph over ``keep``."""
        return _Admg(
            nodes=keep,
            directed=frozenset(e for e in self.directed if e[0] in keep and e[1] in keep),
            bidirected=frozenset(p for p in self.bidirected if p <= keep),
        )

    def ancestors(self, of: frozenset[str]) -> frozenset[str]:
        """``of`` plus every directed ancestor within the graph."""
        parents_of: dict[str, set[str]] = {n: set() for n in self.nodes}
        for src, dst in self.directed:
            parents_of[dst].add(src)
        out = set(of)
        frontier = list(of)
        while frontier:
            node = frontier.pop()
            for parent in parents_of[node]:
                if parent not in out:
                    out.add(parent)
                    frontier.append(parent)
        return frozenset(out)

    def without_edges_into(self, x: frozenset[str]) -> "_Admg":
        """Graph surgery: cut every directed edge into ``x`` (the ``G_x̄`` of do-calculus)."""
        return _Admg(
            nodes=self.nodes,
            directed=frozenset(e for e in self.directed if e[1] not in x),
            bidirected=self.bidirected,
        )

    def c_components(self) -> list[frozenset[str]]:
        """Connected components under the bidirected edges (districts / c-components)."""
        neighbours: dict[str, set[str]] = {n: set() for n in self.nodes}
        for pair in self.bidirected:
            left, right = sorted(pair)
            neighbours[left].add(right)
            neighbours[right].add(left)
        seen: set[str] = set()
        components: list[frozenset[str]] = []
        for start in sorted(self.nodes):
            if start in seen:
                continue
            component = {start}
            frontier = [start]
            while frontier:
                node = frontier.pop()
                for other in neighbours[node]:
                    if other not in component:
                        component.add(other)
                        frontier.append(other)
            seen |= component
            components.append(frozenset(component))
        return components


def _admg_of(spec: WorldSpec) -> _Admg:
    """The answer-key ADMG of a cross-sectional spec (lag-0 only; temporal refused)."""
    if any(
        term.lag > 0
        for mechanism in spec.mechanisms
        for term in (*mechanism.terms, *(mechanism.regime_terms or ()))
    ):
        msg = "identifiability covers lag-0 graphs only; temporal specs are not supported"
        raise TemporalBackdoorError(msg)
    key = answer_key(spec)
    observed = frozenset(v.name for v in spec.variables if not v.hidden)
    return _Admg(nodes=observed, directed=key.edges, bidirected=key.confounded)


def _identifiable(  # noqa: PLR0911 — one return per step of the published ID algorithm
    graph: _Admg, y: frozenset[str], x: frozenset[str]
) -> bool:
    """The Shpitser-Pearl ID recursion in verdict form: is P(y | do(x)) identifiable?"""
    # 1. no intervention: any marginal of the observational law is identifiable.
    if not x:
        return True
    # 2. restrict to the ancestors of y — everything else marginalises away.
    ancestors_y = graph.ancestors(y)
    if graph.nodes != ancestors_y:
        return _identifiable(graph.induced(ancestors_y), y, x & ancestors_y)
    # 3. force the w-nodes: vars that are neither intervened nor ancestors of y once x is cut.
    w = (graph.nodes - x) - graph.without_edges_into(x).ancestors(y)
    if w:
        return _identifiable(graph, y, x | w)
    # 4. decompose over the c-components of G[V \ X].
    remainder = graph.induced(graph.nodes - x)
    components = remainder.c_components()
    if len(components) > 1:
        return all(_identifiable(graph, s, graph.nodes - s) for s in components)
    # 5. a single component S.
    (s,) = components
    districts = graph.c_components()
    if len(districts) == 1:
        return False  # the hedge: S and X share one district spanning the whole graph
    if s in districts:
        return True  # S is itself a district: the Tian factor is directly estimable
    superset = next(d for d in districts if s <= d)
    return _identifiable(graph.induced(superset), y, x & superset)


def is_effect_identifiable(spec: WorldSpec, cause: str, outcome: str) -> bool:
    """Is P(outcome | do(cause)) identifiable from observational data — the complete verdict.

    Decided by the ID algorithm on the answer-key ADMG, so it is sound and complete where
    :func:`~causal_worlds.control.backdoor_identifiability` is only sufficient: a front-door world
    returns ``True`` here (and ``False`` there); a bow returns ``False`` in both.

    Args:
        spec: A valid, cross-sectional world.
        cause: The observed treatment variable.
        outcome: The observed outcome variable.

    Returns:
        ``True`` iff the interventional distribution is identifiable from the observed law.

    Raises:
        TemporalBackdoorError: ``spec`` has lagged terms (lag-0 analysis would be wrong).
        ValueError: ``cause`` or ``outcome`` is not an observed variable.
    """
    graph = _admg_of(spec)
    for role, name in (("cause", cause), ("outcome", outcome)):
        if name not in graph.nodes:
            msg = f"{role} {name!r} is not an observed variable"
            raise ValueError(msg)
    return _identifiable(graph, frozenset({outcome}), frozenset({cause}))
