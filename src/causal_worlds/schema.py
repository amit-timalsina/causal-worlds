"""The world-spec IR (the generative truth) plus its derived answer-key and static validation.

A :class:`WorldSpec` is the single source of truth: variables (incl. hidden confounders) plus a
generative :class:`Mechanism` per non-root. The answer-key is *derived* by :func:`answer_key`,
never stored separately, so the spec and the key can never disagree.

:func:`validate` is the static T1 gate: it rejects ill-formed specs before any sampling happens.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import overload

import numpy as np
from numpy.typing import NDArray

from causal_worlds.errors import CausalWorldsError

type _FloatArray = NDArray[np.float64]
type _TransformFn = Callable[[float | _FloatArray], float | _FloatArray]


class Role(StrEnum):
    """The role a variable plays in an operation."""

    CONTROLLABLE = "controllable"
    OBSERVABLE = "observable"
    DISTURBANCE = "disturbance"
    OUTCOME = "outcome"


class MechanismKind(StrEnum):
    """What an equation IS — Pearl §1.4/Ch. 5: only autonomous mechanisms support ``do()`` (F4).

    Operational prose is full of equations that are not causal laws: accounting **identities**
    (``profit = revenue - cost`` — intervening on profit is meaningless) and **policies** (decision
    rules that would change under intervention elsewhere; the Lucas critique). ``LAW`` (default)
    is an autonomous mechanism; ``IDENTITY`` is deterministic bookkeeping (``noise_scale`` must be
    0 and the variable is excluded from the intervenable set); ``POLICY`` is an honesty label — in
    fiction its autonomy is *stipulated*, and the label records that a real-world counterpart
    would not be autonomous.
    """

    LAW = "law"
    IDENTITY = "identity"
    POLICY = "policy"


class NoiseFamily(StrEnum):
    """The additive-noise distribution — variance-matched, so ``scale`` is always the std.

    Additivity is the rung-3 red line: abduction (``noise = factual - f(parents)``) stays
    closed-form for **every** family, so counterfactual ground truth remains exact. The *family*
    is the identifiability knob (pearl-review, Axis B): non-Gaussian noise makes linear worlds
    *more* observationally identifiable (LiNGAM-family orientability) while stressing every method
    that silently assumes Gaussianity. ``GAUSSIAN`` is the default, so existing worlds are
    unchanged; posterior counterfactuals are exact for all-Gaussian worlds only.
    """

    GAUSSIAN = "gaussian"
    LAPLACE = "laplace"  # heavy-tailed
    UNIFORM = "uniform"  # bounded, sub-Gaussian

    def draw(self, rng: np.random.Generator, scale: float, n: int) -> _FloatArray:
        """Draw ``n`` samples with mean 0 and standard deviation ``scale``."""
        if self is NoiseFamily.LAPLACE:
            return rng.laplace(0.0, scale / _SQRT2, n)
        if self is NoiseFamily.UNIFORM:
            return rng.uniform(-_SQRT3 * scale, _SQRT3 * scale, n)
        return rng.normal(0.0, scale, n)

    def draw_one(self, rng: np.random.Generator, scale: float) -> float:
        """Draw a single sample with mean 0 and standard deviation ``scale``."""
        return float(self.draw(rng, scale, 1)[0])


_SQRT2 = float(np.sqrt(2.0))  # Laplace(b): std = b·√2, so b = scale/√2
_SQRT3 = float(np.sqrt(3.0))  # Uniform(-a, a): std = a/√3, so a = √3·scale


class Transform(StrEnum):
    """A nonlinearity applied to a parent *before* its coefficient: ``coeff·f(parent)``.

    A mechanism is then a **generalized additive model**, ``X = Σ coeffᵢ·fᵢ(parentᵢ) + noise`` — the
    *additive nonlinear* form (issue #10). The noise stays additive, which is what keeps abduction
    closed-form (``noise = factual - f(parents)``), so counterfactuals remain exact; and the
    *answer-key edge set is unchanged* (a transform alters how a parent acts, not whether it does),
    so grading stays correct-by-construction.

    Every member is **total over the reals** (safe on standardized, possibly-negative data — no
    domain errors, no NaNs) and serializes to a string, so a world stays a pure declarative spec.
    ``IDENTITY`` recovers the linear-Gaussian mechanism, so existing worlds are unchanged.
    """

    IDENTITY = "identity"
    SQUARE = "square"
    CUBE = "cube"
    TANH = "tanh"
    RELU = "relu"
    ABS = "abs"

    @property
    def is_bounded(self) -> bool:
        """Whether the output is bounded for all real inputs, so it can't make a loop diverge.

        Drawn from :data:`_BOUNDED` (kept beside :data:`_TRANSFORMS` so adding a transform forces a
        conscious bounded/unbounded choice). Used by :func:`validate` to admit bounded nonlinear
        autoregression while rejecting explosive forms.
        """
        return self in _BOUNDED

    @overload
    def apply(self, x: float) -> float: ...
    @overload
    def apply(self, x: _FloatArray) -> _FloatArray: ...
    def apply(self, x: float | _FloatArray) -> float | _FloatArray:
        """Apply the nonlinearity elementwise (works on a scalar or a NumPy column)."""
        return _TRANSFORMS[self](x)


_TRANSFORMS: dict[Transform, _TransformFn] = {
    Transform.IDENTITY: lambda x: x,
    Transform.SQUARE: np.square,
    Transform.CUBE: lambda x: np.power(x, 3.0),
    Transform.TANH: np.tanh,
    Transform.RELU: lambda x: np.maximum(x, 0.0),
    Transform.ABS: np.abs,
}

# Transforms whose output is bounded for all real inputs — safe in a feedback loop at any
# coefficient. Keep in sync with the members above: a new bounded form (sigmoid, …) belongs here.
_BOUNDED: frozenset[Transform] = frozenset({Transform.TANH})


@dataclass(frozen=True, slots=True)
class Variable:
    """A variable in a world. Hidden variables drive sampling but are not emitted as data.

    ``noise_family`` applies when the variable is an exogenous root (no mechanism): the root
    samples ``family(0, std=1)``. Regime switches ignore it (they are Bernoulli by definition).
    """

    name: str
    role: Role
    hidden: bool = False
    noise_family: NoiseFamily = NoiseFamily.GAUSSIAN


@dataclass(frozen=True, slots=True)
class Term:
    """A single term ``coeff · transform(parent)`` in a mechanism.

    With the default ``transform`` (``IDENTITY``) this is the linear term ``coeff·parent``; a
    non-identity :class:`Transform` (e.g. ``SQUARE``) makes the term *additive nonlinear*, so a
    mechanism becomes a generalized additive model ``Σ coeffᵢ·fᵢ(parentᵢ) + noise``.

    ``lag`` is how many timesteps back the parent is read: ``0`` is contemporaneous (the default;
    purely cross-sectional worlds use only this), ``>= 1`` is a temporal/lagged edge. A lagged
    self-reference (``parent`` equals the target) is autoregression and is allowed; a *lag-0*
    self-reference is an instantaneous cycle and is rejected.
    """

    parent: str
    coeff: float
    lag: int = 0
    transform: Transform = Transform.IDENTITY


@dataclass(frozen=True, slots=True)
class Mechanism:
    """How one variable is generated: an additive function of its parents plus Gaussian noise.

    Each term contributes ``coeff·transform(parent)``; with all-``IDENTITY`` transforms this is the
    linear-Gaussian mechanism, and a non-identity transform makes it *additive nonlinear*. A
    variable with no terms and no regime is an exogenous root (pure noise). When ``regime`` names a
    binary variable, ``regime_terms`` apply on rows where it is truthy and ``terms`` on the rest —
    how a regime flips or rescales an effect (the anti-cliché lever).
    """

    target: str
    terms: tuple[Term, ...] = ()
    noise_scale: float = 0.3
    regime: str | None = None
    regime_terms: tuple[Term, ...] | None = None
    noise_family: NoiseFamily = NoiseFamily.GAUSSIAN
    kind: MechanismKind = MechanismKind.LAW


@dataclass(frozen=True, slots=True)
class Claim:
    """Which observed variables embody the prompt's causal question — the user's cause and outcome.

    Optional author-declared metadata: when a world is authored from a prompt asking whether some
    X causes some Y (e.g. *"does nature or nurture create psychopaths?"*), the author knows which
    spec variables those are, but the mapping is otherwise lost. Carrying it lets a downstream UI
    quiz the *intended* pair rather than guess it from the answer key (and guess wrong). Both names
    must be distinct observed (non-hidden) variables in the spec; see :func:`validate`.
    """

    cause: str
    outcome: str


@dataclass(frozen=True, slots=True)
class Selection:
    """A sample-selection filter on *emission*: keep only rows where ``variable > keep_above``.

    Selection bias, declared. The generative SCM is unchanged — only which rows are *emitted* is
    restricted, exactly what happens when a dataset is collected on a condition (admitted-only,
    survivors-only). Selecting on a **collider** (or its descendant) opens a spurious association
    between the collider's parents that no back-door adjustment removes — the mirror of confounding
    (a fork left open). ``variable`` must be an observed variable; supported on cross-sectional
    worlds only (see :func:`validate`).
    """

    variable: str
    keep_above: float = 0.0


@dataclass(frozen=True, slots=True)
class WorldSpec:
    """A fictional world: variables (incl. hidden) plus the generative mechanism per non-root.

    ``claim`` optionally records which observed variables embody the authoring prompt's cause and
    outcome (``None`` for worlds authored without a focus pair, e.g. from a flat edge list).
    ``selection`` optionally declares sample-selection bias (``None`` for an unbiased world).
    """

    variables: tuple[Variable, ...]
    mechanisms: tuple[Mechanism, ...]
    claim: Claim | None = None
    selection: Selection | None = None


@dataclass(frozen=True, slots=True)
class AnswerKey:
    """The ground truth a discoverer is graded against — an ADMG over the observed variables.

    ``edges`` = directed causal edges. ``confounded`` = observed pairs sharing a hidden common
    cause — the bidirected edges, **including bows** (a pair that is confounded AND causally
    linked; since F1b). Reporting a causal edge for a *purely* confounded pair is the trap
    (:func:`causal_worlds.evaluation.score` counts it); for a bow the edge is the correct claim
    and the confounding is credited separately by ADMG scoring.
    """

    edges: frozenset[tuple[str, str]]
    confounded: frozenset[frozenset[str]]


class SpecError(CausalWorldsError):
    """Base error for an invalid :class:`WorldSpec`."""


class DanglingReferenceError(SpecError):
    """A mechanism references a variable not declared in the spec."""


class CyclicGraphError(SpecError):
    """The declared causal graph contains a cycle."""


class RoleError(SpecError):
    """The spec lacks a required role (an observed controllable lever and an observed outcome)."""


class ClaimError(SpecError):
    """The declared claim references a non-observed variable, or names the same variable twice."""


class SelectionError(SpecError):
    """A declared selection names a non-observed variable, or the world is temporal."""


class DuplicateMechanismError(SpecError):
    """More than one mechanism targets the same variable."""


class NonStationaryError(SpecError):
    """A temporal feedback cycle is explosive — its dynamics have no stationarity guarantee."""


class NonRootHiddenError(SpecError):
    """A mechanism targets a hidden variable — hidden variables must be exogenous roots."""


class MechanismKindError(SpecError):
    """A mechanism's kind is inconsistent (noisy identity, or an identity-driven lever)."""


def _parents(mechanism: Mechanism) -> set[str]:
    """Return every variable that directly drives a mechanism's target (incl. the regime switch)."""
    parents = {term.parent for term in mechanism.terms}
    parents |= {term.parent for term in (mechanism.regime_terms or ())}
    if mechanism.regime is not None:
        parents.add(mechanism.regime)
    return parents


def _contemporaneous_parents(mechanism: Mechanism) -> set[str]:
    """Parents read at the *current* timestep (lag-0 terms + the regime switch).

    These are the only edges that constrain within-timestep evaluation order and the only ones that
    can form an instantaneous cycle; lagged edges read already-computed history.
    """
    parents = {term.parent for term in mechanism.terms if term.lag == 0}
    parents |= {term.parent for term in (mechanism.regime_terms or ()) if term.lag == 0}
    if mechanism.regime is not None:
        parents.add(mechanism.regime)
    return parents


def validate(spec: WorldSpec) -> None:
    """Validate a world spec — the static T1 gate.

    Args:
        spec: The world spec to check.

    Raises:
        DuplicateMechanismError: Two mechanisms target the same variable.
        DanglingReferenceError: A mechanism references an undeclared variable.
        RoleError: No observed controllable variable, or no observed outcome.
        CyclicGraphError: The declared causal graph is cyclic.
        ClaimError: A declared claim names a non-observed variable, or the same variable twice.
        SelectionError: A selection names a non-observed variable, or the spec is temporal.
        MechanismKindError: An identity mechanism has noise, or targets a controllable lever.
        NonRootHiddenError: A mechanism targets a hidden variable (a hidden mediator/chain —
            the derived answer-key cannot represent it and would contradict the data).
        NonStationaryError: A lagged self-loop is explosive (unbounded nonlinear feedback, or
            linear autoregression with total ``sum |coeff| >= 1``).
    """
    names = {variable.name for variable in spec.variables}

    seen: set[str] = set()
    for mechanism in spec.mechanisms:
        if mechanism.target not in names:
            msg = f"mechanism targets undeclared variable {mechanism.target!r}"
            raise DanglingReferenceError(msg)
        if mechanism.target in seen:
            msg = f"more than one mechanism targets {mechanism.target!r}"
            raise DuplicateMechanismError(msg)
        seen.add(mechanism.target)
        for parent in _parents(mechanism):
            if parent not in names:
                msg = (
                    f"mechanism for {mechanism.target!r} references undeclared variable {parent!r}"
                )
                raise DanglingReferenceError(msg)

    observed_roles = {variable.role for variable in spec.variables if not variable.hidden}
    if Role.CONTROLLABLE not in observed_roles:
        msg = "a world needs at least one observed controllable variable"
        raise RoleError(msg)
    if Role.OUTCOME not in observed_roles:
        msg = "a world needs at least one observed outcome variable"
        raise RoleError(msg)

    _validate_claim(spec)
    _validate_selection(spec)
    _ensure_kinds_are_coherent(spec)
    _ensure_hidden_are_roots(spec)
    _ensure_acyclic(spec)
    _ensure_stationary(spec)


def _validate_claim(spec: WorldSpec) -> None:
    """A declared claim must name two distinct observed variables (the cause and outcome)."""
    if spec.claim is None:
        return
    observed = {variable.name for variable in spec.variables if not variable.hidden}
    for field, name in (("cause", spec.claim.cause), ("outcome", spec.claim.outcome)):
        if name not in observed:
            msg = f"claim {field} {name!r} is not an observed variable"
            raise ClaimError(msg)
    if spec.claim.cause == spec.claim.outcome:
        msg = f"claim cause and outcome must differ (both {spec.claim.cause!r})"
        raise ClaimError(msg)


def _validate_selection(spec: WorldSpec) -> None:
    """A declared selection must name an observed variable on a cross-sectional world."""
    if spec.selection is None:
        return
    observed = {variable.name for variable in spec.variables if not variable.hidden}
    if spec.selection.variable not in observed:
        msg = f"selection variable {spec.selection.variable!r} is not an observed variable"
        raise SelectionError(msg)
    if any(
        term.lag > 0
        for mechanism in spec.mechanisms
        for term in (*mechanism.terms, *(mechanism.regime_terms or ()))
    ):
        msg = "selection (sample-selection bias) is supported on cross-sectional worlds only"
        raise SelectionError(msg)


def _ensure_stationary(spec: WorldSpec) -> None:
    """Reject explosive temporal feedback so it fails at authoring, not as a silent ``inf`` later.

    A directed cycle in the lag-collapsed graph is feedback *through time* (the contemporaneous
    graph is already acyclic, so any cycle routes through a lagged edge — a recurrence that can
    diverge). Two forms are rejected: an **unbounded** nonlinear transform anywhere on a cycle, and
    an explosive linear self-loop (see the two ``_reject_*`` helpers below).
    """
    successors = _temporal_successors(spec)
    for mechanism in spec.mechanisms:
        _reject_unbounded_feedback(mechanism, successors)
        _reject_explosive_ar(mechanism)


def _temporal_successors(spec: WorldSpec) -> dict[str, set[str]]:
    """The lag-collapsed successor graph: ``parent -> {targets}`` over terms of every lag."""
    successors: dict[str, set[str]] = {v.name: set() for v in spec.variables}
    for mechanism in spec.mechanisms:
        for term in (*mechanism.terms, *(mechanism.regime_terms or ())):
            successors[term.parent].add(mechanism.target)
    return successors


def _reaches(successors: dict[str, set[str]], src: str, dst: str) -> bool:
    """Whether ``dst`` is reachable from ``src`` (so an edge ``dst -> src`` would close a cycle)."""
    stack, seen = [src], set()
    while stack:
        node = stack.pop()
        if node == dst:
            return True
        if node not in seen:
            seen.add(node)
            stack.extend(successors[node])
    return False


def _reject_unbounded_feedback(mechanism: Mechanism, successors: dict[str, set[str]]) -> None:
    """Reject an unbounded nonlinear transform on an edge that lies on a temporal cycle.

    Covers a lagged self-loop and a multi-variable cycle (``a_t -> b_{t+1} -> a_{t+2}``) alike —
    such a loop has no sound stationarity certificate and diverges under noise. A bounded transform
    (``tanh``) is allowed at any coefficient; an unbounded transform *off* every cycle (e.g. driven
    by a root) is fine and never flagged.
    """
    for term in (*mechanism.terms, *(mechanism.regime_terms or ())):
        if term.transform is Transform.IDENTITY or term.transform.is_bounded:
            continue
        if _reaches(successors, mechanism.target, term.parent):  # target reaches parent ⇒ cycle
            msg = (
                f"{mechanism.target!r} is on a temporal feedback cycle with an unbounded nonlinear "
                f"edge from {term.parent!r} ({term.transform.value}); no stationarity guarantee — "
                f"use a bounded transform (tanh) or break the cycle"
            )
            raise NonStationaryError(msg)


def _reject_explosive_ar(mechanism: Mechanism) -> None:
    """Reject a linear lagged self-loop whose total load ``sum |coeff| >= 1`` (explosive AR).

    Checked per branch (base ``terms`` vs ``regime_terms``); ``sum |coeff| < 1`` is a sufficient
    stability condition. Linear *multi-variable* cycles are not checked here (their stationarity is
    the companion matrix's spectral radius) — the author keeps those stable, per the author prompt.
    """
    for branch in (mechanism.terms, mechanism.regime_terms or ()):
        load = sum(
            abs(t.coeff)
            for t in branch
            if t.parent == mechanism.target and t.lag >= 1 and t.transform is Transform.IDENTITY
        )
        if load >= 1.0:
            msg = (
                f"{mechanism.target!r} has explosive linear autoregression "
                f"(sum |coeff| = {load:.3g} >= 1); keep the autoregressive load below 1"
            )
            raise NonStationaryError(msg)


def _ensure_acyclic(spec: WorldSpec) -> None:
    """Raise :class:`CyclicGraphError` if the *contemporaneous* graph has a cycle.

    Only lag-0 edges are checked: lagged edges read past timesteps, so a temporal cycle (e.g. an
    autoregressive self-loop, or ``x_t -> y_{t+1} -> x_{t+2}``) is legitimate, not a contradiction.
    """
    adjacency: dict[str, list[str]] = {variable.name: [] for variable in spec.variables}
    for mechanism in spec.mechanisms:
        for parent in _contemporaneous_parents(mechanism):
            adjacency[parent].append(mechanism.target)

    visiting: set[str] = set()
    done: set[str] = set()

    def walk(node: str) -> None:
        """Depth-first visit, raising on a back-edge into the current path."""
        visiting.add(node)
        for successor in adjacency[node]:
            if successor in visiting:
                msg = f"cycle through {node}->{successor}"
                raise CyclicGraphError(msg)
            if successor not in done:
                walk(successor)
        visiting.discard(node)
        done.add(node)

    for variable in spec.variables:
        if variable.name not in done:
            walk(variable.name)


def _ensure_kinds_are_coherent(spec: WorldSpec) -> None:
    """Reject noisy identities and identity-driven levers (the T1 mechanism-kind rules, F4).

    An IDENTITY is deterministic bookkeeping: giving it noise makes it a disguised law, and
    making a CONTROLLABLE variable an identity target yields a lever that cannot be intervened on.
    """
    roles = {variable.name: variable.role for variable in spec.variables}
    for mechanism in spec.mechanisms:
        if mechanism.kind is not MechanismKind.IDENTITY:
            continue
        if mechanism.noise_scale != 0.0:
            msg = (
                f"identity mechanism {mechanism.target!r} has noise_scale "
                f"{mechanism.noise_scale}; an identity is deterministic (noise_scale must be 0)"
            )
            raise MechanismKindError(msg)
        if roles.get(mechanism.target) is Role.CONTROLLABLE:
            msg = (
                f"controllable {mechanism.target!r} is an identity target; a lever must be "
                "intervenable (do() on an identity is meaningless)"
            )
            raise MechanismKindError(msg)


def intervenable(spec: WorldSpec) -> frozenset[str]:
    """The observed variables ``do()`` is well-posed on — everything except identity targets (F4).

    Intervening on an accounting identity (``do(profit)`` with revenue and cost untouched) is
    semantically meaningless: there is no mechanism to replace (Pearl §3.2). The substrate refuses
    it and the reference discoverer only experiments on this set.
    """
    identity_targets = {
        mechanism.target
        for mechanism in spec.mechanisms
        if mechanism.kind is MechanismKind.IDENTITY
    }
    return frozenset(
        variable.name
        for variable in spec.variables
        if not variable.hidden and variable.name not in identity_targets
    )


def _ensure_hidden_are_roots(spec: WorldSpec) -> None:
    """Reject any mechanism that targets a hidden variable (a hidden mediator or hidden chain).

    :func:`answer_key` projects the spec onto its observed variables; that projection is correct
    only when every hidden variable is an exogenous root (a latent common cause). A hidden variable
    *with* a mechanism is a hidden mediator: its incoming and outgoing influence would vanish from
    the key while still driving the data, so the key would contradict the world's own
    interventional behavior (docs/pearl-review.md, F1).
    """
    hidden = {variable.name for variable in spec.variables if variable.hidden}
    for mechanism in spec.mechanisms:
        if mechanism.target in hidden:
            msg = (
                f"mechanism targets hidden variable {mechanism.target!r}; hidden variables must "
                "be exogenous roots — a hidden mediator corrupts the derived answer-key"
            )
            raise NonRootHiddenError(msg)


def answer_key(spec: WorldSpec) -> AnswerKey:
    """Derive the ground-truth answer-key — the exact latent projection (an ADMG) of the spec.

    Correct because :func:`validate` forces every hidden variable to be an exogenous root, so the
    projection is closed-form: ``edges`` = the declared observed-to-observed edges, ``confounded``
    = every observed pair sharing a hidden parent — **including pairs that also have a direct
    edge** (a *bow*, Pearl §3.5: a cause confounded with its own effect; since F1b the confounding
    is represented rather than dropped). Directed-only scoring treats a bow's edge as the correct
    causal claim (:func:`causal_worlds.evaluation.score` counts only *pure* confounded pairs as
    traps); ADMG scoring credits both parts.

    Args:
        spec: A spec that has passed :func:`validate`.

    Returns:
        The directed edges over observed variables and the hidden-confounded observed pairs.
    """
    observed = {variable.name for variable in spec.variables if not variable.hidden}
    hidden = {variable.name for variable in spec.variables if variable.hidden}

    # The summary graph: collapse lags, drop autoregressive self-loops (not cross-variable edges).
    edges = {
        (parent, mechanism.target)
        for mechanism in spec.mechanisms
        for parent in _parents(mechanism)
        if parent in observed and mechanism.target in observed and parent != mechanism.target
    }

    children_of: dict[str, set[str]] = {name: set() for name in hidden}
    for mechanism in spec.mechanisms:
        if mechanism.target not in observed:
            continue
        for parent in _parents(mechanism):
            if parent in hidden:
                children_of[parent].add(mechanism.target)

    confounded: set[frozenset[str]] = set()
    for shared_children in children_of.values():
        ordered = sorted(shared_children)
        for i, left in enumerate(ordered):
            confounded.update(frozenset((left, right)) for right in ordered[i + 1 :])

    return AnswerKey(edges=frozenset(edges), confounded=frozenset(confounded))


def temporal_answer_key(spec: WorldSpec) -> frozenset[tuple[str, str, int]]:
    """Derive the lagged ground-truth edges ``(src, dst, lag)`` over observed variables.

    Unlike the summary :func:`answer_key`, this keeps the lag on each edge and retains
    autoregressive self-loops (``src == dst``, ``lag >= 1``) — the truth a time-series method is
    graded against. Regime terms contribute their own lagged edges.
    """
    observed = {variable.name for variable in spec.variables if not variable.hidden}
    return frozenset(
        (term.parent, mechanism.target, term.lag)
        for mechanism in spec.mechanisms
        for term in (*mechanism.terms, *(mechanism.regime_terms or ()))
        if term.parent in observed and mechanism.target in observed
    )


def selection_induced_pairs(spec: WorldSpec) -> frozenset[frozenset[str]]:
    """Observed pairs made spuriously dependent by the spec's ``selection`` (empty if none).

    Conditioning on a collider — the selection variable — opens a path between its parents. This
    reports the direct case: pairs among the selection variable's observed parents that are neither
    directly linked nor already hidden-confounded in the answer-key. These are the associations a
    method sees in the *selected* data but that are **absent from the true structure** — the
    collider trap, the mirror of the confounding trap (:func:`answer_key`'s ``confounded`` pairs).
    """
    if spec.selection is None:
        return frozenset()
    observed = {variable.name for variable in spec.variables if not variable.hidden}
    mechanism = next((m for m in spec.mechanisms if m.target == spec.selection.variable), None)
    if mechanism is None:
        return frozenset()
    parents = sorted(parent for parent in _parents(mechanism) if parent in observed)
    key = answer_key(spec)
    induced: set[frozenset[str]] = set()
    for i, left in enumerate(parents):
        for right in parents[i + 1 :]:
            linked = (left, right) in key.edges or (right, left) in key.edges
            pair = frozenset((left, right))
            if not linked and pair not in key.confounded:
                induced.add(pair)
    return frozenset(induced)


def has_nonlinear_terms(spec: WorldSpec) -> bool:
    """Whether any mechanism uses a non-identity :class:`Transform` (an additive-nonlinear world).

    The linear-only machinery (e.g. the closed-form control optimum, which solves ``(I - B)⁻¹``) is
    valid only when this is ``False``; sampling, grading, and counterfactuals handle either.
    """
    return any(
        term.transform is not Transform.IDENTITY
        for mechanism in spec.mechanisms
        for term in (*mechanism.terms, *(mechanism.regime_terms or ()))
    )
