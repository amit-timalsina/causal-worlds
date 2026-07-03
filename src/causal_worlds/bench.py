"""Benchmark a causal-discovery method against a shipped world — the package's reason to exist.

Point any :class:`Discoverer` at a persisted bundle (or a built-in :class:`WorldSpec`) and get a
:class:`Report` scoring it against the declared answer-key. The discoverer drives its own sampling
from the rebuilt substrate, so this works for observational and interventional methods alike.

Rung 3 is graded here too (:func:`grade_counterfactual`): a
:class:`~causal_worlds.protocols.CounterfactualPredictor` replays factual units under
interventions and is scored against the exact **posterior** counterfactual — never against the
latent-informed point value no test-taker could match (pearl-review F2/F8).
"""

from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from typing import TYPE_CHECKING

from causal_worlds.artifact import load_bundle
from causal_worlds.control import control_substrate
from causal_worlds.discover import InterventionalCiDiscoverer
from causal_worlds.evaluation import Report, TemporalReport, score, score_admg, temporal_score
from causal_worlds.posterior import CounterfactualQuery, posterior_counterfactual
from causal_worlds.protocols import (
    CounterfactualPredictor,
    Discoverer,
    EffectPredictor,
    TemporalDiscoverer,
)
from causal_worlds.sample import build_substrate
from causal_worlds.schema import Role, WorldSpec, answer_key, temporal_answer_key

if TYPE_CHECKING:
    from collections.abc import Mapping

    from causal_worlds.evaluation import AdmgReport
    from causal_worlds.protocols import LatentDiscoverer, Substrate

_DO_VALUES = (-1.5, 0.0, 1.5)  # intervention levels cycled across queries (raw units)
_EFFECT_TRUTH_N = 20_000  # rows per interventional-truth estimate (large: MC error << effects)


def grade_spec(spec: WorldSpec, discoverer: Discoverer | None = None, *, seed: int = 0) -> Report:
    """Grade a discoverer on a :class:`WorldSpec` against its derived answer-key.

    Args:
        spec: The world to grade against (its answer-key is the ground truth).
        discoverer: The method under test (defaults to the reference interventional-CI grader).
        seed: Seeds the discoverer's sampling.

    Returns:
        The :class:`Report` (directed/skeleton SHD, F1, confounded_reported).
    """
    grader = discoverer if discoverer is not None else InterventionalCiDiscoverer()
    recovered = grader.recover(build_substrate(spec), seed=seed)
    return score(recovered, answer_key(spec))


def grade_bundle(
    bundle_dir: Path, discoverer: Discoverer | None = None, *, seed: int = 0
) -> Report:
    """Grade a discoverer on a persisted world bundle (see :func:`grade_spec`)."""
    return grade_spec(load_bundle(bundle_dir).spec, discoverer, seed=seed)


def grade_admg(spec: WorldSpec, discoverer: "LatentDiscoverer", *, seed: int = 0) -> "AdmgReport":
    """Grade a latent-aware discoverer's ADMG (directed + bidirected edges) against the key (F10).

    Args:
        spec: The world to grade against (its answer-key supplies both edge types).
        discoverer: A latent-aware method returning ``(directed, bidirected)``.
        seed: Seeds the discoverer's sampling.

    Returns:
        An :class:`~causal_worlds.evaluation.AdmgReport` crediting both substructures.
    """
    directed, bidirected = discoverer.recover_admg(build_substrate(spec), seed=seed)
    return score_admg(directed, bidirected, answer_key(spec))


def grade_temporal_spec(
    spec: WorldSpec, discoverer: TemporalDiscoverer, *, seed: int = 0
) -> TemporalReport:
    """Grade a time-series discoverer on a (temporal) spec against its lagged answer-key.

    Args:
        spec: The temporal world to grade against.
        discoverer: The time-series method under test (recovers ``(src, dst, lag)`` edges).
        seed: Seeds the discoverer's sampling.

    Returns:
        The :class:`TemporalReport` (temporal SHD + F1 over lagged edges).
    """
    recovered = discoverer.recover_temporal(build_substrate(spec), seed=seed)
    return temporal_score(recovered, temporal_answer_key(spec))


@dataclass(frozen=True, slots=True)
class EffectQuery:
    """One rung-2 query: what is E[target | do(lever = value)]?"""

    lever: str
    value: float
    target: str


@dataclass(frozen=True, slots=True)
class EffectGrade:
    """How an effect predictor did against simulated interventional truth (F9).

    Two discoverers with identical SHD can imply wildly different effects — this grades the
    quantity the graph is *for*: P(y | do(x)). Truth is the mean of a large interventional sample
    from the true substrate (model-free, so it covers nonlinear and temporal worlds alike).
    """

    mae: float  # mean |prediction - E[target | do(lever=value)]| over queries
    worst_abs_error: float
    baseline_mae: float  # the observational-mean floor ("no causal knowledge") on the same queries
    n_queries: int


class ObservationalMeanPredictor:
    """The rung-2 floor baseline: predicts the observational mean, ignoring the intervention.

    This is the "correlation is all you need" strawman — on a world where the lever genuinely
    moves the target, any real effect predictor must beat it.
    """

    def effect(self, substrate: "Substrate", query: EffectQuery, *, seed: int) -> float:
        """Return the target's plain observational mean (the do() is deliberately ignored)."""
        sample = substrate.sample(_EFFECT_TRUTH_N, seed=seed)
        column = sample.variables.index(query.target)
        return float(sample.data[:, column].mean())


def effect_queries(
    spec: WorldSpec, *, values: tuple[float, ...] = _DO_VALUES
) -> tuple[EffectQuery, ...]:
    """Every observed lever x every observed outcome x the ``values`` grid."""
    levers = [v.name for v in spec.variables if v.role is Role.CONTROLLABLE and not v.hidden]
    outcomes = [v.name for v in spec.variables if v.role is Role.OUTCOME and not v.hidden]
    return tuple(
        EffectQuery(lever=lever, value=value, target=outcome)
        for lever in levers
        for outcome in outcomes
        for value in values
    )


def _true_effect(substrate: "Substrate", query: EffectQuery, *, seed: int) -> float:
    """E[target | do(lever = value)] by large-sample simulation on the true world."""
    sample = substrate.sample(_EFFECT_TRUTH_N, seed=seed, do={query.lever: query.value})
    column = sample.variables.index(query.target)
    return float(sample.data[:, column].mean())


def grade_effects(spec: WorldSpec, predictor: EffectPredictor, *, seed: int = 0) -> EffectGrade:
    """Grade an effect predictor against simulated interventional truth (F9).

    The predictor sees the raw substrate (it may sample and ``do()``-experiment) and each query;
    truth is the interventional mean on the true world. The observational-mean floor is graded on
    the same queries so every report carries its own baseline.
    """
    substrate = control_substrate(spec)
    queries = effect_queries(spec)
    floor = ObservationalMeanPredictor()
    errors: list[float] = []
    floor_errors: list[float] = []
    for offset, query in enumerate(queries):
        truth = _true_effect(substrate, query, seed=seed + offset + 1)
        errors.append(abs(float(predictor.effect(substrate, query, seed=seed + offset)) - truth))
        floor_errors.append(abs(floor.effect(substrate, query, seed=seed + offset) - truth))
    return EffectGrade(
        mae=sum(errors) / len(errors),
        worst_abs_error=max(errors),
        baseline_mae=sum(floor_errors) / len(floor_errors),
        n_queries=len(queries),
    )


@dataclass(frozen=True, slots=True)
class CounterfactualGrade:
    """How a rung-3 predictor did against the exact posterior counterfactuals."""

    mae: float  # mean |prediction - posterior mean| over queries x observed variables
    worst_abs_error: float
    baseline_mae: float  # the "nothing changes" persistence floor on the same queries
    n_queries: int


class PersistencePredictor:
    """The rung-3 floor baseline: predicts the factual row unchanged ("nothing changes")."""

    def replay(
        self,
        substrate: "Substrate",  # noqa: ARG002 — the floor ignores the world on purpose
        query: CounterfactualQuery,
        *,
        seed: int,  # noqa: ARG002
    ) -> "Mapping[str, float]":
        """Return the evidence as the prediction; any real predictor must beat this."""
        return dict(query.evidence)


def counterfactual_queries(
    spec: WorldSpec, *, n: int = 12, seed: int = 0
) -> tuple[CounterfactualQuery, ...]:
    """Sample ``n`` rung-3 queries: factual units from the raw world + a cycled lever ``do``.

    Evidence rows come from the unstandardized substrate (raw structural units — the same units
    :func:`posterior_counterfactual` answers in); the intervention cycles a fixed grid of values
    on the first observed lever so queries span "push down / zero / push up".
    """
    lever = next(
        variable.name
        for variable in spec.variables
        if variable.role is Role.CONTROLLABLE and not variable.hidden
    )
    sample = control_substrate(spec).sample(n, seed=seed)
    rows = (dict(zip(sample.variables, row, strict=True)) for row in sample.data.tolist())
    return tuple(
        CounterfactualQuery(evidence=row, do={lever: value})
        for row, value in zip(rows, cycle(_DO_VALUES), strict=False)
    )


def grade_counterfactual(
    spec: WorldSpec,
    predictor: CounterfactualPredictor,
    *,
    n_queries: int = 12,
    seed: int = 0,
) -> CounterfactualGrade:
    """Grade a rung-3 predictor against the exact posterior counterfactual (F8).

    For each query the predictor sees the raw substrate and the factual row, never the spec or
    the hidden noise; its per-variable predictions are scored by absolute error against
    ``posterior_counterfactual``'s means. The persistence floor ("nothing changes") is graded on
    the same queries so every report carries its own baseline.

    Raises:
        PosteriorError: The spec is outside the exact-posterior scope (nonlinear/temporal).
    """
    queries = counterfactual_queries(spec, n=n_queries, seed=seed)
    substrate = control_substrate(spec)
    floor = PersistencePredictor()
    errors: list[float] = []
    floor_errors: list[float] = []
    for offset, query in enumerate(queries):
        truth = posterior_counterfactual(spec, query).means
        got = predictor.replay(substrate, query, seed=seed + offset)
        naive = floor.replay(substrate, query, seed=seed + offset)
        errors.extend(abs(float(got[name]) - value) for name, value in truth.items())
        floor_errors.extend(abs(float(naive[name]) - value) for name, value in truth.items())
    return CounterfactualGrade(
        mae=sum(errors) / len(errors),
        worst_abs_error=max(errors),
        baseline_mae=sum(floor_errors) / len(floor_errors),
        n_queries=len(queries),
    )
