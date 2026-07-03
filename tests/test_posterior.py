"""Tests for posterior counterfactuals — P(Y_do | evidence), the gradeable rung-3 quantity."""

import math

import numpy as np
import pytest

from causal_worlds.counterfactual import abduct, predict
from causal_worlds.posterior import (
    CounterfactualQuery,
    PosteriorError,
    posterior_counterfactual,
)
from causal_worlds.schema import Mechanism, Role, Term, Transform, Variable
from causal_worlds.schema import WorldSpec as Spec

_H_SCALE = 1.0  # hidden root ~ N(0, 1)


def _confounded_world() -> Spec:
    """ad -> traffic -> sales, with hidden H -> {traffic, sales} (the irreducible uncertainty)."""
    variables = (
        Variable("H", Role.DISTURBANCE, hidden=True),
        Variable("ad", Role.CONTROLLABLE),
        Variable("traffic", Role.OBSERVABLE),
        Variable("sales", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("traffic", (Term("ad", 0.8), Term("H", 1.1)), noise_scale=0.3),
        Mechanism("sales", (Term("traffic", 0.9), Term("H", 0.7)), noise_scale=0.3),
    )
    return Spec(variables=variables, mechanisms=mechanisms)


def _no_hidden_world() -> Spec:
    variables = (
        Variable("ad", Role.CONTROLLABLE),
        Variable("traffic", Role.OBSERVABLE),
        Variable("sales", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("traffic", (Term("ad", 0.8),), noise_scale=0.3),
        Mechanism("sales", (Term("traffic", 0.9),), noise_scale=0.3),
    )
    return Spec(variables=variables, mechanisms=mechanisms)


def _factual(spec: Spec, noise: dict[str, float]) -> dict[str, float]:
    return predict(spec, noise, {})


def test_no_hidden_variables_collapses_to_the_point_counterfactual() -> None:
    # With every variable observed, abduction is exact and the posterior must be degenerate.
    spec = _no_hidden_world()
    evidence = _factual(spec, {"ad": 1.2, "traffic": 0.1, "sales": -0.2})
    do = {"ad": 3.0}
    point = predict(spec, abduct(spec, evidence), do)
    result = posterior_counterfactual(spec, CounterfactualQuery(evidence=evidence, do=do))
    for name, value in point.items():
        assert result.means[name] == pytest.approx(value)
        assert result.stds[name] == pytest.approx(0.0, abs=1e-6)


def test_no_intervention_reproduces_the_evidence_exactly() -> None:
    # P(X | e) with do={} is degenerate at the observed row — even with hidden variables.
    spec = _confounded_world()
    evidence = _factual(spec, {"H": 0.7, "ad": -0.5, "traffic": 0.2, "sales": 0.1})
    result = posterior_counterfactual(spec, CounterfactualQuery(evidence=evidence, do={}))
    for name, value in evidence.items():
        assert result.means[name] == pytest.approx(value)
        assert result.stds[name] == pytest.approx(0.0, abs=1e-6)


def test_hidden_noise_leaves_irreducible_uncertainty_under_do() -> None:
    spec = _confounded_world()
    evidence = _factual(spec, {"H": 0.7, "ad": -0.5, "traffic": 0.2, "sales": 0.1})
    result = posterior_counterfactual(spec, CounterfactualQuery(evidence=evidence, do={"ad": 2.0}))
    # sales sits downstream of the intervened lever AND the hidden noise: its posterior must be
    # genuinely uncertain (this is exactly the gap that makes point-counterfactual grading unfair).
    assert result.stds["sales"] > 0.0
    assert result.stds["traffic"] > 0.0
    assert result.means["ad"] == pytest.approx(2.0)
    assert result.stds["ad"] == pytest.approx(0.0, abs=1e-6)


def test_posterior_mean_matches_importance_sampling() -> None:
    # Independent validation of the closed form: importance-sample the hidden root from its prior,
    # weight by the likelihood of the observed residuals, replay each particle under do.
    spec = _confounded_world()
    evidence = _factual(spec, {"H": 0.9, "ad": -0.4, "traffic": 0.3, "sales": -0.1})
    do = {"ad": 2.0}
    result = posterior_counterfactual(spec, CounterfactualQuery(evidence=evidence, do=do))

    rng = np.random.default_rng(11)
    scales = {"traffic": 0.3, "sales": 0.3}
    weights, replays = [], []
    for _ in range(60_000):
        h = float(rng.normal(0.0, _H_SCALE))
        noise = abduct(spec, {**evidence, "H": h})
        log_weight = sum(
            -0.5 * (noise[name] / scale) ** 2 - math.log(scale) for name, scale in scales.items()
        )
        weights.append(math.exp(log_weight))
        replays.append(predict(spec, noise, do)["sales"])
    weights_arr = np.array(weights)
    mc_mean = float(np.average(np.array(replays), weights=weights_arr))
    mc_var = float(np.average((np.array(replays) - mc_mean) ** 2, weights=weights_arr))

    assert result.means["sales"] == pytest.approx(mc_mean, abs=0.02)
    assert result.stds["sales"] == pytest.approx(math.sqrt(mc_var), abs=0.02)


def test_regime_branch_is_pinned_by_the_evidence() -> None:
    # A sign-flip world: the do-effect on the outcome must flip with the observed regime value.
    variables = (
        Variable("R", Role.DISTURBANCE),
        Variable("price", Role.CONTROLLABLE),
        Variable("demand", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism(
            "demand",
            (Term("price", -1.0),),
            regime="R",
            regime_terms=(Term("price", 1.0),),
        ),
    )
    spec = Spec(variables=variables, mechanisms=mechanisms)

    def effect(regime: float) -> float:
        evidence = _factual(spec, {"R": regime, "price": 0.5, "demand": 0.1})
        lo = posterior_counterfactual(
            spec, CounterfactualQuery(evidence=evidence, do={"price": 0.0})
        )
        hi = posterior_counterfactual(
            spec, CounterfactualQuery(evidence=evidence, do={"price": 1.0})
        )
        return hi.means["demand"] - lo.means["demand"]

    assert effect(0.0) == pytest.approx(-1.0)
    assert effect(1.0) == pytest.approx(1.0)


def test_nonlinear_world_is_refused() -> None:
    spec = Spec(
        variables=(Variable("a", Role.CONTROLLABLE), Variable("y", Role.OUTCOME)),
        mechanisms=(Mechanism("y", (Term("a", 1.0, transform=Transform.SQUARE),)),),
    )
    with pytest.raises(PosteriorError):
        posterior_counterfactual(spec, CounterfactualQuery(evidence={"a": 0.0, "y": 0.0}, do={}))


def test_temporal_world_is_refused() -> None:
    spec = Spec(
        variables=(Variable("a", Role.CONTROLLABLE), Variable("y", Role.OUTCOME)),
        mechanisms=(
            Mechanism(
                "y",
                (Term("a", 1.0, lag=1), Term("y", 0.4, lag=1)),
            ),
        ),
    )
    with pytest.raises(PosteriorError):
        posterior_counterfactual(spec, CounterfactualQuery(evidence={"a": 0.0, "y": 0.0}, do={}))


def test_partial_evidence_is_refused() -> None:
    spec = _no_hidden_world()
    with pytest.raises(PosteriorError):
        posterior_counterfactual(
            spec, CounterfactualQuery(evidence={"ad": 0.0, "traffic": 0.0}, do={})
        )


def test_do_on_a_hidden_variable_is_refused() -> None:
    spec = _confounded_world()
    evidence = _factual(spec, {"H": 0.0, "ad": 0.0, "traffic": 0.0, "sales": 0.0})
    with pytest.raises(PosteriorError):
        posterior_counterfactual(spec, CounterfactualQuery(evidence=evidence, do={"H": 1.0}))
