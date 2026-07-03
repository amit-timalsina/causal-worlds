"""Tests for conditional (state-dependent) policies — Pearl Ch. 4 species 2 (F13)."""

import pytest

from causal_worlds import worlds
from causal_worlds.control import (
    ConditionalControlReport,
    default_objective,
    grade_conditional_control,
    optimal_conditional_policy,
    regime_optimal_policy,
)
from causal_worlds.schema import Mechanism, Role, Term, Variable
from causal_worlds.schema import WorldSpec as Spec


def _sign_flip_world() -> Spec:
    """price -> demand flips sign by regime R: the canonical stay-optimal-under-shift world."""
    return Spec(
        variables=(
            Variable("R", Role.DISTURBANCE),
            Variable("price", Role.CONTROLLABLE),
            Variable("demand", Role.OUTCOME),
        ),
        mechanisms=(
            Mechanism(
                "demand",
                (Term("price", -1.0),),
                regime="R",
                regime_terms=(Term("price", 1.0),),
            ),
        ),
    )


def test_optimal_conditional_policy_is_the_per_regime_optimum() -> None:
    spec = _sign_flip_world()
    objective = default_objective(spec)
    policy = optimal_conditional_policy(spec, objective)
    assert set(policy) == {"baseline", "R"}  # R off, R on
    assert policy["baseline"] == regime_optimal_policy(spec, objective, set())
    assert policy["R"] == regime_optimal_policy(spec, objective, {"R"})
    # the sign flip must show up: opposite-signed price in the two branches
    assert policy["baseline"]["price"] * policy["R"]["price"] < 0


def test_optimal_conditional_policy_scores_near_zero_regret() -> None:
    spec = _sign_flip_world()
    objective = default_objective(spec)
    report = grade_conditional_control(
        spec, objective, optimal_conditional_policy(spec, objective), seed=0
    )
    assert isinstance(report, ConditionalControlReport)
    assert report.regret == pytest.approx(0.0, abs=0.05)


def test_value_of_adaptation_is_large_on_a_sign_flip_world() -> None:
    # A sign-flip world is exactly where a static policy cannot win in both regimes: the best
    # conditional policy must beat the best static one by a clear margin (species 2 > species 1).
    spec = _sign_flip_world()
    objective = default_objective(spec)
    report = grade_conditional_control(
        spec, objective, optimal_conditional_policy(spec, objective), seed=0
    )
    assert report.value_of_adaptation > 0.2


def test_value_of_adaptation_is_near_zero_when_no_regime_exists() -> None:
    # No regime → nothing to adapt to → the best conditional policy IS the best static one.
    spec = worlds.get("ecommerce")  # no regimes
    objective = default_objective(spec)
    report = grade_conditional_control(
        spec, objective, optimal_conditional_policy(spec, objective), seed=0
    )
    assert report.value_of_adaptation == pytest.approx(0.0, abs=0.05)
    assert set(report.per_regime) == {"baseline"}


def test_a_static_policy_submitted_as_conditional_incurs_regret_under_flip() -> None:
    # Submit the same vector for both regimes (no adaptation): it must lose to the regime-aware
    # optimum in at least one branch of a sign-flip world.
    spec = _sign_flip_world()
    objective = default_objective(spec)
    static = optimal_conditional_policy(spec, objective)["baseline"]
    report = grade_conditional_control(spec, objective, {"baseline": static, "R": static}, seed=0)
    assert report.regret > 0.2
