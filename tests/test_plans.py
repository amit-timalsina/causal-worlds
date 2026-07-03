"""Tests for sequential plans — species 3, exact DP optimum on carryover worlds (F13)."""

import numpy as np
import pytest

from causal_worlds.plans import (
    PlanError,
    PlanObjective,
    PlanReport,
    _open_loop_schedule,
    _rollout_cost,
    default_plan_objective,
    grade_plan,
    optimal_plan,
)
from causal_worlds.schema import Mechanism, NoiseFamily, Role, Term, Transform, Variable
from causal_worlds.schema import WorldSpec as Spec


def _carryover_world(noise: float = 0.1) -> Spec:
    """order acts with a one-step delay through stock: planning (acting early) is essential."""
    return Spec(
        variables=(
            Variable("order", Role.CONTROLLABLE),
            Variable("stock", Role.OBSERVABLE),
            Variable("service", Role.OUTCOME),
        ),
        mechanisms=(
            Mechanism(
                "stock",
                (Term("order", 1.0, lag=1), Term("stock", 0.5, lag=1)),
                noise_scale=noise,
            ),
            Mechanism("service", (Term("stock", 0.8),), noise_scale=noise),
        ),
    )


def _no_carryover_world() -> Spec:
    """The lever acts instantly and feeds nothing forward: myopia is already optimal."""
    return Spec(
        variables=(
            Variable("order", Role.CONTROLLABLE),
            Variable("drift", Role.OBSERVABLE),
            Variable("service", Role.OUTCOME),
        ),
        mechanisms=(
            Mechanism("drift", (Term("drift", 0.5, lag=1),), noise_scale=0.1),
            Mechanism("service", (Term("order", 1.0), Term("drift", 0.3)), noise_scale=0.1),
        ),
    )


class _Zero:
    """Do nothing — the null baseline."""

    def plan_step(self, t: int, history: dict) -> dict[str, float]:  # noqa: ARG002
        return {}


class _Myopic:
    """Optimise only the current step (a horizon-1 plan applied at every t)."""

    def __init__(self, spec: Spec, objective: PlanObjective) -> None:
        short = PlanObjective(
            outcome=objective.outcome,
            levers=objective.levers,
            horizon=1,
            target=objective.target,
            cost=objective.cost,
        )
        self._plan = optimal_plan(spec, short)

    def plan_step(self, t: int, history: dict) -> dict[str, float]:  # noqa: ARG002
        return self._plan.plan_step(0, history)


def test_noise_free_feedback_cost_matches_least_squares_open_loop() -> None:
    # Independent validation of the DP algebra: with no noise, the feedback optimum's episode
    # cost must equal the deterministic open-loop optimum solved as ridge least squares.
    spec = _carryover_world(noise=0.0)
    objective = default_plan_objective(spec, horizon=6, target=1.0, cost=0.1)
    plan = optimal_plan(spec, objective)
    rng = np.random.default_rng(0)
    dp_cost = _rollout_cost(plan.dynamics, objective, plan, rng, noisy=False)

    # y = Phi a by unit impulses through the noise-free dynamics
    horizon, dyn = objective.horizon, plan.dynamics
    phi = np.zeros((horizon, horizon))
    for s in range(horizon):
        state = np.zeros(dyn.transition.shape[0])
        for t in range(horizon):
            action = np.array([1.0 if t == s else 0.0])
            state = dyn.transition @ state + dyn.control @ action
            phi[t, s] = float(dyn.outcome_row @ state)
    target_vec = np.full(horizon, objective.target)
    a_star, *_ = np.linalg.lstsq(
        phi.T @ phi + objective.cost * np.eye(horizon), phi.T @ target_vec, rcond=None
    )
    residual = phi @ a_star - target_vec
    ls_cost = float(residual @ residual + objective.cost * (a_star @ a_star))

    assert dp_cost == pytest.approx(ls_cost, rel=1e-6)


def test_optimal_plan_beats_myopia_on_a_carryover_world() -> None:
    spec = _carryover_world()
    objective = default_plan_objective(spec, horizon=8)
    report = grade_plan(spec, objective, _Myopic(spec, objective), seed=1)
    assert isinstance(report, PlanReport)
    # the lever acts with a one-step delay: a myopic controller sees no immediate effect,
    # under-acts, and pays for it — the species-3 signature.
    assert report.regret > 0.5


def test_myopia_is_fine_without_carryover() -> None:
    spec = _no_carryover_world()
    objective = default_plan_objective(spec, horizon=8)
    report = grade_plan(spec, objective, _Myopic(spec, objective), seed=1)
    assert report.regret == pytest.approx(0.0, abs=0.05)


def test_doing_nothing_incurs_regret() -> None:
    spec = _carryover_world()
    objective = default_plan_objective(spec, horizon=8)
    report = grade_plan(spec, objective, _Zero(), seed=1)
    assert report.regret > 1.0  # the target is 1.0 and the null controller never moves


def test_value_of_feedback_positive_under_noise_and_zero_without() -> None:
    objective_kwargs = {"horizon": 8}
    noisy = grade_plan(
        _carryover_world(noise=0.4),
        default_plan_objective(_carryover_world(noise=0.4), **objective_kwargs),
        _Zero(),
        seed=2,
    )
    quiet = grade_plan(
        _carryover_world(noise=0.0),
        default_plan_objective(_carryover_world(noise=0.0), **objective_kwargs),
        _Zero(),
        seed=2,
    )
    assert noisy.value_of_feedback > 0.01  # feedback corrects noise the schedule cannot
    assert quiet.value_of_feedback == pytest.approx(0.0, abs=1e-9)


def test_open_loop_schedule_equals_feedback_when_noise_free() -> None:
    spec = _carryover_world(noise=0.0)
    objective = default_plan_objective(spec, horizon=6)
    plan = optimal_plan(spec, objective)
    open_loop = _open_loop_schedule(plan, objective)
    rng = np.random.default_rng(0)
    a = _rollout_cost(plan.dynamics, objective, plan, rng, noisy=False)
    b = _rollout_cost(plan.dynamics, objective, open_loop, rng, noisy=False)
    assert a == pytest.approx(b)


def test_out_of_class_worlds_are_refused() -> None:
    objective = PlanObjective(outcome="y", levers=("x",), horizon=4)
    cross_sectional = Spec(
        variables=(Variable("x", Role.CONTROLLABLE), Variable("y", Role.OUTCOME)),
        mechanisms=(Mechanism("y", (Term("x", 1.0),)),),
    )
    with pytest.raises(PlanError, match="temporal"):
        optimal_plan(cross_sectional, objective)

    nonlinear = Spec(
        variables=(Variable("x", Role.CONTROLLABLE), Variable("y", Role.OUTCOME)),
        mechanisms=(
            Mechanism(
                "y",
                (Term("x", 1.0, transform=Transform.TANH), Term("y", 0.4, lag=1)),
            ),
        ),
    )
    with pytest.raises(PlanError, match="linear"):
        optimal_plan(nonlinear, objective)

    hidden_non_gaussian = Spec(
        variables=(
            Variable("H", Role.DISTURBANCE, hidden=True, noise_family=NoiseFamily.LAPLACE),
            Variable("x", Role.CONTROLLABLE),
            Variable("y", Role.OUTCOME),
        ),
        mechanisms=(
            Mechanism(
                "y",
                (Term("x", 1.0), Term("H", 0.5), Term("y", 0.4, lag=1)),
            ),
        ),
    )
    with pytest.raises(PlanError, match="Kalman"):
        optimal_plan(hidden_non_gaussian, objective)  # hidden state needs Gaussian exactness
