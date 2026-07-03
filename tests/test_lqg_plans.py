"""Tests for LQG plans — Kalman filtering + certainty equivalence on hidden-state worlds (F13).

In this world class hidden variables are exogenous roots drawn fresh each step, so filtering has
value exactly when a hidden draw reaches observables at MULTIPLE lags: the controller glimpses it
early (through the signal) and counteracts it later (before it hits the outcome).
"""

from dataclasses import replace

import numpy as np
import pytest

from causal_worlds.plans import (
    LqgPlan,
    _open_loop_schedule,
    _rollout_cost,
    default_plan_objective,
    optimal_plan,
)
from causal_worlds.schema import Mechanism, Role, Term, Variable
from causal_worlds.schema import WorldSpec as Spec


def _glimpse_world(signal_coeff: float = 1.0, noise: float = 0.05) -> Spec:
    """Hidden demand shows up in today's signal and hits the outcome two steps later.

    ``signal_t = signal_coeff*demand_t + eps`` (the glimpse);
    ``service_t = 0.9*demand_{t-2} + 0.8*order_{t-1} + eps`` (the delayed hit + the lever).
    The timing is what gives filtering value: at decision time ``t`` the history contains
    ``signal_{t-1}``, which reveals ``demand_{t-1}`` — exactly the draw that will hit
    ``service_{t+1}``, which ``order_t`` (lag 1) can counteract. With ``signal_coeff = 0`` the
    glimpse carries no information and filtering is worthless.
    """
    return Spec(
        variables=(
            Variable("demand", Role.DISTURBANCE, hidden=True),
            Variable("order", Role.CONTROLLABLE),
            Variable("signal", Role.OBSERVABLE),
            Variable("service", Role.OUTCOME),
        ),
        mechanisms=(
            Mechanism("signal", (Term("demand", signal_coeff),), noise_scale=noise),
            Mechanism(
                "service",
                (Term("demand", 0.9, lag=2), Term("order", 0.8, lag=1)),
                noise_scale=noise,
            ),
        ),
    )


def _mean_cost(spec: Spec, controller: object, objective: object, *, seed: int = 3) -> float:
    plan = optimal_plan(spec, objective)
    rng = np.random.default_rng(seed)
    return float(
        np.mean([_rollout_cost(plan.dynamics, objective, controller, rng) for _ in range(256)])
    )


def test_hidden_world_yields_an_lqg_plan() -> None:
    spec = _glimpse_world()
    plan = optimal_plan(spec, default_plan_objective(spec, horizon=6))
    assert isinstance(plan, LqgPlan)


def test_lqg_sits_between_open_loop_and_the_full_information_oracle() -> None:
    # information ordering: oracle (sees the hidden state) <= LQG (filters it from the glimpse)
    # <= open-loop (ignores observations entirely).
    spec = _glimpse_world()
    objective = default_plan_objective(spec, horizon=8)
    lqg = optimal_plan(spec, objective)
    unhidden = replace(spec, variables=tuple(replace(v, hidden=False) for v in spec.variables))
    oracle = optimal_plan(unhidden, objective)
    open_loop = _open_loop_schedule(lqg, objective)

    def cost(controller: object) -> float:
        rng = np.random.default_rng(5)
        return float(
            np.mean(
                [_rollout_cost(oracle.dynamics, objective, controller, rng) for _ in range(256)]
            )
        )

    oracle_cost, lqg_cost, open_cost = cost(oracle), cost(lqg), cost(open_loop)
    assert oracle_cost <= lqg_cost + 0.02
    assert lqg_cost < open_cost - 0.05  # the glimpse is genuinely worth money
    # and the filter recovers most of the oracle's edge in this near-noiseless signal world
    assert (open_cost - lqg_cost) / (open_cost - oracle_cost) > 0.6


def test_uninformative_signal_makes_filtering_worthless() -> None:
    spec = _glimpse_world(signal_coeff=0.0)  # the glimpse never sees the hidden draw
    objective = default_plan_objective(spec, horizon=8)
    lqg = optimal_plan(spec, objective)
    open_loop = _open_loop_schedule(lqg, objective)
    lqg_cost = _mean_cost(spec, lqg, objective)
    open_cost = _mean_cost(spec, open_loop, objective)
    assert lqg_cost == pytest.approx(open_cost, abs=0.05)


def test_noise_free_lqg_equals_the_oracle_exactly() -> None:
    # from rest with zero noise the filter reconstructs the state exactly: LQG == LQR.
    spec = _glimpse_world(noise=0.0)
    objective = default_plan_objective(spec, horizon=6)
    lqg = optimal_plan(spec, objective)
    unhidden = replace(spec, variables=tuple(replace(v, hidden=False) for v in spec.variables))
    oracle = optimal_plan(unhidden, objective)
    rng = np.random.default_rng(0)
    a = _rollout_cost(oracle.dynamics, objective, lqg, rng, noisy=False)
    b = _rollout_cost(oracle.dynamics, objective, oracle, rng, noisy=False)
    assert a == pytest.approx(b, abs=1e-9)


def test_rollout_history_never_contains_the_hidden_variable() -> None:
    spec = _glimpse_world()
    objective = default_plan_objective(spec, horizon=4)
    plan = optimal_plan(spec, objective)
    seen: set[str] = set()

    class _Spy:
        def plan_step(self, t: int, history: dict) -> dict[str, float]:  # noqa: ARG002
            seen.update(history)
            return {}

    _rollout_cost(plan.dynamics, objective, _Spy(), np.random.default_rng(0))
    assert "demand" not in seen  # no latent access — the F2 trap stays closed
    assert {"order", "signal", "service"} <= seen
