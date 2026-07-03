"""Sequential plans — Pearl Ch. 4 species 3: actions conditioned on what earlier actions did (F13).

A conditional policy (species 2) reacts to an exogenous regime; a **plan** acts *through time* on
a world with carryover — today's lever value echoes into tomorrow's state, which the next action
observes. Pearl §4.3-4.4: plans are strictly more powerful than fixed sequences, and grading them
needs their own optimum, not the per-step one.

**World class (fail loud outside it):** temporal (lagged) linear worlds with no hidden variables
and no regime switches. **Episode semantics:** rollouts start at rest (all values 0 before t=0)
and run ``horizon`` steps in raw units — the control-episode frame, not the stationary
time-series frame (no burn-in; the Gym shares this frame).

**Objective:** drive the outcome to a target — minimise
``E[ Σ_t (outcome_t - target)² + cost·||a_t||² ]``. On a linear system this is finite-horizon LQ
tracking: the exact optimum is time-varying **affine state feedback** computed by backward dynamic
programming (a Riccati-type recursion with direct feedthrough, since the step-t action moves the
step-t outcome). Under noise, feedback strictly beats the best open-loop schedule — that gap
(``value_of_feedback``) is the species-3 non-triviality signal, and it is ~0 exactly when the
world has no carryover or no noise.

The optimum is correct-by-construction (exact DP on the known mechanisms) and validated
independently: on a noise-free episode its rollout cost equals the deterministic open-loop optimum
solved as a linear least-squares problem.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from causal_worlds.errors import CausalWorldsError
from causal_worlds.schema import Role, WorldSpec, has_nonlinear_terms, validate

if TYPE_CHECKING:
    from collections.abc import Mapping

type FloatArray = np.ndarray

_ROOT_STD = 1.0  # exogenous roots draw N(0, 1) per step (substrate semantics)
_DEFAULT_HORIZON = 12
_DEFAULT_COST = 0.1
_ROLLOUTS = 256  # Monte-Carlo rollouts per grading estimate


class PlanError(CausalWorldsError):
    """The spec is outside the plans world class (see the message)."""


@runtime_checkable
class SequentialController(Protocol):
    """A species-3 test-taker: choose this step's lever values from the observed history."""

    def plan_step(
        self, t: int, history: "Mapping[str, tuple[float, ...]]"
    ) -> "Mapping[str, float]":
        """Lever values for step ``t`` given each variable's past values (most recent last)."""
        ...


@dataclass(frozen=True, slots=True)
class PlanObjective:
    """Finite-horizon tracking: keep ``outcome`` near ``target`` with quadratic lever cost."""

    outcome: str
    levers: tuple[str, ...]
    horizon: int = _DEFAULT_HORIZON
    target: float = 1.0
    cost: float = _DEFAULT_COST


def default_plan_objective(spec: WorldSpec, **overrides: float) -> PlanObjective:
    """The role-derived objective: observed controllables drive the first outcome to the target."""
    levers = tuple(v.name for v in spec.variables if v.role is Role.CONTROLLABLE)
    outcomes = [v.name for v in spec.variables if v.role is Role.OUTCOME]
    if not levers or not outcomes:
        msg = "a plan objective needs at least one controllable lever and one outcome"
        raise PlanError(msg)
    return PlanObjective(outcome=outcomes[0], levers=levers, **overrides)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class _Dynamics:
    """The stacked-state linear system ``z_t = A z_{t-1} + B a_t + w_t`` compiled from a spec."""

    names: tuple[str, ...]
    lags: int
    transition: FloatArray  # A over the stacked state [x_t; ...; x_{t-L+1}]
    control: FloatArray  # B: action -> top block
    noise_cov: FloatArray  # cov of w (top block only is nonzero)
    outcome_row: FloatArray  # e' selecting the outcome from the stacked state
    levers: tuple[str, ...]


def _require_plannable(spec: WorldSpec, objective: PlanObjective) -> None:
    """Linear + temporal + fully observed + regime-free, or raise."""
    validate(spec)
    if has_nonlinear_terms(spec):
        msg = "plans cover linear worlds only (nonlinear terms found)"
        raise PlanError(msg)
    if any(v.hidden for v in spec.variables):
        msg = "plans cover fully observed worlds only (hidden state needs the LQG/Kalman step)"
        raise PlanError(msg)
    if any(m.regime is not None for m in spec.mechanisms):
        msg = "plans cover regime-free worlds only (regime switches are the species-2 axis)"
        raise PlanError(msg)
    if all(term.lag == 0 for mechanism in spec.mechanisms for term in mechanism.terms):
        msg = "plans cover temporal worlds only (no lagged terms: nothing carries over)"
        raise PlanError(msg)
    known = {v.name for v in spec.variables}
    if not set(objective.levers) <= known or objective.outcome not in known:
        msg = "objective levers/outcome must be spec variables"
        raise PlanError(msg)


def _compile(spec: WorldSpec, objective: PlanObjective) -> _Dynamics:
    """Stack the lagged linear system into ``z_t = A z_{t-1} + B a_t + w_t`` (levers cut)."""
    names = tuple(v.name for v in spec.variables)
    index = {name: i for i, name in enumerate(names)}
    n = len(names)
    levers = set(objective.levers)
    mechanisms = {m.target: m for m in spec.mechanisms}
    max_lag = max(
        (term.lag for mechanism in spec.mechanisms for term in mechanism.terms), default=0
    )
    lags = max(max_lag, 1)

    lag_matrices = [np.zeros((n, n)) for _ in range(lags + 1)]
    for mechanism in spec.mechanisms:
        if mechanism.target in levers:
            continue  # a planned lever is exogenous: its mechanism is cut
        for term in mechanism.terms:
            lag_matrices[term.lag][index[mechanism.target], index[term.parent]] += term.coeff

    solve = np.linalg.inv(np.eye(n) - lag_matrices[0])
    top_blocks = [solve @ lag_matrices[lag] for lag in range(1, lags + 1)]
    transition = np.zeros((n * lags, n * lags))
    transition[:n, :] = np.hstack(top_blocks)
    if lags > 1:
        transition[n:, : n * (lags - 1)] = np.eye(n * (lags - 1))

    selector = np.zeros((n, len(objective.levers)))
    for column, lever in enumerate(objective.levers):
        selector[index[lever], column] = 1.0
    control = np.zeros((n * lags, len(objective.levers)))
    control[:n, :] = solve @ selector

    noise_std = np.zeros(n)
    for i, name in enumerate(names):
        if name in levers:
            continue
        noise_std[i] = mechanisms[name].noise_scale if name in mechanisms else _ROOT_STD
    noise_cov = np.zeros((n * lags, n * lags))
    noise_cov[:n, :n] = solve @ np.diag(noise_std**2) @ solve.T

    outcome_row = np.zeros(n * lags)
    outcome_row[index[objective.outcome]] = 1.0
    return _Dynamics(
        names=names,
        lags=lags,
        transition=transition,
        control=control,
        noise_cov=noise_cov,
        outcome_row=outcome_row,
        levers=objective.levers,
    )


@dataclass(frozen=True, slots=True)
class OptimalPlan:
    """The exact species-3 optimum: time-varying affine feedback ``a_t = K_t z_{t-1} + k_t``."""

    gains: tuple[FloatArray, ...]
    offsets: tuple[FloatArray, ...]
    dynamics: _Dynamics

    def plan_step(self, t: int, history: "Mapping[str, tuple[float, ...]]") -> dict[str, float]:
        """Feedback action for step ``t`` from the observed history (rest-padded)."""
        state = _stack_history(self.dynamics, history)
        action = self.gains[t] @ state + self.offsets[t]
        return dict(zip(self.dynamics.levers, (float(a) for a in action), strict=True))


def _stack_history(dynamics: _Dynamics, history: "Mapping[str, tuple[float, ...]]") -> FloatArray:
    """The stacked state ``[x_{t-1}; ...; x_{t-L}]`` from per-variable pasts (rest-padded)."""
    state = np.zeros(len(dynamics.names) * dynamics.lags)
    for block in range(dynamics.lags):
        for i, name in enumerate(dynamics.names):
            past = history.get(name, ())
            if len(past) > block:
                state[block * len(dynamics.names) + i] = past[-1 - block]
    return state


def optimal_plan(spec: WorldSpec, objective: PlanObjective) -> OptimalPlan:
    """The exact finite-horizon optimum by backward dynamic programming (direct feedthrough).

    Minimises ``E[Σ (outcome_t - target)² + cost·||a_t||²]``. The step-``t`` action moves the
    step-``t`` outcome (contemporaneous solve), so the stage cost carries the action directly;
    the value function stays quadratic, giving time-varying affine feedback — exact on this world
    class, correct-by-construction from the declared mechanisms.
    """
    _require_plannable(spec, objective)
    dynamics = _compile(spec, objective)
    dim = dynamics.transition.shape[0]
    n_actions = dynamics.control.shape[1]
    e = dynamics.outcome_row

    value_quad = np.zeros((dim, dim))
    value_lin = np.zeros(dim)
    gains: list[FloatArray] = []
    offsets: list[FloatArray] = []
    for _ in range(objective.horizon):
        weight = np.outer(e, e) + value_quad  # this step's outcome cost + cost-to-go
        linear = -objective.target * e + value_lin
        curvature = (
            objective.cost * np.eye(n_actions) + dynamics.control.T @ weight @ dynamics.control
        )
        gain = -np.linalg.solve(curvature, dynamics.control.T @ weight @ dynamics.transition)
        offset = -np.linalg.solve(curvature, dynamics.control.T @ linear)
        closed = dynamics.transition + dynamics.control @ gain
        value_quad = dynamics.transition.T @ weight @ closed
        value_lin = closed.T @ linear
        gains.append(gain)
        offsets.append(offset)
    gains.reverse()
    offsets.reverse()
    return OptimalPlan(gains=tuple(gains), offsets=tuple(offsets), dynamics=dynamics)


@dataclass(frozen=True, slots=True)
class PlanReport:
    """How a sequential controller did against the exact plan optimum.

    ``value_of_feedback`` = best open-loop schedule's cost minus the feedback optimum's cost on
    the same rollouts — the species-3 non-triviality signal (~0 means noise or carryover is
    missing, so the world cannot test planning; flagged, not silently passed).
    """

    regret: float
    optimal_cost: float
    achieved_cost: float
    value_of_feedback: float


def _rollout_cost(
    dynamics: _Dynamics,
    objective: PlanObjective,
    controller: SequentialController,
    rng: np.random.Generator,
    *,
    noisy: bool = True,
) -> float:
    """One episode from rest; returns Σ (outcome - target)² + cost·||a||²."""
    n = len(dynamics.names)
    state = np.zeros(dynamics.transition.shape[0])
    history: dict[str, list[float]] = {name: [] for name in dynamics.names}
    total = 0.0
    root = np.linalg.cholesky(dynamics.noise_cov[:n, :n] + 1e-12 * np.eye(n))
    for t in range(objective.horizon):
        chosen = controller.plan_step(t, {name: tuple(values) for name, values in history.items()})
        action = np.array([float(chosen.get(lever, 0.0)) for lever in dynamics.levers])
        state = dynamics.transition @ state + dynamics.control @ action
        if noisy:
            state[:n] += root @ rng.standard_normal(n)
        outcome = float(dynamics.outcome_row @ state)
        total += (outcome - objective.target) ** 2 + objective.cost * float(action @ action)
        for i, name in enumerate(dynamics.names):
            history[name].append(float(state[i]))
    return total


class _OpenLoop:
    """A fixed action schedule (certainty-equivalent), ignoring everything it observes."""

    def __init__(self, schedule: list[dict[str, float]]) -> None:
        self._schedule = schedule

    def plan_step(
        self,
        t: int,
        history: "Mapping[str, tuple[float, ...]]",  # noqa: ARG002
    ) -> dict[str, float]:
        """The precomputed step-``t`` action."""
        return self._schedule[t]


def _open_loop_schedule(plan: OptimalPlan, objective: PlanObjective) -> _OpenLoop:
    """The optimal plan unrolled on the noise-free trajectory — the best fixed schedule."""
    state = np.zeros(plan.dynamics.transition.shape[0])
    schedule: list[dict[str, float]] = []
    for t in range(objective.horizon):
        action = plan.gains[t] @ state + plan.offsets[t]
        schedule.append(dict(zip(plan.dynamics.levers, (float(a) for a in action), strict=True)))
        state = plan.dynamics.transition @ state + plan.dynamics.control @ action
    return _OpenLoop(schedule)


def grade_plan(
    spec: WorldSpec,
    objective: PlanObjective,
    controller: SequentialController,
    *,
    seed: int = 0,
) -> PlanReport:
    """Grade a sequential controller by regret against the exact feedback optimum.

    Costs are Monte-Carlo means over episodic rollouts from rest (identical noise seeds for
    every controller, so the comparison is paired). Also reports ``value_of_feedback``.
    """
    plan = optimal_plan(spec, objective)
    open_loop = _open_loop_schedule(plan, objective)

    def mean_cost(candidate: SequentialController) -> float:
        rng = np.random.default_rng(seed)
        return float(
            np.mean(
                [_rollout_cost(plan.dynamics, objective, candidate, rng) for _ in range(_ROLLOUTS)]
            )
        )

    optimal_cost = mean_cost(plan)
    achieved_cost = mean_cost(controller)
    open_loop_cost = mean_cost(open_loop)
    return PlanReport(
        regret=achieved_cost - optimal_cost,
        optimal_cost=optimal_cost,
        achieved_cost=achieved_cost,
        value_of_feedback=open_loop_cost - optimal_cost,
    )
