"""Posterior counterfactuals — the rung-3 quantity a graded agent can actually be scored on.

:func:`causal_worlds.counterfactual.counterfactual` computes the *point* counterfactual Y_x(u),
which requires the unit's full exogenous vector — including hidden noise no test-taker can ever
observe. Grading an agent against it is ill-posed: even the oracle (true SCM + infinite data)
cannot match it (docs/pearl-review.md, F2). The answerable query is Pearl's **posterior
counterfactual** P(Y_x | e) (Ch. 7, Thm 7.1.7): abduction as *updating* — condition the exogenous
noise on the observed evidence, then run the mutilated model over that posterior.

For linear-Gaussian worlds this is exact and closed-form: with ``x = Bx + u`` the observed row is
a linear image of jointly Gaussian noise, so ``u | e`` is Gaussian by conditioning, and the
counterfactual ``x' = (I - B_do)⁻¹ u'`` is an affine image of it — mean and covariance follow.
Regime switches are pinned by the evidence (their factual value is observed), which fixes the
active branch exactly as sampling does.

Scope (fail loud, no approximation): linear mechanisms only, cross-sectional only, evidence must
cover every observed variable, and regime switches must be observed. Additive-nonlinear worlds
need Monte-Carlo posteriors — a later step, kept out rather than done badly.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from causal_worlds.errors import CausalWorldsError
from causal_worlds.schema import NoiseFamily, WorldSpec, has_nonlinear_terms, validate

if TYPE_CHECKING:
    from collections.abc import Mapping

    from causal_worlds.schema import Mechanism, Term

type FloatArray = np.ndarray

_REGIME_ON = 0.5  # a regime switch is "on" above this (matches sampling/counterfactual semantics)
_ROOT_SCALE = 1.0  # exogenous roots sample N(0, 1) (matches the substrate)


class PosteriorError(CausalWorldsError):
    """The posterior counterfactual is not computable for this spec/query (see the message)."""


@dataclass(frozen=True, slots=True)
class CounterfactualQuery:
    """One rung-3 query: a fully-observed factual unit and the intervention to replay."""

    evidence: dict[str, float]  # factual value for EVERY observed variable
    do: dict[str, float]


@dataclass(frozen=True, slots=True)
class PosteriorCounterfactual:
    """P(X_do | evidence) over the observed variables: per-variable posterior mean and std."""

    means: dict[str, float]
    stds: dict[str, float]


def posterior_counterfactual(
    spec: WorldSpec, query: CounterfactualQuery
) -> PosteriorCounterfactual:
    """The exact posterior counterfactual P(X_do | evidence) for a linear-Gaussian world.

    Args:
        spec: A valid, linear, cross-sectional world.
        query: The observed factual unit (every observed variable) and the intervention.

    Returns:
        Posterior mean and standard deviation of every observed variable under ``do``, given the
        evidence. With no hidden variables the posterior collapses to the point counterfactual
        (stds are zero); with hidden noise the stds carry the irreducible rung-3 uncertainty.

    Raises:
        PosteriorError: The spec is nonlinear or temporal, a regime switch is hidden, the evidence
            does not cover exactly the observed variables, or a ``do`` target is not observed.
    """
    validate(spec)
    _require_supported(spec)
    names = [variable.name for variable in spec.variables]
    observed = [variable.name for variable in spec.variables if not variable.hidden]
    _require_full_evidence(query, observed)

    index = {name: i for i, name in enumerate(names)}
    regimes = {m.regime for m in spec.mechanisms if m.regime is not None}

    coefficients = _coefficient_matrix(spec, query.evidence)
    noise_mean, noise_var = _noise_prior(spec, query.evidence)

    # Condition the exogenous noise on the evidence rows (observed, non-regime variables — the
    # regime rows are consumed by pinning their branch and their noise value above).
    solve = np.linalg.inv(np.eye(len(names)) - coefficients)
    rows = [index[name] for name in observed if name not in regimes]
    row_map = solve[rows, :]
    innovation = np.array([query.evidence[names[i]] for i in rows]) - row_map @ noise_mean
    gram = row_map @ np.diag(noise_var) @ row_map.T
    gain = np.diag(noise_var) @ row_map.T @ np.linalg.inv(gram)
    posterior_mean = noise_mean + gain @ innovation
    posterior_cov = np.diag(noise_var) - gain @ row_map @ np.diag(noise_var)

    # Surgery: cut the intervened rows, force their "noise" to the intervention value exactly.
    mutilated = coefficients.copy()
    for name, value in query.do.items():
        i = index[name]
        mutilated[i, :] = 0.0
        posterior_mean[i] = value
        posterior_cov[i, :] = 0.0
        posterior_cov[:, i] = 0.0
    solve_do = np.linalg.inv(np.eye(len(names)) - mutilated)
    mean = solve_do @ posterior_mean
    cov = solve_do @ posterior_cov @ solve_do.T

    return PosteriorCounterfactual(
        means={name: float(mean[index[name]]) for name in observed},
        stds={name: float(np.sqrt(max(cov[index[name], index[name]], 0.0))) for name in observed},
    )


def _require_supported(spec: WorldSpec) -> None:
    """Linear + cross-sectional + observed regime switches, or raise."""
    if has_nonlinear_terms(spec):
        msg = "posterior_counterfactual is closed-form for linear worlds only (nonlinear terms)"
        raise PosteriorError(msg)
    if any(m.noise_scale == 0.0 for m in spec.mechanisms):
        msg = (
            "posterior_counterfactual needs every mechanism to carry noise: a deterministic "
            "(identity) target makes the evidence degenerate"
        )
        raise PosteriorError(msg)
    families = {v.noise_family for v in spec.variables} | {m.noise_family for m in spec.mechanisms}
    if families != {NoiseFamily.GAUSSIAN}:
        msg = (
            "posterior_counterfactual is exact for all-Gaussian noise only (Gaussian conditioning)"
        )
        raise PosteriorError(msg)
    if any(
        term.lag > 0
        for mechanism in spec.mechanisms
        for term in (*mechanism.terms, *(mechanism.regime_terms or ()))
    ):
        msg = "posterior_counterfactual covers cross-sectional worlds only (lagged terms found)"
        raise PosteriorError(msg)
    hidden = {variable.name for variable in spec.variables if variable.hidden}
    for mechanism in spec.mechanisms:
        if mechanism.regime is not None and mechanism.regime in hidden:
            msg = f"regime switch {mechanism.regime!r} is hidden; its branch cannot be pinned"
            raise PosteriorError(msg)


def _require_full_evidence(query: CounterfactualQuery, observed: list[str]) -> None:
    """Evidence must cover exactly the observed variables; do-targets must be observed."""
    if set(query.evidence) != set(observed):
        missing = sorted(set(observed) - set(query.evidence))
        extra = sorted(set(query.evidence) - set(observed))
        msg = f"evidence must cover every observed variable; missing={missing}, extra={extra}"
        raise PosteriorError(msg)
    if not set(query.do) <= set(observed):
        msg = f"do targets must be observed variables: {sorted(set(query.do) - set(observed))}"
        raise PosteriorError(msg)


def _active_terms(mechanism: "Mechanism", evidence: "Mapping[str, float]") -> "tuple[Term, ...]":
    """The branch sampling would use for this unit: regime_terms when the pinned switch is on."""
    if (
        mechanism.regime is not None
        and mechanism.regime_terms is not None
        and evidence[mechanism.regime] > _REGIME_ON
    ):
        return mechanism.regime_terms
    return mechanism.terms


def _coefficient_matrix(spec: WorldSpec, evidence: "Mapping[str, float]") -> FloatArray:
    """The linear system ``x = Bx + u`` with each regime branch pinned by the evidence."""
    names = [variable.name for variable in spec.variables]
    index = {name: i for i, name in enumerate(names)}
    matrix = np.zeros((len(names), len(names)))
    for mechanism in spec.mechanisms:
        for term in _active_terms(mechanism, evidence):
            matrix[index[mechanism.target], index[term.parent]] += term.coeff
    return matrix


def _noise_prior(spec: WorldSpec, evidence: "Mapping[str, float]") -> tuple[FloatArray, FloatArray]:
    """Prior mean and variance of the exogenous vector, with regime roots pinned to the evidence."""
    mechanisms = {mechanism.target: mechanism for mechanism in spec.mechanisms}
    regimes = {m.regime for m in spec.mechanisms if m.regime is not None}
    mean = np.zeros(len(spec.variables))
    var = np.zeros(len(spec.variables))
    for i, variable in enumerate(spec.variables):
        if variable.name in regimes:
            mean[i] = evidence[variable.name]  # observed switch: pinned, zero variance
        elif variable.name in mechanisms:
            var[i] = mechanisms[variable.name].noise_scale ** 2
        else:
            var[i] = _ROOT_SCALE**2
    return mean, var
