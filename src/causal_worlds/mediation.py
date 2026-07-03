"""Mediation — decompose a cause's total effect into direct and indirect (through-mediator) parts.

Pearl §4.5 (and Ch. 9): the total effect of X on Y splits into the **direct** effect (X → Y not
routed through the mediators) and the **indirect** effect (the part carried through them). Grading
only total effects (F9) cannot tell a method that gets the wiring right for the wrong reason from
one that gets the mechanism right; the direct/indirect split is the finer rung-2.5 quantity
(pearl-review F12).

On a linear-Gaussian SCM the decomposition is exact path analysis: the **total** effect is the
path-sum ``(I - B)^-1[Y, X]`` (regimes marginalised as elsewhere), the **direct** effect is the
single coefficient on the ``X → Y`` edge, and the **indirect** effect is ``total - direct`` — the
influence flowing through every intermediate variable. Nonlinear worlds are refused (the
natural-effects decomposition is not a plain path-sum there).
"""

from dataclasses import dataclass

import numpy as np

from causal_worlds.control import NonlinearControlError, _branch_coefficients, regime_configs
from causal_worlds.schema import WorldSpec, has_nonlinear_terms

_NO = "mediation is a linear-SCM decomposition; this world has nonlinear mechanisms"


@dataclass(frozen=True, slots=True)
class MediationEffects:
    """A cause→outcome effect split into direct and indirect (through-mediator) components.

    ``total = direct + indirect`` (up to floating error). ``direct`` is the ``cause → outcome``
    edge coefficient (regime-marginalised); ``indirect`` is everything routed through mediators.
    """

    cause: str
    outcome: str
    total: float
    direct: float
    indirect: float


def _direct_coefficient(spec: WorldSpec, cause: str, outcome: str, regime_on: set[str]) -> float:
    """The lag-0 ``cause -> outcome`` coefficient in one regime branch (0 if there is no edge)."""
    mechanism = next((m for m in spec.mechanisms if m.target == outcome), None)
    if mechanism is None:
        return 0.0
    on = mechanism.regime is not None and mechanism.regime in regime_on
    terms = (
        mechanism.regime_terms if (on and mechanism.regime_terms is not None) else mechanism.terms
    )
    return float(sum(t.coeff for t in terms if t.parent == cause and t.lag == 0))


def _total_effect(spec: WorldSpec, cause: str, outcome: str, regime_on: set[str]) -> float:
    """Path-sum total effect of ``cause`` on ``outcome`` in one regime branch (cause intervened)."""
    names = tuple(v.name for v in spec.variables)
    index = {name: i for i, name in enumerate(names)}
    coeff = _branch_coefficients(spec, regime_on, index, {cause})
    influence = np.linalg.inv(np.eye(len(names)) - coeff)
    return float(influence[index[outcome], index[cause]])


def mediation_effects(spec: WorldSpec, cause: str, outcome: str) -> MediationEffects:
    """Decompose ``cause``'s total effect on ``outcome`` into direct and indirect, over regimes.

    Args:
        spec: A valid, linear world.
        cause: The observed driver whose effect is decomposed.
        outcome: The observed outcome.

    Returns:
        The regime-marginalised total, direct, and indirect effects.

    Raises:
        NonlinearControlError: The world has nonlinear mechanisms (no plain path-sum).
        ValueError: ``cause`` or ``outcome`` is not an observed variable.
    """
    if has_nonlinear_terms(spec):
        raise NonlinearControlError(_NO)
    observed = {v.name for v in spec.variables if not v.hidden}
    for role, name in (("cause", cause), ("outcome", outcome)):
        if name not in observed:
            msg = f"{role} {name!r} is not an observed variable"
            raise ValueError(msg)

    configs = regime_configs(spec)
    total = sum(_total_effect(spec, cause, outcome, on) for on in configs) / len(configs)
    direct = sum(_direct_coefficient(spec, cause, outcome, on) for on in configs) / len(configs)
    return MediationEffects(
        cause=cause,
        outcome=outcome,
        total=total,
        direct=direct,
        indirect=total - direct,
    )
