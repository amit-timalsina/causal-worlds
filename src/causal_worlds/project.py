"""Exact elimination of hidden mediators — rewrite a spec into canonical latent form.

A hidden variable with a mechanism (a hidden *mediator*) makes the derived answer-key wrong, and
:func:`causal_worlds.schema.validate` rejects it (``NonRootHiddenError`` — docs/pearl-review.md,
F1). When every consumer reads the mediator *linearly*, the mediator can be eliminated **exactly**:

given ``M = Σ aᵢ·fᵢ(Pᵢ) + ε`` with ``ε ~ N(0, s)``, a consuming term ``b·M`` in child ``C``
substitutes to ``C += Σ (b·aᵢ)·fᵢ(Pᵢ) + b·ε``. Each composed term keeps the mediator's own
transform and adds the two lags; the mediator's noise becomes a **new hidden root** (roots sample
``N(0, 1)``, so consumer edges carry ``b·s``). The rewritten spec generates *identical* observed
values for the same exogenous draw — pathwise, not merely in distribution — so an existing
bundle's ``data.npz`` remains a valid sample. Its derived answer-key is the true latent
projection: induced directed edges through the mediator, plus the mediator's noise as a genuine
latent common cause of its children.

Elimination is exact only when every consuming term is ``IDENTITY``, the mediator's mechanism has
no regime branch, and the mediator is not itself a regime switch; anything else raises
:class:`EliminationError` — no approximate rewrites.
"""

from dataclasses import dataclass, replace

from causal_worlds.errors import CausalWorldsError
from causal_worlds.schema import Mechanism, Role, Term, Transform, Variable, WorldSpec


class EliminationError(CausalWorldsError):
    """A hidden mediator cannot be eliminated exactly (nonlinear consumer, regime, or cycle)."""


def eliminate_hidden_mediators(spec: WorldSpec) -> WorldSpec:
    """Rewrite ``spec`` so every hidden variable is an exogenous root, preserving behavior.

    Returns ``spec`` unchanged when no hidden variable has a mechanism. Otherwise eliminates each
    hidden mediator exactly (see module docstring); the result generates identical observed values
    for the same exogenous draw and passes :func:`causal_worlds.schema.validate`'s hidden-root rule.

    Args:
        spec: The spec to rewrite; may violate the hidden-root rule (that is the point).

    Returns:
        A behaviorally identical spec whose hidden variables are all exogenous roots.

    Raises:
        EliminationError: A mediator is consumed nonlinearly, carries a regime branch, is used as
            a regime switch, or sits on a hidden cycle (e.g. a lagged self-loop).
    """
    current = spec
    while (name := _next_eliminable(current)) is not None:
        current = _eliminate(current, name)
    return current


def _mediators(spec: WorldSpec) -> set[str]:
    """The hidden variables that (invalidly) have a mechanism."""
    hidden = {variable.name for variable in spec.variables if variable.hidden}
    return {mechanism.target for mechanism in spec.mechanisms if mechanism.target in hidden}


def _next_eliminable(spec: WorldSpec) -> str | None:
    """A mediator whose mechanism reads no other mediator, or ``None`` when none remain."""
    mediators = _mediators(spec)
    if not mediators:
        return None
    for name in sorted(mediators):
        mechanism = _mechanism_of(spec, name)
        parents = {term.parent for term in (*mechanism.terms, *(mechanism.regime_terms or ()))}
        if not parents & mediators:
            return name
    msg = f"hidden mediators form a cycle (self-loop or mutual reference): {sorted(mediators)}"
    raise EliminationError(msg)


def _mechanism_of(spec: WorldSpec, name: str) -> Mechanism:
    """The unique mechanism targeting ``name``."""
    return next(mechanism for mechanism in spec.mechanisms if mechanism.target == name)


def _fresh_name(spec: WorldSpec, base: str) -> str:
    """``base`` if unused, else raise — a collision here means the spec is adversarial."""
    if base in {variable.name for variable in spec.variables}:
        msg = f"cannot allocate noise-root name {base!r}: already taken"
        raise EliminationError(msg)
    return base


@dataclass(frozen=True, slots=True)
class _Substitution:
    """The exact rewrite for one mediator: composed source terms plus its noise as a root."""

    mediator: str
    noise_root: str
    mechanism: Mechanism

    def apply(self, terms: tuple[Term, ...]) -> tuple[Term, ...]:
        """Replace every term consuming the mediator; merge duplicates by summing coefficients."""
        merged: dict[tuple[str, int, Transform], float] = {}

        def add(term: Term) -> None:
            key = (term.parent, term.lag, term.transform)
            merged[key] = merged.get(key, 0.0) + term.coeff

        for term in terms:
            if term.parent != self.mediator:
                add(term)
                continue
            if term.transform is not Transform.IDENTITY:
                msg = (
                    f"mediator {self.mediator!r} is consumed via {term.transform.value!r}; "
                    "only linear (identity) consumption is exactly eliminable"
                )
                raise EliminationError(msg)
            for source in self.mechanism.terms:
                add(
                    Term(
                        parent=source.parent,
                        coeff=term.coeff * source.coeff,
                        lag=term.lag + source.lag,
                        transform=source.transform,
                    )
                )
            add(
                Term(
                    parent=self.noise_root,
                    coeff=term.coeff * self.mechanism.noise_scale,
                    lag=term.lag,
                )
            )
        return tuple(
            Term(parent=parent, coeff=coeff, lag=lag, transform=transform)
            for (parent, lag, transform), coeff in merged.items()
            if coeff != 0.0
        )


def _eliminate(spec: WorldSpec, name: str) -> WorldSpec:
    """Eliminate one mediator exactly, returning the rewritten spec."""
    mediator = _mechanism_of(spec, name)
    if mediator.regime is not None:
        msg = f"hidden mediator {name!r} has a regime branch; not exactly eliminable"
        raise EliminationError(msg)
    substitution = _Substitution(
        mediator=name, noise_root=_fresh_name(spec, f"{name}_noise"), mechanism=mediator
    )

    mechanisms: list[Mechanism] = []
    for mechanism in spec.mechanisms:
        if mechanism.target == name:
            continue
        if mechanism.regime == name:
            msg = f"hidden mediator {name!r} is used as the regime switch of {mechanism.target!r}"
            raise EliminationError(msg)
        mechanisms.append(
            replace(
                mechanism,
                terms=substitution.apply(mechanism.terms),
                regime_terms=(
                    None
                    if mechanism.regime_terms is None
                    else substitution.apply(mechanism.regime_terms)
                ),
            )
        )

    variables = tuple(variable for variable in spec.variables if variable.name != name)
    if any(
        term.parent == substitution.noise_root
        for mechanism in mechanisms
        for term in (*mechanism.terms, *(mechanism.regime_terms or ()))
    ):
        variables += (
            Variable(
                substitution.noise_root,
                Role.DISTURBANCE,
                hidden=True,
                noise_family=mediator.noise_family,
            ),
        )
    return replace(spec, variables=variables, mechanisms=tuple(mechanisms))
