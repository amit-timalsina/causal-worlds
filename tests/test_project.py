"""Tests for exact hidden-mediator elimination (canonical latent form)."""

import numpy as np
import pytest

from causal_worlds.counterfactual import predict
from causal_worlds.project import EliminationError, eliminate_hidden_mediators
from causal_worlds.schema import (
    Mechanism,
    Role,
    Term,
    Transform,
    Variable,
    answer_key,
    temporal_answer_key,
    validate,
)
from causal_worlds.schema import WorldSpec as Spec

_NOISE_SCALE = 0.4


def _mediator_world() -> Spec:
    """ad -> (hidden) buzz -> {traffic, sales}; buzz's own input is nonlinear (square)."""
    variables = (
        Variable("ad", Role.CONTROLLABLE),
        Variable("buzz", Role.DISTURBANCE, hidden=True),
        Variable("traffic", Role.OBSERVABLE),
        Variable("sales", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism(
            "buzz",
            (Term("ad", 0.9, transform=Transform.SQUARE),),
            noise_scale=_NOISE_SCALE,
        ),
        Mechanism("traffic", (Term("buzz", 1.2), Term("ad", 0.5))),
        Mechanism("sales", (Term("buzz", 0.7), Term("traffic", 0.6))),
    )
    return Spec(variables=variables, mechanisms=mechanisms)


def test_repaired_spec_passes_validation() -> None:
    validate(eliminate_hidden_mediators(_mediator_world()))  # should not raise


def test_canonical_spec_is_returned_unchanged() -> None:
    spec = Spec(
        variables=(
            Variable("price", Role.CONTROLLABLE),
            Variable("L", Role.DISTURBANCE, hidden=True),
            Variable("sales", Role.OUTCOME),
        ),
        mechanisms=(Mechanism("sales", (Term("price", 1.0), Term("L", 0.8))),),
    )
    assert eliminate_hidden_mediators(spec) is spec


def test_elimination_is_pathwise_exact_including_under_do() -> None:
    # The rewritten spec must produce IDENTICAL observed values for the same exogenous draw —
    # equality in distribution is not enough; this is what keeps a bundle's data.npz valid.
    original = _mediator_world()
    repaired = eliminate_hidden_mediators(original)
    rng = np.random.default_rng(7)
    for do in ({}, {"ad": 2.0}):
        for _ in range(50):
            noise = {
                "ad": float(rng.normal()),
                "buzz": float(rng.normal(0.0, _NOISE_SCALE)),
                "traffic": float(rng.normal(0.0, 0.3)),
                "sales": float(rng.normal(0.0, 0.3)),
            }
            mapped = {k: v for k, v in noise.items() if k != "buzz"}
            mapped["buzz_noise"] = noise["buzz"] / _NOISE_SCALE
            want = predict(original, noise, do)
            got = predict(repaired, mapped, do)
            assert got == pytest.approx(want)


def test_repaired_key_has_induced_edges_and_latent_noise_root() -> None:
    repaired = eliminate_hidden_mediators(_mediator_world())
    key = answer_key(repaired)
    # induced directed edges through the eliminated mediator
    assert ("ad", "traffic") in key.edges
    assert ("ad", "sales") in key.edges
    # traffic-sales share the noise root AND have a direct edge — a bow: since F1b the key
    # represents BOTH (the edge as a causal claim, the pair as confounded)
    assert ("traffic", "sales") in key.edges
    assert frozenset(("traffic", "sales")) in key.confounded


def test_noise_root_becomes_genuine_confounder_without_direct_edge() -> None:
    # Same shape but no traffic -> sales edge: the mediator's noise must surface as confounding.
    variables = (
        Variable("ad", Role.CONTROLLABLE),
        Variable("buzz", Role.DISTURBANCE, hidden=True),
        Variable("traffic", Role.OBSERVABLE),
        Variable("sales", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("buzz", (Term("ad", 0.9),), noise_scale=_NOISE_SCALE),
        Mechanism("traffic", (Term("buzz", 1.2),)),
        Mechanism("sales", (Term("buzz", 0.7),)),
    )
    key = answer_key(eliminate_hidden_mediators(Spec(variables=variables, mechanisms=mechanisms)))
    assert frozenset(("traffic", "sales")) in key.confounded


def test_lags_compose_through_the_mediator() -> None:
    variables = (
        Variable("ad", Role.CONTROLLABLE),
        Variable("buzz", Role.DISTURBANCE, hidden=True),
        Variable("sales", Role.OUTCOME),
        Variable("kpi", Role.OBSERVABLE),
    )
    mechanisms = (
        Mechanism("buzz", (Term("ad", 0.9, lag=1),), noise_scale=_NOISE_SCALE),
        Mechanism("sales", (Term("buzz", 1.1, lag=2),)),
        Mechanism("kpi", (Term("buzz", 0.5),)),
    )
    repaired = eliminate_hidden_mediators(Spec(variables=variables, mechanisms=mechanisms))
    assert ("ad", "sales", 3) in temporal_answer_key(repaired)  # lag 1 + lag 2


def test_duplicate_terms_merge_by_coefficient() -> None:
    # traffic already reads ad directly (identity, lag 0) and gains a composed identity term.
    variables = (
        Variable("ad", Role.CONTROLLABLE),
        Variable("buzz", Role.DISTURBANCE, hidden=True),
        Variable("traffic", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("buzz", (Term("ad", 0.5),), noise_scale=_NOISE_SCALE),
        Mechanism("traffic", (Term("ad", 0.3), Term("buzz", 2.0))),
    )
    repaired = eliminate_hidden_mediators(Spec(variables=variables, mechanisms=mechanisms))
    (traffic,) = (m for m in repaired.mechanisms if m.target == "traffic")
    ad_terms = [t for t in traffic.terms if t.parent == "ad"]
    assert len(ad_terms) == 1
    assert ad_terms[0].coeff == pytest.approx(0.3 + 2.0 * 0.5)


def test_nonlinear_consumption_is_rejected() -> None:
    variables = (
        Variable("ad", Role.CONTROLLABLE),
        Variable("buzz", Role.DISTURBANCE, hidden=True),
        Variable("sales", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("buzz", (Term("ad", 0.9),), noise_scale=_NOISE_SCALE),
        Mechanism("sales", (Term("buzz", 1.0, transform=Transform.TANH),)),
    )
    with pytest.raises(EliminationError):
        eliminate_hidden_mediators(Spec(variables=variables, mechanisms=mechanisms))


def test_regime_branch_on_mediator_is_rejected() -> None:
    variables = (
        Variable("R", Role.DISTURBANCE),
        Variable("ad", Role.CONTROLLABLE),
        Variable("buzz", Role.DISTURBANCE, hidden=True),
        Variable("sales", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism(
            "buzz",
            (Term("ad", 0.9),),
            regime="R",
            regime_terms=(Term("ad", -0.9),),
        ),
        Mechanism("sales", (Term("buzz", 1.0),)),
    )
    with pytest.raises(EliminationError):
        eliminate_hidden_mediators(Spec(variables=variables, mechanisms=mechanisms))


def test_mediator_as_regime_switch_is_rejected() -> None:
    variables = (
        Variable("ad", Role.CONTROLLABLE),
        Variable("buzz", Role.DISTURBANCE, hidden=True),
        Variable("sales", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("buzz", (Term("ad", 0.9),), noise_scale=_NOISE_SCALE),
        Mechanism("sales", (Term("ad", 1.0),), regime="buzz", regime_terms=(Term("ad", -1.0),)),
    )
    with pytest.raises(EliminationError):
        eliminate_hidden_mediators(Spec(variables=variables, mechanisms=mechanisms))


def test_hidden_self_loop_is_rejected_as_a_cycle() -> None:
    variables = (
        Variable("ad", Role.CONTROLLABLE),
        Variable("buzz", Role.DISTURBANCE, hidden=True),
        Variable("sales", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("buzz", (Term("ad", 0.9), Term("buzz", 0.5, lag=1)), noise_scale=_NOISE_SCALE),
        Mechanism("sales", (Term("buzz", 1.0),)),
    )
    with pytest.raises(EliminationError):
        eliminate_hidden_mediators(Spec(variables=variables, mechanisms=mechanisms))
