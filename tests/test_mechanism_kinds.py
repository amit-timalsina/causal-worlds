"""Tests for the mechanism-kind ontology — law / identity / policy (F4)."""

import pytest

from causal_worlds.discover import InterventionalCiDiscoverer
from causal_worlds.sample import NonIntervenableError, build_substrate
from causal_worlds.schema import (
    Mechanism,
    MechanismKind,
    MechanismKindError,
    Role,
    Term,
    Variable,
    intervenable,
    validate,
)
from causal_worlds.schema import WorldSpec as Spec
from causal_worlds.serde import spec_from_json, spec_to_json


def _accounting_world() -> Spec:
    """revenue & cost (levers) -> profit (IDENTITY: bookkeeping) -> morale (a law)."""
    return Spec(
        variables=(
            Variable("revenue", Role.CONTROLLABLE),
            Variable("cost", Role.CONTROLLABLE),
            Variable("profit", Role.OBSERVABLE),
            Variable("morale", Role.OUTCOME),
        ),
        mechanisms=(
            Mechanism(
                "profit",
                (Term("revenue", 1.0), Term("cost", -1.0)),
                noise_scale=0.0,
                kind=MechanismKind.IDENTITY,
            ),
            Mechanism("morale", (Term("profit", 0.8),)),
        ),
    )


def test_accounting_world_is_valid_and_profit_is_not_intervenable() -> None:
    spec = _accounting_world()
    validate(spec)  # should not raise
    assert intervenable(spec) == frozenset({"revenue", "cost", "morale"})


def test_noisy_identity_is_rejected() -> None:
    spec = Spec(
        variables=(Variable("x", Role.CONTROLLABLE), Variable("y", Role.OUTCOME)),
        mechanisms=(
            Mechanism("y", (Term("x", 1.0),), noise_scale=0.3, kind=MechanismKind.IDENTITY),
        ),
    )
    with pytest.raises(MechanismKindError, match="deterministic"):
        validate(spec)


def test_identity_driven_lever_is_rejected() -> None:
    spec = Spec(
        variables=(
            Variable("a", Role.OBSERVABLE),
            Variable("x", Role.CONTROLLABLE),
            Variable("y", Role.OUTCOME),
        ),
        mechanisms=(
            Mechanism("x", (Term("a", 1.0),), noise_scale=0.0, kind=MechanismKind.IDENTITY),
            Mechanism("y", (Term("x", 1.0),)),
        ),
    )
    with pytest.raises(MechanismKindError, match="lever"):
        validate(spec)


def test_do_on_an_identity_target_is_refused() -> None:
    substrate = build_substrate(_accounting_world())
    with pytest.raises(NonIntervenableError, match="profit"):
        substrate.sample(10, seed=0, do={"profit": 1.0})


def test_do_on_a_law_still_works_and_identity_still_computes() -> None:
    substrate = build_substrate(_accounting_world(), standardize=False)
    sample = substrate.sample(500, seed=0, do={"revenue": 2.0, "cost": 0.5})
    profit = sample.data[:, sample.variables.index("profit")]
    assert profit == pytest.approx(1.5)  # deterministic bookkeeping: exactly revenue - cost


def test_reference_discoverer_skips_the_identity_but_still_runs() -> None:
    # do(profit) is refused, so the discoverer must not attempt it — and must still recover
    # the identity's incoming edges from experiments on the levers.
    spec = _accounting_world()
    edges = InterventionalCiDiscoverer(n=2000).recover(build_substrate(spec), seed=0)
    assert ("revenue", "profit") in edges
    assert ("cost", "profit") in edges


def test_policy_kind_is_an_honesty_label_with_no_structural_constraint() -> None:
    spec = Spec(
        variables=(Variable("demand", Role.CONTROLLABLE), Variable("price", Role.OUTCOME)),
        mechanisms=(Mechanism("price", (Term("demand", -0.5),), kind=MechanismKind.POLICY),),
    )
    validate(spec)  # should not raise
    assert intervenable(spec) == frozenset({"demand", "price"})


def test_kind_roundtrips_and_defaults_to_law() -> None:
    spec = _accounting_world()
    assert spec_from_json(spec_to_json(spec)) == spec
    legacy = """{"variables": [{"name": "x", "role": "controllable", "hidden": false},
                 {"name": "y", "role": "outcome", "hidden": false}],
                 "mechanisms": [{"target": "y", "terms": [{"parent": "x", "coeff": 1.0}]}]}"""
    assert spec_from_json(legacy).mechanisms[0].kind is MechanismKind.LAW
