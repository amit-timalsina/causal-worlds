"""Tests for the world-spec IR, the static validation gate, and the derived answer-key."""

from dataclasses import replace

import pytest

from causal_worlds.schema import (
    AnswerKey,
    Claim,
    ClaimError,
    CyclicGraphError,
    DanglingReferenceError,
    DuplicateMechanismError,
    Mechanism,
    NonRootHiddenError,
    Role,
    RoleError,
    Term,
    Variable,
    answer_key,
    validate,
)
from causal_worlds.schema import WorldSpec as Spec


def _coffee():
    """A small anti-cliché world: hidden L confounds O and S; price->demand flips by regime R."""
    variables = (
        Variable("R", Role.DISTURBANCE),
        Variable("price", Role.CONTROLLABLE),
        Variable("L", Role.DISTURBANCE, hidden=True),
        Variable("foot", Role.OBSERVABLE),
        Variable("overtime", Role.OBSERVABLE),
        Variable("demand", Role.OBSERVABLE),
        Variable("sales", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("foot", (Term("L", 0.8),)),
        Mechanism("overtime", (Term("L", 0.8), Term("foot", 0.3))),
        Mechanism(
            "demand",
            terms=(Term("price", -1.0), Term("foot", 0.5)),
            regime="R",
            regime_terms=(Term("price", 1.0), Term("foot", 0.5)),
        ),
        Mechanism("sales", (Term("demand", 1.0), Term("foot", 0.4), Term("L", 0.6))),
    )
    return Spec(variables=variables, mechanisms=mechanisms)


def test_valid_spec_passes():
    validate(_coffee())  # should not raise


def test_answer_key_derives_observed_edges_and_confounding():
    key = answer_key(_coffee())
    assert isinstance(key, AnswerKey)
    # observed edges incl. price->demand, R->demand, foot->overtime, demand->sales
    assert ("price", "demand") in key.edges
    assert ("R", "demand") in key.edges
    assert ("demand", "sales") in key.edges
    # the hidden L confounds overtime & sales with no direct edge between them (a pure pair)
    assert frozenset(("overtime", "sales")) in key.confounded
    # since F1b, BOWS are represented too: L confounds foot & overtime, which ALSO have an edge
    assert ("foot", "overtime") in key.edges
    assert frozenset(("foot", "overtime")) in key.confounded
    # hidden L never appears as a node in the observed answer-key
    assert all("L" not in edge for edge in key.edges)


def test_claim_defaults_to_none():
    assert _coffee().claim is None


def test_valid_claim_passes():
    validate(replace(_coffee(), claim=Claim(cause="price", outcome="sales")))  # should not raise


def test_claim_rejects_undeclared_variable():
    spec = replace(_coffee(), claim=Claim(cause="ghost", outcome="sales"))
    with pytest.raises(ClaimError):
        validate(spec)


def test_claim_rejects_hidden_variable():
    # L is hidden, so it can't be the user's (observed) cause
    spec = replace(_coffee(), claim=Claim(cause="L", outcome="sales"))
    with pytest.raises(ClaimError):
        validate(spec)


def test_claim_rejects_same_cause_and_outcome():
    spec = replace(_coffee(), claim=Claim(cause="sales", outcome="sales"))
    with pytest.raises(ClaimError):
        validate(spec)


def test_dangling_reference_rejected():
    spec = Spec(
        variables=(Variable("price", Role.CONTROLLABLE), Variable("sales", Role.OUTCOME)),
        mechanisms=(Mechanism("sales", (Term("ghost", 1.0),)),),
    )
    with pytest.raises(DanglingReferenceError):
        validate(spec)


def test_cycle_rejected():
    spec = Spec(
        variables=(
            Variable("a", Role.CONTROLLABLE),
            Variable("b", Role.OBSERVABLE),
            Variable("c", Role.OUTCOME),
        ),
        mechanisms=(
            Mechanism("b", (Term("a", 1.0),)),
            Mechanism("c", (Term("b", 1.0),)),
            Mechanism("a", (Term("c", 1.0),)),
        ),
    )
    with pytest.raises(CyclicGraphError):
        validate(spec)


def test_duplicate_mechanism_rejected():
    spec = Spec(
        variables=(Variable("price", Role.CONTROLLABLE), Variable("sales", Role.OUTCOME)),
        mechanisms=(
            Mechanism("sales", (Term("price", 1.0),)),
            Mechanism("sales", (Term("price", 2.0),)),
        ),
    )
    with pytest.raises(DuplicateMechanismError):
        validate(spec)


def test_hidden_mediator_rejected():
    # marketing -> (hidden) word_of_mouth -> sales: the derived key would say "no edges" while
    # do(marketing) still moves sales — the key would contradict its own simulator.
    spec = Spec(
        variables=(
            Variable("marketing", Role.CONTROLLABLE),
            Variable("word_of_mouth", Role.DISTURBANCE, hidden=True),
            Variable("sales", Role.OUTCOME),
        ),
        mechanisms=(
            Mechanism("word_of_mouth", (Term("marketing", 1.0),)),
            Mechanism("sales", (Term("word_of_mouth", 1.0),)),
        ),
    )
    with pytest.raises(NonRootHiddenError):
        validate(spec)


def test_hidden_chain_rejected():
    # L1 -> L2 (both hidden): confounding via a hidden ancestor the key cannot represent.
    spec = Spec(
        variables=(
            Variable("lever", Role.CONTROLLABLE),
            Variable("L1", Role.DISTURBANCE, hidden=True),
            Variable("L2", Role.DISTURBANCE, hidden=True),
            Variable("kpi", Role.OUTCOME),
        ),
        mechanisms=(
            Mechanism("L2", (Term("L1", 0.9),)),
            Mechanism("kpi", (Term("L2", 0.8), Term("lever", 0.5))),
        ),
    )
    with pytest.raises(NonRootHiddenError):
        validate(spec)


def test_hidden_root_confounder_with_direct_edge_stays_valid():
    # A "bow": L -> foot and L -> overtime coexist with foot -> overtime. Allowed — since F1b
    # the key represents both the edge and the confounding; only non-root hiddens are invalid.
    validate(_coffee())  # should not raise


def test_missing_controllable_rejected():
    spec = Spec(
        variables=(Variable("demand", Role.OBSERVABLE), Variable("sales", Role.OUTCOME)),
        mechanisms=(Mechanism("sales", (Term("demand", 1.0),)),),
    )
    with pytest.raises(RoleError):
        validate(spec)


def test_missing_outcome_rejected():
    spec = Spec(
        variables=(Variable("price", Role.CONTROLLABLE), Variable("demand", Role.OBSERVABLE)),
        mechanisms=(Mechanism("demand", (Term("price", 1.0),)),),
    )
    with pytest.raises(RoleError):
        validate(spec)
