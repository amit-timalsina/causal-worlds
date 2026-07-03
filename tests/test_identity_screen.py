"""Tests for the undeclared-identity screen — deterministic-in-disguise mechanisms (F4)."""

from causal_worlds.admission import identity_shaped
from causal_worlds.gates import run_gates
from causal_worlds.schema import Mechanism, MechanismKind, Role, Term, Variable
from causal_worlds.schema import WorldSpec as Spec


def _world(noise: float, kind: MechanismKind = MechanismKind.LAW) -> Spec:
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
                noise_scale=noise,
                kind=kind,
            ),
            Mechanism("morale", (Term("profit", 0.8),), noise_scale=0.3),
        ),
    )


def test_token_noise_identity_is_flagged() -> None:
    # profit = revenue - cost + N(0, 0.001): an accounting identity wearing a fig leaf.
    assert identity_shaped(_world(noise=0.001)) == ("profit",)


def test_honest_law_with_real_noise_is_clean() -> None:
    assert identity_shaped(_world(noise=0.3)) == ()


def test_declared_identity_is_exempt() -> None:
    # the honest declaration: kind='identity', noise 0 — nothing to flag.
    assert identity_shaped(_world(noise=0.0, kind=MechanismKind.IDENTITY)) == ()


def test_t3_gate_rejects_a_disguised_identity() -> None:
    report = run_gates(_world(noise=0.001))
    assert report.admitted is False
    assert "undeclared identity" in report.reason
    assert "profit" in report.reason


def test_t3_gate_admits_the_declared_identity_world() -> None:
    report = run_gates(_world(noise=0.0, kind=MechanismKind.IDENTITY))
    assert report.admitted is True
