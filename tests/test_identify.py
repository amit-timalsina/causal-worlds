"""Tests for the ID-algorithm verdict — complete identifiability on the answer-key ADMG (F3)."""

import pytest

from causal_worlds import worlds
from causal_worlds.control import TemporalBackdoorError, backdoor_identifiability, default_objective
from causal_worlds.identify import is_effect_identifiable
from causal_worlds.schema import Mechanism, Role, Term, Variable
from causal_worlds.schema import WorldSpec as Spec

C, OUT, D, OBS = Role.CONTROLLABLE, Role.OUTCOME, Role.DISTURBANCE, Role.OBSERVABLE


def _front_door() -> Spec:
    """smoking -> tar -> cancer with hidden H -> {smoking, cancer}: Pearl §3.5.2."""
    return Spec(
        variables=(
            Variable("H", D, hidden=True),
            Variable("smoking", C),
            Variable("tar", OBS),
            Variable("cancer", OUT),
        ),
        mechanisms=(
            Mechanism("smoking", (Term("H", 0.9),)),
            Mechanism("tar", (Term("smoking", 0.8),)),
            Mechanism("cancer", (Term("tar", 0.7), Term("H", 1.1))),
        ),
    )


def _bow() -> Spec:
    """X -> Y with hidden H -> {X, Y}: the canonical hedge — NOT identifiable."""
    return Spec(
        variables=(
            Variable("H", D, hidden=True),
            Variable("X", C),
            Variable("Y", OUT),
        ),
        mechanisms=(
            Mechanism("X", (Term("H", 0.9),)),
            Mechanism("Y", (Term("X", 0.5), Term("H", 1.2))),
        ),
    )


def test_front_door_is_identifiable_where_backdoor_says_no() -> None:
    # THE flagship F3 fix: the ID verdict must recover Pearl's proudest result.
    spec = _front_door()
    assert is_effect_identifiable(spec, "smoking", "cancer") is True
    assert backdoor_identifiability(spec, default_objective(spec))["smoking"].identifiable is False


def test_bow_is_not_identifiable() -> None:
    assert is_effect_identifiable(_bow(), "X", "Y") is False


def test_confounded_mediator_breaks_front_door() -> None:
    # front-door needs the mediator unconfounded with the treatment: X <-> M kills it.
    spec = Spec(
        variables=(
            Variable("H", D, hidden=True),
            Variable("G", D, hidden=True),
            Variable("X", C),
            Variable("M", OBS),
            Variable("Y", OUT),
        ),
        mechanisms=(
            Mechanism("X", (Term("H", 0.9), Term("G", 0.7))),
            Mechanism("M", (Term("X", 0.8), Term("G", 0.6))),
            Mechanism("Y", (Term("M", 0.7), Term("H", 1.1))),
        ),
    )
    assert is_effect_identifiable(spec, "X", "Y") is False


def test_observed_confounder_is_identifiable() -> None:
    spec = Spec(
        variables=(Variable("Z", D), Variable("X", C), Variable("Y", OUT)),
        mechanisms=(
            Mechanism("X", (Term("Z", 0.9),)),
            Mechanism("Y", (Term("X", 0.5), Term("Z", 1.2))),
        ),
    )
    assert is_effect_identifiable(spec, "X", "Y") is True


def test_pure_confounding_without_causal_path_is_identifiable() -> None:
    # no directed path X -> Y: P(y | do(x)) = P(y), trivially identifiable despite X <-> Y.
    spec = Spec(
        variables=(Variable("H", D, hidden=True), Variable("X", C), Variable("Y", OUT)),
        mechanisms=(
            Mechanism("X", (Term("H", 0.9),)),
            Mechanism("Y", (Term("H", 1.2),)),
        ),
    )
    assert is_effect_identifiable(spec, "X", "Y") is True


def test_backdoor_true_implies_id_true_on_curated_worlds() -> None:
    # backdoor-adjustable is a strict subset of identifiable: no curated cross-sectional world
    # may be backdoor-True yet ID-False.
    for name in ("coffee", "ecommerce", "braking"):
        spec = worlds.get(name)
        objective = default_objective(spec)
        verdicts = backdoor_identifiability(spec, objective)
        for lever, verdict in verdicts.items():
            if verdict.identifiable:
                assert is_effect_identifiable(spec, lever, objective.outcome) is True, (
                    f"{name}:{lever} backdoor-True but ID-False — impossible"
                )


def test_temporal_spec_is_refused() -> None:
    spec = worlds.get("supply")
    with pytest.raises(TemporalBackdoorError):
        is_effect_identifiable(spec, "order", "stockout")


def test_hidden_cause_is_rejected() -> None:
    with pytest.raises(ValueError, match="not an observed variable"):
        is_effect_identifiable(_bow(), "H", "Y")
