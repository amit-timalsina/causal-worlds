"""Tests for mediation — direct/indirect effect decomposition on linear worlds (F12)."""

import pytest

from causal_worlds.control import NonlinearControlError
from causal_worlds.mediation import MediationEffects, mediation_effects
from causal_worlds.schema import Mechanism, Role, Term, Transform, Variable
from causal_worlds.schema import WorldSpec as Spec


def test_pure_mediation_has_zero_direct_effect() -> None:
    # X -> M -> Y with NO direct X -> Y edge: all effect is indirect.
    spec = Spec(
        variables=(
            Variable("x", Role.CONTROLLABLE),
            Variable("m", Role.OBSERVABLE),
            Variable("y", Role.OUTCOME),
        ),
        mechanisms=(
            Mechanism("m", (Term("x", 1.5),)),
            Mechanism("y", (Term("m", 2.0),)),
        ),
    )
    effects = mediation_effects(spec, "x", "y")
    assert isinstance(effects, MediationEffects)
    assert effects.direct == pytest.approx(0.0)
    assert effects.indirect == pytest.approx(3.0)  # 1.5 * 2.0
    assert effects.total == pytest.approx(3.0)


def test_direct_and_indirect_paths_sum_to_total() -> None:
    # X -> Y (direct 0.5) AND X -> M -> Y (indirect 1.0 * 0.8).
    spec = Spec(
        variables=(
            Variable("x", Role.CONTROLLABLE),
            Variable("m", Role.OBSERVABLE),
            Variable("y", Role.OUTCOME),
        ),
        mechanisms=(
            Mechanism("m", (Term("x", 1.0),)),
            Mechanism("y", (Term("x", 0.5), Term("m", 0.8))),
        ),
    )
    effects = mediation_effects(spec, "x", "y")
    assert effects.direct == pytest.approx(0.5)
    assert effects.indirect == pytest.approx(0.8)  # 1.0 * 0.8
    assert effects.total == pytest.approx(1.3)
    assert effects.total == pytest.approx(effects.direct + effects.indirect)


def test_no_path_gives_zero_effect() -> None:
    spec = Spec(
        variables=(
            Variable("x", Role.CONTROLLABLE),
            Variable("y", Role.OUTCOME),
            Variable("z", Role.OBSERVABLE),
        ),
        mechanisms=(Mechanism("y", (Term("z", 1.0),)),),
    )
    effects = mediation_effects(spec, "x", "y")
    assert effects.total == pytest.approx(0.0)
    assert effects.direct == pytest.approx(0.0)
    assert effects.indirect == pytest.approx(0.0)


def test_regime_marginalizes_the_direct_effect() -> None:
    # direct x -> y flips +1 / -1 by regime, so the marginal direct effect is ~0.
    spec = Spec(
        variables=(
            Variable("r", Role.DISTURBANCE),
            Variable("x", Role.CONTROLLABLE),
            Variable("y", Role.OUTCOME),
        ),
        mechanisms=(
            Mechanism(
                "y",
                (Term("x", 1.0),),
                regime="r",
                regime_terms=(Term("x", -1.0),),
            ),
        ),
    )
    effects = mediation_effects(spec, "x", "y")
    assert effects.direct == pytest.approx(0.0)  # (+1 -1) / 2


def test_nonlinear_world_is_refused() -> None:
    spec = Spec(
        variables=(Variable("x", Role.CONTROLLABLE), Variable("y", Role.OUTCOME)),
        mechanisms=(Mechanism("y", (Term("x", 1.0, transform=Transform.SQUARE),)),),
    )
    with pytest.raises(NonlinearControlError):
        mediation_effects(spec, "x", "y")


def test_hidden_cause_is_rejected() -> None:
    spec = Spec(
        variables=(
            Variable("h", Role.DISTURBANCE, hidden=True),
            Variable("x", Role.CONTROLLABLE),
            Variable("y", Role.OUTCOME),
        ),
        mechanisms=(Mechanism("y", (Term("x", 1.0), Term("h", 0.5))),),
    )
    with pytest.raises(ValueError, match="not an observed variable"):
        mediation_effects(spec, "h", "y")
