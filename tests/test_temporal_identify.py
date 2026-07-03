"""Tests for temporal identifiability — the ID verdict on the episodic unrolled ADMG."""

import pytest

from causal_worlds import worlds
from causal_worlds.identify import is_effect_identifiable, is_temporal_effect_identifiable
from causal_worlds.schema import Mechanism, Role, Term, Variable
from causal_worlds.schema import WorldSpec as Spec

C, OUT, D, OBS = Role.CONTROLLABLE, Role.OUTCOME, Role.DISTURBANCE, Role.OBSERVABLE


def test_supply_world_lever_is_identifiable_through_time() -> None:
    # order acts on stockout only through observed lagged paths; the hidden 'logistics'
    # confounds leadtime & cost but never the lever — the effect is identifiable.
    spec = worlds.get("supply")
    assert is_temporal_effect_identifiable(spec, "order", "stockout", horizon=5) is True


def test_temporal_bow_is_not_identifiable() -> None:
    # hidden H@t drives lever@t and outcome@t while lever@t -> outcome@t+1... make the bow
    # contemporaneous: H -> {X, Y} at lag 0 with X -> Y at lag 0, plus an AR term for temporality.
    spec = Spec(
        variables=(
            Variable("H", D, hidden=True),
            Variable("X", C),
            Variable("Y", OUT),
        ),
        mechanisms=(
            Mechanism("X", (Term("H", 0.9),)),
            Mechanism("Y", (Term("X", 0.5), Term("H", 1.1), Term("Y", 0.4, lag=1))),
        ),
    )
    assert is_temporal_effect_identifiable(spec, "X", "Y", horizon=4) is False


def test_lagged_hidden_confounding_is_caught() -> None:
    # H's draw at t reaches X at t (lag 0) and Y at t+1 (lag 1): a cross-time bow on X's
    # one-step effect (query do(X@2) -> Y@3). The lag-0 projection cannot even see this
    # confounder — the two arrivals never share a timestep; the unrolled ADMG catches it.
    spec = Spec(
        variables=(
            Variable("H", D, hidden=True),
            Variable("X", C),
            Variable("Y", OUT),
        ),
        mechanisms=(
            Mechanism("X", (Term("H", 0.9),)),
            Mechanism("Y", (Term("X", 0.7, lag=1), Term("H", 1.1, lag=1))),
        ),
    )
    assert is_temporal_effect_identifiable(spec, "X", "Y", horizon=4, at_step=2) is False
    # ...while an intervention too early to reach the final outcome is trivially identifiable.
    assert is_temporal_effect_identifiable(spec, "X", "Y", horizon=4, at_step=0) is True


def test_temporal_front_door_is_identifiable() -> None:
    # smoking -> tar -> cancer with the hidden habit confounding smoking & cancer, all
    # propagating with a lag: the front-door logic survives unrolling.
    spec = Spec(
        variables=(
            Variable("habit", D, hidden=True),
            Variable("smoking", C),
            Variable("tar", OBS),
            Variable("cancer", OUT),
        ),
        mechanisms=(
            Mechanism("smoking", (Term("habit", 0.9),)),
            Mechanism("tar", (Term("smoking", 0.8, lag=1),)),
            Mechanism("cancer", (Term("tar", 0.7, lag=1), Term("habit", 1.1))),
        ),
    )
    assert is_temporal_effect_identifiable(spec, "smoking", "cancer", horizon=5) is True


def test_cross_sectional_world_agrees_with_the_static_verdict() -> None:
    # unrolling a lag-free world gives independent slices: the verdict must match the static ID.
    for name in ("tobacco", "ecommerce"):
        spec = worlds.get(name)
        levers = [v.name for v in spec.variables if v.role is Role.CONTROLLABLE]
        outcome = next(v.name for v in spec.variables if v.role is Role.OUTCOME)
        for lever in levers:
            static = is_effect_identifiable(spec, lever, outcome)
            unrolled = is_temporal_effect_identifiable(spec, lever, outcome, horizon=3, at_step=2)
            assert static == unrolled, f"{name}:{lever} static={static} unrolled={unrolled}"


def test_bad_step_is_rejected() -> None:
    with pytest.raises(ValueError, match="at_step"):
        is_temporal_effect_identifiable(worlds.get("supply"), "order", "stockout", at_step=9)
