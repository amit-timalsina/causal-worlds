"""Tests for `backdoor_identifiability` (#27) — the observational backdoor-adjustment check.

The four canonical structures: a hidden lever↔outcome confounder (non-identifiable), an observed
confounder (adjust for it), a mediator (must not adjust), and an exogenous lever (no backdoor).
Plus the two documented scope limits (pearl-review F3): front-door worlds report False even though
the ID algorithm identifies them, and temporal specs are refused outright.
"""

import pytest

from causal_worlds import (
    TemporalBackdoorError,
    backdoor_identifiability,
    default_objective,
    worlds,
)
from causal_worlds.schema import Mechanism, Role, Term, Variable, WorldSpec

C, OUT, D = Role.CONTROLLABLE, Role.OUTCOME, Role.DISTURBANCE


def _world(variables: tuple[Variable, ...], mechanisms: tuple[Mechanism, ...]) -> WorldSpec:
    return WorldSpec(variables=variables, mechanisms=mechanisms)


def test_hidden_lever_outcome_confounder_is_not_identifiable() -> None:
    spec = _world(
        (Variable("H", D, hidden=True), Variable("L", C), Variable("Y", OUT)),
        (Mechanism("L", (Term("H", 0.9),)), Mechanism("Y", (Term("L", 0.5), Term("H", 1.2)))),
    )
    result = backdoor_identifiability(spec, default_objective(spec))["L"]
    assert result.identifiable is False
    assert result.adjustment_set is None


def test_observed_confounder_is_identifiable_by_adjusting_for_it() -> None:
    spec = _world(
        (Variable("Ho", D), Variable("L", C), Variable("Y", OUT)),
        (Mechanism("L", (Term("Ho", 0.9),)), Mechanism("Y", (Term("L", 0.5), Term("Ho", 1.2)))),
    )
    result = backdoor_identifiability(spec, default_objective(spec))["L"]
    assert result.identifiable is True
    assert result.adjustment_set is not None
    assert "Ho" in result.adjustment_set  # the observed confounder must be in the backdoor set


def test_mediator_is_identifiable_without_adjusting_for_the_mediator() -> None:
    spec = _world(
        (Variable("L", C), Variable("M", OUT), Variable("Y", OUT)),
        (Mechanism("M", (Term("L", 0.8),)), Mechanism("Y", (Term("M", 0.8),))),
    )
    result = backdoor_identifiability(spec, default_objective(spec))["L"]
    assert result.identifiable is True
    assert result.adjustment_set is not None
    assert "M" not in result.adjustment_set  # a mediator (descendant of L) must NOT be adjusted for


def test_exogenous_lever_is_identifiable() -> None:
    # coffee's `price` is a root with no incoming edges → no backdoor path to block.
    spec = worlds.get("coffee")
    result = backdoor_identifiability(spec, default_objective(spec))
    assert result["price"].identifiable is True


def test_front_door_world_reports_false_a_documented_scope_limit() -> None:
    # Pearl §3.5.2 (smoking→tar→cancer with a hidden confounder): the effect IS observationally
    # identifiable via the front-door formula, but admits NO backdoor set. This check is
    # adjustment-only, so it must report False — pinned here so the limitation stays documented
    # behavior, not a silent wrong verdict (pearl-review F3; ID algorithm is the F3-large fix).
    spec = _world(
        (
            Variable("H", D, hidden=True),
            Variable("smoking", C),
            Variable("tar", D),
            Variable("cancer", OUT),
        ),
        (
            Mechanism("smoking", (Term("H", 0.9),)),
            Mechanism("tar", (Term("smoking", 0.8),)),
            Mechanism("cancer", (Term("tar", 0.7), Term("H", 1.1))),
        ),
    )
    result = backdoor_identifiability(spec, default_objective(spec))["smoking"]
    assert result.identifiable is False  # conservative: backdoor-adjustable ⊂ identifiable


def test_temporal_spec_is_refused_not_misjudged() -> None:
    # The check analyzes the lag-0 graph only; lagged confounding would be invisible, so a
    # temporal spec must raise instead of returning a confident wrong verdict.
    spec = worlds.get("supply")  # the curated temporal world (lagged terms)
    with pytest.raises(TemporalBackdoorError):
        backdoor_identifiability(spec, default_objective(spec))
