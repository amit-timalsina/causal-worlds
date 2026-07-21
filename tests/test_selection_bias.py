"""Tests for sample-selection bias — collider conditioning on emission (#35)."""

import dataclasses

import numpy as np
import pytest

from causal_worlds import worlds
from causal_worlds.sample import (
    InfeasibleSelectionError,
    SelectionInterventionError,
    build_substrate,
)
from causal_worlds.schema import (
    Selection,
    SelectionError,
    answer_key,
    selection_induced_pairs,
    validate,
)
from causal_worlds.serde import spec_from_json, spec_to_json


def _corr(spec: object, a: str, b: str, *, n: int = 20_000) -> float:
    sample = build_substrate(spec).sample(n, seed=0)
    col = {name: i for i, name in enumerate(sample.variables)}
    return float(np.corrcoef(sample.data[:, col[a]], sample.data[:, col[b]])[0, 1])


def test_selection_manufactures_a_spurious_correlation() -> None:
    selected = worlds.get("admissions")  # emits admitted-only (admit_score > 0)
    unbiased = dataclasses.replace(selected, selection=None)
    assert abs(_corr(unbiased, "talent", "luck")) < 0.03  # independent, as declared
    assert _corr(selected, "talent", "luck") < -0.1  # collider bias: spuriously anti-correlated


def test_answer_key_is_unchanged_by_selection() -> None:
    key = answer_key(worlds.get("admissions"))
    assert key.edges == frozenset({("talent", "admit_score"), ("luck", "admit_score")})
    assert frozenset({"talent", "luck"}) not in {frozenset(e) for e in key.edges}


def test_induced_pairs_flags_the_collider_parents() -> None:
    assert selection_induced_pairs(worlds.get("admissions")) == frozenset(
        {frozenset({"talent", "luck"})}
    )


def test_no_selection_induces_nothing() -> None:
    assert selection_induced_pairs(worlds.get("coffee")) == frozenset()


def test_sample_returns_exactly_n_selected_rows() -> None:
    assert build_substrate(worlds.get("admissions")).sample(500, seed=1).data.shape[0] == 500


def test_selection_on_unobserved_variable_is_rejected() -> None:
    spec = dataclasses.replace(worlds.get("admissions"), selection=Selection("nope", 0.0))
    with pytest.raises(SelectionError, match="observed"):
        validate(spec)


def test_selection_on_temporal_world_is_rejected() -> None:
    spec = dataclasses.replace(worlds.get("supply"), selection=Selection("inventory", 0.0))
    with pytest.raises(SelectionError, match="cross-sectional"):
        validate(spec)


def test_infeasible_selection_is_a_loud_error() -> None:
    spec = dataclasses.replace(worlds.get("admissions"), selection=Selection("admit_score", 1e6))
    with pytest.raises(InfeasibleSelectionError):
        build_substrate(spec).sample(100, seed=0)


def test_scalar_do_composes_with_selection() -> None:
    # A scalar intervention on a selection world is well-defined: sample, filter, return n rows.
    got = build_substrate(worlds.get("admissions")).sample(200, seed=0, do={"talent": 1.0})
    assert got.data.shape[0] == 200


def test_array_do_on_selection_world_is_refused() -> None:
    # Per-row array interventions are ill-defined under rejection selection: a loud, clear error
    # rather than a broadcasting crash deep in the substrate (regression from the eval harness).
    spec = worlds.get("admissions")
    with pytest.raises(SelectionInterventionError):
        build_substrate(spec).sample(200, seed=0, do={"talent": np.zeros(200)})


def test_selection_round_trips_through_serde() -> None:
    spec = worlds.get("admissions")
    restored = spec_from_json(spec_to_json(spec))
    assert restored.selection == spec.selection
