"""Tests for rung-3 grading — counterfactual replay scored against the exact posterior (F8)."""

import pytest

from causal_worlds import worlds
from causal_worlds.bench import (
    CounterfactualGrade,
    PersistencePredictor,
    counterfactual_queries,
    grade_counterfactual,
)
from causal_worlds.posterior import CounterfactualQuery, PosteriorError, posterior_counterfactual
from causal_worlds.schema import WorldSpec


class _Oracle:
    """A cheating reference: answers with the true posterior (test-only ceiling)."""

    def __init__(self, spec: WorldSpec) -> None:
        self._spec = spec

    def replay(self, substrate: object, query: CounterfactualQuery, *, seed: int) -> dict:  # noqa: ARG002
        return posterior_counterfactual(self._spec, query).means


def test_queries_cover_observed_variables_and_cycle_the_lever() -> None:
    spec = worlds.get("coffee")
    observed = {v.name for v in spec.variables if not v.hidden}
    queries = counterfactual_queries(spec, n=6, seed=3)
    assert len(queries) == 6
    for query in queries:
        assert set(query.evidence) == observed
        assert set(query.do) == {"price"}  # the observed lever
    assert {q.do["price"] for q in queries} == {-1.5, 0.0, 1.5}


def test_oracle_scores_zero_and_beats_the_persistence_floor() -> None:
    spec = worlds.get("coffee")
    grade = grade_counterfactual(spec, _Oracle(spec), n_queries=6, seed=0)
    assert isinstance(grade, CounterfactualGrade)
    assert grade.mae == pytest.approx(0.0, abs=1e-9)
    assert grade.baseline_mae > 0.0  # "nothing changes" is measurably wrong under do()
    assert grade.n_queries == 6


def test_persistence_predictor_scores_exactly_its_baseline() -> None:
    spec = worlds.get("coffee")
    grade = grade_counterfactual(spec, PersistencePredictor(), n_queries=6, seed=0)
    assert grade.mae == pytest.approx(grade.baseline_mae)


def test_nonlinear_world_is_refused() -> None:
    with pytest.raises(PosteriorError):
        grade_counterfactual(worlds.get("braking"), PersistencePredictor(), n_queries=3, seed=0)


def test_temporal_world_is_refused() -> None:
    with pytest.raises(PosteriorError):
        grade_counterfactual(worlds.get("supply"), PersistencePredictor(), n_queries=3, seed=0)
