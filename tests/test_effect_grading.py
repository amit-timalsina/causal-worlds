"""Tests for rung-2 effect grading — E[target | do(lever)] vs simulated truth (F9)."""

import pytest

from causal_worlds import worlds
from causal_worlds.bench import (
    EffectGrade,
    EffectQuery,
    ObservationalMeanPredictor,
    effect_queries,
    grade_effects,
)
from causal_worlds.protocols import Substrate


class _AnalyticOracle:
    """Test-only ceiling for the ecommerce world: the do-effect is the path product.

    ad -> traffic -> sales is 1.0 * 1.0; discount -> sales is 0.8 (worlds._ecommerce).
    """

    def effect(self, substrate: Substrate, query: EffectQuery, *, seed: int) -> float:  # noqa: ARG002
        return query.value * (1.0 if query.lever == "ad" else 0.8)


def test_queries_cover_lever_by_outcome_by_grid() -> None:
    spec = worlds.get("coffee")  # one observed lever (price), one outcome (sales)
    queries = effect_queries(spec)
    assert {(q.lever, q.target) for q in queries} == {("price", "sales")}
    assert sorted(q.value for q in queries) == [-1.5, 0.0, 1.5]


def test_analytic_oracle_beats_the_observational_floor() -> None:
    spec = worlds.get("ecommerce")  # linear, no regimes: the do-effect is exactly the path product
    grade = grade_effects(spec, _AnalyticOracle(), seed=0)
    assert isinstance(grade, EffectGrade)
    assert grade.mae < 0.05  # analytic truth up to Monte-Carlo error on the truth estimate
    assert grade.baseline_mae > 0.5  # "no causal knowledge" is badly wrong when the lever matters
    assert grade.mae < grade.baseline_mae


def test_observational_floor_scores_exactly_its_baseline() -> None:
    spec = worlds.get("ecommerce")
    grade = grade_effects(spec, ObservationalMeanPredictor(), seed=0)
    assert grade.mae == pytest.approx(grade.baseline_mae)


def test_nonlinear_world_is_graded_by_simulation() -> None:
    # Unlike rung-3 (exact posterior, linear-only), effect truth is simulated — nonlinear works.
    spec = worlds.get("braking")
    grade = grade_effects(spec, ObservationalMeanPredictor(), seed=0)
    assert grade.n_queries == len(effect_queries(spec))
    assert grade.mae == pytest.approx(grade.baseline_mae)
