"""Tests for the ATE contrast — E[Y|do(t=high)] - E[Y|do(t=low)] vs simulated truth (F9)."""

import dataclasses

import pytest

from causal_worlds import worlds
from causal_worlds.bench import (
    AteGrade,
    AteQuery,
    EffectQuery,
    MissingClaimError,
    ObservationalMeanPredictor,
    grade_ate,
    true_ate,
)
from causal_worlds.protocols import Substrate
from causal_worlds.schema import Claim

# ecommerce: ad -> traffic -> sales is 1.0 * 1.0, so the unit ATE of ad on sales is exactly 1.0.
_ECOMMERCE_ATE = AteQuery(treatment="ad", outcome="sales")


class _AnalyticOracle:
    """Test-only rung-2 ceiling for ecommerce: the do-effect is the path product (see F9 test)."""

    def effect(self, substrate: Substrate, query: EffectQuery, *, seed: int) -> float:  # noqa: ARG002
        return query.value * (1.0 if query.lever == "ad" else 0.8)


def test_true_ate_recovers_the_path_product() -> None:
    spec = worlds.get("ecommerce")  # linear, no regimes: ATE(ad -> sales) = 1.0 exactly
    ate = true_ate(spec, query=_ECOMMERCE_ATE, seed=0)
    assert ate == pytest.approx(1.0, abs=0.05)  # up to Monte-Carlo error on the two truth samples


def test_analytic_oracle_beats_the_observational_floor() -> None:
    spec = worlds.get("ecommerce")
    grade = grade_ate(spec, _AnalyticOracle(), query=_ECOMMERCE_ATE, seed=0)
    assert isinstance(grade, AteGrade)
    assert grade.true_ate == pytest.approx(1.0, abs=0.05)
    assert grade.abs_error < 0.05  # the oracle knows the effect
    assert grade.baseline_abs_error > 0.5  # correlation "sees no effect": its ATE is ~0
    assert grade.abs_error < grade.baseline_abs_error


def test_observational_floor_scores_exactly_its_baseline() -> None:
    spec = worlds.get("ecommerce")
    grade = grade_ate(spec, ObservationalMeanPredictor(), query=_ECOMMERCE_ATE, seed=0)
    assert grade.abs_error == pytest.approx(grade.baseline_abs_error)


def test_query_defaults_from_the_declared_claim() -> None:
    spec = dataclasses.replace(worlds.get("ecommerce"), claim=Claim(cause="ad", outcome="sales"))
    defaulted = true_ate(spec, seed=0)
    explicit = true_ate(spec, query=_ECOMMERCE_ATE, seed=0)
    assert defaulted == pytest.approx(explicit)


def test_missing_claim_is_a_loud_error() -> None:
    spec = worlds.get("ecommerce")  # no claim declared
    with pytest.raises(MissingClaimError):
        true_ate(spec, seed=0)
