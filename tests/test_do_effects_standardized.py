"""Regression tests for #21 and #22 — do-effects under standardization, per-regime effects."""

import pytest

from causal_worlds import build_substrate, worlds
from causal_worlds.control import (
    default_objective,
    lever_effects,
    regime_dependent_edges,
    regime_lever_effects,
)


def _do_contrast(spec, a: str, b: str, *, standardize: bool) -> float:
    substrate = build_substrate(spec, standardize=standardize)
    idx = {n: i for i, n in enumerate(substrate.variables)}
    hi = substrate.sample(20_000, seed=1, do={a: 1.0}).data[:, idx[b]].mean()
    lo = substrate.sample(20_000, seed=1, do={a: 0.0}).data[:, idx[b]].mean()
    return float(hi - lo)


def test_issue_21_do_contrasts_survive_default_standardization() -> None:
    # The exact repro from issue #21: with per-batch z-scoring these were 0.0.
    spec = worlds.get("coffee")
    raw = _do_contrast(spec, "demand", "sales", standardize=False)
    std = _do_contrast(spec, "demand", "sales", standardize=True)
    assert raw == pytest.approx(1.0, abs=0.05)  # declared coefficient
    assert std > 0.3  # nonzero, same sign — rescaled by the frozen std of `sales`
    assert _do_contrast(spec, "footfall", "sales", standardize=True) > 0.2


def test_issue_21_temporal_do_contrasts_survive_too() -> None:
    spec = worlds.get("supply")  # order -> (lag) -> inventory: raise order, inventory rises
    substrate = build_substrate(spec, standardize=True)
    idx = {n: i for i, n in enumerate(substrate.variables)}
    hi = substrate.sample(3_000, seed=2, do={"order": 1.5}).data[:, idx["inventory"]].mean()
    lo = substrate.sample(3_000, seed=2, do={"order": -1.5}).data[:, idx["inventory"]].mean()
    assert hi - lo > 0.5


def test_issue_21_standardization_is_still_a_fixed_map() -> None:
    # observational data stays ~unit-scale, and the same seed reproduces exactly (frozen affine)
    spec = worlds.get("coffee")
    substrate = build_substrate(spec, standardize=True)
    a = substrate.sample(5_000, seed=3).data
    b = substrate.sample(5_000, seed=3).data
    assert (a == b).all()
    assert abs(float(a.mean())) < 0.15
    stds = a.std(axis=0)
    assert (stds[stds > 0.1] < 2.0).all()  # continuous columns near unit scale


def test_issue_22_per_regime_effects_expose_the_sign_flip() -> None:
    spec = worlds.get("coffee")  # price -> demand flips sign on the weekend regime
    objective = default_objective(spec)
    per_regime = regime_lever_effects(spec, objective)
    assert set(per_regime) == {"baseline", "weekend"}
    weekday = per_regime["baseline"]["price"]
    weekend = per_regime["weekend"]["price"]
    assert weekday < 0 < weekend  # the conditional story the aggregate hides
    aggregate = lever_effects(spec, objective)["price"]
    assert abs(aggregate) < min(abs(weekday), abs(weekend))  # netting toward zero


def test_issue_22_regime_dependent_edges_are_reported() -> None:
    spec = worlds.get("coffee")
    edges = regime_dependent_edges(spec)
    assert ("price", "demand") in edges
    assert ("demand", "sales") not in edges  # not regime-modulated
    assert regime_dependent_edges(worlds.get("ecommerce")) == frozenset()
