"""Tests for noise families (Axis B) — additive stays the red line; the family is the knob."""

import numpy as np
import pytest

from causal_worlds.counterfactual import abduct, predict
from causal_worlds.posterior import CounterfactualQuery, PosteriorError, posterior_counterfactual
from causal_worlds.project import eliminate_hidden_mediators
from causal_worlds.sample import build_substrate
from causal_worlds.schema import Mechanism, NoiseFamily, Role, Term, Variable, validate
from causal_worlds.schema import WorldSpec as Spec
from causal_worlds.serde import spec_from_json, spec_to_json

_N = 40_000
_UNIFORM_BOUND = float(np.sqrt(3.0))


def _root_spec(family: NoiseFamily) -> Spec:
    return Spec(
        variables=(
            Variable("lever", Role.CONTROLLABLE, noise_family=family),
            Variable("kpi", Role.OUTCOME),
        ),
        mechanisms=(Mechanism("kpi", (Term("lever", 1.0),)),),
    )


def _column(spec: Spec, name: str) -> np.ndarray:
    substrate = build_substrate(spec, standardize=False)
    sample = substrate.sample(_N, seed=5)
    return sample.data[:, sample.variables.index(name)]


@pytest.mark.parametrize("family", list(NoiseFamily))
def test_every_family_is_variance_matched(family: NoiseFamily) -> None:
    # noise_scale must always mean "std", whatever the family — T3's covariance math relies on it.
    column = _column(_root_spec(family), "lever")
    assert float(column.std()) == pytest.approx(1.0, abs=0.02)
    assert float(column.mean()) == pytest.approx(0.0, abs=0.02)


def test_laplace_is_heavy_tailed_and_uniform_is_bounded() -> None:
    def excess_kurtosis(column: np.ndarray) -> float:
        centered = column - column.mean()
        return float((centered**4).mean() / (centered**2).mean() ** 2 - 3.0)

    laplace = _column(_root_spec(NoiseFamily.LAPLACE), "lever")
    uniform = _column(_root_spec(NoiseFamily.UNIFORM), "lever")
    assert excess_kurtosis(laplace) > 1.5  # Laplace: +3 in population
    assert excess_kurtosis(uniform) < -0.8  # Uniform: -1.2 in population
    assert float(np.abs(uniform).max()) <= _UNIFORM_BOUND + 1e-9


def test_abduction_stays_exact_under_any_family() -> None:
    # Additivity, not Gaussianity, is what makes rung-3 exact: noise = factual - f(parents).
    spec = Spec(
        variables=(
            Variable("lever", Role.CONTROLLABLE, noise_family=NoiseFamily.LAPLACE),
            Variable("kpi", Role.OUTCOME),
        ),
        mechanisms=(Mechanism("kpi", (Term("lever", 1.3),), noise_family=NoiseFamily.UNIFORM),),
    )
    factual = predict(spec, {"lever": 0.8, "kpi": 0.4}, {})
    assert abduct(spec, factual) == pytest.approx({"lever": 0.8, "kpi": 0.4})


def test_posterior_refuses_non_gaussian_worlds() -> None:
    spec = _root_spec(NoiseFamily.LAPLACE)
    evidence = predict(spec, {"lever": 0.5, "kpi": 0.1}, {})
    with pytest.raises(PosteriorError):
        posterior_counterfactual(spec, CounterfactualQuery(evidence=evidence, do={"lever": 1.0}))


def test_serde_roundtrip_and_gaussian_default_compat() -> None:
    spec = Spec(
        variables=(
            Variable("lever", Role.CONTROLLABLE, noise_family=NoiseFamily.UNIFORM),
            Variable("kpi", Role.OUTCOME),
        ),
        mechanisms=(Mechanism("kpi", (Term("lever", 1.0),), noise_family=NoiseFamily.LAPLACE),),
    )
    assert spec_from_json(spec_to_json(spec)) == spec
    # a pre-0.40 payload with no noise_family fields must parse as all-Gaussian
    legacy = """{"variables": [{"name": "lever", "role": "controllable", "hidden": false},
                 {"name": "kpi", "role": "outcome", "hidden": false}],
                 "mechanisms": [{"target": "kpi", "terms": [{"parent": "lever", "coeff": 1.0}]}]}"""
    parsed = spec_from_json(legacy)
    assert parsed.variables[0].noise_family is NoiseFamily.GAUSSIAN
    assert parsed.mechanisms[0].noise_family is NoiseFamily.GAUSSIAN


def test_elimination_carries_the_mediator_family_to_the_noise_root() -> None:
    spec = Spec(
        variables=(
            Variable("ad", Role.CONTROLLABLE),
            Variable("buzz", Role.DISTURBANCE, hidden=True),
            Variable("traffic", Role.OBSERVABLE),
            Variable("sales", Role.OUTCOME),
        ),
        mechanisms=(
            Mechanism("buzz", (Term("ad", 0.9),), noise_family=NoiseFamily.LAPLACE),
            Mechanism("traffic", (Term("buzz", 1.2),)),
            Mechanism("sales", (Term("buzz", 0.7),)),
        ),
    )
    repaired = eliminate_hidden_mediators(spec)
    validate(repaired)
    (root,) = (v for v in repaired.variables if v.name == "buzz_noise")
    assert root.noise_family is NoiseFamily.LAPLACE


def test_sampling_is_deterministic_per_seed() -> None:
    spec = _root_spec(NoiseFamily.LAPLACE)
    substrate = build_substrate(spec, standardize=False)
    a = substrate.sample(100, seed=9).data
    b = substrate.sample(100, seed=9).data
    assert np.array_equal(a, b)
