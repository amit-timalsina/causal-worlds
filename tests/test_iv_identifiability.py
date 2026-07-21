"""Tests for instrumental-variable identifiability — the third identification tier (#34)."""

import numpy as np
import pytest

from causal_worlds import worlds
from causal_worlds.control import (
    IvIdentifiability,
    TemporalBackdoorError,
    backdoor_identifiability,
    control_substrate,
    default_objective,
    is_iv_identifiable,
)
from causal_worlds.identify import is_effect_identifiable


def test_coupon_world_is_identified_by_its_instrument() -> None:
    spec = worlds.get("coupon")
    verdict = is_iv_identifiable(spec, treatment="price", outcome="spend")
    assert isinstance(verdict, IvIdentifiability)
    assert verdict.identifiable
    assert verdict.instrument == "coupon_draw"


def test_coupon_is_the_third_tier_backdoor_no_id_no_iv_yes() -> None:
    # The money property: a bow is non-identifiable by BOTH backdoor and the ID algorithm,
    # yet an instrument identifies it.
    spec = worlds.get("coupon")
    backdoor = backdoor_identifiability(spec, default_objective(spec))
    assert not backdoor["price"].identifiable  # hidden confounder, no adjustment set
    assert not is_effect_identifiable(spec, "price", "spend")  # a bow: not observationally ID
    assert is_iv_identifiable(spec, treatment="price", outcome="spend").identifiable


def test_the_instrument_actually_recovers_the_effect() -> None:
    # Measured, not asserted: the Wald ratio cov(Z,Y)/cov(Z,X) equals the true price->spend
    # coefficient (1.0) on the linear substrate.
    spec = worlds.get("coupon")
    sample = control_substrate(spec).sample(40_000, seed=0)
    col = {name: i for i, name in enumerate(sample.variables)}
    z = sample.data[:, col["coupon_draw"]]
    price = sample.data[:, col["price"]]
    spend = sample.data[:, col["spend"]]
    wald = np.cov(z, spend)[0, 1] / np.cov(z, price)[0, 1]
    assert wald == pytest.approx(1.0, abs=0.05)


def test_frontdoor_world_has_no_instrument() -> None:
    # tobacco is identifiable by the front door, but its mediator is not a valid instrument
    # (cutting smoking's out-edges leaves tar -> cancer, so exclusion fails).
    spec = worlds.get("tobacco")
    verdict = is_iv_identifiable(spec, treatment="smoking", outcome="cancer")
    assert not verdict.identifiable
    assert verdict.instrument is None


def test_unobserved_variable_is_a_loud_error() -> None:
    spec = worlds.get("coupon")
    with pytest.raises(ValueError, match="observed"):
        is_iv_identifiable(spec, treatment="brand_loyalty", outcome="spend")  # hidden


def test_temporal_spec_is_refused() -> None:
    spec = worlds.get("supply")  # lagged
    with pytest.raises(TemporalBackdoorError):
        is_iv_identifiable(spec, treatment="order", outcome="stockout")
