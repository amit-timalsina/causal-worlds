"""Built-in example worlds — ready-to-run specs, each with a derived ground-truth answer-key.

``coffee`` is the hero: a hidden confounder (``local_buzz`` -> footfall, overtime, sales) plus a
regime sign-flip (``price`` -> demand, inverted on ``weekend``) — the trap that defeats standard
observational discovery. ``ecommerce`` is an easy textbook control. ``braking`` is the nonlinear
showcase: stopping distance grows with **speed²**, a relationship a linear discoverer literally
cannot see. Variable names are deliberately self-explanatory so the rendered graph reads on its own.
All pass :func:`causal_worlds.schema.validate`.
"""

from causal_worlds.errors import CausalWorldsError
from causal_worlds.schema import (
    Claim,
    Mechanism,
    Role,
    Selection,
    Term,
    Transform,
    Variable,
    WorldSpec,
)


class UnknownWorldError(CausalWorldsError):
    """No built-in world is registered under the requested name."""


def _coffee() -> WorldSpec:
    """Hidden ``local_buzz`` confounds ``overtime ~ sales``; ``price`` flips sign on ``weekend``.

    Names are deliberately self-explanatory (this is the showcase world): ``local_buzz`` is the
    unobserved local activity that lifts footfall, staff overtime, AND sales together — the latent
    confounder a discovery method never sees; ``weekend`` is the regime that raises demand and
    *inverts* price sensitivity (on weekends a higher price no longer deters).
    """
    variables = (
        Variable("weekend", Role.DISTURBANCE),
        Variable("price", Role.CONTROLLABLE),
        Variable("local_buzz", Role.DISTURBANCE, hidden=True),
        Variable("footfall", Role.OBSERVABLE),
        Variable("overtime", Role.OBSERVABLE),
        Variable("demand", Role.OBSERVABLE),
        Variable("sales", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("footfall", (Term("local_buzz", 0.8),)),
        Mechanism("overtime", (Term("local_buzz", 0.8), Term("footfall", 0.3))),
        Mechanism(
            "demand",
            terms=(Term("price", -1.0), Term("footfall", 0.5), Term("weekend", 2.0)),
            regime="weekend",
            regime_terms=(Term("price", 1.0), Term("footfall", 0.5), Term("weekend", 2.0)),
        ),
        Mechanism("sales", (Term("demand", 1.0), Term("footfall", 0.4), Term("local_buzz", 0.6))),
    )
    return WorldSpec(variables=variables, mechanisms=mechanisms)


def _supply() -> WorldSpec:
    """A temporal supply operation: autoregressive lead time + inventory + a hidden confounder.

    Lags make it genuinely temporal: ``leadtime`` and ``inventory`` carry their own past (AR < 1,
    so stationary), orders arrive next step, and a long lead time depletes next-step inventory. A
    hidden ``logistics`` drives both ``leadtime`` and ``cost`` with no direct edge between them
    (the confounded pair). Grading this needs a time-series method (later); here it exercises the
    temporal substrate and the lagged answer-key.
    """
    variables = (
        Variable("order", Role.CONTROLLABLE),
        Variable("demand", Role.DISTURBANCE),
        Variable("logistics", Role.DISTURBANCE, hidden=True),
        Variable("leadtime", Role.OBSERVABLE),
        Variable("inventory", Role.OBSERVABLE),
        Variable("cost", Role.OBSERVABLE),
        Variable("stockout", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("leadtime", (Term("logistics", 0.8), Term("leadtime", 0.4, lag=1))),
        Mechanism("cost", (Term("logistics", 0.6), Term("order", 0.3))),
        Mechanism(
            "inventory",
            (
                Term("inventory", 0.5, lag=1),
                Term("order", 0.8, lag=1),
                Term("leadtime", -0.5, lag=1),
            ),
        ),
        Mechanism("stockout", (Term("inventory", -0.8), Term("demand", 0.6))),
    )
    return WorldSpec(variables=variables, mechanisms=mechanisms)


def _ecommerce() -> WorldSpec:
    """Textbook control: ad spend -> traffic -> sales; discounts -> sales. No hidden confounder."""
    variables = (
        Variable("ad", Role.CONTROLLABLE),
        Variable("discount", Role.CONTROLLABLE),
        Variable("traffic", Role.OBSERVABLE),
        Variable("sales", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("traffic", (Term("ad", 1.0),)),
        Mechanism("sales", (Term("traffic", 1.0), Term("discount", 0.8))),
    )
    return WorldSpec(variables=variables, mechanisms=mechanisms)


def _braking() -> WorldSpec:
    """Auto-emergency-braking physics: stopping distance grows with **speed²** (nonlinear).

    The showcase for additive-nonlinear mechanisms. ``braking_distance`` follows the kinematic
    ``v²`` law (``Term("speed", …, transform=SQUARE)``) — so on standardized, symmetric speed data
    its *linear* correlation with speed is ≈ 0, and a linear/PC discoverer drops the
    ``speed -> braking_distance`` edge even though the causal dependence is total. A ``do(speed)``
    intervention still moves braking distance strongly: the nonlinearity is real, only invisible to
    a method that assumes lines.

    It also keeps the classic trap: a hidden ``weather`` lowers both ``road_grip`` and
    ``visibility`` with no edge between them — the confounded pair. ``road_grip`` cuts braking.
    """
    variables = (
        Variable("weather", Role.DISTURBANCE, hidden=True),
        Variable("speed", Role.CONTROLLABLE),
        Variable("road_grip", Role.OBSERVABLE),
        Variable("visibility", Role.OBSERVABLE),
        Variable("braking_distance", Role.OBSERVABLE),
        Variable("stopping_distance", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("road_grip", (Term("weather", -0.8),)),
        Mechanism("visibility", (Term("weather", -0.7),)),
        Mechanism(
            "braking_distance",
            (Term("speed", 0.9, transform=Transform.SQUARE), Term("road_grip", -0.5)),
        ),
        Mechanism("stopping_distance", (Term("braking_distance", 1.0), Term("visibility", -0.3))),
    )
    return WorldSpec(variables=variables, mechanisms=mechanisms)


def _tobacco() -> WorldSpec:
    """Pearl's front-door flagship (§3.5.2): the world class only the ID algorithm can vouch for.

    ``habit`` (hidden) confounds smoking and cancer, so no backdoor adjustment set exists — yet
    the effect of smoking on cancer IS observationally identifiable through the unconfounded
    mediator ``tar`` (the front-door formula). ``backdoor_identifiability`` says False;
    ``is_effect_identifiable`` says True. The seed of the identifiable-only-by-front-door
    benchmark stratum (pearl-review F3).
    """
    variables = (
        Variable("habit", Role.DISTURBANCE, hidden=True),
        Variable("smoking", Role.CONTROLLABLE),
        Variable("tar", Role.OBSERVABLE),
        Variable("cancer", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("smoking", (Term("habit", 0.9),)),
        Mechanism("tar", (Term("smoking", 0.8),)),
        Mechanism("cancer", (Term("tar", 0.7), Term("habit", 1.1))),
    )
    return WorldSpec(variables=variables, mechanisms=mechanisms)


def _coupon() -> WorldSpec:
    """The instrumental-variable flagship: the third identification tier, past back- and front-door.

    A hidden ``brand_loyalty`` confounds ``price`` and ``spend`` (a loyal customer both tolerates
    a higher price and spends more), and there is **no mediator** between them — so this is a *bow*:
    ``backdoor_identifiability`` says False *and* ``is_effect_identifiable`` (the ID algorithm) also
    says False, as ``price``'s effect on ``spend`` is not identifiable from observation alone.

    But ``coupon_draw`` — a randomized coupon assignment — nudges the ``price`` a customer faces
    and reaches ``spend`` **only through** ``price`` (the exclusion restriction), independent of
    loyalty. That makes it a valid **instrument**: ``is_iv_identifiable`` says True, and on this
    linear world the effect is point-identified by ``cov(coupon_draw, spend)/cov(coupon_draw,
    price)``. The seed of the identifiable-only-by-instrument stratum (issue #34).
    """
    variables = (
        Variable("brand_loyalty", Role.DISTURBANCE, hidden=True),
        Variable("coupon_draw", Role.DISTURBANCE),
        Variable("price", Role.CONTROLLABLE),
        Variable("spend", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("price", (Term("coupon_draw", 0.8), Term("brand_loyalty", 0.7))),
        Mechanism("spend", (Term("price", 1.0), Term("brand_loyalty", 0.8))),
    )
    return WorldSpec(
        variables=variables, mechanisms=mechanisms, claim=Claim(cause="price", outcome="spend")
    )


def _admissions() -> WorldSpec:
    """Selection-bias flagship: the mirror of the confounding trap (collider bias, issue #35).

    ``talent`` and ``luck`` are independent — there is **no edge between them** — yet both raise an
    ``admit_score``. The world declares a **selection** on that score (admitted-only), so the
    *emitted* data conditions on the collider ``admit_score``, opening a spurious **negative**
    association between ``talent`` and ``luck`` (a low-talent admit must have been lucky). A method
    run on the selected data sees a ``talent``/``luck`` correlation that is **absent from the true
    structure**: :func:`~causal_worlds.schema.answer_key` has no such edge, and
    :func:`~causal_worlds.schema.selection_induced_pairs` flags the pair. Confounding punishes
    *failing to adjust*; selection punishes *conditioning on a collider*.
    """
    variables = (
        Variable("talent", Role.CONTROLLABLE),
        Variable("luck", Role.DISTURBANCE),
        Variable("admit_score", Role.OUTCOME),
    )
    mechanisms = (Mechanism("admit_score", (Term("talent", 1.0), Term("luck", 1.0))),)
    return WorldSpec(
        variables=variables,
        mechanisms=mechanisms,
        selection=Selection(variable="admit_score", keep_above=0.0),
    )


BUILTINS: dict[str, WorldSpec] = {
    "admissions": _admissions(),
    "braking": _braking(),
    "coffee": _coffee(),
    "coupon": _coupon(),
    "ecommerce": _ecommerce(),
    "tobacco": _tobacco(),
}
"""Cross-sectional built-ins — gradeable by the (contemporaneous) reference discoverer today."""

TEMPORAL: dict[str, WorldSpec] = {
    "supply": _supply(),
}
"""Temporal (lagged) built-ins — sampleable now; time-series grading lands in a later release."""

_ALL = {**BUILTINS, **TEMPORAL}


def names() -> list[str]:
    """The cross-sectional built-in world names, sorted (what the CLI grades/gates)."""
    return sorted(BUILTINS)


def temporal_names() -> list[str]:
    """The temporal built-in world names, sorted."""
    return sorted(TEMPORAL)


def get(name: str) -> WorldSpec:
    """Return a built-in world spec by name (cross-sectional or temporal).

    Args:
        name: A built-in world name (see :func:`names` and :func:`temporal_names`).

    Returns:
        The world spec.

    Raises:
        UnknownWorldError: No built-in world has that name.
    """
    try:
        return _ALL[name]
    except KeyError:
        available = ", ".join(sorted(_ALL))
        msg = f"unknown world {name!r}; available: {available}"
        raise UnknownWorldError(msg) from None
