"""The SCM substrate: compile a validated :class:`WorldSpec` into a deterministic executable world.

Sampling is the functional core — pure and seeded, so ``(spec, n, seed, do)`` is reproducible.
Hidden variables drive the data but are not emitted. A variable used as a mechanism ``regime`` is
sampled as a binary {0, 1} switch; other roots are standard normal; the rest follow their mechanism.

Two sampling regimes, chosen by whether any term carries a lag:

* **Cross-sectional** (all lags 0) — rows are i.i.d.; computed vectorized in topological order.
* **Temporal** (some lag >= 1) — rows are timesteps; each is computed from the current step's lag-0
  parents and earlier steps' lagged parents, with a burn-in discarded so the series settles.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from causal_worlds.errors import CausalWorldsError
from causal_worlds.schema import Mechanism, Term, WorldSpec, intervenable, validate

type FloatArray = NDArray[np.float64]

_ROOT_SCALE = 1.0  # an exogenous root (no mechanism, not a regime switch) ~ N(0, 1)
_REGIME_ON = 0.5  # a regime switch variable is "on" where its value exceeds this
_BURN_IN = 200  # temporal: discard this many leading steps so the series settles
_STD_EPS = 1e-9  # columns below this std are left as-is (avoid divide-by-zero)
_FREEZE_N = 20_000  # reference rows used to freeze the standardization constants (issue #21)
_FREEZE_N_TEMPORAL = 2_000  # reference steps for the temporal constants
_FREEZE_SEED = 20_260_703  # internal seed for the reference run (independent of user seeds)
_MAX_BINARY = 2  # columns with <= this many unique values are left as-is (regimes/switches)
_SELECT_OVERSAMPLE = 4  # rejection-sampling pool = this * n (≈50% keep ⇒ usually one batch)
_SELECT_MAX_BATCHES = 50  # give up past this (a selection keeping < ~0.5% of rows is infeasible)


def _affine_of(column: FloatArray) -> tuple[float, float]:
    """The frozen (mean, std) for a column — (0, 0) means "leave untouched" (binary/constant)."""
    if len(np.unique(column)) <= _MAX_BINARY:
        return (0.0, 0.0)
    std = float(column.std())
    if std < _STD_EPS:
        return (0.0, 0.0)
    return (float(column.mean()), std)


def _apply_affine(column: FloatArray, affine: tuple[float, float]) -> FloatArray:
    """Apply a frozen standardization; the (0, 0) sentinel leaves the column untouched."""
    mean, std = affine
    if std == 0.0:
        return column
    out: FloatArray = (column - mean) / std
    return out


def _as_column(value: float | FloatArray, n: int) -> FloatArray:
    """A do() value as a length-n column: an array is used as-is, a scalar is broadcast."""
    if isinstance(value, np.ndarray):
        arr: FloatArray = value.astype(np.float64)
        return arr
    full: FloatArray = np.full(n, float(value), dtype=np.float64)
    return full


@dataclass(frozen=True, slots=True)
class Sample:
    """One sampled environment: the observed data plus which variables were intervened on."""

    variables: tuple[str, ...]
    data: FloatArray
    intervened: frozenset[str]


def _contemporaneous(mechanism: Mechanism) -> set[str]:
    """Parents read at the current timestep: lag-0 terms plus the regime switch (set the order)."""
    parents = {term.parent for term in mechanism.terms if term.lag == 0}
    parents |= {term.parent for term in (mechanism.regime_terms or ()) if term.lag == 0}
    if mechanism.regime is not None:
        parents.add(mechanism.regime)
    return parents


def _topological_order(spec: WorldSpec) -> list[str]:
    """Variable names ordered contemporaneous-parents-before-children (DFS post-order)."""
    parents_of: dict[str, set[str]] = {variable.name: set() for variable in spec.variables}
    for mechanism in spec.mechanisms:
        parents_of[mechanism.target] |= _contemporaneous(mechanism)

    order: list[str] = []
    visited: set[str] = set()

    def visit(node: str) -> None:
        """Depth-first post-order visit (parents appended before the node)."""
        if node in visited:
            return
        visited.add(node)
        for parent in parents_of[node]:
            visit(parent)
        order.append(node)

    for variable in spec.variables:
        visit(variable.name)
    return order


def _max_lag(spec: WorldSpec) -> int:
    """The largest lag anywhere in the spec (0 means the world is purely cross-sectional)."""
    lags = [
        term.lag
        for mechanism in spec.mechanisms
        for term in (*mechanism.terms, *(mechanism.regime_terms or ()))
    ]
    return max(lags, default=0)


class NonIntervenableError(CausalWorldsError):
    """``do()`` on an identity target: there is no mechanism to replace (Pearl §3.2; F4)."""


class InfeasibleSelectionError(CausalWorldsError):
    """A declared selection is so extreme that ``n`` passing rows could not be collected."""


class SelectionInterventionError(CausalWorldsError):
    """A per-row array ``do()`` was requested on a selection world — an ill-defined combination."""


class ScmSubstrate:
    """A deterministic SCM world compiled from a *validated* :class:`WorldSpec`."""

    def __init__(self, spec: WorldSpec, *, standardize: bool = True) -> None:
        """Compile a validated spec. ``standardize`` standardizes emitted variables (the default).

        Cross-sectional worlds use **internal standardization (iSCM, Ormaniec et al. 2024)**: each
        continuous variable is z-scored *as it is generated*, in topological order, so children read
        unit-variance parents and neither marginal variance nor predictability (R^2) can compound
        along the causal order. This removes *both* the varsortability and the scale-invariant
        R^2-sortability giveaways that mere post-hoc standardization cannot. Temporal worlds, where
        per-step standardization is ill-defined, fall back to post-hoc column z-scoring. Regime
        switches stay {0, 1}; standardization is affine per column, preserving the CI relationships
        the interventional-CI grader relies on.
        """
        self._order = _topological_order(spec)
        self._mechanisms = {mechanism.target: mechanism for mechanism in spec.mechanisms}
        self._regime_vars = {m.regime for m in spec.mechanisms if m.regime is not None}
        self._root_families = {v.name: v.noise_family for v in spec.variables}
        self._observed = tuple(v.name for v in spec.variables if not v.hidden)
        self._intervenable = intervenable(spec)
        self._max_lag = _max_lag(spec)
        self._standardize = standardize
        self._selection = (
            spec.selection
        )  # sample-selection bias (emission filter); None if unbiased
        # Frozen standardization constants (issue #21): per-BATCH z-scoring re-centres every
        # sample call, silently erasing across-batch do() contrasts. Freezing the constants from
        # one reference observational run keeps the iSCM anti-leakage property (children read
        # unit-scale parents) while making standardization a FIXED affine map — so interventional
        # shifts survive, merely rescaled by 1/std(target).
        self._affine: dict[str, tuple[float, float]] = {}
        self._temporal_affine: list[tuple[float, float]] = []
        if standardize:
            if self._max_lag == 0:
                self._freeze_cross_sectional()
            else:
                self._freeze_temporal()

    @property
    def variables(self) -> tuple[str, ...]:
        """The observed variable names, in the column order of sampled data."""
        return self._observed

    @property
    def intervenable(self) -> frozenset[str]:
        """The variables ``do()`` is well-posed on — observed minus identity targets (F4)."""
        return self._intervenable

    def sample(
        self, n: int, *, seed: int, do: Mapping[str, float | FloatArray] | None = None
    ) -> Sample:
        """Sample ``n`` rows; ``do`` fixes variables to constants or per-row arrays."""
        rng = np.random.default_rng(seed)
        forced: dict[str, float | FloatArray] = dict(do) if do else {}
        blocked = set(forced) - self._intervenable
        if blocked:
            msg = (
                f"do() on non-intervenable variable(s) {sorted(blocked)}: an identity has no "
                "mechanism to replace (Pearl §3.2; pearl-review F4)"
            )
            raise NonIntervenableError(msg)
        if self._max_lag == 0:
            data = (
                self._sample_cross_sectional(n, forced, rng)  # iSCM applied in-loop
                if self._selection is None
                else self._sample_selected(n, forced, rng)  # emission filtered (selection bias)
            )
        else:
            data = self._sample_temporal(n, forced, rng)
            if self._standardize:  # frozen constants (#21): do() contrasts survive across batches
                data = np.column_stack(
                    [
                        _apply_affine(data[:, j], self._temporal_affine[j])
                        for j in range(data.shape[1])
                    ]
                )
        return Sample(variables=self._observed, data=data, intervened=frozenset(forced))

    def _freeze_cross_sectional(self) -> None:
        """One reference observational run; record each variable's iSCM (mean, std)."""
        rng = np.random.default_rng(_FREEZE_SEED)
        values: dict[str, FloatArray] = {}
        for name in self._order:
            if name in self._mechanisms:
                column = self._apply(self._mechanisms[name], values, _FREEZE_N, rng)
            else:
                column = self._sample_root(name, _FREEZE_N, rng)
            self._affine[name] = _affine_of(column)
            values[name] = _apply_affine(column, self._affine[name])

    def _freeze_temporal(self) -> None:
        """One reference observational rollout; record each observed column's (mean, std)."""
        rng = np.random.default_rng(_FREEZE_SEED)
        data = self._sample_temporal(_FREEZE_N_TEMPORAL, {}, rng)
        self._temporal_affine = [_affine_of(data[:, j]) for j in range(data.shape[1])]

    # -- cross-sectional (i.i.d. rows) -------------------------------------------------------------

    def _sample_cross_sectional(
        self, n: int, forced: dict[str, float | FloatArray], rng: np.random.Generator
    ) -> FloatArray:
        """Vectorized i.i.d. sampling (every term is lag-0), with iSCM standardization in-loop.

        Standardizing each continuous variable in topological order *before* its children read it is
        what makes the world iSCM: variance and R^2 cannot accumulate along the causal order. Forced
        (``do``) variables are left exactly as the intervention set them.
        """
        values: dict[str, FloatArray] = {}
        for name in self._order:
            if name in forced:
                values[name] = _as_column(forced[name], n)
                continue
            if name in self._mechanisms:
                column = self._apply(self._mechanisms[name], values, n, rng)
            else:
                column = self._sample_root(name, n, rng)
            values[name] = (
                _apply_affine(column, self._affine[name]) if self._standardize else column
            )
        data: FloatArray = np.column_stack([values[name] for name in self._observed])
        return data

    def _sample_selected(
        self, n: int, forced: dict[str, float | FloatArray], rng: np.random.Generator
    ) -> FloatArray:
        """Rejection-sample ``n`` emitted rows passing the declared selection (bias by design).

        The SCM is untouched; rows are drawn as usual and only those with the selection variable
        above its threshold are kept — the exact meaning of sample-selection bias. Each batch reuses
        the advancing ``rng``, so the result is deterministic in the caller's seed.
        """
        selection = self._selection
        if selection is None:  # pragma: no cover — sample() only routes here when selection is set
            msg = "internal: _sample_selected called without a declared selection"
            raise InfeasibleSelectionError(msg)
        if any(isinstance(value, np.ndarray) for value in forced.values()):
            msg = (
                "per-row array do() does not compose with sample-selection: rejection sampling "
                "drops rows, so which entry of the do-array maps to a surviving row is undefined. "
                "Use a scalar do() on a selection world, or drop the selection to sample per-row."
            )
            raise SelectionInterventionError(msg)
        column = self._observed.index(selection.variable)
        kept: list[FloatArray] = []
        collected = 0
        for _ in range(_SELECT_MAX_BATCHES):
            batch = self._sample_cross_sectional(n * _SELECT_OVERSAMPLE, forced, rng)
            passing = batch[batch[:, column] > selection.keep_above]
            if passing.shape[0]:
                kept.append(passing)
                collected += passing.shape[0]
            if collected >= n:
                return np.vstack(kept)[:n]
        msg = (
            f"selection {selection.variable!r} > {selection.keep_above} kept too few rows "
            f"({collected} of {n} needed after {_SELECT_MAX_BATCHES} batches); loosen the threshold"
        )
        raise InfeasibleSelectionError(msg)

    def _sample_root(self, name: str, n: int, rng: np.random.Generator) -> FloatArray:
        """A variable with no mechanism: a binary switch if it's a regime, else its family(0, 1)."""
        if name in self._regime_vars:
            out: FloatArray = rng.integers(0, 2, n).astype(np.float64)
            return out
        noise: FloatArray = self._root_families[name].draw(rng, _ROOT_SCALE, n)
        return noise

    def _apply(
        self,
        mechanism: Mechanism,
        values: dict[str, FloatArray],
        n: int,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Evaluate a mechanism: (regime-switched) additive combo of parents plus Gaussian noise."""
        out: FloatArray = self._combine(mechanism.terms, values, n)
        if mechanism.regime is not None and mechanism.regime_terms is not None:
            switched = self._combine(mechanism.regime_terms, values, n)
            on = values[mechanism.regime] > _REGIME_ON
            out = np.where(on, switched, out)
        out = out + mechanism.noise_family.draw(rng, mechanism.noise_scale, n)
        return out

    @staticmethod
    def _combine(terms: tuple[Term, ...], values: dict[str, FloatArray], n: int) -> FloatArray:
        """Sum ``coeff · transform(parent)`` over the terms (lag-0 only path).

        With identity transforms this is the linear combination; a non-identity transform makes the
        term additive-nonlinear.
        """
        acc: FloatArray = np.zeros(n, dtype=np.float64)
        for term in terms:
            acc = acc + term.coeff * term.transform.apply(values[term.parent])
        return acc

    # -- temporal (rows are timesteps) -------------------------------------------------------------

    def _sample_temporal(
        self, n: int, forced: dict[str, float | FloatArray], rng: np.random.Generator
    ) -> FloatArray:
        """Sequential sampling with a burn-in; lagged terms read earlier timesteps from history."""
        total = n + _BURN_IN
        forced_cols = {name: self._forced_column(value, n) for name, value in forced.items()}
        history: dict[str, FloatArray] = {v: np.zeros(total, dtype=np.float64) for v in self._order}
        for t in range(total):
            for name in self._order:
                if name in forced_cols:
                    history[name][t] = forced_cols[name][t]
                elif name in self._mechanisms:
                    history[name][t] = self._step(self._mechanisms[name], history, t, rng)
                else:
                    history[name][t] = self._root_step(name, rng)
        data: FloatArray = np.column_stack([history[name][_BURN_IN:] for name in self._observed])
        return data

    @staticmethod
    def _forced_column(value: float | FloatArray, n: int) -> FloatArray:
        """A do() column over burn-in + n steps; arrays are front-padded with their first value."""
        if isinstance(value, np.ndarray):
            return np.concatenate([np.full(_BURN_IN, value[0], dtype=np.float64), value])
        return np.full(_BURN_IN + n, float(value), dtype=np.float64)

    def _root_step(self, name: str, rng: np.random.Generator) -> float:
        """One timestep of an exogenous root: binary if a regime switch, else standard normal."""
        if name in self._regime_vars:
            return float(rng.integers(0, 2))
        return self._root_families[name].draw_one(rng, _ROOT_SCALE)

    def _step(
        self, mechanism: Mechanism, history: dict[str, FloatArray], t: int, rng: np.random.Generator
    ) -> float:
        """One timestep of a mechanism: regime-switched lagged additive combo + Gaussian noise."""
        out = self._combine_at(mechanism.terms, history, t)
        regime, regime_terms = mechanism.regime, mechanism.regime_terms
        if regime is not None and regime_terms is not None and history[regime][t] > _REGIME_ON:
            out = self._combine_at(regime_terms, history, t)
        return out + mechanism.noise_family.draw_one(rng, mechanism.noise_scale)

    @staticmethod
    def _combine_at(terms: tuple[Term, ...], history: dict[str, FloatArray], t: int) -> float:
        """Sum ``coeff · transform(parent[t - lag])`` over the terms; reads before t=0 are 0."""
        acc = 0.0
        for term in terms:
            past = t - term.lag
            if past >= 0:
                acc += term.coeff * float(term.transform.apply(float(history[term.parent][past])))
        return acc


def build_substrate(spec: WorldSpec, *, standardize: bool = True) -> ScmSubstrate:
    """Validate a spec and compile it into an executable substrate (the Factory).

    ``standardize`` (default) standardizes emitted variables — iSCM in-loop for cross-sectional
    worlds, post-hoc for temporal — to remove the varsortability and R^2-sortability giveaways.
    """
    validate(spec)
    return ScmSubstrate(spec, standardize=standardize)
