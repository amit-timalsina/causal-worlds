"""Repair F1-corrupted bundles by exact hidden-mediator elimination (docs/pearl-review.md, F1).

For every committed bundle whose spec contains a non-root hidden variable (a hidden mediator —
found by ``audit.py``), rewrite the spec with
:func:`causal_worlds.project.eliminate_hidden_mediators`, verify the rewrite is **pathwise
identical** (same exogenous draw → identical observed values, with and without ``do``), re-derive
the answer-key, re-grade the reference discoverer against the corrected key, and update the bundle
in place. ``data.npz`` is untouched: pathwise identity means the existing data is a valid sample
of the repaired spec.

The manifest gains a ``repair`` block recording what was eliminated, the verification bound, the
re-grade, and the honest caveat that the pre-repair ``grade``/``difficulty`` were measured against
the corrupted key.

Run: ``uv run python evals/f1a-audit/repair.py`` (idempotent: already-repaired bundles are skipped
because their specs pass the hidden-root rule).
"""

import json
import pathlib
import sys

import numpy as np

from causal_worlds.admission import check_faithfulness, is_nontrivial
from causal_worlds.artifact import _answer_key_json  # noqa: PLC2701  (one-off maintenance script)
from causal_worlds.bench import grade_spec
from causal_worlds.counterfactual import _draw_noise, predict  # noqa: PLC2701
from causal_worlds.project import eliminate_hidden_mediators
from causal_worlds.schema import Role, WorldSpec, validate
from causal_worlds.serde import spec_from_json, spec_to_json

BENCHMARK_ROOT = pathlib.Path(__file__).resolve().parents[2] / "benchmark"
REPAIR_DATE = "2026-07-03"
_N_DRAWS = 500
_TOLERANCE = 1e-9


def _mediators(spec: WorldSpec) -> dict[str, float]:
    """Non-root hidden variables and their noise scales."""
    hidden = {v.name for v in spec.variables if v.hidden}
    return {m.target: m.noise_scale for m in spec.mechanisms if m.target in hidden}


def _pathwise_delta(original: WorldSpec, repaired: WorldSpec) -> float:
    """Max |observed difference| across draws, with and without a do() on the first lever."""
    scales = _mediators(original)
    lever = next(v.name for v in original.variables if v.role is Role.CONTROLLABLE and not v.hidden)
    rng = np.random.default_rng(0)
    worst = 0.0
    for do in ({}, {lever: 1.7}):
        for _ in range(_N_DRAWS):
            noise = _draw_noise(original, rng)
            mapped = {k: v for k, v in noise.items() if k not in scales}
            for name, scale in scales.items():
                mapped[f"{name}_noise"] = noise[name] / scale
            want = predict(original, noise, do)
            got = predict(repaired, mapped, do)
            worst = max(worst, max(abs(got[k] - want[k]) for k in want))
    return worst


def _repair_bundle(bundle: pathlib.Path) -> str:
    """Repair one bundle in place; returns a one-line report."""
    original = spec_from_json((bundle / "spec.json").read_text())
    eliminated = sorted(_mediators(original))
    repaired = eliminate_hidden_mediators(original)
    validate(repaired)

    delta = _pathwise_delta(original, repaired)
    if delta > _TOLERANCE:
        msg = f"{bundle}: pathwise mismatch {delta:.2e} exceeds {_TOLERANCE}"
        raise AssertionError(msg)

    faithfulness = check_faithfulness(repaired)
    regrade = grade_spec(repaired, seed=0)

    (bundle / "spec.json").write_text(spec_to_json(repaired) + "\n")
    (bundle / "answer_key.json").write_text(json.dumps(_answer_key_json(repaired), indent=2))
    manifest = json.loads((bundle / "manifest.json").read_text())
    manifest["repair"] = {
        "date": REPAIR_DATE,
        "what": "hidden mediator(s) eliminated exactly (linear marginalization)",
        "eliminated": eliminated,
        "why": "non-root hidden variable corrupted the derived answer-key (pearl-review F1)",
        "pathwise_max_abs_delta": delta,
        "n_verification_draws": _N_DRAWS,
        "faithful_after_repair": faithfulness.faithful,
        "min_partial_corr_after_repair": faithfulness.min_partial_corr,
        "nontrivial_after_repair": is_nontrivial(repaired),
        "regrade_against_corrected_key": {
            "grader": "interventional-ci",
            "directed_shd": regrade.directed_shd,
            "skeleton_shd": regrade.skeleton_shd,
            "f1": regrade.f1,
            "confounded_reported": regrade.confounded_reported,
        },
        "note": (
            "data.npz unchanged (pathwise-identical generative law); pre-repair 'grade' and "
            "'difficulty' were measured against the corrupted key"
        ),
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return (
        f"{bundle.relative_to(BENCHMARK_ROOT)}: eliminated {eliminated}, "
        f"max|Δ|={delta:.1e}, faithful={faithfulness.faithful}, "
        f"regrade f1={regrade.f1:.2f} shd={regrade.directed_shd}"
    )


def main() -> int:
    repaired = 0
    for spec_path in sorted(BENCHMARK_ROOT.rglob("spec.json")):
        raw = json.loads(spec_path.read_text())
        hidden = {v["name"] for v in raw["variables"] if v.get("hidden")}
        if not any(m["target"] in hidden for m in raw["mechanisms"]):
            continue
        print(_repair_bundle(spec_path.parent))
        repaired += 1
    print(f"\nrepaired {repaired} bundles")
    return 0


if __name__ == "__main__":
    sys.exit(main())
