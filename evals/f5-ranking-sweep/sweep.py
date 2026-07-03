"""F5 ranking-sensitivity sweep — does the method ranking survive the world-distribution knobs?

The benchmark's transfer claim (rankings on fictional worlds → competence on real data) only
holds along axes where the fictional distribution matches reality's *discriminating* features
(docs/pearl-review.md, F5). This sweep measures it directly: fix two structural templates, vary
the two Axis-B knobs — **noise family** (gaussian / laplace / uniform) and **mechanism form**
(linear / additive-nonlinear) — run the stock observational baselines in every cell, and report
the per-cell ranking plus how much it *moves* across cells (Spearman footrule vs the
gaussian-linear anchor cell).

An axis whose cells reorder the ranking cannot be left fictional-and-unstated: it must be matched
to the target domain or declared as a scope limit. Hypothesis (LiNGAM theory): DirectLiNGAM jumps
under non-Gaussian noise; if the sweep confirms it, "noise family" is a declared selection axis.

Run: ``uv run python evals/f5-ranking-sweep/sweep.py`` (a few minutes; writes report.json here).
"""

import json
import pathlib
import time

from causal_worlds.baselines import BASELINES
from causal_worlds.evaluation import f1 as edge_f1
from causal_worlds.sample import build_substrate
from causal_worlds.schema import (
    Mechanism,
    NoiseFamily,
    Role,
    Term,
    Transform,
    Variable,
    WorldSpec,
    answer_key,
    validate,
)

OUT = pathlib.Path(__file__).with_name("report.json")
SEEDS = (0, 1, 2)
N_ROWS = 2000
FAMILIES = (NoiseFamily.GAUSSIAN, NoiseFamily.LAPLACE, NoiseFamily.UNIFORM)
FORMS = ("linear", "nonlinear")
# ges is a known numpy-2 crasher (hld §4d); gies needs interventional data — observational sweep.
METHODS = ("pc", "fci", "dagma", "directlingam")


def _template_chain(family: NoiseFamily, form: str) -> WorldSpec:
    """lever -> load -> queue -> kpi with a hidden confounder on (load, kpi)."""
    squash = Transform.TANH if form == "nonlinear" else Transform.IDENTITY
    variables = (
        Variable("H", Role.DISTURBANCE, hidden=True, noise_family=family),
        Variable("lever", Role.CONTROLLABLE, noise_family=family),
        Variable("load", Role.OBSERVABLE),
        Variable("queue", Role.OBSERVABLE),
        Variable("kpi", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("load", (Term("lever", 1.1), Term("H", 0.9)), noise_family=family),
        Mechanism("queue", (Term("load", 1.0, transform=squash),), noise_family=family),
        Mechanism("kpi", (Term("queue", 0.9), Term("H", 0.8)), noise_family=family),
    )
    return WorldSpec(variables=variables, mechanisms=mechanisms)


def _template_fork(family: NoiseFamily, form: str) -> WorldSpec:
    """A collider-rich fork: two levers -> shared mediator -> two outcomes-ish sinks."""
    squash = Transform.SQUARE if form == "nonlinear" else Transform.IDENTITY
    variables = (
        Variable("supply", Role.CONTROLLABLE, noise_family=family),
        Variable("price", Role.CONTROLLABLE, noise_family=family),
        Variable("demand", Role.OBSERVABLE),
        Variable("backlog", Role.OBSERVABLE),
        Variable("margin", Role.OUTCOME),
    )
    mechanisms = (
        Mechanism("demand", (Term("price", -1.2), Term("supply", 0.6)), noise_family=family),
        Mechanism("backlog", (Term("demand", 1.0, transform=squash), Term("supply", -0.8)), noise_family=family),
        Mechanism("margin", (Term("demand", 0.9), Term("backlog", -0.5)), noise_family=family),
    )
    return WorldSpec(variables=variables, mechanisms=mechanisms)


TEMPLATES = {"chain_confounded": _template_chain, "fork_collider": _template_fork}


def _cell_scores(spec: WorldSpec) -> dict[str, float]:
    """Mean directed-edge F1 per method over the seeds."""
    validate(spec)
    key = answer_key(spec)
    substrate = build_substrate(spec)
    scores: dict[str, float] = {}
    for name in METHODS:
        per_seed = []
        for seed in SEEDS:
            try:
                result = BASELINES[name]().recover(substrate, seed=seed)
                edges = result.edges if hasattr(result, "edges") else result
                per_seed.append(edge_f1(edges, key.edges))
            except Exception as error:  # noqa: BLE001 — a crashing method scores 0, honestly noted
                print(f"    {name} crashed ({type(error).__name__}); scoring 0")
                per_seed.append(0.0)
        scores[name] = sum(per_seed) / len(per_seed)
    return scores


def _ranking(scores: dict[str, float]) -> list[str]:
    return sorted(scores, key=lambda name: -scores[name])


def _footrule(anchor: list[str], other: list[str]) -> int:
    """Spearman footrule: total displacement of methods between two rankings (0 = identical)."""
    return sum(abs(anchor.index(name) - other.index(name)) for name in anchor)


def main() -> None:
    started = time.time()
    report: dict[str, dict] = {}
    for template_name, build in TEMPLATES.items():
        cells: dict[str, dict] = {}
        for family in FAMILIES:
            for form in FORMS:
                label = f"{family.value}-{form}"
                print(f"{template_name} / {label}")
                scores = _cell_scores(build(family, form))
                cells[label] = {"scores": scores, "ranking": _ranking(scores)}
                print(f"    ranking: {cells[label]['ranking']}  scores: " + ", ".join(f"{k}={v:.2f}" for k, v in scores.items()))
        anchor = cells["gaussian-linear"]["ranking"]
        for label, cell in cells.items():
            cell["footrule_vs_anchor"] = _footrule(anchor, cell["ranking"])
        report[template_name] = cells

    moved = {
        t: {label: c["footrule_vs_anchor"] for label, c in cells.items() if c["footrule_vs_anchor"] > 0}
        for t, cells in report.items()
    }
    summary = {
        "n_rows": N_ROWS,
        "seeds": list(SEEDS),
        "methods": list(METHODS),
        "ranking_moves": moved,
        "verdict": (
            "rankings are NOT invariant to these axes — they are selection variables and must be "
            "declared/matched, not left implicit"
            if any(m for m in moved.values())
            else "rankings were invariant across the swept cells (at this template/sample size)"
        ),
        "runtime_s": round(time.time() - started, 1),
    }
    OUT.write_text(json.dumps({"summary": summary, "cells": report}, indent=2))
    print("\nranking moves vs gaussian-linear anchor:", json.dumps(moved, indent=2))
    print(summary["verdict"])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
