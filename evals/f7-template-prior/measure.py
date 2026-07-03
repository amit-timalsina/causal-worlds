"""F7 template-leak meter — what does knowing ONLY the public author template buy, with no data?

The author template (variable count, one hidden confounder, one regime flip, coefficient range —
``author.py``) is public in this repo, so a test-taker can fit the *generator* instead of doing
causal discovery (docs/pearl-review.md, F7). This meter measures that leak's floor: data-free
structure guesses built from each world's ROLES plus the template's shape facts, graded against
every committed answer key.

Guessers (no data, no names, no LLM):
- ``lever_to_outcome`` — every observed controllable -> every observed outcome (the minimal
  role-template guess).
- ``role_dense`` — controllable -> observable, observable -> outcome, controllable -> outcome
  (the "operations flow downhill through the roles" template).

Read the result against the reference grader's data-driven F1 (recorded per manifest): the gap is
what actual discovery buys over reading the repo.

Run: ``uv run python evals/f7-template-prior/measure.py`` (writes report.json here).
"""

import json
import pathlib

BENCHMARK_ROOT = pathlib.Path(__file__).resolve().parents[2] / "benchmark"
OUT = pathlib.Path(__file__).with_name("report.json")


def _f1(guessed: set[tuple[str, str]], truth: set[tuple[str, str]]) -> float:
    if not guessed or not truth:
        return 0.0
    hits = len(guessed & truth)
    precision = hits / len(guessed)
    recall = hits / len(truth)
    return 0.0 if hits == 0 else 2 * precision * recall / (precision + recall)


def _roles(spec: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {"controllable": [], "observable": [], "outcome": []}
    for variable in spec["variables"]:
        if variable.get("hidden"):
            continue
        role = variable["role"]
        if role in out:
            out[role].append(variable["name"])
        elif role == "disturbance":
            out.setdefault("disturbance", []).append(variable["name"])
    return out


def _lever_to_outcome(roles: dict[str, list[str]]) -> set[tuple[str, str]]:
    return {(c, o) for c in roles["controllable"] for o in roles["outcome"]}


def _role_dense(roles: dict[str, list[str]]) -> set[tuple[str, str]]:
    guessed = _lever_to_outcome(roles)
    guessed |= {(c, m) for c in roles["controllable"] for m in roles["observable"]}
    guessed |= {(m, o) for m in roles["observable"] for o in roles["outcome"]}
    return guessed


GUESSERS = {"lever_to_outcome": _lever_to_outcome, "role_dense": _role_dense}


def main() -> None:
    per_guesser: dict[str, list[float]] = {name: [] for name in GUESSERS}
    reference: list[float] = []
    n_worlds = 0
    for key_path in sorted(BENCHMARK_ROOT.rglob("answer_key.json")):
        bundle = key_path.parent
        spec = json.loads((bundle / "spec.json").read_text())
        truth = {tuple(edge) for edge in json.loads(key_path.read_text())["edges"]}
        manifest = json.loads((bundle / "manifest.json").read_text())
        roles = _roles(spec)
        n_worlds += 1
        for name, guess in GUESSERS.items():
            per_guesser[name].append(_f1(guess(roles), truth))
        grade = (manifest.get("repair") or {}).get("regrade_against_corrected_key") or manifest.get(
            "grade"
        )
        if grade and grade.get("f1") is not None:
            reference.append(float(grade["f1"]))

    report = {
        "n_worlds": n_worlds,
        "template_prior_mean_f1": {
            name: round(sum(scores) / len(scores), 3) for name, scores in per_guesser.items()
        },
        "template_prior_max_f1": {
            name: round(max(scores), 3) for name, scores in per_guesser.items()
        },
        "reference_grader_mean_f1": round(sum(reference) / len(reference), 3) if reference else None,
        "reading": (
            "template_prior_mean_f1 is the data-free leak floor; the reference grader's data-driven "
            "F1 minus that floor is what discovery actually buys over reading the repo"
        ),
    }
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
