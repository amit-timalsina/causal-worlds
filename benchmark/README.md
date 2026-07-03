# causal-worlds benchmark — v0.2

12/12 prompts authored, gated, and admitted. Author `claude-opus-4-8`, independent judge `gemini-2.5-flash`, grader `interventional-ci@1`, seed 7, 2000 rows/world. Package `v0.2.0`.

Each world is a self-describing bundle: `spec.json` (generative truth), `data.npz` (observed time-series), `answer_key.json` (ground-truth edges + confounded pairs), `manifest.json` (provenance + grade). **Fictional** — not a model of any real system.

Aggregate over the 12 admitted worlds: mean anti-cliché difficulty **0.28**, mean faithfulness **1.00**, mean reference-grader directed SHD **1.25**, mean F1 **0.92**.

| world | operation | difficulty | faithfulness | SHD | F1 |
|---|---|---|---|---|---|
| `world_00` | A regional coffee chain with weekend demand swings, lo | 0.22 | 1.00 | 2 | 0.88 |
| `world_01` | A hospital emergency department: triage staffing, pati | 0.29 | 1.00 | 1 | 0.91 |
| `world_02` | A ride-hailing marketplace with surge pricing, driver  | 0.33 | 0.95 | 1 | 0.95 |
| `world_03` | A solar microgrid with battery storage, dynamic tariff | 0.37 | 1.00 | 1 | 0.94 |
| `world_04` | A contract manufacturing line: machine maintenance, th | 0.18 | 1.00 | 1 | 0.93 |
| `world_05` | A SaaS support desk: ticket inflow, staffing, automati | 0.44 | 1.00 | 1 | 0.92 |
| `world_06` | A last-mile delivery network: courier dispatch, traffi | 0.20 | 1.00 | 1 | 0.92 |
| `world_07` | A boutique hotel with dynamic room pricing, seasonal e | 0.26 | 1.00 | 1 | 0.96 |
| `world_08` | A grocery cold chain: refrigeration setpoints, energy  | 0.26 | 1.00 | 1 | 0.95 |
| `world_09` | A call-center workforce plan: shift scheduling, call v | 0.33 | 1.00 | 1 | 0.91 |
| `world_10` | A bike-share network: station rebalancing, dynamic pri | 0.29 | 1.00 | 2 | 0.86 |
| `world_11` | A wastewater treatment plant: aeration control, inflow | 0.14 | 1.00 | 2 | 0.88 |

*difficulty* = `1 - F1(judge_prior, truth)` (higher ⇒ harder to guess from priors); *SHD/F1* are the reference interventional-CI grader vs the answer-key (the floor any discoverer should beat).

Reproduce:
```bash
set -a && . ../.env && set +a
CAUSAL_WORLDS_DISCOVERER_N=6000 causal-worlds benchmark benchmark/prompts.txt benchmark/v0.2 --seed 7
```

## Declared assumptions (all versions)

Every bundle rests on these, declared rather than silently assumed (each manifest carries the same
block under `assumptions`; see `docs/pearl-review.md` F11):

- **Causal Markov** — mechanisms are autonomous with jointly independent exogenous noises, so the
  Markov condition holds by construction (Pearl, *Causality* Thm 1.4.1).
- **Canonical latents** — every hidden variable is an exogenous root (`validate()` enforces this),
  so the derived answer-key is the latent projection of the spec.
- **Additive noise** — additivity is the rung-3 red line: it makes counterfactuals unique
  (closed-form abduction); non-additive noise would break the answer-key. The noise *family*
  (gaussian default / laplace / uniform, variance-matched) is a declared per-world knob;
  posterior counterfactuals are exact for all-Gaussian worlds.
- **Faithfulness floor** — every declared edge induces |partial correlation| ≥ 0.05 (T3 gate).
- **Acyclicity & stationarity** — the lag-0 graph is a DAG; feedback only through lags; explosive
  dynamics rejected.

## Declared selection axes (pearl-review F5, measured 2026-07-03)

The method ranking this benchmark produces is a ranking **on its declared world distribution** —
and the sweep (`evals/f5-ranking-sweep/`) measured that it is **not invariant** to two axes:
**noise family** (gaussian/laplace/uniform — DirectLiNGAM jumps under non-Gaussian noise, as
LiNGAM theory predicts) and **mechanism form** (linear vs additive-nonlinear). These are therefore
*selection variables*: a claim that transfers this ranking to another domain must match or
disclaim them. Both are now first-class declared knobs (`NoiseFamily`, `Transform`) recorded in
each world's spec; the historical v0.2–v0.7 sets are all-Gaussian and mostly linear.

## 2026-07-03 normalization (pearl-review F1)

27 of 85 bundles across v0.2–v0.7 contained a non-root hidden variable and were rewritten in place
by exact marginalization (`evals/f1a-audit/repair.py`; pathwise-verified, `data.npz` unchanged).
Three worlds — `v0.5/world_10`, `v0.6/world_09`, `v0.6/world_28` — had genuinely **wrong answer
keys** (missing induced edges); their keys were corrected and the reference grades refreshed in
the version `index.json` (SHD improved 3→0/1: the grader had been finding the true edges and
getting penalized for them). The other 24 worlds (including this version's `world_00/04/10`) were
noise-only declarations — keys unchanged, grades in the table above still valid. Details per
world: `manifest.json → repair`.
