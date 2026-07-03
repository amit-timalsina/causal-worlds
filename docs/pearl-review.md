# Pearl review — findings & change candidates

> **Status: EXECUTED (2026-07-03).** All thirteen findings closed or measured across eight
> releases (v0.38.0-v0.45.0); per-finding statuses inline. **All follow-up threads closed 2026-07-03 (v0.46.0):** LQG/Kalman
> plans on hidden-state worlds (separation principle; no latent access — the F2 trap stays
> closed); temporal ID on the episodic unrolled ADMG (catches cross-time confounders the lag-0
> projection cannot see); the undeclared-identity screen (closed-form R² ≥ 0.999, T3-wired — no
> LLM needed); batch-randomized author templates (`--template-seed`, seed kept private — the F7
> anti-Goodhart mechanism). F5's "match the axes to a target domain" is an *application step*
> awaiting a real target domain, not missing machinery — building a matcher with no target would
> violate the no-speculative-abstraction rule; the declared axes + sweep are the complete tool.
> The one item only Amit can do: register the PyPI trusted publisher (RELEASING.md, ~2 minutes).
> Originally: review findings (2026-07-03), input to planning. Not a plan, not a commitment — each
> finding names its evidence, its grounding in Pearl's *Causality: Models, Reasoning, and Inference*
> (2nd ed.), a failure mode, and a candidate fix with a size guess. Sequencing proposal at the end.
> Line numbers are as of v0.37.1 (`799d393`); every citation was verified against the code, not
> asserted from memory. F13 and the **expansion roadmap** (§ after F12) came out of the follow-up
> discussion the same day (rung-2 depth; nonlinearity strategy).

**Severity scheme**

- **S1 — soundness:** the benchmark can grade the *truth* as wrong. Breaks the
  correct-by-construction guarantee the product rests on.
- **S2 — validity:** scores are correct for the fiction, but the claims made *with* them (agent
  rankings, "observationally solvable", real-world competence) don't follow.
- **S3 — completeness / honesty:** missing machinery, or an assumption that is load-bearing but
  undocumented ("measured, not asserted" violations).

---

## What survives the review (do not "fix" these)

- `do()` is genuine Pearl surgery — the forced value replaces the equation, incoming edges cut
  (`sample/substrate.py:168-176`, `counterfactual.py:141`). Correct.
- `abduct → do → predict` is the textbook three-step (Ch. 7.1), exact under the declared additive
  noise (`counterfactual.py:154-196`). Correct *as a ground-truth generator* (see F2 for its limit
  as a *grading* target).
- The T3 closed-form faithfulness gate (population covariance, per-edge partial-correlation floor,
  `admission.py:63-148`) is grader-independent and unusually rigorous.
- `_d_connected` (`control.py:368-391`) is a correct Koller–Friedman reachability implementation,
  and the canonical-adjustment-set construction is complete *for single-lever backdoor adjustment*
  (the label around it is the problem — F3).
- Correct-by-construction is philosophically sound (Ch. 7: an SCM answers all three rungs relative
  to itself) — **for the full SCM over all variables**. F1 is about the projection, not the idea.
- `confounded_reported` (`evaluation.py:57-73`) — scoring "did you mistake confounding for
  causation" — is the benchmark's signature metric and worth keeping through any F1/F10 rework.

---

## S1 — soundness

### F1. The answer key is not the latent projection — correct-by-construction fails under non-canonical latents

**The flaw.** `answer_key()` (`schema.py:393-429`) derives: (a) `edges` = declared edges whose
endpoints are **both observed** (any edge touching a hidden variable is silently deleted), and
(b) `confounded` = observed pairs sharing a hidden **direct parent**, only when no direct edge
exists. That is the correct observable-level structure (the Verma–Pearl **latent projection**,
*Causality* §2.6) for exactly one latent topology: *every hidden variable is a root with ≥2
observed children and no bow*. Nothing enforces that topology:

- `validate()` (`schema.py:225-269`) has **zero** constraints on hidden-variable structure.
- The canonical-confounder shape lives only in the author *prompt* (`author.py:45-47`) — and the
  author is, per `docs/scope.md` §8, the untested riskiest component. `WorldSpec` is also a public
  API; users can construct arbitrary latent topologies directly.

**Counterexample (passes every gate today).** `marketing (observed, controllable) → word_of_mouth
(hidden) → sales (observed, outcome)`. Passes `validate()`. Derived key: **no edges, no confounded
pairs**. But the substrate samples the full SCM, so marketing and sales correlate **and
`do(marketing)` moves sales**. A discoverer that correctly reports `marketing → sales` — which *is*
the latent projection, i.e. the true observable causal structure — is scored a false positive. The
key contradicts its own simulator's interventional behavior.

**The gates amplify rather than catch it:**

- T3 skips hidden-parent edges outright (`admission.py:54` — "not hidden vars"), so the world passes.
- T4 grades the judge's prior guesses **against the corrupted key**: the judge correctly guesses
  `marketing → sales`, scores F1 = 0 against the empty key, and the broken world is admitted as
  *maximally anti-cliché*. The admission pipeline **selects for** the corruption.

**Variants with the same root cause:**

- **Hidden mediator** — true directed influence erased from the key (the counterexample).
- **Hidden ancestor chain** (`L1→L2` hidden; `L1→X`, `L2→Y`): X,Y are confounded but share no hidden
  *parent* → missed by `confounded` (`schema.py:413-419` collects direct children only), so
  `confounded_reported` undercounts.
- **Bow** (hidden parent of both X,Y *plus* edge X→Y): `schema.py:426` drops the confounding from
  the key whenever an edge exists, so confounding-behind-a-direct-edge is never represented or scored.
- **Temporal**: `temporal_answer_key()` (`schema.py:432-445`) has it worse — a hidden mediator
  `X --lag1--> L --lag1--> Y` induces a true X→Y influence at lag 2; grading is on exact
  `(src, dst, lag)` triples, so recovering the real lagged effect is penalized.

**Pearl grounding:** §2.6 (latent structures; Verma's projection theorem): marginalizing latents
induces both bidirected edges (hidden common ancestors) *and directed edges* (hidden-mediated
directed paths). The key implements only a special case of the projection and never validates the
special case's precondition.

**Measured impact (2026-07-03, `evals/f1a-audit/audit.py` + `repair.py`):**
**27 of 84 committed benchmark bundles (~32%) contained a non-root hidden variable**
(v0.2: 3/12 · v0.5: 8/35 · v0.6: 13/26 · v0.7: 3/11). Honest breakdown of the 31
offending hidden variables:

- **3 were genuine hidden mediators with parents** (v0.5/world_10 `ridership_demand`,
  v0.6/world_09 `queue_pressure`, v0.6/world_28 `worker_fatigue`) — these three worlds **shipped
  with wrong answer keys** (missing induced edges) that every gate admitted. The live F1 damage.
- **28 (across 24 worlds) were noise-only declarations** — `Mechanism(target, terms=[])`, the
  author LLM's idiom for giving a hidden root a custom `noise_scale`. Non-canonical form (rejected
  by `validate()` since F1a, so the bundles no longer loaded), but their **answer keys were
  correct all along**.

**Disposition (decided with Amit, same day): repair by exact marginalization** — all were linearly
consumed, so `eliminate_hidden_mediators` (`src/causal_worlds/project.py`) rewrote each bundle in
place: composed direct edges + the mediator's noise as a genuine latent root (for noise-only
declarations this reduces to normalizing them into true roots). Verified **pathwise** (same
exogenous draw → identical observed values, with and without `do`; max |Δ| ≤ 3e-15 over 500 draws
× 27 worlds), so every `data.npz` remains a valid sample. The 3 real-mediator worlds got corrected
keys; all 27 pass T3 faithfulness; the reference discoverer was re-graded against the final keys
(F1 0.75–1.00; per-manifest `repair` block). Audit now reports **0 corrupted**.

**Candidate fixes:**

- **(F1a — small, ships first) — DONE 2026-07-03.** `validate()` now raises `NonRootHiddenError`
  when any mechanism targets a hidden variable (kills hidden mediators and hidden chains — the two
  shapes where the key contradicts the data). **Bow policy decided: allowed** — the flagship bistro
  world *is* a bow (`local_buzz` → footfall/overtime with footfall→overtime edge); the key keeps
  the edge and drops the confounding, documented in the `answer_key` docstring; representation
  deferred to F10. The ≥2-observed-children rule stays prompt-level (a 1-child hidden is harmless
  noise, not a soundness hole). Regression tests: hidden mediator, hidden chain, bow-stays-valid
  (`tests/test_schema.py`). Author prompt now states the rule. Corrupted committed bundles fail
  loud at load time (by design); `tests/test_bench.py` repointed from corrupted `world_00` to clean
  `world_01`.
- **(F1b) — DONE 2026-07-03.** With the F1a invariant enforced (hidden = exogenous roots) and
  `eliminate_hidden_mediators` mapping arbitrary specs into canonical form *exactly*, the full
  transitive projection reduced to one remaining gap: **bows**. `answer_key()` now lists every
  shared-hidden-parent pair in `confounded` — including pairs with a direct edge — making the key
  the exact latent-projection ADMG. The trap metric (`confounded_reported` in both `score` and
  `score_admg`) counts only *pure* pairs, so a bow's correct edge claim is never penalized;
  recorded grades stay valid. **Measured impact** (`evals/f1b-refresh/refresh.py`): 21 of 98
  committed worlds carried 23 previously-unrepresented bows; all keys refreshed in place
  (directed edges untouched, asserted by the script), manifests stamped `key_semantics: admg-v2`.

### F2. Counterfactual ground truth is Y_x(u) with latent access — a graded agent can never match it, even in principle

**The flaw.** `abduct()` requires "a value for **every** variable, including hidden ones"
(`counterfactual.py:157` — its own docstring). Fine as a truth *generator*. But `docs/scope.md:45`
claims counterfactual outcomes are "deterministic functions of the *known* mechanisms" — they are
functions of the mechanisms **and the unit's full exogenous vector u, including hidden noise**.
Pearl Ch. 7 (Theorem 7.1.7): given evidence *e*, abduction yields a **posterior** P(u|e) and the
answerable query is P(Y_x|e) — a distribution, not a point. The moment Stage-2 grades an agent's
"counterfactual replay" against the latent-informed point value, the benchmark is ill-posed: the
oracle agent (true SCM + infinite data) still cannot match the key; the gap is the irreducible
variance of Y_x given only observed evidence.

**Status:** armed, not yet firing — no eval currently grades counterfactuals (F8). It fires the day
rung-3 grading ships, which `docs/scope.md` §1a says is the plan.

**Status: DONE 2026-07-03** — `causal_worlds.posterior.posterior_counterfactual` (closed-form
linear-Gaussian; validated against 60k-particle importance sampling; fails loud outside scope).

**Candidate fix (medium):** a **posterior-counterfactual** module: ground truth for graded rung-3
queries = P(Y_x | e_observed) — closed-form Gaussian conditioning in linear-Gaussian worlds (the
hidden noise posterior is jointly Gaussian with the observations); Monte-Carlo over P(u_hidden|e)
for additive-nonlinear. Grade agents on the posterior mean (or CRPS against the posterior), never
on Y_x(u). Also: fix the `docs/scope.md:45` wording now (S3-sized edit, S1-sized confusion).

---

## S2 — validity

### F3. `is_control_identifiable` conflates "backdoor-adjustable" with "observationally identifiable" — false negative on the book's flagship example

**The flaw.** `control.py:394-431` labels levers/worlds "observationally solvable vs
interventions-required" using **backdoor adjustment only**. Front-door graph (smoking–tar–cancer,
§3.5.2): hidden lever↔outcome confounder plus lever→mediator→outcome — no valid backdoor set, but
the effect **is** observationally identifiable. The check returns `identifiable=False` → the world
is mislabeled "interventions-required". The complete predicate is the ID algorithm (Tian–Pearl;
do-calculus completeness). The docstring's "complete adjustment criterion" is complete *for
adjustment*; the exported label claims identifiability tout court.

**Also:** it runs on the lag-0 graph only (`_lag0_graph`, `control.py:337-353`); in temporal worlds
a lag-1 hidden confounder is invisible to it → wrong verdicts. (Scope is admitted in the docstring
but the verdict is not marked temporal-unsafe.)

**F3-large DONE 2026-07-03** — `causal_worlds.identify.is_effect_identifiable`: the
Shpitser–Pearl ID recursion in verdict form on the answer-key ADMG (sound and complete;
front-door → True, bow → hedge → False, confounded-mediator front-door → False). Cross-validated
over the whole corpus: 161 lever→outcome queries, **0 soundness violations** (backdoor-True ⇒
ID-True everywhere) and **7 queries identifiable only via ID** — front-door-like structures were
already in the benchmark, mislabeled interventions-required. Curated `tobacco` world added as the
front-door stratum seed. Temporal ID (unrolled ADMG) remains open.

**Candidate fixes:** (small) rename/re-document — `backdoor_identifiable`, and refuse (or warn) on
temporal specs; (large) implement ID over the unrolled temporal ADMG; (medium, high-value) make
**front-door worlds a benchmark stratum** — "identifiable observationally but only via front-door"
is a discriminating world class no current gate can even express.

### F4. Mechanism ontology: prose-transcribed equations may be identities/policies, not autonomous mechanisms — and `do()` is applied to all of them

**The flaw.** Pearl §1.4 / Ch. 5: an equation is *structural* only if it is an autonomous,
independently-modifiable mechanism; `do()` is defined as mechanism replacement (§3.2) and
presupposes this. Operational prose is full of non-mechanisms: **accounting identities**
(`profit = revenue − cost`; `do(profit)` is meaningless), **definitions** (`utilization =
load/capacity`), and **policies** (manager rules — exactly the equations that *change* under
intervention elsewhere; the Lucas critique, which Pearl cites). No gate distinguishes these from
causal laws; the T4 prose-faithfulness gate actively pulls identities *in* (faithful transcription
of an operation includes its identities). And the reference discoverer performs `do(v)` on **every
variable** (`discover/interventional.py:141-143`), including ones where the fiction-as-operation
makes intervention incoherent — producing regimes (profit forced, revenue/cost untouched) that
violate the world's own conservation claims (scope gate 2).

**Candidate fix (large, research-flavored):** a mechanism-kind ontology — each mechanism classified
`law | identity | policy` (author-declared, judge-checked); identities get `noise_scale=0` +
excluded from the intervenable set; the intervenable set becomes first-class (roles already exist —
extend, don't fork); discoverers/graders only `do()` intervenables. Interim (small): an
author-prompt + judge check that flags deterministic-identity-shaped mechanisms.

**Status: core ontology DONE 2026-07-03** — `MechanismKind` (law default / identity / policy) on
`Mechanism`; T1 rules (`MechanismKindError`: identities are deterministic, levers can't be
identity-driven); `intervenable(spec)` first-class; the substrate refuses `do()` on identity
targets (`NonIntervenableError` — Pearl §3.2: no mechanism to replace); the reference discoverer
experiments only on the intervenable set (an identity's outgoing edges are observational-only, as
they should be); posterior refuses deterministic targets (degenerate evidence); author prompt
carries the kinds. Open: a judge check that *flags* identity-shaped prose the author failed to
mark (needs LLM calls per world).

### F5. External validity: the ranking is measured on a narrow fictional slice, but is used to make real-world claims

**The flaw.** Fiction is airtight for key-correctness (Ch. 7) — but `docs/scope.md:72-75` uses the
benchmark to test "the agent's real differentiator", a **transfer claim**. Transfer is a
transportability problem (Pearl–Bareinboim selection diagrams, built on the book's do-calculus):
rankings transport only across axes where source and target distributions agree. The authored slice
is narrow: additive mechanisms, Gaussian noise ≈0.3, coefficients 0.5–2.0, 5–9 variables,
stationary (`author.py:33-48,73-79`). Real ops data is heavy-tailed, saturating, hysteretic,
discrete/mixed, measurement-noisy, timescale-mismatched — and discovery methods differ *most* along
exactly these axes (LiNGAM ⇄ non-Gaussianity; PCMCI+ ⇄ timescale; score methods ⇄ noise family).

**Status: axes declared + sweep MEASURED 2026-07-03** — `evals/f5-ranking-sweep/` ran the stock
observational baselines over 2 templates × {gaussian, laplace, uniform} × {linear, nonlinear}:
rankings moved in 6 of 10 non-anchor cells (footrule up to 4/8; DirectLiNGAM → 1.00 under
non-Gaussian noise, per LiNGAM theory). Noise family and mechanism form are confirmed selection
variables, declared in `benchmark/README.md`. Remaining: matching axes to a named target domain.
**Axis-matching EXECUTED against a real operations domain 2026-07-03** (private analysis; a
production plant's historian, measured at its honest daily grain): the measured dials were
non-Gaussian (heavy-tailed lab outcomes), small-n (~500), near-i.i.d. at the decision grain — and
the method ranking **flipped** exactly as the sweep predicted (DirectLiNGAM first under the
matched settings, PC first under the default). F5's transfer warning is now a demonstrated fact
on real data, and the matched-leaderboard recipe is in use for that deployment.

**Candidate fix (medium, measurable — repo idiom):** (a) declare the world-distribution's
difference axes explicitly in docs/manifest ("selection variables", stated not hoped); (b) a
**ranking-sensitivity sweep**: re-run the baseline ranking while toggling noise family, functional
form, topology stats — ranking-invariant axes are safe to leave fictional; ranking-flipping axes
must be either matched or disclaimed.

### F6. The anti-cliché gate makes semantic priors *anti-informative* — the opposite of real operations

**The flaw.** T4 admits only worlds whose structure a prior-only judge fails to guess
(`gates.py:12-14`, `judge.py:129`). That doesn't make name/semantics priors *uninformative* on the
admitted distribution — it conditions on their being **wrong**. In real operations the cliché is
mostly true (semantics are legitimate evidence; that's why domain experts help). So benchmark-optimal
agents learn "distrust semantics" while product-optimal agents should exploit them. The repo already
saw the symptom — T4 "rejects most intuitive prompts" (`docs/scope.md:182-184`) — and read it as a
pass-rate problem; it is a validity problem.

**Status: cliché stratum SHIPPED 2026-07-03** — `benchmark/v0.8-cliche/` (12 worlds,
`--playground`); the F7 meter shows the two leaks are **orthogonal** (role-template F1 0.482
cliché vs 0.435 anti-cliché — anti-cliché gating targets *name* guessability, not *role/template*
guessability). Both strata reported separately; never mixed in one ranking.

**Candidate fix (medium):** **stratify** instead of gate-only — publish a *cliché stratum*
(priors valid; anti-circularity handled by scoring statistical discoverers + the prior-only meter as
a covariate) alongside the *anti-cliché stratum*, and report both "uses priors well" and "survives
without priors". Playground mode is the UX valve, not the fix.

### F7. The generator's prior is published — the benchmark is Goodhart-able from the repo

**The flaw.** The author template — 5–9 variables, exactly ONE hidden confounder, ONE regime flip,
coefficients 0.5–2.0, noise 0.3 (`author.py:33-56`) — is public. A test-taker can fit the
*generator*: always posit ~one latent, expect a sign-flip on the most salient edge, expect
effect/noise ≈ 2–7. Nature doesn't publish its hyperparameters; this repo does. Sharper than the
documented shared-LLM-prior circularity risk (hld §4a) — it needs no shared model, just reading the
prompt.

**Candidate fix (medium):** held-out template variants (private structure-target distributions),
randomized ranges per batch, and treating the template's distributional facts as eval-secret
(publish the *schema*, not the *distribution*). Add a "template-prior baseline" (a discoverer that
only knows author.py) to *measure* how much the leak buys — measured, not asserted.

**Leak MEASURED 2026-07-03** (`evals/f7-template-prior/measure.py`, all 86 committed worlds): a
data-free guesser using only ROLES + the template's shape facts scores **mean F1 0.435** (peak
0.875 on its best world) vs the reference grader's data-driven 0.912. Nearly half the benchmark's
structure is readable from the repo without any data. Every published score should be read against
this floor; the held-out/randomized-template work is the open remedy.

### F13. Rung 2 is atomic-only — no conditional policies, no sequential plans; the thesis skill is untested

**The flaw.** Pearl Ch. 4 ("Actions, Plans, and Direct Effects") distinguishes three species of
rung-2 query, in increasing power: **(1) atomic** interventions `do(X=x)` (§4.1); **(2) conditional
actions / stochastic policies** `do(X=g(Z))` (§4.2 — provably *not* derivable from atomic effects
alone; you need z-specific effects); **(3) sequential plans** — actions conditioned on observations
that earlier actions influenced (§4.3–4.4; sequential back-door / g-formula; adaptive strategies
strictly dominate fixed sequences). In plain terms: a fixed decision ("set price to $4"), an
if-then rule ("$4 if raining, $3 if sunny"), a keep-adjusting strategy ("each morning, react to
yesterday"). Being able to grade the first says nothing about the other two.

**causal-worlds implements only species 1, on every surface:**

- `do: Mapping[str, float | FloatArray]` (`protocols.py:82-84`) — constants or *pre-drawn* per-row
  arrays. Emulates exogenous randomization; structurally cannot express `g(endogenous state)`
  (arrays are fixed before sampling).
- A control "policy" is `Mapping[str, float]` — a constant open-loop lever vector, throughout
  `control.py` (`optimal_policy`, `grade_control`, both reference controllers).
- `counterfactual_temporal` supports only a *sustained constant* intervention.
- The Gym lets the agent react per step, but each step's intervention is an atomic constant graded
  against the *static per-regime* optimum (`gym.py:1-12`).

**Why it bites here.** The load-bearing product claim — "does a policy *stay* near-optimal when the
regime shifts" (`docs/scope.md:72-75`) — is inherently a species-2 question: `do(u = g(regime))`.
It is currently answered by **enumeration**: `regime_optimal_policy` computes an atomic optimum per
regime configuration and `regret_under_perturbation` scores a fixed vector against that lookup
table. Exact today *only because* regimes are a finite grid of observed Bernoulli switches; the
loophole snaps under continuous or compound perturbations, or **unobserved** regimes (the agent
must infer state — no lookup table applies). Species 3 is unreachable: action carryover (a lever
with lagged out-edges) is *expressible* in the schema but never a structure target, never gated,
never graded — so nothing can ever test plan-level competence, though "operations" are precisely
the domain of sequential, state-contingent decisions.

**Severity calibration:** unlike F1, *nothing currently graded is wrong* — every emitted number is
still correct-by-construction. The issue is that the benchmark certifies a strictly weaker skill
than the one it is named for: it is the **ceiling** on what the eval can prove about
noumenal_agent's differentiator, not a crack in the foundation.

**Discovery-side variant (same "three things, we do one" shape):** shipped interventional data is
hard/perfect/known-target only. Soft/parametric interventions (mechanism nudged, edges kept — the
regime switch is one, but it is not an *experiment primitive* a discoverer can apply) and
unknown-target ("fat-hand") interventions — the realistic experiment classes — are absent, which
flatters methods (e.g. GIES) that assume perfect known-target do-data.

**Fix path — the lucky break.** The declared world class (linear + Gaussian noise + quadratic
reward) is exactly the family where species 2 and 3 have *exact classical answer keys*, so
correct-by-construction survives both upgrades — engineering, not research:

- **Species 2 (observed-regime case) — DONE 2026-07-03.** `optimal_conditional_policy` (the
  exact per-regime-branch optimum) + `grade_conditional_control` (regret vs the regime-aware
  optimum, plus `value_of_adaptation` = best-conditional minus best-static — the species-2
  non-triviality gate). Closes the species-1→2 gap for the observed-regime case, which *is* the
  stay-optimal-under-shift thesis. General continuous-context `g(Z)` and sequential plans
  (species 3, LQR/LQG) remain open.
- **Species 2 (medium):** the optimal conditional rule is *linear in the observed context*,
  closed-form from the SCM covariance (the same `(I−B)⁻¹` machinery). Needs: `do` accepts
  callables evaluated in topological order (validity rule: a rule may only read non-descendants of
  the lever, or past timesteps — no circularity); a function-valued `Policy` protocol; a new gate
  mirroring Gate 8 (best *static* policy must be measurably worse than best *rule*, else the rule
  is decorative). The current per-regime lookup table is the finite special case of this.
- **Species 3 (fully-observed case) — DONE 2026-07-03.** `causal_worlds.plans`: episodic
  linear temporal worlds with carryover; exact finite-horizon DP optimum (direct-feedthrough
  Riccati; validated against an independent least-squares solve to 1e-6);
  `grade_plan`/`SequentialController` with paired-rollout regret and `value_of_feedback` (the
  species-3 non-triviality signal: ~0 without noise or carryover, flagged not silently passed).
  Myopia measurably loses exactly when the lever acts with delay. **Open: LQG** — hidden state
  needs the Kalman step (worlds with latents are refused loudly).
- **Species 3 (large but standard):** finite-horizon **LQR** (backward Riccati recursion) for
  carryover worlds — provably optimal, offline, exact. With hidden variables: **LQG** (Kalman
  filter + separation principle) — *still exact and defined over observables*, so it never hits
  F2's latent-access trap. Needs: carryover structure targets (lagged lever out-edges) + author
  clause; a myopic-vs-planned gate (myopic per-step policy must incur measurable regret vs the
  plan); the Gym's per-step `info["optimal_reward"]` becomes the Riccati value. Existing Gate-7
  pattern (reference controller achieves ~zero regret vs the key) carries over unchanged.
- **Wave-1 honesty fix (small, now):** one sentence in `docs/scope.md` — "the control track
  currently grades *static* policies against per-regime optima over *finite observed* regimes" —
  so the claim matches the measurement.

**Constraint:** species 2/3 land on **linear worlds only** — see the expansion roadmap below
(don't stack frontiers).

---

## S3 — completeness / honesty

### F8. "All three rungs are live" — but rung 3 is never graded anywhere

`docs/scope.md:63-70` claims all three rungs; `counterfactual`/`abduct`/`predict` are exported and
used by **zero** evals, gates, or CLI paths (grep across `evals/`, `benchmark/`, `spikes/`). The
grader scores edges only. Direct "measured, not asserted" violation. **Fix (medium, depends on
F2):** wire posterior-counterfactual queries into grading. **Status: DONE 2026-07-03** —
`grade_counterfactual` + `CounterfactualPredictor` protocol + `counterfactual_queries` in
`bench.py`: replay graded by absolute error against the exact posterior means, every report
carrying its own persistence-floor baseline. Scope: linear cross-sectional worlds (the posterior's
exact domain); nonlinear/temporal refuse loudly. scope.md claim updated to match.

### F9. Discovery grading is graph-only — no interventional-query or effect scoring

`evaluation.py` is edge-set math (SHD/F1/`confounded_reported`); no P(y|do(x)) accuracy, no effect
error — while ground-truth effects already exist (`control.py:133-162`, `lever_effects`). Two
discoverers with equal SHD can imply wildly different effects. Ch. 1/3: the graph is the carrier of
queries, not the deliverable. **Fix (medium):** add an interventional-query score (agent predicts
E[Y|do(X=x)] for sampled queries; graded against substrate truth) alongside SHD/F1.
**Status: DONE 2026-07-03** — `grade_effects` + `EffectPredictor` protocol + `effect_queries`
(lever × outcome × value grid) in `bench.py`; truth is large-sample interventional simulation
(model-free — covers nonlinear worlds), with the observational-mean floor graded on the same
queries as the built-in baseline.

### F10. No ADMG truth object; confounding scoring is one-sided

`AnswerKey.confounded` is unordered pairs; bidirected edges appear only in baseline *outputs*
(FCI/LPCMCI). A latent-aware method is penalized for calling a confounded pair causal but never
*credited* for asserting the bidirected edge; bows are unrepresentable (F1). **Fix (large, with
F1b):** ADMG answer key (directed + bidirected), symmetric scoring over both edge types.

**Bidirected scoring DONE 2026-07-03** — `score_admg` (directed F1/SHD + bidirected F1 +
`joint_f1` over the union) + `LatentDiscoverer` protocol + `grade_admg`; a latent-aware method
(FCI/LPCMCI, whose `BaselineResult` already carries `bidirected`) is now *credited* for a correct
`X <-> Y`, not merely spared the causal-claim penalty. Remaining F1b: bows (confounding behind a
direct edge) still drop from the key — needs the full transitive projection over hidden ancestors.

### F11. Load-bearing assumptions are silent

- Causal Markov condition: holds by construction (autonomous mechanisms, independent noises —
  Pearl Thm 1.4.1) but stated nowhere.
- Rig-v0 stationarity: relied on, never asserted (self-loop coefficients < 1 by choice).
- **Additive-Gaussian noise is what makes rung-3 answers unique** (Ch. 7.2.2: counterfactuals
  depend on functional form beyond graph+distribution) — an implementation comment today
  (`counterfactual.py:106-108`), should be a manifest-level declared assumption.

**Fix (small):** an "Assumptions" block in the manifest + rig README: Markov, faithfulness-floor,
stationarity, additive-Gaussian exogeneity, canonical latent form (post-F1a).

### F12. No mediation / direct-effect machinery; front-door worlds inexpressible

Mediators are only *excluded* from adjustment sets; natural direct/indirect effects (§4.5) never
computed or graded; no benchmark stratum exercises front-door identification (ties F3, F9).
**Fix (large, later):** mediation queries as a rung-2.5 grading axis once F9's query scoring exists.

**Direct/indirect decomposition DONE 2026-07-03** — `causal_worlds.mediation.mediation_effects`
splits a cause's total effect into `direct` (the cause→outcome edge coefficient) and `indirect`
(everything through mediators), exact path analysis on linear worlds, regime-marginalised;
nonlinear worlds refused. Natural-effects grading of an agent's *decomposition* (not just totals)
is the remaining rung-2.5 axis.

---

## Expansion roadmap — richer decisions × richer worlds

Two independent expansion axes surfaced by F5 and F13, and a rule for their intersection. The
organizing principle: **every expansion must keep an answer key you can prove** — the same razor
that deferred the discrete-event substrate ("projected, not by-construction" keys don't ship).

**Axis A — richer decisions (F13):** atomic `do` → conditional rules → sequential plans. Exact
keys exist across the whole axis *on linear-Gaussian + quadratic worlds* (linear rules;
LQR/Riccati; LQG/Kalman). The linear-quadratic choice made to make *fixed* decisions gradable is
the same choice that makes rules and strategies gradable.

**Axis B — richer worlds (serves F5's transfer claim):** functional form and noise family are the
axes discovery methods differ on most, so they are where fictional narrowness costs the most
ranking validity.

- **Status (2026-07-03): noise families SHIPPED** — `NoiseFamily` (gaussian/laplace/uniform,
  variance-matched so `noise_scale` is always the std) on both roots (`Variable.noise_family`)
  and mechanisms (`Mechanism.noise_family`); sampling/abduction family-aware; posterior refuses
  non-Gaussian (exactness guard); serde backward-compatible; author prompt carries the knob.
  Interaction terms remain open.
- **Discovery track — expand aggressively.** The graph answer key is form-agnostic:
  correct-by-construction is untouched by any mechanism family. Priorities, by value: **(1)
  non-Gaussian noise** — the counterintuitive win: it makes linear worlds *more* observationally
  identifiable (LiNGAM-family orientability) while stressing every method that silently assumes
  Gaussianity; scope.md already declares noise "a first-class designed knob". **(2) interaction
  terms** (products of parents — already open in scope §4). These two feed F5's
  ranking-sensitivity sweep directly.
- **Rung-3 red line: keep noise ADDITIVE wherever counterfactual exactness is claimed.** Additive
  noise — even with nonlinear transforms — keeps abduction closed-form (`counterfactual.py:
  106-108`). Post-nonlinear (`g(Σ·)+noise`) or multiplicative noise breaks uniqueness of the
  rung-3 key. Additive-nonlinear is the sweet spot: nonlinear enough to discriminate methods,
  additive enough that rung 3 stays exact. (Declare in the F11 manifest block.)
- **Control track — tiered guarantees:**
  - **Tier 1 (exact):** linear worlds, closed-form keys — today.
  - **Tier 2 (certified):** nonlinear *static* policies with **certified ε-optimal** keys —
    bounded transforms + compact action boxes admit grid/Lipschitz or convexity certificates;
    Gate 7 becomes "reference regret ≤ declared ε". Design-out failure mode: an agent *beating*
    the key (negative regret) means the ground truth was wrong — a certificate, not a best-effort
    optimizer result, is what prevents it.
  - **No Tier 3:** a control world whose key can't be certified ships as a discovery world only.

**Intersection rule — don't stack frontiers.** Skills 2/3 land on **linear** worlds (exact keys);
nonlinearity lands on **discovery** first (key doesn't care); nonlinear control arrives later as
Tier-2 *static* policies. Nonlinear × adaptive stays explicitly out of scope until someone can
certify it — approximate dynamic programming has no provable optimum, and with it
correct-by-construction dies.

---

## Suggested sequencing

**Wave 1 — close the S1 exposure + honesty fixes (small, days):**
F1a (canonical latent form in `validate()` + regression tests) — **DONE 2026-07-03** · F2-docs +
F8-docs + F13-docs (scope.md wording: posterior counterfactuals; rung-3 grading open; control
grades *static* policies over *finite observed* regimes) — **DONE 2026-07-03** · F3-small (rename
to backdoor-identifiability, temporal guard) — **DONE 2026-07-03** · F11 (manifest assumptions
block, incl. the additive-noise red line) — **DONE 2026-07-03** · disposition of the 27 corrupted committed bundles — **DONE
2026-07-03: all repaired in place by exact marginalization** (`project.py` + `repair.py`,
pathwise-verified; see F1's measured-impact block). After Wave 1, correct-by-construction is
*true again* and nothing in the docs overclaims.

**Wave 2 — make the benchmark grade what it preaches (medium, weeks):**
F2 (posterior-counterfactual module) → F8 (rung-3 grading) · F9 (interventional-query scoring) ·
F6 (cliché/anti-cliché strata) · F7 (held-out templates + template-prior baseline) · F5 (declared
axes + ranking-sensitivity sweep) · Axis-B discovery knobs (non-Gaussian noise, interaction terms
— they feed F5's sweep, so land them together).

**Wave 3 — the right long-term objects (large, research-flavored):**
F1b + F10 (true latent projection → ADMG answer key + symmetric scoring) · F3-large (ID algorithm;
front-door stratum) · F4 (mechanism ontology + intervenable set) · F12 (mediation axis) · F13
(species 2 then species 3, on linear worlds: callable-`do` + `Policy` protocol + linear-rule
solver; then LQR/Riccati + LQG/Kalman + carryover targets + the two new gates) · Tier-2 certified
nonlinear control (static only).

**Dependency notes:** F8 blocks on F2; F12 blocks on F9; F10 pairs with F1b; F13 species 3 builds
on species 2's policy protocol; F13 lands on linear worlds only and Tier-2 nonlinear control must
not be combined with it (intersection rule above); soft/unknown-target interventional data (F13's
discovery-side variant) slots naturally beside the Axis-B knobs in a later realism pass. F1a is
prerequisite to trusting *any* existing LLM-authored world — consider a one-off audit script that
re-derives keys for already-admitted worlds and flags non-canonical latents.
