# causal-worlds benchmark — v0.8 (the **cliché stratum**)

12/12 prompts authored in **playground mode** (`--playground`) — the anti-cliché gate is advisory,
so a world is **never rejected for being guessable from its variable names**. Author
`claude-opus-4-8`, independent judge `gemini-2.5-flash`, grader `interventional-ci@1`, seed 7,
2000 rows/world. Package `v0.40.0`. **Fictional** — not a model of any real system.

## Why a cliché stratum exists (pearl-review F6)

The main benchmark (v0.2–v0.7) rejects worlds a prior-only judge can guess. That doesn't make
semantic priors *uninformative* — it conditions the admitted distribution on their being **wrong**.
But in real operations the cliché is mostly *true* (price↓ raises demand; that's why domain experts
help). So a benchmark-optimal agent learns "distrust names," while a product-optimal agent should
*exploit* them. Reporting **both strata separately** measures both skills: "survives without priors"
(anti-cliché) and "uses priors well" (this stratum). **Never mix the two in one ranking.**

## Stratum stats (12 admitted)

mean anti-cliché difficulty **0.25**, mean faithfulness **0.98**, mean reference F1 **0.91**, mean
directed SHD **1.25**. (Difficulty here is *lower by design* — that is the whole point of the
stratum, not a defect.)

## Honest finding: the two leaks are orthogonal (F6 × F7)

The F7 role-template meter (`evals/f7-template-prior/`) scores the cliché stratum at **role_dense
mean F1 0.482** vs the anti-cliché corpus's **0.435** — essentially the same. The anti-cliché gate
targets **name** guessability (the Gemini judge reads variable names); the F7 leak is **role/
template** guessability (structure inferable from roles alone, no names). They are *different
leaks*: gating one does not close the other. Both must be reported, and the held-out/randomized
template work (F7's open remedy) is what would move the 0.435/0.482 floor.

Reproduce:
```bash
set -a && . ../.env && set +a
causal-worlds benchmark benchmark/prompts.txt benchmark/v0.8-cliche --playground --seed 7
```
