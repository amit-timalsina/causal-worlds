"""The Claude author adapter: natural-language prompt -> :class:`WorldSpec`, behind the seam.

This is the imperative shell's LLM edge. ``instructor`` forces the model to emit a validated
:class:`WorldSpecModel` (the pydantic boundary) with bounded re-ask, which we convert to the frozen
core IR. The provider SDKs are imported lazily in :func:`build_claude_author` so the package imports
(and CI runs) without the ``llm`` extra; the adapter logic itself takes an injected client and is
unit-tested with a fake — no API key required.

The author is deliberately a *different model family* than the Gemini judge (see
:mod:`causal_worlds.judge`): a world is never graded easy by the same brain that wrote it.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Any

from causal_worlds.serde import WorldSpecModel

if TYPE_CHECKING:
    import instructor

    from causal_worlds.schema import WorldSpec

DEFAULT_AUTHOR_MODEL = "claude-opus-4-8"
_MAX_TOKENS = 4096
_MAX_RETRIES = 2  # instructor's bounded re-ask on a schema-invalid response
# A finite per-request timeout + SDK-level HTTP retries: a reset/overloaded connection must fail
# fast (and be retried) rather than hang a socket read forever — an unbounded read stalled an
# overnight generation run for 12h on one transient Anthropic 500 + connection reset.
_REQUEST_TIMEOUT_S = 120.0
_HTTP_RETRIES = 4

_SYSTEM_BASE = """\
You design small, fictional-but-internally-consistent CAUSAL OPERATIONS for a causal-discovery
benchmark. Output a world as a structural causal model: variables with roles, and a linear-plus-
Gaussian-noise mechanism per non-root variable.

Hard requirements:
- 5 to 9 variables. The graph MUST be acyclic.
- At least one OBSERVABLE CONTROLLABLE lever and one OBSERVABLE OUTCOME (the KPI).
- Effects must be recoverable: coefficients roughly 0.5-2.0 in magnitude, noise_scale around
  0.3, so signal dominates noise.

Definitions you will be asked to use:
- A HIDDEN confounder = a latent variable (hidden=true) that directly causes TWO OR MORE observed
  variables having NO direct edge between them (they correlate without causation — the trap).
  A hidden variable must be exogenous: NEVER give a mechanism to a hidden variable (no hidden
  mediators, no hidden-to-hidden chains — such a spec is invalid and will be rejected).
- Mechanism kind: mark an accounting relation (e.g. profit = revenue - cost) with
  kind='identity' and noise_scale=0 — it is bookkeeping, not a causal law, and do() on it is
  refused. A decision rule may be marked kind='policy' (an honesty label). Default is 'law'.
- Noise family: 'noise_family' may be 'gaussian' (default), 'laplace' (heavy-tailed), or
  'uniform' (bounded) on a mechanism or root variable. Non-Gaussian noise makes a linear world
  MORE identifiable from observational data alone — use it only when the structure target asks.
- A REGIME flip = a binary disturbance named as 'regime' on a mechanism, with a key coefficient's
  SIGN FLIPPED in 'regime_terms' vs 'terms' (a lever's effect reverses between regimes)."""

# How much structural difficulty to inject — the complexity knob that spreads the benchmark.
_COMPLEXITY = {
    "easy": "Structure target: keep it transparent — a mostly-direct causal chain or two, with NO "
    "hidden confounder and NO regime flip. The world should be relatively easy to recover.",
    "standard": "Structure target: include exactly ONE hidden confounder and ONE regime flip.",
    "hard": "Structure target: make it genuinely deceptive — TWO OR MORE hidden confounders (each "
    "a common cause of 2+ observed variables) AND TWO regime flips. The structure must not be "
    "guessable from the variable names.",
    "adversarial": "Structure target: the obvious common-sense guess from the variable NAMES must "
    "be WRONG, so a name-only guesser scores near chance. Use these levers (keep every declared "
    "edge detectable — do NOT make a true edge invisible by cancellation):\n"
    "  1. PHANTOM EDGE: pick two variables a reader would 'obviously' link causally and make them "
    "have NO direct edge — instead a hidden confounder makes them merely correlate.\n"
    "  2. REVERSED EDGE: where intuition says A causes B, declare the true edge B -> A.\n"
    "  3. FLIPPED REGIME: take a 'known' positive relationship and flip its sign in a regime, so "
    "its pooled effect contradicts the naive expectation.\n"
    "  4. ROLE MISDIRECTION: do NOT give the controllable lever the obvious DIRECT edge to the "
    "outcome its role implies — route its real influence through an OBSERVABLE mediator (lever -> "
    "observable -> outcome, with no direct lever -> outcome edge), so the structure is not "
    "guessable from the roles alone either.\n"
    "Name variables evocatively (real operational terms) so the misdirection is sharp, but the "
    "true mechanism follows the levers above, not the names or roles.",
}


def randomized_target(template_seed: int) -> str:
    """A batch-seeded structure target — the F7 held-out-template remedy.

    The fixed template (5-9 variables, ONE confounder, coefficients 0.5-2.0, noise 0.3) is public
    in this repo, so a test-taker can fit the *generator* instead of doing discovery (the measured
    leak floor: role/template guessing scores F1 0.435 with zero data). Randomizing the
    distributional facts per batch — from a seed the operator keeps private — breaks that fit:
    the *schema* stays public, the batch's *distribution* does not. Reproducible per seed.
    """
    rng = random.Random(template_seed)  # noqa: S311 — batch variety, not cryptography
    n_low = rng.randint(4, 7)
    n_high = n_low + rng.randint(2, 4)
    confounders = rng.randint(0, 3)
    flips = rng.randint(0, 2)
    coeff_low = round(rng.uniform(0.3, 0.8), 1)
    coeff_high = round(rng.uniform(1.2, 2.5), 1)
    noise = round(rng.uniform(0.15, 0.6), 2)
    return (
        f"Structure target (randomized batch template): {n_low} to {n_high} variables; exactly "
        f"{confounders} hidden confounder(s); exactly {flips} regime flip(s); coefficients "
        f"roughly {coeff_low}-{coeff_high} in magnitude; noise_scale around {noise}. These "
        "numbers OVERRIDE the defaults above for this batch."
    )


_TEMPORAL_CLAUSE = (
    "This is a TEMPORAL operation that evolves over time. Use lagged terms (set a term's 'lag' to "
    "1 or 2) for delayed effects, and give at least one variable an autoregressive term (its own "
    "past, lag 1). Keep linear autoregression stationary: a variable's own-past coefficients must "
    "sum to below 1 in magnitude. A self-loop may use a nonlinear transform only if it is bounded "
    "(tanh); square/cube/relu/abs on a self-loop are explosive and will be rejected."
)
_CLAIM_CLAUSE = (
    "Identify the operation's FOCUS PAIR in 'claim': the observed variable that embodies the "
    "prompt's CAUSE (what the user asks about as the driver) and the observed variable that "
    "embodies its OUTCOME (the effect they care about — usually the outcome KPI). If the prompt "
    "poses a specific 'does X affect Y?' question, claim.cause and claim.outcome MUST be the "
    "observed variables standing in for X and Y (never a hidden variable). Under ROLE MISDIRECTION "
    "the cause need not have a direct edge to the outcome — the claim records the user's intent, "
    "not the true wiring. Omit 'claim' only if the prompt implies no specific pair."
)
_CLOSING = (
    "The world should be plausible for the described operation. These worlds are fictional; do not "
    "model any real system. Return ONLY the structured world."
)


def _system(complexity: str, *, temporal: bool = False, template_seed: int | None = None) -> str:
    """Assemble the system brief for a complexity level (optionally temporal/randomized)."""
    if complexity not in _COMPLEXITY:
        msg = f"unknown complexity {complexity!r}; choose from {sorted(_COMPLEXITY)}"
        raise ValueError(msg)
    parts = [_SYSTEM_BASE, _COMPLEXITY[complexity]]
    if template_seed is not None:
        parts.append(randomized_target(template_seed))
    if temporal:
        parts.append(_TEMPORAL_CLAUSE)
    parts.append(_CLAIM_CLAUSE)
    parts.append(_CLOSING)
    return "\n\n".join(parts)


class ClaudeAuthor:
    """Authors a :class:`WorldSpec` from prose via an injected ``instructor`` Claude client."""

    def __init__(  # noqa: PLR0913 — keyword-only construction knobs for the live adapter
        self,
        client: instructor.Instructor,
        model: str = DEFAULT_AUTHOR_MODEL,
        *,
        complexity: str = "standard",
        temporal: bool = False,
        template_seed: int | None = None,
        max_tokens: int = _MAX_TOKENS,
        max_retries: int = _MAX_RETRIES,
    ) -> None:
        """Store the client, model, and the system brief for the chosen complexity level."""
        self._client = client
        self._model = model
        self._system = _system(complexity, temporal=temporal, template_seed=template_seed)
        self._max_tokens = max_tokens
        self._max_retries = max_retries

    def author(self, prompt: str, *, feedback: str | None = None) -> WorldSpec:
        """Author a world from ``prompt``; ``feedback`` re-asks after a failed gate."""
        # `messages` is provider-shaped (OpenAI-style dicts); the precise param type lives in the
        # provider SDK, so it crosses the seam as Any rather than leaking those types into our code.
        messages: Any = self._messages(prompt, feedback)
        spec_model: WorldSpecModel = self._client.chat.completions.create(
            model=self._model,
            max_tokens=self._max_tokens,
            max_retries=self._max_retries,
            response_model=WorldSpecModel,
            messages=messages,
        )
        return spec_model.to_spec()

    def _messages(self, prompt: str, feedback: str | None) -> list[dict[str, str]]:
        """Build the chat messages: the standing system brief, the prompt, and any gate feedback."""
        user = f"Operation to model:\n{prompt}"
        if feedback is not None:
            user = f"{user}\n\nRevise your previous world. {feedback}"
        return [{"role": "system", "content": self._system}, {"role": "user", "content": user}]


def build_claude_author(
    model: str = DEFAULT_AUTHOR_MODEL,
    *,
    complexity: str = "standard",
    temporal: bool = False,
    template_seed: int | None = None,
    api_key: str | None = None,
) -> ClaudeAuthor:  # pragma: no cover - real provider wiring, exercised only in live runs
    """Construct a live Claude author; needs the ``llm`` extra and an Anthropic API key in env."""
    import instructor  # noqa: PLC0415 - lazy: the provider SDK is an optional `llm` extra
    from anthropic import Anthropic  # noqa: PLC0415

    client = instructor.from_anthropic(
        Anthropic(api_key=api_key, timeout=_REQUEST_TIMEOUT_S, max_retries=_HTTP_RETRIES)
    )
    return ClaudeAuthor(
        client, model, complexity=complexity, temporal=temporal, template_seed=template_seed
    )
