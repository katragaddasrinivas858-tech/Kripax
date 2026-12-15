# AI Agent Pipeline — Prompts, Model Config, and Known Limitations

Reference doc for every LLM call this app makes. Written after auditing
`apps/api/app/services/tailoring.py`, `apps/api/app/routers/ai.py`, and
`apps/api/app/services/ai_engine/*` against this repo's actual `.env`
configuration (not just the code's hardcoded defaults).

## Models (2026-12-09)

Every call runs on **`gpt-6-luna`** ($0.10 / $0.50 per 1M input / output
tokens), the user's choice on 2026-12-09. The models are the defaults in
`apps/api/app/core/config.py`; no deploy environment sets them.

```
openai_model_light    = gpt-6-luna   # "fast" and "pro" tiers
openai_model_main     = gpt-6-luna   # "premium" tier
openai_model_standard = gpt-6-luna   # "standard" tier
openai_model_research = gpt-6-luna   # company research with web search
```

Each can be overridden with `OPENAI_MODEL_LIGHT`, `OPENAI_MODEL_MAIN`,
`OPENAI_MODEL_STANDARD` or `OPENAI_MODEL_RESEARCH`; leave them unset unless
an override is deliberate. Every model used must be listed in
`ai_budget._PRICES_PER_MILLION` (a test checks), and a model change means
re-timing a tailor, running `evals.runner` and `evals.prep_runner`, and
repricing `CREDIT_COSTS` in `app/core/credits.py`.

Measured on 2026-12-09, one tailor of the 23-point `long_backend` résumé
with a fresh JD read:

| Models | Cost | Time | Eval notes (vs gpt-6.2-sol) |
|---|---|---|---|
| gpt-6-luna, every step | $0.0096 | 46s | specificity 1.0, word growth 1.20, 4% of rewrites reverted |
| gpt-4.1-mini + gpt-4o-mini | $0.018 | 51s | specificity 0.96, word growth 1.45, 21% reverted |
| gpt-6.2-sol (main) + gpt-6-luna | ~$0.19 | 79-87s | baseline: 1.0, 1.19, 0% |
| gpt-5.6-sol (main) + gpt-5.6-luna | $0.54 | 77s | not run |

The tiers stay separate so one step can move to another model on its own
later.

### History

- Until 2026-12-07 the settings were `OPENAI_MODEL_FAST` /
  `OPENAI_MODEL_PREMIUM`. The code defaulted to `gpt-5.6-luna` /
  `gpt-5.6-sol`, but deploy environments set them to `gpt-4o-mini` /
  `gpt-4.1-mini` (copied from an old `.env.example`), so production ran those
  ("fast" and "pro" on the fast model, "premium" on the premium one).
  Sections below dated before 2026-12-07 describe that setup.
- 2026-12-07 (58bbb90): the settings were renamed so the old variables are
  ignored; `gpt-6.2-sol` for analysis, tailoring and interview prep,
  `gpt-6-luna` for reading uploads. JD analysis, the semantic check, the gap
  filler, number questions and point rewrites moved to the "premium" tier.
- 2026-12-09: `gpt-6-luna` for everything, credits back to their earlier
  prices (tailor 10, analyze 1, interview questions 5, follow-up 3). The old
  variables were deleted from Render.

OpenAI is the only provider. `apps/api/app/services/ai_engine/factory.py`
returns `OpenAIProvider` (`apps/api/app/services/ai_engine/openai_provider.py`)
for **every** agent call in the app. A Gemini provider existed until
2026-09-19 and was removed; the history below still mentions it.

### Cost bounds (2026-10-12)

`app/core/ai_budget.py`, enforced inside `OpenAIProvider` before every call:

- Job-description text in a prompt is trimmed to 12,000 characters at a
  paragraph break (`jd_for_model`) — above every real JD so far (max 9,165).
- A single call whose system + user text is over 60,000 characters is
  refused before it's sent (`AIInputTooLargeError` → 422 to the user).
- A site-wide ceiling pauses AI for the rest of the UTC day once that day's
  spend, priced from `ai_usage_events`, reaches `AI_DAILY_SPEND_LIMIT_USD`
  (`AIPausedError` → 503). Prices live in `_PRICES_PER_MILLION`; a model
  not listed there is priced as expensive, so add any new model to it.

Every charged endpoint refunds when its model call raises, so neither error
costs the user credits.

### Confirmed bug (2026-08-13): 4096 output tokens is too low, and it was silently killing entire tailoring runs

`GeminiProvider` deliberately sets `max_output_tokens=16384`
(`gemini_provider.py:20`), with a comment explaining Agent 3 (the bullet
rewriter) can legitimately need 8k–16k output tokens to rewrite a full
resume's worth of bullets. `OpenAIProvider` under this `.env` was capped at
**4096**. This was flagged below as a theoretical risk; it turned out to be
an active one. Reproduced directly against a real user's resume/JD: the
Prep Questions call's structured-output JSON was cut off mid-string by the
token cap (`gpt-5.6-luna` is a reasoning model — reasoning tokens share the
same `max_output_tokens` budget as the visible output, so the visible JSON
can run out of budget before it's complete), and the resulting
`pydantic.ValidationError` (`Invalid JSON: EOF while parsing a string`)
propagated out of `run_tailoring_pipeline`'s `asyncio.gather(...)` call and
discarded an already-successful Agent 3 bullet rewrite along with it —
every "Tailor Resume" click for that user was failing outright, not just
losing prep questions.

Fixed in two parts:
1. **`.env`**: `OPENAI_MAX_OUTPUT_TOKENS` raised to `16384` (matching
   Gemini's proven-safe cap) locally. This is a per-environment variable —
   the production value on Render must be updated separately; it is not
   controlled by this repo.
2. **Code (`tailoring.py`, `run_tailoring_pipeline`)**: the Agent 3 / Prep
   Questions `asyncio.gather` now uses `return_exceptions=True`. Agent 3
   failing is still fatal (re-raised — there's no tailored resume without
   it). Prep Questions failing is now non-fatal: it's logged and the
   pipeline returns with an empty `prep_questions` list instead of
   discarding a successful bullet rewrite. This is defense-in-depth on top
   of the token-cap fix, not a replacement for it — Agent 3 itself has no
   equivalent fallback (per rule 5 below, a partial rewrite is unacceptable,
   so raising the cap is the only real fix for Agent 3's exposure).

### Per-call output-token ceilings (2026-08-17)

`OpenAIProvider.complete()` / `complete_structured()` now accept an optional
`max_output_tokens` override per call (falling back to the provider's
`OPENAI_MAX_OUTPUT_TOKENS` default, 16384, when omitted) plus a `call_name`
label used only for logging. Every call site in `tailoring.py` and
`routers/ai.py` now passes both, replacing the single blanket 16384-token
ceiling every call used before.

The reasoning: `max_output_tokens` isn't a direct cost lever by itself —
billing is by tokens actually generated, not the ceiling — but the models
used (`gpt-5.6-luna` then, `gpt-6-luna` now) are reasoning models whose **invisible reasoning tokens share the same
output budget and are billed the same as visible output**. A call with a
small, fixed-shape output (a handful of keyword lists, 2-3 interview
questions, one rewritten bullet) gets no quality benefit from a 16384-token
ceiling, and a needlessly high ceiling only gives the model more room to
reason longer than the task needs. Agent 2 and Agent 3 are the exception —
their output is one JSON entry per resume bullet, so it genuinely scales
with resume size, and both keep the full 16384 ceiling (matching
`GeminiProvider`'s original Agent 3 reasoning). See the constants and
comment at the top of `tailoring.py` (`_MAX_TOKENS_*`) for the exact value
per call site. Every value keeps a wide safety margin over its realistic max
output specifically so this doesn't reintroduce the 4096-was-too-low
truncation bug above — this is a headroom trim, not a re-run of that mistake.

### Token-usage telemetry now exists

`OpenAIProvider` and `GeminiProvider` both capture `response.usage` /
`response.usage_metadata` after every call and log it at INFO level under
the `"app"` logger as `ai_usage call=<call_name> tier=<model_tier>
model=<model> input_tokens=... output_tokens=... reasoning_tokens=...
total_tokens=...` (Gemini's line omits `reasoning_tokens`, which OpenAI's
Responses API doesn't expose either unless the model actually used
reasoning tokens — logged as `None` when absent). This is the way to verify,
from real production data rather than the char-count estimates below,
whether the new per-call ceilings above are sized correctly — grep server
logs for `ai_usage call=agent2_semantic_map` etc. to see real per-call-site
consumption. Any token-count figures quoted below are still **estimates
from fixed system-prompt sizes** (measured directly, ~4 chars/token
heuristic), not observed data.

### Cost-reduction pass (2026-09-03): premium Agent 3, lazy prep questions, usage ledger + tailor quota

Driven by unit-economics for a paid plan (target: ~$0.02–0.04 per tailored
résumé). Four changes:

1. **`_agent3_write` moved from `"pro"` → `"premium"`.** With
   `OPENAI_MODEL_FAST` set to a small model, Agent 3 (fact-locked rewrite of
   every bullet in one call) is the call most prone to dropped bullets /
   fabricated metrics / truncated JSON. It now shares the premium model with
   Agent 2. Every other pipeline call still requests `"fast"`/`"pro"` and
   lands on the fast model.
2. **Prep questions are lazy.** `run_tailoring_pipeline` no longer calls
   `get_or_generate_prep_questions` (that was ~15–20% of a run's tokens and
   most tailors are never followed by interview prep). `GET
   /ai/sessions/{id}/questions` now generates + persists them on first view;
   subsequent reads are a plain query. `run_tailoring_pipeline`'s `db` param
   is now unused (kept for signature stability).
3. **`ai_usage_events` ledger.** `app/core/usage.py` provides
   `record_ai_usage(user_id, action)` — an async context manager that
   collects every `record_call(...)` the providers emit and writes one
   `ai_usage_events` row per LLM call (its own session; never raises into the
   caller). Wrapped around the tailor background task, `/ai/analyze`,
   `/ai/rewrite-bullet`, and the lazy prep-questions path. `cover_letter` /
   `parse_resume` / `create_jd` are not wrapped yet (one-line each).
4. **Credit metering** (`app/core/credits.py`, table `subscriptions`, migration
   017) — replaces the interim `TAILOR_MONTHLY_LIMIT` count check.
   `spend_credits(db, user_id, "tailor")` at the top of `POST /ai/tailor`
   resolves (lazily creates) the user's `subscriptions` row, deducts
   `CREDIT_COSTS["tailor"]` (10), or returns **402**. Free plan =
   `PLAN_CREDITS["free"]` (50 = 5 tailors), a one-time grant that never
   refills (`current_period_end` NULL); paid plans refill every 30 days once
   billing sets that column. Since 2026-10-09 every action that calls a
   model is priced and enforced: `tailor` 10, `generate_resume` 3,
   `cover_letter` 3, `prep_questions` 2, `rewrite_bullet` 1,
   `restructure_notes` 1, `analyze` 1, `parse_resume` 1. `analyze` and
   `prep_questions` can be served without a model (cached analysis, an
   existing question set), so they use `require_credits` up front and
   `charge_credits` only once a model actually ran (`record_ai_usage` yields
   the calls it saw). `GET /me/subscription` returns the balance + cost table. Payment-provider
   integration (Razorpay webhook → set plan/refill) is deferred until GST.

### Content-quality prompt upgrade (2026-08-17): responsibility-alignment, not just keyword injection

Three rounds of research (ATS mechanics, keyword-vs-responsibility alignment,
and higher-leverage LLM-quality techniques) drove a set of prompt/schema
changes aimed at two confirmed problems: (1) `pdf.py`'s keyword highlighter
had no word-boundary anchoring (`Java` falsely bolded inside `JavaScript`,
`React` truncated inside `ReactJS`) — fixed by porting `ats.py`'s
`_exact_pattern` alphanumeric-lookaround approach into
`_highlight_keywords`; and (2) tailored bullets read as keyword-stuffed
rather than genuinely tied to what the JD's role actually does.

**Reasoning-first structured output** (`BulletMapping` and `RewrittenBullet`
in `tailoring.py`): both models now declare a `reasoning: str = ""` field
*first*, before any other field. The Responses API generates structured
fields in schema-declaration order, so this forces Agent 2 to reason about
which JD responsibility a bullet serves (and Agent 3 to reason about
fact-lock/specificity) before committing to the rest of the entry — same API
call, no new cost, small output-token increase (well inside the existing
16384 ceiling on both calls, which was already sized for one full JSON entry
per resume bullet).

**New responsibility-alignment fields, threaded through all three agents:**
- Agent 1 (`_AGENT1_SYSTEM` / `JDAnalysis`) now extracts `core_responsibilities`
  — the JD's actual duty lines ("owns X", "partners with Y on Z"), distinct
  from the tool/theme/methodology lists it already pulled out.
- Agent 2 (`_AGENT2_SYSTEM` / `BulletMapping`) now names
  `jd_responsibility_addressed` per bullet — which specific responsibility
  (if any) the transformation serves — before choosing REINFORCE/REFRAME/
  INJECT/SKIP (rule 3, "RESPONSIBILITY-FIRST REASONING"). Rule 5,
  "SPECIFICITY OVER JD-MIRRORING", is the explicit anti-genericness guardrail:
  a bullet that becomes vaguer just to match the JD is a failure even if it
  scores better. INJECT also now carries a density cap (rule 4) — the same
  keyword can't be injected into more than 2-3 bullets unless the JD itself
  repeats it 3+ times, guarding against a term getting stuffed everywhere.
- Agent 2 also receives `jd_terms_only_in_skills` (2026-11-01): JD terms the
  résumé lists under Skills that no bullet shows in use — the same list the
  ATS check warns on (`ats_check.skills_only_terms`). `MappingPlan` opens with
  `listed_skill_placements` (term → bullet, with a ≤8-word quote of the work
  the skill does, or `""`); `apply_listed_skill_placements` adds each placed
  term to its bullet's keywords as spelled and strips any unplaced or
  badly-quoted term from every bullet. Eval results: `apps/api/evals/README.md`.
- Agent 3 (`_build_agent3_system`) rule 1 reframes keyword injection as a
  byproduct of demonstrating `jd_responsibility_addressed`, not the goal
  itself; rule 3, "PRESERVE SPECIFICS", is the last-line-of-defense version
  of the same anti-genericness guardrail, applied at final-text time.

**Other prompt additions to Agent 3, same call, no new cost:**
- Rule 4 adds action-verb variety (don't open more than one bullet with the
  same verb unless no synonym fits — a known LLM regression-to-a-few-verbs
  failure mode).
- Rule 5 adds acronym/full-form pairing on first use (e.g. "Search Engine
  Optimization (SEO)") — some ATS platforms index only the literal string
  present.
- Rule 6 adds tense consistency (past tense throughout, including the
  current role) — ATS itself barely cares which tense, but mixed tense
  across 40-80 independently-rewritten bullets is a real LLM risk.
- Rule 12, "SENIORITY-AWARE EMPHASIS", passes `seniority_indicators` (already
  extracted by Agent 1, previously unused beyond keyword injection) into
  Agent 3 so IC/management/executive bullets get different rhetorical
  emphasis (technical depth vs. team scope vs. strategic outcomes), not just
  different keywords. `run_tailoring_pipeline` threads
  `analysis.jd_analysis.seniority_indicators` into `_agent3_write` for this.
- A `<examples>` block gives Agent 3 one concrete bad (keyword-stuffed) and
  one good (specific + responsibility-demonstrating) bullet transformation —
  few-shot exemplars for single-turn stylistic control, evidenced as a strong
  complement to (not replacement for) rule-based instructions.

**Explicitly not implemented this round** (flagged as real gaps, deliberately
deferred — see git history / conversation record for the reasoning): embedding-based
semantic matching for `ats_score`/`missing_skills` (lowest ROI of the
research findings — `ats.py`'s existing 3-pass matcher already beats naive
keyword-only matching, and true embeddings would need a new API dependency
for a UI metric, not the bullet text users read); auto-tailoring the
Summary/Objective field inside `run_tailoring_pipeline` (needs a new agent
call, real added cost per run); and reintroducing a JD-title-matching
headline field (conflicts with an earlier explicit product decision to
remove it).

### Document-level ATS parseability audit + fix (2026-08-17)

A follow-up deep-research pass (three parallel tracks: recruiter psychology,
document/template-level ATS parseability, and per-platform ATS behavior)
found a critical, previously-unknown bug via direct empirical testing —
rendering real resumes through the actual pipeline and extracting text with
pdfminer, the same way an ATS would, rather than trusting how the PDF looks
on screen.

**The bug:** every one of the 5 templates used `display:flex;
justify-content:space-between` (or, for `ats_sidebar`'s skills list, CSS
`columns: 2`) to lay out a title on the left and a date range / skill on the
right. WeasyPrint 68.0 emits PDF text content streams for anything visually
right-pushed or column-reflowed by *paint position*, not DOM order — so
every job/education date range was silently dumped at the very end of
ATS-extracted text, disconnected from the role it belongs to. This is
invisible on screen; it only shows up when the text layer is actually
extracted. Real impact: any ATS computing years-of-experience or associating
a date with a role got garbage, for every resume this tool ever generated.

**Why the fix took two attempts:** the first fix replaced the flex row with
a two-cell `<table>` (mirroring the technique already safely used for
bullets) and *appeared* to work — but only by luck of test data length.
Direct empirical bisection (see `tests/test_pdf_ats_text_order.py`'s
docstring) found the real root cause is broader: **any** mechanism that
visually right-aligns or right-pushes text with slack space — flex
`justify-content`, `float: right`, and even a plain table cell whose column
is wider than its content — makes WeasyPrint reorder that text's paint
position. It reproduces with short titles/companies and not with long ones,
so a spot-check with realistic sample data would not have caught it. The
only combination that stayed correct regardless of content length is **pure
inline normal-flow text** — no separate box/column for the date at all. All
5 templates now render title+dates as `<div>{{ title }} <span>| {{
dates }}</span></div>`, not a flex row or table. `ats_sidebar`'s skills list
also dropped `columns: 2` for the same class of reason (second-column items
extracted after the next section's heading).

`tests/test_pdf_ats_text_order.py` is a permanent regression test —
parametrized across all 5 templates, using deliberately SHORT title/company
content (the case that actually catches this bug class) — asserting every
date stays adjacent to its role in pdfminer-extracted text. Requires
`pdfminer.six` (dev-only, `requirements-dev.txt`) and the same system-level
WeasyPrint libraries `test_pdf.py` already needs; skips gracefully if either
is unavailable.

**Also fixed the same pass:** `BANNED_GENERIC_PHRASES`
(`resume_spec.py`) now bans "spearheaded", "leveraged", "orchestrated",
"pivotal", "delve" — independently cited across 5+ 2026 sources as the
most-flagged AI-generated-resume tells; "spearheaded" was previously an
example verb in Agent 3's own prompt (now swapped for "Launched"). Agent 3
rule 4 also now explicitly says quantification isn't mandatory on every
bullet — a specific, concrete bullet with no number is better than one that
forces or fabricates a weak metric to fit the `[Action Verb] + [Method] +
[Impact]` format.

### Fluency grade and polish pass (2026-12-13): a 0–5 score per point, one rewrite call, and a variable surcharge

Every résumé point now gets a 0–5 English-fluency grade on top of the
JD-keyword score ATS has always computed — nothing before this measured
whether a point reads as fluent English at all. The new module is
`app/services/fluency_grader.py`; `grade_and_uplift()` is the orchestrator
both `run_tailoring_pipeline` and `POST /ai/rewrite-bullet` call.

**The grade is `clamp(llm_band - sum(deductions), 0, 5)`.** `grade_fluency()`
asks the model for a coarse *integer* band 0–5, judging a point's wording in
isolation — no JD, no mapping plan, no other point's text, so the score
can't be nudged by what the rest of the pipeline is trying to achieve with
that point. `deductions()` is a separate, deterministic regex table
(`DEDUCTION_WEIGHTS`: passive voice 1.0, weak opener 0.5, first person 1.5,
third-person narration 1.0, a banned phrase 0.5, over the 35-word cap 0.5,
present-tense-opener inconsistency 1.0) that supplies the decimal — pure, no
AI call, no I/O, no DB, the same reasons `bullet_guard.py` gives for staying
a leaf. The split exists because an LLM judge is only reliable to the
nearest whole band; sourcing the decimal from the model too would make the
`< 3.0` uplift threshold fire on sampling noise instead of a real defect.

**Uplift target:** `target_for(grade)` returns 3.5 if `grade < 3.0`, else
`min(5.0, grade + 0.5)`. `NO_HEADROOM_AT = 4.5` skips a point that's already
past where another half-point is worth chasing — the grader's own
resolution (an integer band) can't distinguish a 4.5 from a 5 anyway, so
spending a call to find out would buy nothing.

**Points below target get one batched rewrite** (`uplift_fluency`), under an
absolute fact lock matching Agent 3's own (every proper noun, metric and
technology must survive verbatim; "unchanged is success" is itself a correct
answer), then a re-grade of only the points that actually changed and
survived the keyword guard below — a rewrite identical to its input can't
score differently, so re-grading it would spend tokens to learn nothing.

**A keyword-loss guard reverts an uplift that drops a JD phrase**
(`_keywords_lost`), matched with `app.services.ats._exact_pattern` — the
same matcher the ATS score itself uses, so "the keyword survived" means
exactly "the keyword still scores" (a benign tense fix still matches; a
reorder or substitution doesn't). This is the one place fluency *reverts*
text instead of only flagging it — the opposite of `bullet_guard`'s "flag,
never revert" contract, and deliberately so: a dropped keyword is an
objective regression against a score this module computes itself, so
reverting costs nothing but a missed polish on one point. A possibly-invented
metric (what `bullet_guard` watches for) can only be judged by the
candidate, who alone knows whether "cut latency 40%" is true — reverting
that silently would take a decision away from the one person qualified to
make it, so `bullet_guard` flags and leaves the rewrite in place instead.

**Pipeline placement:** `grade_and_uplift` runs in `run_tailoring_pipeline`
between `_vary_opening_verbs` and `_guard_writer_output` — after the
verb-variety pass (so a point's grade can't be silently invalidated by a
later verb swap) and before the fact-lock guard (so uplifted text, which is
LLM-authored prose standing in for Agent 3's own words, gets the same
fact-lock coverage Agent 3's own output gets). It also runs on `POST
/ai/rewrite-bullet`, on the single rewritten bullet, after `provider.complete()`
and before that handler's existing `guard_rewrite` call — `guard_rewrite`'s
own docstring is explicit that it only ever returns reasons and never edits
the text, so the fact lock has to run last, against whatever text the polish
pass left behind, to cover both the model's first draft and anything the
polish changed.

**Pricing.** `tailor` stays 10 credits, charged up front exactly as before.
After grading, `N` = the number of points that actually entered the uplift
batch (every outcome except `already_at_target`/`no_headroom`/`not_graded`),
and `polish_surcharge(N) = min(5, ceil(N / 4))` (`app/core/credits.py`) is
charged as *extra* credits — `spend_extra_credits`, not a second
`spend_credits` call — before the uplift model call runs. A clean résumé
(`N` = 0) never calls the billing callback at all, so it still costs exactly
10; a résumé with every point below target costs up to 15. If the surcharge
can't be afforded, `spend_extra_credits` returns `False`, every batched point
is marked `"uplift_unaffordable"` (kept distinct from `"shortfall"` — one
means "never tried, for a billing reason," the other "tried, and the rewrite
still fell short"), the uplift call is never made, and Agent 3's text
stands. The run never fails for this — declining is a successful outcome,
not an error.

`rewrite_bullet` stays 1 credit; the polish adds +1, only if the reworded
point grades below target (max 2 total), spent the same way via
`spend_extra_credits(db, uid, 1, "rewrite_bullet", ...)` after the base
rewrite is already in hand — an unaffordable polish just means the candidate
keeps the rewrite they already paid for, not a 402 on an optional add-on.

**No new `CREDIT_COSTS` key for either surcharge — on purpose, and worth
watching for.** `ENFORCED_ACTIONS = set(CREDIT_COSTS)`, so a label absent
from that dict makes `_exempt()` return `True` and the surcharge would
silently never be charged to anyone. Both surcharges are charged under the
existing `"tailor"` / `"rewrite_bullet"` action names instead — the polish
isn't an action in its own right, it's more of whichever action already paid
the base cost, which also keeps Admin Analytics' per-action grouping correct
for free. The surcharge is committed immediately after `spend_extra_credits`
succeeds, before the uplift model call runs: `spend_credits`'s own docstring
warns that an uncommitted deduction holds the `Subscription` row's lock
across a long call, blocking every other paid request the user makes until
it finishes.

**Where it's persisted.** `TailoringSession.fluency_grades` (migration 069,
a nullable JSONB column) holds `{"points": {bullet_id: {grade_before,
grade_after, target, llm_band_before, llm_band_after, deductions_before,
deductions_after, outcome, shortfall_reason}}, "polish": {"needed",
"credits_charged", "skipped"}}`. It's an envelope rather than a flat
per-point map because the per-point records alone can't reconstruct what was
actually billed: `credits_charged` reads 0 both when no polish was needed
*and* when the user's balance couldn't cover it, so re-deriving a charge
from `needed` at read time would report a charge that was never made.
`tailoring.py` builds the envelope with `needed` and leaves
`credits_charged`/`skipped` as placeholders (`0`/`""`) — it stays
deliberately ignorant of credits, the same reason `grade_and_uplift` takes
an `approve_uplift` callback instead of a price; only `routers/ai.py`'s
background task, which actually ran that callback and knows what it
charged, fills the two fields in before the row is saved. `skipped` reads
`"insufficient_credits"` exactly when polish was needed and nothing was
charged for it, and `""` otherwise (not needed at all, or needed and
charged).

**What the API returns.** Both session reads — `GET /ai/sessions/latest`
and `GET /ai/sessions/{id}` — carry `"fluency_grades"` beside
`"quantify_prompts"`, `{}` for every session tailored before migration 069
(the web app reads that as "no grades, show nothing", not as an error).
`RewriteBulletOut` gains four defaulted fields — `fluency_grade` (the final
0–5, `grade_after` when an uplift ran else `grade_before`), `fluency_target`,
`fluency_outcome` and `fluency_shortfall`. They are deliberately separate
from `reverted_reasons`: the review screen does `setBulletDecision(key,
flags.length > 0 ? "reject" : "accept")`, so folding a fluency note into that
array would silently un-tick points the fact lock was happy with. A point
that merely reads awkwardly is not a factual risk and must not be gated like
one.

**One guard against a paid run vanishing.** The router reads
`result.fluency_grades["polish"]` on the success path, *outside* the
try/except that wraps the pipeline — so it is shape-checked with `isinstance`
and read with `.get()`. The envelope's contract makes both keys present, but
an unguarded `KeyError` there would escape `_run_tailoring_background`
uncaught and leave the session `"pending"` forever on a run the user had
already been charged for.

**Not yet measured.** No one has timed a tailor with the fluency grader and
uplift calls turned on, so the $0.0096 / 46s figures in the Models table at
the top of this doc don't include them. Expect at least one extra
`"premium"`-tier call per tailor (the grade) and a second (the uplift, plus
a re-grade of whatever it touched) on any résumé with real headroom below
target — no measured cost or latency number exists yet for either.

> **Superseded in part (2026-12-15):** the `target_for(grade)` rule described
> above — "3.5 if under 3.0, else `grade + 0.5`" — is no longer what a
> "Tailor Resume" run actually uses for its per-point target. It is still the
> *code* in `target_for()`, and it is still exactly what runs for the
> single-bullet `POST /ai/rewrite-bullet` path described in this section. But
> for a full tailor, every point now shares one target derived from the
> candidate's own writing, not `grade + 0.5` per point. See
> `docs/2026-12-15-matching-the-author-s-english.md` for the replacement and
> the reasoning; the short version follows.

### Matching the author's own register (2026-12-15): one target per résumé, not one target per point

The `grade + 0.5` rule above let each point chase its own ceiling
independently, which could leave some bullets reading more sophisticated
than the candidate actually writes — the résumé no longer read as though one
person wrote all of it. The fix adds a document-level step before Agent 3
ever writes:

`_original_points(resume_content)` grades the candidate's own, untouched
bullets — `grade_fluency(..., call_name="fluency_grade_author")`, run via
`asyncio.gather` *alongside* `analyze_jd_match` rather than awaited after it,
since the two share no ordering dependency. This costs one extra
`"premium"`-tier call and zero extra wall-clock latency. `author_band()`
takes the **mean** composite grade over every point the grader scored (never
the median, never a single point — the LLM band is reliable only to about
±1, and averaging over N bullets cuts that error by roughly `√N`).
`target_for_resume(band)` turns that mean into one shared target: `None` or
`< MATCH_FLOOR` (3.0) → `LIFT_TARGET` (3.5), same floor as before;
`>= MATCH_FLOOR` → the band itself, now read as a **cap** rather than a floor
to climb past.

That shared target does two things. `grade_and_uplift(..., resume_target=...)`
gives every point the same target instead of `target_for(grade_before)` each.
And, more importantly, the same number (as `register_ceiling`) reaches
**Agent 3's own system prompt** as a new rule — "REGISTER CEILING," "do not
write a sentence more elaborate than the candidate would write themselves" —
threaded through `_write_in_parts` → `_agent3_write` → `_agent3_call` →
`_build_agent3_system`, including the truncation-split recursion and the
multi-part `asyncio.gather`. This matters because the uplift step alone could
never have fixed the original complaint: it only ever raises points that
graded *below* target, never simplifies one that already reads above the
author's level, and by construction can't (its fact-lock rule leaves no
mechanism for making a sentence read as less sophisticated). The
over-elaborate prose is written by Agent 3 at first draft, so the fix has to
reach the writer, with the uplift's shared target as a backstop. The rule is
**omitted entirely**, not rendered as "None," when there is no ceiling (lift
mode, or the author grading failed open), and the following rules renumber
so there's never a gap.

`target_for()` itself is untouched and still used exactly as documented
above — by the single-bullet reword path, which has one point and no résumé
to average a band over.

The `polish` envelope (below) gains three keys for this: `author_band`
(nullable), `resume_target`, and `mode` (`"match"` | `"lift"`), the last
derived from `register_ceiling` rather than re-tested, so it can never
disagree with what Agent 3 actually received.

## Every agent / prompt call site

| # | Agent | Trigger | `model_tier` requested | System prompt size | `max_output_tokens` (`call_name`) |
|---|-------|---------|------------------------|---------------------|-------------------------------------|
| 0 | Company Intel (`_agent0_company_intel`) | Optional, only when a company name is given to Analyze/Tailor; cached per company | research model, with web search | 1,866 chars (~466 tokens) | 3000 (`agent0_company_intel`) |
| 1 | JD Deconstructor (`_agent1_parse_jd`) | Every "Analyze Description" and every "Tailor Resume" (cached on the JD) | `"premium"` | 1,284 chars (~321 tokens) | 3000 (`agent1_parse_jd`) |
| 2 | Semantic Mapper / planner (`_agent2_semantic_map`) | Every "Tailor Resume" only; parallel parts on résumés over 10 points | `"premium"` | 3,288 chars (~822 tokens) | 16384 (`agent2_semantic_map`), scales with bullet count |
| 3 | Precision Writer (`_agent3_write`) | Every "Tailor Resume" only; parallel parts as above | `"premium"` | 2,302 chars (~575 tokens, varies slightly with humanize tone) | 16384 (`agent3_write`), scales with bullet count |
| — | Fluency grader, author pass (`grade_fluency(..., call_name="fluency_grade_author")`, `fluency_grader.py`) | Every "Tailor Resume" only, on the candidate's own untouched bullets, gathered alongside Agent 1's `analyze_jd_match` (2026-12-15) | `"premium"` | 3,140 chars (~785 tokens) — same prompt as the default call below | 4000, same ceiling as `fluency_grade`, batched up to 40 points/call |
| — | Fluency grader (`grade_fluency`, `fluency_grader.py`) | Every "Tailor Resume" (grade of Agent 3's rewrites, then a re-grade of whichever points an uplift changed and the keyword guard didn't revert) and every `/ai/rewrite-bullet` | `"premium"` | 3,140 chars (~785 tokens) | 4000 (`fluency_grade`), batched up to 40 points/call |
| — | Fluency uplift (`uplift_fluency`, `fluency_grader.py`) | Only points that graded below target — a subset of the above, same trigger | `"premium"` | 3,255 chars (~814 tokens) | 8000 (`fluency_uplift`), batched up to 40 points/call |
| — | Summary (`summary_writer.py`) | Tailor Resume and the Builder's "Write summary" | `"premium"` | — | see `summary_writer._MAX_TOKENS` |
| — | Number questions (`_agent_quantify_questions`) | Every "Tailor Resume" | `"premium"` | — | `_MAX_TOKENS_QUANTIFY` (`quantify_questions`) |
| — | Semantic presence verify (`_verify_semantic_presence`) | Twice per "Tailor Resume" (pre + post re-score); once per "Analyze" | `"premium"` | ~1,250 chars (~314 tokens) | 4000 (`verify_semantic_presence`) |
| — | Gap filler (`_agent_gap_filler`) | Every "Tailor Resume" only | `"premium"` | ~1,200 chars (~308 tokens) | 4000 (`agent_gap_filler`) |
| — | Rewrite/Humanize bullet (`/ai/rewrite-bullet`, `apps/api/app/routers/ai.py`) | Per-click "Rewrite"/"Humanize" in the tailoring review | `"premium"` | 250–350 chars (~70–90 tokens) | 1200 (`rewrite_bullet`) |
| — | Prep Questions (`_agent4_generate_interview_questions`) | Save to JD (`POST /jd/{id}/prep-questions`), NOT the tailoring pipeline | `"premium"` | ~6,400 chars (~1,600 tokens) | 12000 (`prep_questions_interview`) |
| — | Prep answers (`_agent4_write_answers`) | Same Save to JD, right after the questions | `"standard"` | ~3,000 chars (~750 tokens) | 10000 (`prep_questions_answers`) |
| — | Follow-up answer | On request, per question | `"standard"` | — | `prep_followup_answer` |
| — | Cover letter (`write_cover_letter`) | "Generate Cover Letter" action | `"pro"` | ~1,000 chars (~250 tokens) | 3000 (`cover_letter`) |
| — | Builder generator (`resume_generator.py`) | Builder "Generate" | `"pro"` (three calls) | — | — |
| — | Résumé parser (`resume_parser._read`) | Upload | `"fast"` | — | `parse_resume` |
| — | Notes tidy (`/ai/restructure-notes`) | Notes canvas | `"fast"` | — | 2000 (`restructure_notes`) |

Every tier is `gpt-6-luna` today (see "Models" at the top). `"fast"` and
`"pro"` use `openai_model_light`, `"premium"` `openai_model_main`,
`"standard"` `openai_model_standard` (`openai_provider._model_for`).

A "Tailor Resume" run now makes **at least two** `fluency_grade*` calls
before any re-grade: one `call_name="fluency_grade_author"` over the
candidate's own original bullets (gathered alongside `analyze_jd_match`,
2026-12-15), then one default `call_name="fluency_grade"` over Agent 3's
rewrites. `call_name="fluency_grade"` can additionally appear **twice** in
the usage logs for one run that needed polish: once for that grade of every
rewritten point, once more for the re-grade of whichever points an uplift
actually changed and the keyword guard didn't revert. Those two are
literally the same `grade_fluency()` call reused by `grade_and_uplift`'s step
(e), not two different call sites — look for the second occurrence before
assuming the grader ran twice by mistake. So a single tailor can log
`fluency_grade_author` once and `fluency_grade` either once or twice,
depending on whether any point needed uplifting.

**Per "Tailor Resume" click:** Agent 1 (cached after a prior Analyze) →
semantic verify → Agent 2 → Agent 3 → semantic verify (on the tailored
résumé) → gap filler, plus optional Agent 0 if a company name was entered.
That's Agent 2 + Agent 3 (in parallel parts on longer résumés) plus the
summary, number questions, two semantic checks and the gap filler, all on
`gpt-6-luna`: about $0.01 a run. Prep questions are no longer part of this — they are made by Save to
JD.

**Per question set (2026-10-27):** two calls. Written in one premium call,
the likely answers stated details the résumé never said as things the
candidate did ("you used dual writes", "Jenkins pipelines") and the
follow-up then probed them, whatever the prompt said. The answers and first
follow-ups now come from a second, focused call on the standard tier (the
one follow-up answers already used, honestly). The budget model was tried
for it and invented details again. Measured on `experienced_backend_ic`:
$0.0033 per set before, $0.0276 after, so a set now costs 5 credits (was 3;
≈ $0.042 on the $5 / 600 plan). Checked by
`python -m evals.prep_runner run` (see `apps/api/evals/prep_runner.py`).

**Cost guardrail:** `POST /ai/tailor` calls `spend_credits(db, uid, "tailor")`
(`app/core/credits.py`) — deducts 10 credits from the user's `subscriptions`
row or returns 402. Every LLM call is also logged to the `ai_usage_events`
ledger via `app.core.usage.record_ai_usage` for per-user cost analytics. See
the 2026-09-03 section above for the credit model.

**Per "Analyze Description" click:** just Agent 1 (+ optional Agent 0) — no
resume rewriting, no pro-tier-in-name-only calls.
