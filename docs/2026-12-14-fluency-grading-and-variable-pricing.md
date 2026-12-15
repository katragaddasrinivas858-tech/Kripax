# English fluency grading and a bill that tracks it — before and after

Nothing in the pipeline measured whether a résumé point reads as fluent
English. Agent 3's prompt *instructs* grammatical output (rules 4–5) and
nothing afterward verified it — the same shape of gap the fact lock was in
before `bullet_guard.py` existed. This records the grader, its wiring, the
pricing change it pays for, and the five defects implementation exposed.

Tracked diff: 15 files, +918/−35. New: migration 069 (49 lines) and its test
(84). Already uncommitted from the prior session and now wired for the first
time: `fluency_grader.py` (996), `test_fluency_grader.py` (961),
`prose_patterns.py` (42). API suite 4392 passing; `test_fluency_grader.py`
56 → 62, `test_credits.py` +9 test functions, `test_credits_concurrency.py`
+2, `test_migration_069.py` 6 new. Web typecheck clean, 75/75 in the
feature's two test files.

See `docs/ai-pipeline.md` for the grader's prompts, token ceilings and
call-site table. This file records the decisions and what went wrong.

> **Superseded in part (2026-12-15).** Changed: the `>= 3.0` branch of
> `target_for()` — "else `grade + 0.5`, capped at 5.0" — described below as
> each point's uplift target is, for a full "Tailor Resume" run, no longer
> what fires. It is replaced by a single résumé-level **cap**
> (`target_for_resume`, reading `author_band()`'s mean over the candidate's
> own original bullets) that every point shares, so a résumé whose author
> already writes decently reads as one person's work throughout instead of
> each point separately climbing half a point past its own grade. Unchanged:
> the `< 3.0 → 3.5` lift rule below, the entire pricing model (`N`, the
> surcharge formula, the credit gate), the keyword-loss guard, and the fact
> lock — none of those are touched by that change. `target_for()` itself is
> also unchanged in code and is still exactly what the single-bullet
> `POST /ai/rewrite-bullet` path (described below) uses. See
> `docs/2026-12-15-matching-the-author-s-english.md` for the new mechanism.

---

## Grading the English

### Writing quality moved the score by exactly zero

**Before** — every input to the ATS score was a JD-phrase-presence signal.
`ats.blend_scores()` weighted matched/partial/missing verdicts by
requirement type and importance. Grammar, tense, voice and clarity
contributed nothing. Fixing a point's English moved the score by 0.00.

The only English checks that existed were `ats_check._quality_findings()` —
binary regex warnings (`_PASSIVE`, `_WEAK_OPENERS`, `_FIRST_PERSON`) on the
**export** path, carrying no score and reaching no decision.

**After** — every point carries `clamp(llm_band − Σ deductions, 0, 5)`.

### Why the grade is split in half

An LLM judge is reliable to about ±1 band. The same sentence grades 2.8 then
3.4 across runs, which would make a `< 3.0` uplift threshold fire on sampling
variance rather than on a defect.

So the model supplies only a coarse **integer** band 0–5, judging wording
with nothing else in view — no JD, no mapping plan, no other point's text, so
its score cannot be nudged by what the pipeline was trying to achieve with
that point. The decimal comes entirely from a frozen deterministic table:

| check | weight |
|---|---|
| `first_person` | 1.5 |
| `passive_voice` | 1.0 |
| `third_person_narration` | 1.0 |
| `tense_inconsistency` | 1.0 |
| `weak_opener` | 0.5 |
| `banned_phrase` | 0.5 (flat — three clichés in one point is one defect) |
| `word_count_over_max` | 0.5 (over 35 words) |

Identical text earns an identical deduction dict on every run. Every weight
is a multiple of 0.5, so a composite grade always lands on a 0.5 step — which
is what makes `NO_HEADROOM_AT = 4.5` a real boundary rather than an arbitrary
float cutoff.

### Brevity is not a defect

The deduction table fires on over-length only. An earlier draft deducted for
falling *outside* 15–35 words, which penalised Agent 3's own good examples —
"Migrated the checkout database to PostgreSQL with zero downtime." (9 words)
scored 4.5 instead of 5. Worse, it made the system fight itself: the uplift
would pad toward 15 words, Agent 3 rule 6 forbids padding ("the range is a
ceiling, never a quota"), and `bullet_guard._TAIL_RE` would then flag the
padding as an invented purpose tail. Whether a short point is a real sentence
or a bare fragment is a judgment call, which is what the LLM band's
`structural_deficiency` field exists to make.

### The uplift cannot invent its way to a better grade

Points below `target_for(grade)` (3.5 if under 3.0, else `grade + 0.5`
capped at 5.0) get one batched rewrite under an absolute fact lock: no number,
tool, team, scope or outcome beyond what the text already states, no
placeholders, and every proper noun, metric and technology surviving verbatim.
Returning the input unchanged is explicitly a correct answer.

A point whose grade is capped by missing *content* rather than bad wording
returns `shortfall` with a named reason (`no_outcome`, `fragment`, …) instead
of a fabricated success. *"Worked on the backend"* is grammatically fine and
merely empty; reaching 3.5 would require inventing. The uplift says so rather
than guessing.

### The keyword guard reverts — the fact lock does not

Agent 3 plants `target_jd_keywords_to_inject` **verbatim** because the matcher
compares literally. A perfectly reasonable grammar fix — `Owned the platform
roadmap` → `Managed the platform roadmap` — reads fine to a human and breaks
the exact match, lowering the ATS score. That is the precise opposite of the
feature's purpose, and `bullet_guard` would never catch it: it checks facts,
not keywords.

So `_keywords_lost()` compares pre- and post-uplift text with
`ats._exact_pattern` — the same matcher the score itself runs, so "the keyword
survived" means exactly "the keyword still scores". A benign tense fix passes
(`own the platform roadmap` already matches `owned the platform roadmap`); a
reorder or substitution does not. A point that loses one is **reverted** to
Agent 3's text.

That asymmetry with `bullet_guard`'s "flag, never revert" is deliberate. A
dropped keyword is an objective regression against a score this module
computes itself — no candidate judgement is involved, so reverting costs
nothing but a missed polish. A possibly-invented metric can only be
adjudicated by the candidate, who alone knows whether "cut latency 40%" is
true; reverting that silently would take a decision away from the one person
qualified to make it.

### Where it runs, and why there

```
Agent 3 → _vary_opening_verbs → grade_and_uplift → _guard_writer_output → _apply_writer_output
```

**After the verb pass**, so a stored grade can't be silently invalidated by a
later verb swap — the persisted grade describes the text the user actually
sees. **Before the fact-lock guard**, because the uplift is LLM-authored prose
standing in for Agent 3's own words and must be checked like any other
rewrite. `tailoring.py` already stated the principle for the verb pass:
*"Varied before the fact check, so a swapped point is checked like any other
rewrite."* Leaving `_guard_writer_output` where it was would have let uplifted
prose reach `tailored_content` with zero fact-lock coverage, making the
uplift's own fact lock a prompt promise with nothing behind it.

---

## Pricing the polish

### Before: one price regardless of how much work the résumé needed

`tailor` cost 10 credits, charged up front, whether the résumé needed no
polish or twenty rewrites. There was no variable-amount primitive anywhere in
`credits.py` — `spend_credits` derives its cost from a frozen `CREDIT_COSTS`
dict.

### After: the base 10, plus what the polish actually cost

`N` = points that entered the uplift batch. `polish_surcharge(N) = min(5,
ceil(N / 4))`, charged **before** the uplift model call:

```
N = 0        → 0   (total 10 — unchanged from before)
N = 1..4     → 1   (total 11)
N = 5..8     → 2   (total 12)
N = 17+      → 5   (total 15, capped)
```

A clean résumé never reaches the billing callback at all, so it still costs
exactly 10. `rewrite_bullet` stays 1 credit and adds +1 only when the reworded
point grades below target.

Charging *before* the work, not after, preserves the invariant the rest of
`credits.py` holds: a credit is only ever taken for work that then happens.
Billing afterward would mean either charging for work the user couldn't afford
or letting a balance go negative.

### An unaffordable polish skips the polish — it never fails the run

`spend_extra_credits` returns `False` rather than raising 402. The user
already paid for the tailor; destroying it because an optional add-on is
unaffordable would be the wrong trade. Every batched point is then marked
`uplift_unaffordable` — kept distinct from `shortfall`, because "never tried,
for a billing reason" and "tried, and still fell short" are different facts.
The module already refuses to collapse different facts into one value (see
`PointGrade`'s `None`-versus-band-0 reasoning).

### Three hazards the design is shaped around

**The row lock.** `spend_credits`'s own docstring warns: *"commit it before a
long model call … or the row stays locked — and the user's other paid requests
wait — until it ends."* The surcharge is charged immediately before an
8000-token call, so it commits before the callback returns. Getting this wrong
would block every other paid request that user makes for the duration of a
tailor.

**`refund_credits` cannot refund a surcharge.** It reads
`CREDIT_COSTS[action]`, so it structurally can only return the base 10, and it
calls `mark_run_failed`. Hence `refund_extra_credits`, called alongside it on
the failure path, which deliberately does not re-mark the run.

**No new `CREDIT_COSTS` key — and this one is a trap.** `ENFORCED_ACTIONS =
set(CREDIT_COSTS)`, and `_exempt()` returns `True` for any action absent from
it. A surcharge under a new label like `"tailor_polish"` would therefore have
been **silently never charged to anyone**. Both surcharges ride the existing
`"tailor"` / `"rewrite_bullet"` names, which also keeps Admin Analytics'
per-action grouping and `record_ai_usage`'s nesting correct for free.
Verified directly: `_exempt("tailor", 2, None)` is `False`.

### The grader stays DB-free

`fluency_grader.py` commits to "no AI call, no I/O, no DB" for its
deterministic half and takes pipeline-agnostic inputs — `list[tuple[id,
text]]`, not a résumé dict. That is what lets its 62 tests run in 0.6s against
a fake provider. Billing therefore enters as an injected
`approve_uplift: Callable[[int], Awaitable[bool]]` callback, never a session
handle. The caller already *sees* the count (it is the argument) and *decides*
the outcome (it is the return value), so nothing needed to come back through
the return tuple — which is why all 56 pre-existing tests kept passing
untouched.

---

## The review screen

`TailoringSession.fluency_grades` (migration 069, nullable JSONB) holds an
envelope, not a flat per-point map:

```json
{"points": {"exp0_b2": {"grade_before": 2.0, "grade_after": 3.5, "...": "..."}},
 "polish": {"needed": 6, "credits_charged": 2, "skipped": ""}}
```

The per-point records alone cannot reconstruct what was billed:
`credits_charged` is 0 both when no polish was needed *and* when the balance
couldn't cover it, so re-deriving a charge from `needed` would report a charge
never made. Recording it alongside the grades also keeps the web app from
duplicating the surcharge formula in TypeScript, where the two would drift.

Two UI elements, both neutral:

- **A session-level receipt**, only when `needed > 0`: *"Polished 6 points for
  better English (+2 credits)."* or, when priced out, *"6 points could read
  better — not enough credits to polish them."* Since `N` now sets the price,
  a user charged 12 instead of 10 must be able to see the count behind it.
- **A per-point note** — *"Polished for fluency."* on `reached_target`, a
  neutral sentence naming what's missing on `shortfall` /
  `uplift_unaffordable`, nothing otherwise.

### Not the amber fact-lock box

The existing flag box reads *"Check before you keep this - it {flags}. Only
switch it on if that's true."* That is a **truth-claim** prompt belonging to
the fact lock. A point that merely reads awkwardly is not a truth claim and
needs no confirmation from the candidate; borrowing that copy would both
misdescribe the issue and dilute the real warning. The fluency note uses the
file's neutral register instead, and a point can carry both.

For the same reason the reword endpoint's fluency fields are **separate from
`reverted_reasons`**: `ReviewShell.tsx` does `setBulletDecision(key,
flags.length > 0 ? "reject" : "accept")`, so folding a fluency note into that
array would silently un-tick points the fact lock was happy with.

The per-point note also fires on `reached_target`, not only on points that
still fall short. The bill is driven by every point that *entered* the batch,
most of which the polish fixed — gating the note on final `shortfall` would
have hidden the rationale for most of what was paid for.

---

## Five defects the implementation exposed

Each was caught by reading or running the code, not by reviewing the plan.

**1. The reword path's second fact-lock call was based on a false premise.**
The plan had grading run *after* `guard_rewrite`, then a second `guard_rewrite`
on the uplifted text. But that function's docstring states *"The rewrite always
comes back as written"* — it never alters text, only returns reasons. Guard
order therefore cannot change the output, and one guard running last on the
final text is both simpler and strictly more correct.

**2. The reword path's fluency calls were untracked telemetry.**
`record_ai_usage`'s `async with` block closed *before* `grade_and_uplift` ran,
so its `fluency_grade` / `fluency_uplift` calls were captured by nothing —
invisible to `ai_usage_events`, to the `AiRun.cost_usd` behind
`GET /admin/analytics`, and to the daily spend ceiling. Real money spent, no
record. The tailor path was unaffected, because its whole pipeline sits inside
the block and `record_ai_usage` nests. Fixed by moving the grading inside,
keeping exactly one `AiRun` row per reword.

**3. `GET /ai/sessions/{id}` never serialized `fluency_grades`.** Specified in
the plan, implemented by nobody — the entire web surface would have shipped
reading a field the API never sent. Added to both session response dicts.

**4. A `KeyError` that would have eaten a paid tailor.** `polish["needed"]` ran
on the success path, *outside* the enclosing try/except, so a malformed
envelope would escape `_run_tailoring_background` uncaught and leave the
session `"pending"` forever on a run the user had already been charged for.
Now shape-checked with `isinstance` and read with `.get()`. The contract makes
both keys present; the cost of not trusting it is one `isinstance` against a
failure mode that silently eats a paid run.

**5. `already_at_target` was unreachable** (carried over from the prior
session's C4). Swept across 0.0–5.0, `target_for()` exceeds its input
everywhere except 5.0, and 5.0 was intercepted by the `no_headroom` check
first. Checking `grade >= target` *before* `NO_HEADROOM_AT` makes both fire:
5.0 is genuinely *at* its target; 4.5 merely *cannot reach* one. Both skip the
uplift, so it costs nothing at runtime — but an eval report needs "already
perfect" and "capped by the instrument" apart, since they have different fixes
if the numbers look wrong.

---

## Still open

- **Evals have not been run.** `evals/runner.py` over the 5 fixtures would give
  the grade distribution and, more importantly, the **share of points needing
  uplift — now literally the revenue line and the cost-creep signal**. It makes
  real model calls, so it is a deliberate, chargeable step.
- **The fact-lock regression check is eval-gated.** Running
  `bullet_guard.rewrite_violations()` over pre- and post-uplift text to assert
  the violation count does not rise needs real uplift output.
- **Nothing is measured.** No one has timed a tailor with grading on, so the
  $0.0096 / 46s figures in `ai-pipeline.md` exclude it. Expect one extra
  `"premium"` call per tailor, plus a second and a re-grade on any résumé with
  real headroom.
- **`AiRun` has no per-call cost breakdown**, so the polish's share of a
  tailor's `cost_usd` can't be separated from the rest in Analytics.
- **No document-level pass.** The prior plan's D4 (re-running homogenized
  points with a verb avoid-list, reusing `verb_diversity()` /
  `keyword_concentration()`) was deferred and is not built.

## Caveats

- **Exempt accounts over-report the surcharge.** For an account on
  `UNLIMITED_CREDIT_EMAILS`, `spend_extra_credits` returns `True` via
  `_exempt` *without deducting*, but the caller still records the amount — so
  the envelope reads "+2 credits" for an account that paid nothing. Cosmetic,
  and only ever on QA accounts; a real user is never on that allowlist. Left
  as-is rather than contorting `spend_extra_credits`'s bool contract to
  distinguish "took it" from "exempt, took nothing".
- **The tense check is new and will misfire.** No tense checker existed
  anywhere in the repo. A curated verb list plus a `\w+ing` gerund catch-all
  has false-positive edges ("Testing lead for…" reads as a present-tense
  opener). Mitigated only by the low 1.0 weight and by the fact that it can
  only ever deduct, never block.
- **The LLM band drifts.** A band swing moves the composite by a visible whole
  point rather than hiding inside a fake-precise decimal — that is the design
  working, not a bug, but it means two runs of the same résumé can be billed
  differently.
- **The reword path has no keyword guard**, deliberately: it has no Agent 2
  mapping plan, so there are no verbatim-planted JD phrases to protect — the
  request carries only free-text `jd_context`, never parsed terms. Not an
  oversight to "fix" later.
- **99 of the API suite's tests fail on a Windows dev box** —
  `OSError: cannot load library 'libgobject-2.0-0'` (WeasyPrint/pikepdf need a
  GTK runtime), plus one order-dependent flake in `test_security.py` that
  passes 11/11 in isolation. All pre-existing and unrelated; CI's Ubuntu
  runner installs the library. The count was identical before and after this
  work.
