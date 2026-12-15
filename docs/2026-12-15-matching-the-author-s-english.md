# Matching the author's own English, not lifting every point past it

The fluency grader shipped the day before this (`2026-12-14`) raised every
point that graded below target to `min(5.0, grade + 0.5)` — "half a point
better than it already was," decided **per point**. That produces a résumé
where some bullets read more polished than others, because each one chased
its own ceiling with no view of the rest of the document. A candidate who
already writes decent English ended up with a résumé that doesn't read like
one person wrote it. This records the fix: a single, document-level target
every point is written and uplifted toward, so the whole résumé reads at the
author's own level instead of a half-step above each point's own starting
line.

**What's measurable right now:** `tests/test_fluency_grader.py` 62 → 75
tests (+13, all new — `author_band`, `target_for_resume`,
`MATCH_FLOOR`/`LIFT_TARGET`, `resume_target` threading, `call_name` on
`grade_fluency`). `tests/test_tailoring.py` holds at **172** collected tests,
unchanged — this change adds no test there. `_build_agent3_system`'s
rendered system prompt grows by roughly **1,000 characters** when
`register_ceiling` is not `None` (measured here at 8,576 → 9,643 chars with
no seniority indicators; the brief for this doc cites 8,585 → 9,617 from a
run with indicators present — both runs agree on the size and shape of the
growth, just not the exact byte count, since that depends on what
`seniority_indicators` and seniority text happen to be in the specific
résumé/JD pair measured). `fluency_grader.py` grew 996 → 1,146 lines (+150);
its test file grew 961 → 1,177 lines (+216). None of this has been committed
yet, and `tailoring.py` already carried uncommitted changes from the
2026-12-14 session before this one started, so a plain `git diff --stat`
cannot isolate this change's lines from that one's — these per-file line
counts are what can be isolated instead.

---

## Grading the author, not just the output

**Before** — the only fluency grading in the pipeline ran on Agent 3's
rewritten bullets, after the fact. Nothing ever looked at how the candidate
*originally* wrote.

**After** — `_original_points(resume_content)` walks the résumé's
`experience`/`projects` bullets exactly as the candidate wrote them, before
any ID-injection, planning, or rewriting, and `grade_fluency(original_points,
provider, call_name="fluency_grade_author")` grades them. That call is
`asyncio.gather`ed **alongside `analyze_jd_match`**, not awaited after it —
`analyze_jd_match` is documented read-only and `_original_points` only reads
`resume_content`, so the two have no ordering dependency on each other. The
result: one extra `"premium"`-tier call per tailor, zero extra wall-clock
latency, since both run on the wire at once.

```
tailoring.py:2937-2944
original_points = _original_points(resume_content)
analysis, author_grades = await asyncio.gather(
    analyze_jd_match(resume_content, jd_text, provider, company_name, ...),
    grade_fluency(original_points, provider, call_name="fluency_grade_author"),
)
```

`call_name="fluency_grade_author"` exists so Admin Analytics' per-`call_name`
usage grouping can tell this call apart from the default `"fluency_grade"`
(the grade of Agent 3's rewrites) and from `"fluency_uplift"` — three
distinct rows instead of two calls hiding under one label.

## The mean, not a single point or the median

`author_band(points, grades)` composes every point the grader returned a
band for with the existing `grade_point()` — never reimplemented — and
averages the composites to one decimal. A point absent from the grader's
response is **excluded from the mean, never folded in as a 0**: `grade_point`
produces a real, meaningful 0.0 ("judged, and found unintelligible"), and an
omitted point is a different fact ("never judged") that must not collapse
into it.

Mean over median or a single point, because the LLM band is reliable only to
about ±1 — it's a coarse integer, and the grading prompt itself forbids a
decimal for exactly that reason. A single bullet's band is too noisy to cap
a whole résumé's target on; averaging over every bullet cuts that error by
roughly `√N`, which is the entire reason this is a document-level number
rather than a per-point one.

```
fluency_grader.py:246-281
def target_for_resume(band: float | None) -> float:
    if band is None or band < MATCH_FLOOR:   # MATCH_FLOOR = 3.0
        return LIFT_TARGET                    # LIFT_TARGET = 3.5
    return band                               # a CAP, not a floor to climb past
```

`band is None` (the grader's response had no usable entries at all) fails
open to `LIFT_TARGET` — the same floor a sub-3.0 résumé already lifts to —
so a missing document-level judgment never blocks or penalizes a tailor.

## Why the ceiling had to reach Agent 3, not just the uplift

This is the part worth remembering if this gets revisited later: capping
only the uplift step would not have fixed the complaint at all. The uplift
only ever touches points that graded **below** target — it never simplifies
a point that already reads above the author's level, and by design couldn't:
the uplift prompt's rule 2 locks every meaning-carrying word, leaving no
mechanism for making a sentence read as *less* sophisticated. The
over-elaborate prose that prompted this whole change is written by **Agent
3**, at first draft. So the fix is prevention at the writer, with the
uplift's shared target left as a backstop for points that still read below
it.

`register_ceiling = band if band is not None and band >= MATCH_FLOOR else
None` is computed once in `run_tailoring_pipeline` and threaded through
`_write_in_parts` → `_agent3_write` → `_agent3_call` → `_build_agent3_system`
— including the recursive split `_agent3_call` takes on `AITruncatedError`
(a long résumé split into two halves each still gets the same ceiling; see
`tailoring.py:2060-2063`) and the multi-part `asyncio.gather` `_write_in_parts`
runs for résumés over the per-part bullet cap. `None` means no ceiling — lift
mode, or the author grading failed open — and in that case rule 14 is
**omitted entirely** from the rendered prompt rather than rendered as
"None," with the two rules after it (PROJECT BULLETS, reasoning) renumbering
so there is never a gap:

```
tailoring.py:1793-1794
project_num = 15 if register_ceiling is not None else 14
reasoning_num = project_num + 1
```

Rule 14, REGISTER CEILING, does three things, each for a specific reason:

1. **Caps vocabulary and sentence shape, not correctness** — "Do not write a
   sentence more elaborate than the candidate would write themselves... A
   point that reads more sophisticated than the rest of the résumé is a
   defect even when it is good English."
2. **States explicitly it is not a license for worse grammar.** Without this
   sentence, a model told "write at band 3" has an obvious failure mode:
   reading that as permission to make mistakes. The rule spells out that
   every bullet is still one complete, grammatical, past-tense sentence, and
   that rule 2 (no added detail) still binds.
3. **States explicitly it never overrides rule 1** — planted
   `target_jd_keywords_to_inject` phrases still go in verbatim even when more
   elaborate than the author's own prose. The keyword is the one documented
   exception to the ceiling; nothing else is.

## A correction made during review

The first draft of rule 14's BAD/GOOD example was:

> BAD: "Fixed the bug in the login" → GOOD: "Fixed a login bug affecting
> returning users."

The GOOD half invented an audience ("returning users") the BAD half never
stated. Rule 2 of the same prompt is a FACT LOCK whose entire point is
forbidding exactly that invention — an example that demonstrates fabrication
inside a prompt that forbids fabrication is actively harmful, not just
imprecise. It was replaced with a pair that differs only in grammar, plus an
explicit reminder that rule 2 still binds:

```
BAD (plain but ungrammatical): "Was fixing the login bug".
GOOD (same facts, plainer, correct): "Fixed the login bug."
```

## `target_for()` is untouched, on purpose

`target_for(grade)` (3.5 under 3.0, else `grade + 0.5` capped at 5.0) is
still exactly what it was, and is still what `grade_and_uplift` uses whenever
a caller doesn't pass `resume_target` — which is exactly the case for `POST
/ai/rewrite-bullet`. That path rewrites one bullet with no résumé around it
to average a band over, so there's no document-level number to compute in
the first place, and "half a point above this one point's own grade" is
still the right answer there. Two functions, two scopes: `target_for_resume`
for a whole résumé read consistently, `target_for` for a single point with
nothing else to read against.

## What gets persisted

`grade_and_uplift(..., resume_target=...)` makes every point in the batch
share that one target instead of deriving `target_for(grade_before)` per
point — a point already reading at or above it becomes `already_at_target`
and costs no rewrite call. The `polish` object inside
`TailoringSession.fluency_grades` (still the same nullable JSONB column, no
new migration) gains three keys:

- `author_band` — the candidate's own measured level, `None` when the
  grader's response had nothing usable (never `0.0`, which means something
  else entirely — see above).
- `resume_target` — the single number every point in this run was written
  and uplifted toward.
- `mode` — `"match"` or `"lift"`, derived from `register_ceiling` rather than
  re-testing `band` against `MATCH_FLOOR`, so the recorded mode can never
  disagree with the ceiling Agent 3 actually received.

---

## Still open

- **None of the 7 eval fixtures has genuinely weak English.** They are
  content-sparse, not English-weak — per `author_band`'s own docstring, mean
  deduction is 0.00–0.14 across the fixtures' original text, and `weak_opener`
  is the only deduction that ever fires. The `< 3.0` **lift** branch has
  therefore never been exercised end to end against real data; the fixtures
  will only ever show the `match` branch. Testing lift needs a fixture with
  genuine non-native phrasing, which none of the current seven provide.
- **The evals have never been run at all**, on this change or the one before
  it. The premise behind this whole feature — that capping at the author's
  band narrows the spread of per-point grades across a résumé, rather than
  just moving the average — is a premise, not a finding. Nobody has measured
  the per-point grade spread before and after this change on a single
  résumé.
- **Author-band stability across repeated runs is unmeasured.** If
  `author_band` swings more than ±0.5 across repeated runs of the same
  fixture, the aggregate is too noisy to cap a whole résumé's register on,
  and the document-level design here needs revisiting. Nobody has run the
  same fixture twice to check.

## Caveats

- **Carried over, still true:** the exempt-account surcharge
  over-reporting (`spend_extra_credits` returns `True` via `_exempt` without
  deducting, but the envelope still records the amount as charged) — see
  `docs/2026-12-14-fluency-grading-and-variable-pricing.md`.
- **Carried over, still true:** the tense-inconsistency check's false-positive
  edges (a present-tense-looking word used as a noun or adjective, e.g.
  "Testing lead for...", reads as a present-tense opener). Unchanged by this
  work; still mitigated only by its low 1.0 weight and by deducting rather
  than blocking.
- **The Agent 3 prompt-size figures in this doc's stats line don't agree to
  the byte** between two measurement attempts (this doc's own spot-check vs.
  the number this doc was asked to cite). Both agree the ceiling adds on the
  order of 1,000 characters; neither claims more precision than that.
