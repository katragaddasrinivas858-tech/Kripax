"""The 0-5 English-fluency grade: deterministic deductions plus the LLM band.

Résumé points have always been scored for JD-keyword coverage; nothing has
ever measured whether a point reads as fluent English. The grade is
`grade = clamp(llm_band - sum(deductions), 0, 5)`. `grade_fluency()` below is
the LLM half: a small batched call that returns a coarse integer band per
point, judging wording in isolation from everything else the pipeline knows.
`deductions()` is the other half, a fixed table of deterministic defects at
fixed weights, with no AI call, no I/O, no DB. The LLM band is allowed to
drift between runs; the deductions are not — identical text must earn an
identical deduction dict every time, which is the one property the overall
grade can't do without. Keeping the two halves in one module (rather than
splitting the LLM call into tailoring.py) keeps `grade_point()`'s pairing of
"this band" with "this text's deductions" next to both halves it pairs.

Pure and cheap on purpose, the same reasons bullet_guard.py gives for the
fact lock: no AI call, no I/O, no DB. The passive-voice/weak-opener/
first-person/point-label regexes come from prose_patterns.py, not from
ats_check directly: ats_check.py imports app.services.pdf (the PDF renderer),
and this module is meant to be imported from tailoring.py's hot path, so it
must not inherit that chain just to reuse a regex. prose_patterns.py holds
no app.* imports of its own, so ats_check and this module both import the
same patterns from it without either dragging the other's dependencies in.
The third-person regex and word_count come from bullet_guard, which is
already a leaf for the same reason.

A deduction only ever lowers the grade; nothing here rewrites or blocks a
point. Same "flag, never revert" contract bullet_guard's docstring states —
the candidate's words are never touched, only scored.

grade_fluency(), below, is the one AI call in this module. It stays a leaf
on the AI side too: app.services.ai_engine.base is itself stdlib-plus-pydantic
only (no app.* imports), so taking on this call does not pull in the PDF
renderer either — the import-chain guarantee the rest of this docstring
describes holds for the AI half as well as the deterministic one.
"""
import json
import logging
import math
import re
from dataclasses import dataclass
from typing import Awaitable, Callable, Literal

from pydantic import BaseModel, Field

from app.services.ai_engine.base import AIProvider
from app.services.ats import _exact_pattern
from app.services.prose_patterns import _FIRST_PERSON, _PASSIVE, _POINT_LABEL, _WEAK_OPENERS, _first_word
from app.services.bullet_guard import _THIRD_PERSON_RE, word_count
from app.services.resume_spec import BANNED_GENERIC_PHRASES, HARD_LIMITS
from app.services.rich_text import strip_inline_tags

logger = logging.getLogger("app")

# Deliberately NOT ats_check._BUZZWORDS: it overlaps BANNED_GENERIC_PHRASES
# heavily ("passionate", "leveraged", "self-starter", "results-driven",
# "utilize" appear in both), and scoring both would deduct twice for the
# same defect in the same word.
#
# Only over-length is a readability defect. A short factual point ("Migrated
# the checkout database to PostgreSQL with zero downtime.", 9 words) is good
# writing, not a flaw — Agent 3's system prompt (tailoring.py, rule 6) says
# so directly: "The range is a ceiling, never a quota: a short original
# stays short." Whether a short point is a genuine sentence or a bare
# fragment is a judgment call, which is exactly what the LLM band exists to
# make; a deterministic length check has no business guessing at it, and
# penalizing brevity here would only fight the uplift step that rule 6
# forbids from padding toward the minimum.
#
# The ceiling below (max, i.e. 35) is deliberately TIGHTER than bullet_guard's
# own fact-lock check (which allows up to max + tolerance = 40). The two
# checks are answering different questions on purpose: the fact lock asks
# "did the rewrite invent or lose something", and is lenient on length
# because a few extra words that carry real context are fine. This check
# asks "does the point read well", where a point that runs long is already a
# readability problem regardless of what it says — so the two are allowed to
# disagree on the same text.
_BULLET_WORDS = HARD_LIMITS["bullet_words"]
_MAX_WORDS = _BULLET_WORDS["max"]

# No tense checker exists anywhere else in this repo (verified against
# ats_check.py, bullet_guard.py, resume_validator.py). Agent 3's system
# prompt (tailoring.py, rule 5) promises "Past tense throughout, current role
# included" with nothing checking it — the same gap bullet_guard.py closed
# for the fact-lock promises before it existed.
#
# Anchored at the string's start, so this judges the OPENER only: a present-
# tense verb buried mid-sentence ("...and mentoring two engineers...") is
# often a dangling modifier, not a tense error, and isn't what Agent 3's
# promise is about. The curated verb stems plus the "\w+ing" gerund
# catch-all both have false-positive edges (a present-tense-looking word
# used as a noun or adjective, e.g. "Testing lead for..."), which is why the
# weight is low and why — like every other check here — this only ever
# deducts, never blocks.
_PRESENT_TENSE_OPENER_RE = re.compile(
    r"^(leads?|manages?|develops?|builds?|owns?|writes?|drives?|delivers?|supports?|"
    r"coordinates?|oversees?|designs?|implements?|maintains?|handles?|runs?|creates?|"
    r"provides?|ensures?|executes?|plans?|analyzes?|reports?|reviews?|trains?|mentors?|"
    r"coaches?|partners?|collaborates?|works?|\w+ing)\b", re.I,
)

# The deduction table: check name -> weight. All multiples of 0.5 so a
# composite grade always lands on a 0.5 step. Exposed at module level for
# tests and for anything that wants to document the table without importing
# a function.
DEDUCTION_WEIGHTS: dict[str, float] = {
    "passive_voice": 1.0,
    "weak_opener": 0.5,
    "first_person": 1.5,
    "third_person_narration": 1.0,
    "banned_phrase": 0.5,
    "word_count_over_max": 0.5,
    "tense_inconsistency": 1.0,
}

# A grade at or above this already has no room to climb toward a 5 — nothing
# uplifts a point that's already here. Not used by this module's own
# functions; carried as a constant so the later uplift step reads it from
# one place instead of re-deriving "5 minus a step" wherever it's needed.
NO_HEADROOM_AT = 4.5


def _clean(text: str) -> str:
    """*text* as every check below judges it: inline markup stripped, then a
    leading point label removed — the same two steps, in the same order,
    that ats_check._points() applies to a stored point before judging it.
    An old or label-style résumé point ("Responsibilities: Developed the
    plan") is judged on what follows the label, not the label itself."""
    plain = strip_inline_tags(text or "")
    return _POINT_LABEL.sub("", plain, count=1)


def deductions(text: str) -> dict[str, float]:
    """Every fluency deduction *text* earns, as {check_name: weight}. Only
    fired checks appear; empty == clean. Pure: identical *text* always
    returns an identical dict, on this call and on every later one."""
    clean = _clean(text)
    fired: dict[str, float] = {}

    if _PASSIVE.search(clean):
        fired["passive_voice"] = DEDUCTION_WEIGHTS["passive_voice"]

    if _first_word(clean) in _WEAK_OPENERS:
        fired["weak_opener"] = DEDUCTION_WEIGHTS["weak_opener"]

    if _FIRST_PERSON.search(clean):
        fired["first_person"] = DEDUCTION_WEIGHTS["first_person"]

    if _THIRD_PERSON_RE.search(clean):
        fired["third_person_narration"] = DEDUCTION_WEIGHTS["third_person_narration"]

    # Flat: one deduction no matter how many banned phrases appear, or how
    # many times. Three clichés in one point are one writing defect, not
    # three.
    low = clean.lower()
    if any(phrase in low for phrase in BANNED_GENERIC_PHRASES):
        fired["banned_phrase"] = DEDUCTION_WEIGHTS["banned_phrase"]

    words = word_count(clean)
    if words > _MAX_WORDS:
        fired["word_count_over_max"] = DEDUCTION_WEIGHTS["word_count_over_max"]

    if _PRESENT_TENSE_OPENER_RE.search(clean):
        fired["tense_inconsistency"] = DEDUCTION_WEIGHTS["tense_inconsistency"]

    return fired


def compose(llm_band: int, fired: dict[str, float]) -> float:
    """clamp(llm_band - sum(fired.values()), 0.0, 5.0), rounded to one
    decimal place."""
    return round(max(0.0, min(5.0, llm_band - sum(fired.values()))), 1)


def target_for(grade: float) -> float:
    """The uplift target for *grade*: 3.5 if *grade* is under 3.0, otherwise
    half a point above it, capped at 5.0."""
    if grade < 3.0:
        return 3.5
    return min(5.0, grade + 0.5)


# A résumé whose author already writes decent English should read as if one
# person wrote every point, at that person's own level — not half a point
# above it the way target_for() lifts a single point. MATCH_FLOOR/
# LIFT_TARGET name the one threshold both author_band() and
# target_for_resume() below share: below it a résumé is still lifted, at or
# above it a résumé is matched to its own level instead.
MATCH_FLOOR = 3.0    # below this a résumé is lifted, not matched
LIFT_TARGET = 3.5    # where a sub-floor résumé is lifted to


def author_band(
    points: list[tuple[str, str]], grades: dict[str, "FluencyGradeEntry"],
) -> float | None:
    """The résumé's own English level: the mean composite grade over every
    point in *points* the grader actually returned a band for, to one
    decimal. None when it returned none.

    Each point is composed with the EXISTING grade_point(entry.band, text)
    — never reimplemented here — taking only the grade ([0]) and discarding
    the fired dict ([1]), so this is exactly the same per-point grade the
    rest of this module already computes; the only thing new here is
    averaging it over a whole résumé instead of reading one point alone.

    Why the MEAN and not the median: the LLM band is reliable only to about
    ±1 — it is a coarse integer judged on wording alone, nothing more
    precise is on offer (see grade_fluency's own prompt, which forbids a
    decimal for exactly this reason). A single point's band is therefore
    too noisy to cap an entire résumé's target on; averaging over every
    bullet cuts that error by roughly sqrt(N), which is the whole reason
    this is a document-level number rather than a per-point one. Measured
    on evals/fixtures/, the deterministic deduction half barely fires on
    ORIGINAL résumé text at all (mean deduction 0.00-0.14 across the
    fixtures, and only weak_opener ever firing) — so this band is
    essentially the LLM's judgement alone, which is exactly why it must be
    averaged rather than trusted point by point.

    A point whose text is empty or whitespace-only contributes nothing.
    grade_fluency() already excludes such points from its payload, so they
    will have no entry in *grades* either and would be skipped by the
    "absent from grades" rule below anyway — but this loop checks the text
    itself too, rather than relying on that exclusion happening elsewhere.

    Pure: no AI call, no I/O, no DB — the same contract deductions()/
    compose()/target_for() above already hold.
    """
    composites: list[float] = []
    for bullet_id, text in points:
        if not text or not text.strip():
            continue
        entry = grades.get(bullet_id)
        if entry is None:
            # Absent from grades, not graded 0: the grader's response
            # simply omitted this point. Excluded from the mean entirely,
            # never folded in as a zero — the same None-vs-0.0 principle
            # PointGrade's docstring states for the per-point case.
            continue
        grade, _fired = grade_point(entry.band, text)
        composites.append(grade)
    if not composites:
        return None
    return round(sum(composites) / len(composites), 1)


def target_for_resume(band: float | None) -> float:
    """The single target every point in a résumé is written and uplifted
    to, derived from author_band()'s document-level number.

    None -> LIFT_TARGET. Fails open to today's behaviour: a missing
    document-level judgment (author_band() returned None because the
    grader's response had no usable entries at all) must never block or
    penalize a tailor, so this falls back to exactly the floor a sub-3.0
    résumé already lifts to.

    band < MATCH_FLOOR -> LIFT_TARGET. A résumé that genuinely writes below
    the floor is still lifted, not matched — matching a weak author's own
    level would leave every point exactly as hard to read as it started.

    band >= MATCH_FLOOR -> band itself, as a CAP rather than a floor to
    climb past. The product requirement this exists for is "an author who
    already writes decent English gets a résumé at their own level", not
    above it, so every point reads as if the same person wrote it instead
    of some points sounding more sophisticated than the candidate actually
    writes.

    target_for() ABOVE IS LEFT COMPLETELY ALONE — not reimplemented, not
    called from here, not folded into this function as another branch. It
    is still correct for the single-point reword path (POST
    /ai/rewrite-bullet): that path has exactly one bullet and no résumé
    around it to average a band over, so there is no document-level number
    for this function to compute in the first place, and target_for()'s
    "half a point above, capped at 5.0" behaviour remains the right answer
    there. It is also pinned by this module's own existing test suite,
    which asserts that exact behaviour. Two functions, two scopes: this one
    for a whole résumé read consistently, the old one for a single point
    with nothing else to read against.
    """
    if band is None or band < MATCH_FLOOR:
        return LIFT_TARGET
    return band


# ── The LLM half: a coarse integer band per point ────────────────────────────

# Matches tailoring.py's _MAX_TOKENS_SEMANTIC_VERIFY: the output here is just
# as small (~20 words of reasoning plus three short fields per point), so it
# gets the same modest ceiling rather than the 16k headroom the big rewrite
# calls need.
_MAX_TOKENS_FLUENCY_GRADE = 4000

# Mirrors the role of tailoring.py's _MAX_QUANTIFY_BULLETS: a cap on one
# call's payload, so a long résumé can't push a single request past its
# token ceiling and so a truncated response can't silently lose grades for
# whatever happened to sort last. Quantify only ever asks about bullets with
# no digit in them (a small subset), but every point in a résumé wants a
# fluency grade, so this ceiling is set higher than that one (20) rather than
# reused from it — 40 comfortably covers a full résumé's bullets in one call
# while staying well inside _MAX_TOKENS_FLUENCY_GRADE's budget.
_MAX_POINTS_PER_FLUENCY_GRADE_CALL = 40


class FluencyGradeEntry(BaseModel):
    """One point's LLM-judged band.

    Field order follows the same schema-order technique as tailoring.py's
    BulletMapping and RewrittenBullet (see the comments there): reasoning and
    structural_deficiency are declared BEFORE band so the Responses API's
    field-by-field generation order forces the model to work out *why* a
    point reads the way it does — and to name any structural problem — before
    it commits to the numeric band, rather than picking a band first and
    rationalizing it afterward.
    """
    reasoning: str = ""
    structural_deficiency: Literal[
        "", "no_object", "no_scope", "no_outcome", "no_method", "fragment"
    ] = ""
    bullet_id: str
    band: int = Field(ge=0, le=5)


class FluencyGradeOutput(BaseModel):
    grades: list[FluencyGradeEntry] = []


def _build_fluency_grader_system() -> str:
    return """\
<system_role>
You judge ONLY the English fluency of résumé points' wording — never their \
content. You are given nothing but a list of (bullet_id, text) pairs: \
nothing about the role this résumé targets, no instruction on what to \
emphasise or change, and no other point's text. This isolation is \
deliberate, and is the whole reason this judgment happens in a call of its \
own: judging a sentence with nothing else in view means your score cannot \
be nudged by what the rest of the process was trying to achieve with that \
point — only by whether the words, as written, are fluent English.
</system_role>

<task>
For each point, assign an integer band from 0 to 5. NEVER output a decimal \
band. You are only reliable to the nearest whole band — a fractional score \
would claim a precision your judgment does not have, and the step that \
reads your output treats anything below 3.0 as needing rewrite work, so a \
decimal could flip that decision on sampling noise alone.

Bands:
5 — Publication-ready: grammatical, natural, precise word choice, no awkwardness.
4 — Fluent and correct; minor stylistic roughness only.
3 — Understandable and mostly correct, with one noticeable grammar, tense, or \
phrasing issue a careful editor would fix.
2 — Readable but awkward: several grammar/tense/structure issues, or a \
sentence that only partly parses.
1 — Hard to parse: broken grammar, fragments, or word-salad; meaning \
guessable, English not acceptable on a résumé.
0 — Not a sentence in English, or empty.

JUDGE ONLY: grammar, verb-tense consistency (résumé points read past tense \
throughout, current role included), voice, word choice, and sentence \
structure.

NEVER judge whether the content is impressive, specific, quantified, or \
relevant to any job — you were not told what role or goal this point is \
for, and must not invent one. This is the most likely way to \
get this task wrong: a grader left unchecked drifts from "is this fluent \
English" into "is this a good resume point", and that is not your job here. \
Also do NOT penalise a point merely for being short: a short, factual, \
grammatical point is a 5. A prior version of this grading penalised exactly \
that, which is why this instruction is explicit.

structural_deficiency: name ONE of the listed values only when the point is \
so short or vague that no amount of grammar or wording polish could \
honestly raise its band — a fragment with no verb, or a clause that never \
says what was done, to what, or with what result. Leave it "" for every \
other point, including a short-but-complete one. Name only what is visibly \
absent from the text exactly as given; never guess at what the candidate \
probably meant. This field exists so a later step knows not to attempt an \
impossible rewrite on a point wording alone could never fix.
</task>

<output>
Output ONLY valid JSON matching the schema: one entry per bullet_id you were \
given, each with reasoning (<=20 words on what drove the band), \
structural_deficiency, bullet_id, and band (an integer 0-5, never a decimal).
</output>"""


async def grade_fluency(
    points: list[tuple[str, str]], provider: AIProvider,
    call_name: str = "fluency_grade",
) -> dict[str, FluencyGradeEntry]:
    """LLM-judged fluency band for each (bullet_id, text) in *points* whose
    text is non-empty, keyed by bullet_id.

    Pipeline-agnostic input on purpose — a list of (id, text) pairs, not a
    résumé dict — so this is testable and callable without building the
    pipeline's own content shape; a later step adapts that shape to this one.

    Best-effort, the same contract as tailoring.py's
    _agent_quantify_questions: wrapped in try/except, any provider failure is
    logged and swallowed, never raised. A grading failure must degrade to "no
    grades, no uplift, keep Agent 3's text" — today's behaviour — and must
    never fail a tailor.

    A point the model omits from its response simply has no entry in the
    dict returned here. The caller is expected to treat a missing entry as
    "not graded" and attempt no uplift on it — this function fails open, it
    never blocks.

    call_name — forwarded to provider.complete_structured's usage ledger as
    is. A tailor now calls this twice for two different purposes: once over
    the candidate's own, untouched bullets to establish their fluency band
    before Agent 3 ever writes, and once over Agent 3's rewrites to grade the
    output it actually produced. Admin Analytics groups usage rows by
    call_name, so leaving both calls as the default "fluency_grade" would
    make those two indistinguishable in the usage ledger. The default is
    unchanged so every existing caller keeps today's call_name exactly.
    """
    bullets = [
        {"bullet_id": bullet_id, "text": text}
        for bullet_id, text in points
        if text and text.strip()
    ][:_MAX_POINTS_PER_FLUENCY_GRADE_CALL]
    if not bullets:
        return {}
    try:
        out = await provider.complete_structured(
            _build_fluency_grader_system(), json.dumps({"bullets": bullets}),
            FluencyGradeOutput,
            # "premium", not "fast"/"pro": this band decides whether an
            # uplift fires at all (the "< 3.0" threshold a later step reads),
            # so a noisier judge would undermine the whole point of keeping
            # that threshold meaningful. See app/core/config.py's tier
            # comment — "premium" is the documented tier for every tailoring
            # judgment call, this one included.
            model_tier="premium", max_output_tokens=_MAX_TOKENS_FLUENCY_GRADE,
            call_name=call_name,
        )
    except Exception:
        logger.warning("fluency grading failed", exc_info=True)
        return {}
    wanted = {b["bullet_id"] for b in bullets}
    result: dict[str, FluencyGradeEntry] = {}
    for entry in out.grades:
        if entry.bullet_id not in wanted or entry.bullet_id in result:
            continue
        # band is schema-constrained (Field(ge=0, le=5)), but anything that
        # slipped past validation is dropped here rather than trusted blind.
        if not (0 <= entry.band <= 5):
            continue
        result[entry.bullet_id] = entry
    return result


def grade_point(band: int, text: str) -> tuple[float, dict[str, float]]:
    """Runs deductions(text) and compose(band, fired) together, returning
    (grade, fired).

    band is the LLM's (from grade_fluency); fired is deterministic, derived
    from text alone. A tiny convenience so a later step pairs the two the
    same way every time instead of re-deriving the pairing itself.
    """
    fired = deductions(text)
    return compose(band, fired), fired


# ── The uplift call: rewrite points that graded below target ─────────────────

# Four times grade_fluency's ceiling (_MAX_TOKENS_FLUENCY_GRADE = 4000), but
# nowhere near tailoring.py's _MAX_TOKENS_BULLET_WRITE (16384) for Agent 3's
# full-résumé rewrite pass. The grader's output is three short fields per
# point; this call's output is those same fields PLUS a full rewritten
# sentence per point, so it needs real headroom over the grader — but it only
# ever runs on the subset of points that graded below target_for(), never
# every point in the résumé the way Agent 3's call does, so it never needs
# that call's ceiling either.
_MAX_TOKENS_FLUENCY_UPLIFT = 8000

# Same role as _MAX_POINTS_PER_FLUENCY_GRADE_CALL above: a cap on one call's
# payload. Below-target points are already a subset of a full résumé's
# bullets, so this mirrors that constant's value rather than deriving a new
# number — a résumé with every point failing its grade is still covered by
# grade_fluency's own 40-point batch, which this uplift step always rewrites
# a subset of.
_MAX_POINTS_PER_FLUENCY_UPLIFT_CALL = 40


@dataclass(frozen=True)
class UpliftRequest:
    """One point to attempt an uplift rewrite on.

    Pipeline-agnostic, like grade_fluency's list[tuple[str, str]] input: a
    bare dataclass, not a résumé dict, so this module stays testable and
    callable without the pipeline's own content shape. A later step adapts
    that shape to this one.
    """
    bullet_id: str
    current_text: str
    target_band: int
    structural_deficiency: str = ""


class FluencyUpliftEntry(BaseModel):
    """One point's uplift attempt.

    Field order follows the same schema-order technique as FluencyGradeEntry
    above: reasoning and shortfall_reason are declared BEFORE rewritten_text
    so the Responses API's field-by-field generation order forces the model
    to work out *what changed, or why nothing could* before it commits to
    the rewritten sentence, rather than writing a rewrite first and
    rationalizing it afterward.
    """
    reasoning: str = ""
    shortfall_reason: Literal[
        "", "no_object", "no_scope", "no_outcome", "no_method",
        "fragment", "insufficient_detail",
    ] = ""
    bullet_id: str
    rewritten_text: str


class FluencyUpliftOutput(BaseModel):
    uplifted: list[FluencyUpliftEntry] = []


def _build_fluency_uplift_system() -> str:
    max_words = HARD_LIMITS["bullet_words"]["max"]
    return f"""\
<system_role>
You rewrite résumé points to raise their English fluency ONLY. You are \
given nothing but a list of points, each with its current text, a target \
fluency band, and sometimes a named structural deficiency: nothing about \
the role this résumé targets, no instruction on what to emphasise, and no \
other point's text. This isolation is deliberate: a rewrite made with \
nothing else in view cannot be nudged by what the rest of the process was \
trying to achieve with that point — it can only fix how the words, as \
already written, read.
</system_role>

<rules>
1. FACT LOCK — ABSOLUTE. Do not add, remove, or change any fact: no number, \
tool, team, scope, outcome, or purpose beyond what current_text already \
states. Never borrow a detail from anywhere else on the résumé — you cannot \
see it anyway. Never insert a placeholder or bracket such as "[X]", \
"[N users]", or "a measurable amount". If fluency cannot be raised without \
adding a fact, fix only the grammar and leave the content exactly as it is.

2. PRESERVE THE EXACT WORDS THAT CARRY MEANING. This is the single most \
important rule here. Every proper noun, product name, technology, tool, \
metric, and multi-word technical or domain phrase in current_text must \
survive verbatim — same words, same order, same spelling. You may change \
ONLY the grammatical connective tissue around them: tense, voice, \
auxiliaries, articles, clause order, a weak opening verb. These points are \
read by automated résumé screeners that match such phrases literally, so \
re-wording one ("roadmap prioritisation" becoming "prioritised the \
roadmap", "Owned" becoming "Managed") destroys a match that the point was \
deliberately written to carry, even though the sentence still reads fine to \
a human. When in doubt, keep the original noun phrase and change something \
else instead.

3. TARGET. Each point carries a target_band and sometimes a \
structural_deficiency. Rewrite only to close that gap — tense, voice, \
structure, word choice. A named structural_deficiency (no_object, \
no_scope, no_outcome, no_method, fragment) cannot be fixed honestly by \
rewording: return current_text UNCHANGED and repeat that same value as \
shortfall_reason. A named deficiency is never an invitation to invent the \
missing piece.

4. STRUCTURE. Past tense throughout, current role included. One main \
clause, at most one supporting clause. Keep the original verb when it is \
already correct — this is a fluency fix, not a re-angling.

5. LENGTH. At most {max_words} words; if current_text is already longer, \
do not lengthen it further. There is no minimum — a short, factual, \
grammatical point is already correct, and adding words to make one look \
more substantial is a defect, not an improvement.

6. UNCHANGED IS SUCCESS. Returning rewritten_text identical to \
current_text, with shortfall_reason "", when nothing honest could be \
improved, is a correct answer and not a failure.
</rules>

<output>
Output ONLY valid JSON matching the schema: one entry per bullet_id you were \
given, each with reasoning (<=15 words on what changed, or why nothing \
could), shortfall_reason, bullet_id, and rewritten_text.
</output>"""


async def uplift_fluency(
    items: list[UpliftRequest], provider: AIProvider,
) -> dict[str, FluencyUpliftEntry]:
    """LLM rewrite attempt for each point in *items*, keyed by bullet_id.

    The counterpart to grade_fluency(): given points that graded below their
    target, rewrite them to fix English only, under the same absolute fact
    lock bullet_guard.py enforces on Agent 3's rewrites. Pipeline-agnostic
    input on purpose, like grade_fluency — a list of UpliftRequest, not a
    résumé dict — so this is testable and callable without the pipeline's
    own content shape; a later step adapts that shape to this one.

    Best-effort, the same contract as grade_fluency: wrapped in try/except,
    any provider failure is logged and swallowed, never raised. An uplift
    failure must degrade to "no uplift, keep Agent 3's text" — exactly
    today's behaviour — and must never fail a tailor.

    A point the model omits from its response, or that it returns with an
    empty or whitespace-only rewritten_text, simply has no entry in the dict
    returned here. The caller is expected to treat a missing entry as "not
    uplifted" and keep the point's current text — this function fails open,
    it never blocks.
    """
    points = [
        {
            "bullet_id": item.bullet_id,
            "current_text": item.current_text,
            "target_band": item.target_band,
            "structural_deficiency": item.structural_deficiency,
        }
        for item in items
    ][:_MAX_POINTS_PER_FLUENCY_UPLIFT_CALL]
    if not points:
        return {}
    try:
        out = await provider.complete_structured(
            _build_fluency_uplift_system(), json.dumps({"points": points}),
            FluencyUpliftOutput,
            # "premium", the documented tier for every tailoring-pipeline
            # call (app/core/config.py: planner, writer, gap filler, number
            # questions, summary, point rewrites) — this uplift is itself a
            # point rewrite, so it takes the same tier as the rest.
            model_tier="premium", max_output_tokens=_MAX_TOKENS_FLUENCY_UPLIFT,
            call_name="fluency_uplift",
        )
    except Exception:
        logger.warning("fluency uplift failed", exc_info=True)
        return {}
    wanted = {p["bullet_id"] for p in points}
    result: dict[str, FluencyUpliftEntry] = {}
    for entry in out.uplifted:
        if entry.bullet_id not in wanted or entry.bullet_id in result:
            continue
        # The one response shape that would cause data loss rather than a
        # missed improvement: an empty rewrite would erase a résumé point
        # outright if it were kept. Dropped here, treated exactly like the
        # model omitting the point, so the caller falls back to the text
        # Agent 3 already wrote.
        if not entry.rewritten_text or not entry.rewritten_text.strip():
            continue
        result[entry.bullet_id] = entry
    return result


# ── Per-point grade record and the keyword-loss guard on an uplift ──────────

@dataclass
class PointGrade:
    """One point's complete grade record, spanning the before/after of an
    uplift attempt.

    ``grade_before``/``llm_band_before``/``deductions_before`` describe the
    point exactly as grade_point() first judged it — the text Agent 3 handed
    to grading, never touched by an uplift attempt. All three are
    ``None``/``None``/``{}`` when no grade was ever obtained at all (outcome
    "not_graded" — the grader's response simply omitted this point).
    ``grade_after``/``llm_band_after``/``deductions_after`` describe the
    point's final text once an uplift was attempted: all three are
    populated when a rewrite was produced, and are ``None``/``None``/``{}``
    when no uplift was attempted at all (outcome "already_at_target",
    "no_headroom", or "not_graded" — there is no "final text" distinct from
    the original in any of those cases).

    ``None`` and ``0.0``/band ``0`` are different facts and must never
    collapse into each other: ``None`` means "no judgment was ever made" —
    the grader's response simply had no entry for this point — while
    ``0.0``/band ``0`` means "judged, and found unintelligible" (band 0 on
    the grader's own scale is "Not a sentence in English, or empty", a real,
    meaningful verdict). Persisting a missing judgment as ``0.0`` would make
    an omitted API response indistinguishable from the grader's own worst
    score, silently dragging down any mean, median, or histogram computed
    over these records later (step 8's eval report) — a metric that looks
    like data but is really an artifact of a missing response.

    ``outcome`` "uplift_unaffordable" is kept distinct from "shortfall" for
    the same reason ``None`` is kept distinct from ``0.0``/band ``0`` above:
    they are different facts, and this module already refuses to collapse
    different facts into one value. "shortfall" means the uplift call was
    made and the rewrite it returned still didn't clear target — we tried
    and fell short. "uplift_unaffordable" means grade_and_uplift's caller
    declined to pay for the uplift batch at all, so no rewrite was ever
    attempted — we never tried, for a billing reason, not a writing one.
    Folding the second into the first would make every declined-for-billing
    point look exactly like a point the model genuinely failed to improve,
    which is exactly the kind of silent data loss this module's docstrings
    keep calling out elsewhere (see the ``None``-vs-``0.0`` reasoning
    above).

    Mutable (not frozen) unlike UpliftRequest above: a later step builds one
    of these incrementally as it works a point through grade -> uplift ->
    accept/revert, rather than constructing it all at once from immutable
    inputs.

    ``bullet_id`` is the key a later step indexes a mapping of these by, but
    ``as_dict()`` includes it anyway (see that method's docstring) so the
    dict is a complete, self-describing record on its own.
    """
    bullet_id: str
    grade_before: float | None
    grade_after: float | None
    target: float
    llm_band_before: int | None
    llm_band_after: int | None
    deductions_before: dict[str, float]
    deductions_after: dict[str, float]
    outcome: Literal[
        "already_at_target", "no_headroom", "reached_target",
        "shortfall", "reverted_keyword_loss", "not_graded",
        "uplift_unaffordable",
    ]
    shortfall_reason: str = ""

    def as_dict(self) -> dict:
        """Every field, including ``bullet_id``, as a plain JSON-safe dict.

        A later step persists these as JSONB rows; keeping bullet_id in the
        output (rather than relying on a caller's own dict key to carry it)
        means one of these round-trips through storage as a complete record
        with nothing lost if it is ever handled apart from the mapping a
        caller happened to key it by.
        """
        return {
            "bullet_id": self.bullet_id,
            "grade_before": self.grade_before,
            "grade_after": self.grade_after,
            "target": self.target,
            "llm_band_before": self.llm_band_before,
            "llm_band_after": self.llm_band_after,
            "deductions_before": self.deductions_before,
            "deductions_after": self.deductions_after,
            "outcome": self.outcome,
            "shortfall_reason": self.shortfall_reason,
        }


def _keywords_lost(before: str, after: str, keywords: list[str]) -> list[str]:
    """The phrases in *keywords* that matched *before* but no longer match
    *after* — the ones an uplift rewrite destroyed.

    Matches with app.services.ats._exact_pattern, the same matcher
    ats_check.py scores JD-keyword coverage with, rather than plain string
    equality — the one subtlety this function has. _exact_pattern's own
    docstring (ats.py:89) explains why: a multi-word phrase's first word
    already matches its usual verb forms, so the keyword "own the platform
    roadmap" still matches "owned the platform roadmap". Checking survival
    with the same pattern the score itself runs therefore defines "the
    keyword survived" as exactly "the keyword still scores" — the benign
    past-tense fix the uplift exists to make passes this guard untouched,
    while a reorder ("roadmap prioritisation" -> "prioritisation of the
    roadmap") or a substitution ("CI/CD pipelines" -> "deployment
    pipelines") is still caught, because neither matches the pattern any
    more either. A stricter literal-text comparison would flag the benign
    fix as a loss too, and a caller reverting on that signal would undo the
    very fixes this feature exists to make.

    A phrase absent from *before* is ignored entirely, whether or not it
    appears in *after*: this guard is only responsible for a keyword the
    rewrite actually had and could have destroyed, never for one that was
    never in the text to begin with.

    Pure: returns the lost phrases in *keywords*' input order, with a
    phrase listed more than once collapsed to a single entry.
    """
    lost: list[str] = []
    considered: set[str] = set()
    for phrase in keywords:
        if phrase in considered:
            continue
        considered.add(phrase)
        pattern = _exact_pattern(phrase)
        if pattern.search(before) and not pattern.search(after):
            lost.append(phrase)
    return lost


# ── The orchestrator: grade, uplift, guard, re-grade ─────────────────────────

async def grade_and_uplift(
    points: list[tuple[str, str]],
    provider: AIProvider,
    keywords_by_id: dict[str, list[str]] | None = None,
    approve_uplift: Callable[[int], Awaitable[bool]] | None = None,
    resume_target: float | None = None,
) -> tuple[dict[str, str], dict[str, PointGrade]]:
    """Grade every point's fluency, uplift the ones with real headroom,
    guard each rewrite against keyword loss, and re-grade only what
    actually changed and survived that guard.

    Returns ``(final_text_by_id, grades_by_id)``. ``grades_by_id`` carries
    one ``PointGrade`` per id in *points*, always — including ids that were
    never graded at all. ``final_text_by_id`` carries ONLY the ids whose
    text actually changed from what *points* handed in: step 5 patches
    exactly those ids into Agent 3's output, so an empty dict must mean
    "change nothing" rather than "something failed".

    ``approve_uplift``, when given, is the billing seam: it is awaited
    EXACTLY ONCE, with the number of points that classified into the uplift
    batch (i.e. ``len(uplift_batch)``), and only when that batch is
    non-empty — a résumé where every point is already "already_at_target"
    or "no_headroom" never calls it at all, because the ``if not
    uplift_batch`` early-return above fires first. That ordering is
    load-bearing for billing, not an accident of where the hook happens to
    sit: a clean résumé that needs no polish must not be charged for one it
    never asked for, and the only way to guarantee that is to never invoke
    the callback in that case rather than invoke it and trust the caller to
    notice the count is zero.

    ``approve_uplift=None`` (the default) means "always proceed" — every
    existing caller that doesn't pass it keeps today's behaviour exactly,
    uplifting whatever fell short with no gate in front of it.

    ``resume_target``, when ``None`` (the default), leaves every point's
    target exactly as today: ``target_for(grade_before)`` per point, byte-
    identical to the behaviour before this parameter existed. Given a
    value instead (the output of ``target_for_resume(author_band(...))``,
    computed by the caller over the WHOLE résumé before this function ever
    runs), EVERY point shares that one target rather than deriving its own
    from ``target_for()``. Sharing one target is the entire point: per-
    point targets are what produce the spread in reading level across a
    résumé that this feature exists to remove, so a single shared number
    is what makes the résumé read as though one person wrote it.

    A point that already grades above ``resume_target`` becomes
    ``"already_at_target"`` and never reaches ``uplift_fluency`` at all —
    the classification order below is unchanged, so this falls out of the
    existing ``grade_before >= target`` check for free. This is a
    deliberate product decision ("cap, don't centre"): the uplift step is
    only ever asked to RAISE prose that reads below the author's level,
    never to simplify prose that already reads above it, even though a
    shared target could in principle mean "move every point toward this
    number" in either direction. Note that the uplift could not simplify
    even if asked to: rule 2 of ``_build_fluency_uplift_system`` locks
    every meaning-carrying word verbatim and only allows touching
    grammatical connective tissue, which has no mechanism for making a
    sentence read as LESS sophisticated. Simplifying a point that reads
    above the author's own level would need a different prompt entirely —
    recorded here so that limitation is a documented choice, not something
    discovered later as a bug.

    A callback rather than returning the batch size and letting the caller
    decide afterward: this module is deliberately DB-free (see the module
    docstring — "no AI call, no I/O, no DB" for the deterministic half, and
    the AI half stays a dependency leaf too), so it must not learn what a
    credit is, how much one costs, or how to debit an account. A callback
    lets the caller own that decision entirely on its own terms while this
    module supplies only the one fact it actually has: how many points need
    uplifting. Nothing needs to travel back through the return tuple either
    — the caller already *saw* the count (its own argument) and *is* the
    one deciding the outcome (its own return value), so threading a second
    copy of either back through ``grade_and_uplift``'s result would just be
    this module restating what the caller already knows.

    Declining is a SUCCESSFUL outcome, not an error or a failure path: when
    ``approve_uplift`` returns falsy, every point in the batch is marked
    ``"uplift_unaffordable"`` (never "shortfall" — see ``PointGrade``'s
    docstring for why those are different facts), the uplift call is never
    made, ``final_text_by_id`` stays empty for those ids (so the caller
    patches nothing and Agent 3's text stands), and nothing raises. This is
    the same fail-open contract ``grade_fluency``/``uplift_fluency``
    themselves hold for a provider failure — a reason to stop never becomes
    an exception here, it becomes a recorded outcome.

    THE KEYWORD GUARD REVERTS; bullet_guard.py ONLY FLAGS. That asymmetry
    is deliberate, not an inconsistency between the two modules. A dropped
    JD keyword is an objective regression against a score this module
    itself computes — no candidate judgement is involved, so reverting
    costs nothing but a missed polish on one point. A possibly-invented
    metric (what bullet_guard.py's fact lock watches for) can only be
    adjudicated by the candidate, who alone knows whether "cut latency 40%"
    is true; reverting that silently would take a decision away from the
    one person qualified to make it, so bullet_guard.py flags and leaves
    the rewrite in place instead. Two different defects, two different
    correct responses.

    Never raises. Both ``grade_fluency`` and ``uplift_fluency`` are already
    best-effort (each returns ``{}`` rather than propagating a provider
    failure), and this function never promotes a missing entry from either
    into anything louder than "this one point fails open" — a point with no
    grade becomes ``"not_graded"``, never an exception that takes down every
    other point in the batch.
    """
    keywords_by_id = keywords_by_id or {}

    grades = await grade_fluency(points, provider)

    final_text_by_id: dict[str, str] = {}
    grades_by_id: dict[str, PointGrade] = {}
    uplift_batch: list[UpliftRequest] = []

    # ── a/b: grade and classify ───────────────────────────────────────────
    for bullet_id, text in points:
        entry = grades.get(bullet_id)
        if entry is None:
            # Fail open: a missing judgment never blocks a point. None/None
            # here — never 0.0/band 0 — because there is no real grade to
            # carry: 0.0/band 0 would mean "judged, and found unintelligible"
            # (a real verdict on the grader's own scale), which is a
            # different fact from "no judgment was ever made" and must not
            # collapse into it (see PointGrade's docstring). `target` has no
            # real grade to derive from either, so it keeps the same
            # placeholder value this module always used — 3.5 when there is
            # no resume_target, or resume_target itself when the caller
            # supplied one, so a not_graded point's recorded target is
            # still consistent with every graded point's target in the same
            # run. (This is what target_for_resume(resume_target) would
            # also return here, since that function is idempotent on its
            # own output — resume_target, when given, is already >=
            # MATCH_FLOOR or already LIFT_TARGET — so the two are written as
            # the same plain conditional rather than a second function
            # call.)
            grades_by_id[bullet_id] = PointGrade(
                bullet_id=bullet_id,
                grade_before=None,
                grade_after=None,
                target=3.5 if resume_target is None else resume_target,
                llm_band_before=None,
                llm_band_after=None,
                deductions_before={},
                deductions_after={},
                outcome="not_graded",
            )
            continue

        grade_before, deductions_before = grade_point(entry.band, text)
        # resume_target, when given, overrides target_for() entirely: every
        # point in the batch shares that one number instead of deriving its
        # own. See grade_and_uplift's docstring for why a shared target is
        # the whole point of this parameter.
        target = target_for(grade_before) if resume_target is None else resume_target

        # `grade_before >= target` is checked BEFORE NO_HEADROOM_AT, not
        # after. The two conditions overlap only at grade_before == 5.0
        # (target_for(5.0) == 5.0, so both are true there); everywhere else
        # they are mutually exclusive, so ordering only matters for that one
        # point — but it matters a lot. A point at 5.0 is genuinely already
        # AT its target: there is nothing left to chase. A point at 4.5 is
        # not at its target (target_for(4.5) == 5.0, so 4.5 < 5.0) — it
        # merely can't reach one, because chasing the last 0.5 would spend a
        # call on a difference below the judge's own resolution (the grader
        # only ever outputs integer bands). Both skip the uplift, so the
        # distinction costs nothing at runtime, but it is exactly the signal
        # an eval harness needs: "how many points were already perfect"
        # and "how many were near-perfect but capped by the judge's
        # resolution" are different facts with different fixes if the
        # numbers look wrong, and checking NO_HEADROOM_AT first would fold
        # the 5.0 case into "no_headroom" and hide the first fact entirely.
        #
        # NO_HEADROOM_AT still cannot be collapsed into the target check —
        # that part is unchanged and still load-bearing. target_for()
        # returns min(5.0, grade + 0.5), which still exceeds grade for
        # every grade in [4.5, 5.0) — so a plain `grade_before >= target`
        # test would NOT catch a 4.5, and chasing half a point there would
        # spend an uplift call on a difference below the judge's own
        # resolution. That is exactly why NO_HEADROOM_AT exists as a second,
        # separate check rather than being folded away now that it runs
        # second instead of first.
        if grade_before >= target:
            outcome = "already_at_target"
        elif grade_before >= NO_HEADROOM_AT:
            outcome = "no_headroom"
        else:
            outcome = None  # into the uplift batch

        if outcome is not None:
            grades_by_id[bullet_id] = PointGrade(
                bullet_id=bullet_id,
                grade_before=grade_before,
                grade_after=None,
                target=target,
                llm_band_before=entry.band,
                llm_band_after=None,
                deductions_before=deductions_before,
                deductions_after={},
                outcome=outcome,
            )
            continue

        grades_by_id[bullet_id] = PointGrade(
            bullet_id=bullet_id,
            grade_before=grade_before,
            grade_after=None,
            target=target,
            llm_band_before=entry.band,
            llm_band_after=None,
            deductions_before=deductions_before,
            deductions_after={},
            outcome="shortfall",  # provisional; replaced once uplift resolves
        )
        uplift_batch.append(UpliftRequest(
            bullet_id=bullet_id,
            current_text=text,
            # The model reasons in integers; target itself stays Python-side
            # bookkeeping (it is compared against a composed float grade
            # later, which ceil() would ruin).
            target_band=math.ceil(target),
            structural_deficiency=entry.structural_deficiency,
        ))

    if not uplift_batch:
        return final_text_by_id, grades_by_id

    # ── b.5: the billing gate, asked exactly once, only now that there is
    # something to buy ──────────────────────────────────────────────────────
    # Deliberately placed AFTER the `if not uplift_batch` return above, not
    # before it: that ordering is the whole mechanism behind "a clean résumé
    # is never charged". Moving this check earlier (e.g. to the top of the
    # function) would call approve_uplift with 0 on every tailor and rely on
    # the caller to treat a zero count as "don't charge" — a second place
    # that fact would have to be remembered correctly instead of one.
    if approve_uplift is not None and not await approve_uplift(len(uplift_batch)):
        # Declining is success, not failure: every batched point gets a real
        # outcome of its own (never raised, never silently dropped), Agent
        # 3's text is left standing (final_text_by_id gets no entry for any
        # of these ids), and the uplift/re-grade calls below simply never
        # run. PointGrade already carries grade_before/llm_band_before/
        # deductions_before from the classification loop above, so nothing
        # here needs to touch those — only outcome changes.
        for req in uplift_batch:
            grades_by_id[req.bullet_id].outcome = "uplift_unaffordable"
        return final_text_by_id, grades_by_id

    # ── c: uplift ──────────────────────────────────────────────────────────
    uplifted = await uplift_fluency(uplift_batch, provider)

    # ── d: keyword guard, run only on points whose text actually changed ───
    changed_survived: dict[str, FluencyUpliftEntry] = {}
    for req in uplift_batch:
        bullet_id = req.bullet_id
        pg = grades_by_id[bullet_id]
        original_text = req.current_text
        entry = uplifted.get(bullet_id)

        if entry is None or entry.rewritten_text == original_text:
            # Not uplifted at all, or uplift_fluency's own rule 6 ("unchanged
            # is success") applied: nothing changed, so there is nothing for
            # the keyword guard to check and nothing worth re-grading (a
            # rewrite identical to its input cannot score differently — see
            # the cost-rule comment below). grade_after/llm_band_after/
            # deductions_after simply carry grade_before/llm_band_before/
            # deductions_before forward.
            grades_by_id[bullet_id] = PointGrade(
                bullet_id=bullet_id,
                grade_before=pg.grade_before,
                grade_after=pg.grade_before,
                target=pg.target,
                llm_band_before=pg.llm_band_before,
                llm_band_after=pg.llm_band_before,
                deductions_before=pg.deductions_before,
                deductions_after=pg.deductions_before,
                outcome="shortfall",
                shortfall_reason=entry.shortfall_reason if entry else "",
            )
            continue

        lost = _keywords_lost(
            original_text, entry.rewritten_text,
            keywords_by_id.get(bullet_id, []),
        )
        if lost:
            grades_by_id[bullet_id] = PointGrade(
                bullet_id=bullet_id,
                grade_before=pg.grade_before,
                grade_after=pg.grade_before,
                target=pg.target,
                llm_band_before=pg.llm_band_before,
                llm_band_after=pg.llm_band_before,
                deductions_before=pg.deductions_before,
                deductions_after=pg.deductions_before,
                outcome="reverted_keyword_loss",
                shortfall_reason="keyword_lost: " + ", ".join(lost),
            )
            # Reverted: the point is excluded from final_text_by_id, which
            # is exactly the point — step 5 must keep Agent 3's original
            # text for this id, not the rewrite that dropped a keyword.
            continue

        final_text_by_id[bullet_id] = entry.rewritten_text
        changed_survived[bullet_id] = entry

    if not changed_survived:
        return final_text_by_id, grades_by_id

    # ── e: re-grade ONLY points whose text changed and survived the guard ──
    # Deliberate cost rule: an uplift that returned text identical to its
    # input (handled above, before this point is ever reached) cannot have
    # a different grade, so re-grading it would spend tokens to learn
    # nothing. Only points reaching this line actually changed.
    regraded = await grade_fluency(
        [(bid, e.rewritten_text) for bid, e in changed_survived.items()],
        provider,
    )

    # ── f: final outcome ─────────────────────────────────────────────────
    for bullet_id, uplift_entry in changed_survived.items():
        pg = grades_by_id[bullet_id]
        new_text = uplift_entry.rewritten_text
        regrade_entry = regraded.get(bullet_id)

        if regrade_entry is None:
            # The re-grade call failed outright or omitted this one point
            # (grade_fluency is itself best-effort). Fail open the same way
            # as every other missing judgment: carry grade_before forward.
            # Still < target by construction (this id only ever entered the
            # uplift batch because grade_before < target), so the outcome
            # below always resolves to "shortfall", never a false
            # "reached_target" with no evidence behind it.
            grade_after = pg.grade_before
            llm_band_after = pg.llm_band_before
            deductions_after = pg.deductions_before
        else:
            grade_after, deductions_after = grade_point(regrade_entry.band, new_text)
            llm_band_after = regrade_entry.band

        if grade_after >= pg.target:
            outcome = "reached_target"
            shortfall_reason = ""
        else:
            outcome = "shortfall"
            # The uplift model is the only one that attempted the rewrite
            # and knows why it fell short; the re-grade judge was never
            # asked and has no basis to say why, so its band is not
            # re-derived into a reason here.
            shortfall_reason = uplift_entry.shortfall_reason

        grades_by_id[bullet_id] = PointGrade(
            bullet_id=bullet_id,
            grade_before=pg.grade_before,
            grade_after=grade_after,
            target=pg.target,
            llm_band_before=pg.llm_band_before,
            llm_band_after=llm_band_after,
            deductions_before=pg.deductions_before,
            deductions_after=deductions_after,
            outcome=outcome,
            shortfall_reason=shortfall_reason,
        )

    return final_text_by_id, grades_by_id
