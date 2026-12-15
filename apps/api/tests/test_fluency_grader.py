"""The 0-5 fluency grade (fluency_grader.py): deterministic deductions, and
the LLM half that supplies the coarse integer band they're composed with.

The deterministic tests below cover the one property the LLM half can't
provide on its own: identical text must always earn an identical deduction
dict. The grade_fluency tests cover its own contract instead: best-effort,
never a failed tailor, independent of the rest of the pipeline.
"""
import json

import pytest
from unittest.mock import AsyncMock, MagicMock

from app.services.fluency_grader import (
    NO_HEADROOM_AT, FluencyGradeEntry, FluencyGradeOutput, FluencyUpliftEntry,
    FluencyUpliftOutput, PointGrade, UpliftRequest, _MAX_TOKENS_FLUENCY_GRADE,
    _MAX_TOKENS_FLUENCY_UPLIFT, _build_fluency_grader_system,
    _build_fluency_uplift_system, _keywords_lost, compose, deductions,
    grade_and_uplift, grade_fluency, grade_point, target_for, uplift_fluency,
)


def make_mock_provider(structured_return=None):
    """Mirrors tests/test_tailoring.py's make_mock_provider: real code calls
    provider.complete_structured(system, user, schema, **kwargs)."""
    provider = MagicMock()
    provider.complete_structured = AsyncMock(return_value=structured_return)
    return provider


CLEAN = (
    "Redesigned the checkout pipeline to cut latency by 40% while mentoring "
    "two junior engineers across three sprints each quarter."
)


# ── A clean point earns nothing ──────────────────────────────────────────────

def test_a_clean_well_formed_past_tense_bullet_earns_no_deductions():
    assert deductions(CLEAN) == {}


# ── Each of the seven checks fires alone ─────────────────────────────────────

def test_passive_voice_fires_alone():
    text = (
        "The checkout pipeline was redesigned to cut latency by 40% for two "
        "million users each quarter."
    )
    assert deductions(text) == {"passive_voice": 1.0}


def test_weak_opener_fires_alone():
    text = (
        "Helped redesign the checkout pipeline to cut latency by 40% for two "
        "million users each quarter."
    )
    assert deductions(text) == {"weak_opener": 0.5}


def test_first_person_fires_alone():
    text = (
        "Redesigned my checkout pipeline to cut latency by 40% for two "
        "million users each quarter."
    )
    assert deductions(text) == {"first_person": 1.5}


def test_third_person_narration_fires_alone():
    text = (
        "The candidate redesigned the checkout pipeline to cut latency by "
        "40% for two million users each quarter."
    )
    assert deductions(text) == {"third_person_narration": 1.0}


def test_banned_phrase_fires_alone():
    text = (
        "Redesigned a dynamic checkout pipeline that reduced latency "
        "significantly for two million daily active users each quarter."
    )
    assert deductions(text) == {"banned_phrase": 0.5}


def test_word_count_over_max_fires_alone_when_too_long():
    text = (
        "Redesigned the entire checkout pipeline architecture across six "
        "engineering teams to reduce latency by forty percent while mentoring "
        "five junior engineers throughout twelve sprints during each product "
        "quarter this year across every region the company serves worldwide "
        "today."
    )
    assert deductions(text) == {"word_count_over_max": 0.5}


def test_tense_inconsistency_fires_alone():
    text = (
        "Manages a team of five engineers to deliver the checkout platform "
        "for two million users each quarter."
    )
    assert deductions(text) == {"tense_inconsistency": 1.0}


# ── Brevity is not a defect: Agent 3's own GOOD examples earn nothing ────────
# These three lines are the GOOD rewrites from tailoring.py's Agent 3 system
# prompt <examples> block (the first two verbatim at lines ~1849 and ~1854;
# the third illustrates the same "short original stays short" rule). Before
# this fix, being short (8, 7, and 9 words respectively — under the 15-word
# preferred minimum) earned each of them a word_count_outside_range
# deduction despite being exactly the writing Agent 3 is told to produce.

def test_agent3_good_example_remediated_wcag_earns_no_deductions():
    text = "Remediated WCAG accessibility issues flagged across client audits."
    assert deductions(text) == {}


def test_agent3_good_example_produced_monthly_reporting_earns_no_deductions():
    text = "Produced monthly campaign-performance reporting across six channels."
    assert deductions(text) == {}


def test_agent3_good_example_migrated_checkout_database_earns_no_deductions():
    text = "Migrated the checkout database to PostgreSQL with zero downtime."
    assert deductions(text) == {}


# ── banned_phrase is flat ─────────────────────────────────────────────────────

def test_three_banned_phrases_still_deduct_exactly_half_a_point():
    text = (
        "Redesigned a seamless, dynamic checkout pipeline using passionate "
        "engineering practices for two million users each quarter."
    )
    assert deductions(text) == {"banned_phrase": 0.5}


# ── Determinism: the plan's core requirement ─────────────────────────────────

def test_the_same_text_returns_identical_dicts_across_five_calls():
    text = "Helped a dynamic team was built for two million users."
    results = [deductions(text) for _ in range(5)]
    assert results == [results[0]] * 5


# ── compose() clamps at both ends ─────────────────────────────────────────────

def test_compose_clamps_a_low_band_with_deductions_at_zero():
    assert compose(0, {"passive_voice": 1.0, "first_person": 1.5}) == 0.0


def test_compose_leaves_a_perfect_band_with_no_deductions_at_five():
    assert compose(5, {}) == 5.0


# ── target_for() ──────────────────────────────────────────────────────────────

def test_target_for_below_three_is_always_three_point_five():
    assert target_for(2.0) == 3.5
    assert target_for(2.9) == 3.5
    assert target_for(3.0) == 3.5


def test_target_for_at_or_above_three_is_half_a_point_higher_capped_at_five():
    assert target_for(3.5) == 4.0
    assert target_for(4.8) == 5.0
    assert target_for(5.0) == 5.0


# ── A leading point label is stripped before judging ─────────────────────────

def test_a_leading_point_label_is_stripped_before_judging():
    labelled = "Responsibilities: Built the thing"
    unlabelled = "Built the thing"
    result = deductions(labelled)
    assert result == deductions(unlabelled)
    assert "weak_opener" not in result
    assert "tense_inconsistency" not in result


# ── grade_fluency(): best-effort LLM band, mirroring quantify's contract ────

@pytest.mark.asyncio
async def test_grade_fluency_with_no_points_makes_no_provider_call_and_returns_empty():
    provider = make_mock_provider()
    result = await grade_fluency([], provider)
    assert result == {}
    provider.complete_structured.assert_not_called()


@pytest.mark.asyncio
async def test_a_normal_batch_returns_one_entry_per_asked_id_keyed_by_bullet_id():
    provider = make_mock_provider(FluencyGradeOutput(grades=[
        FluencyGradeEntry(bullet_id="b1", band=5),
        FluencyGradeEntry(bullet_id="b2", band=2),
    ]))
    result = await grade_fluency(
        [("b1", "Migrated the checkout database to PostgreSQL."),
         ("b2", "Was responsible for things being done.")],
        provider,
    )
    assert set(result) == {"b1", "b2"}
    assert result["b1"].band == 5
    assert result["b2"].band == 2


@pytest.mark.asyncio
async def test_the_call_is_made_with_the_documented_tier_name_and_token_ceiling():
    provider = make_mock_provider(FluencyGradeOutput(grades=[]))
    await grade_fluency([("b1", "Migrated the checkout database.")], provider)
    kwargs = provider.complete_structured.call_args.kwargs
    assert kwargs["model_tier"] == "premium"
    assert kwargs["call_name"] == "fluency_grade"
    assert kwargs["max_output_tokens"] == _MAX_TOKENS_FLUENCY_GRADE


@pytest.mark.asyncio
async def test_the_schema_is_passed_positionally_as_the_third_argument():
    provider = make_mock_provider(FluencyGradeOutput(grades=[]))
    await grade_fluency([("b1", "Migrated the checkout database.")], provider)
    assert provider.complete_structured.call_args.args[2] is FluencyGradeOutput


@pytest.mark.asyncio
async def test_an_entry_for_a_bullet_id_never_asked_about_is_dropped():
    provider = make_mock_provider(FluencyGradeOutput(grades=[
        FluencyGradeEntry(bullet_id="b1", band=5),
        FluencyGradeEntry(bullet_id="never_asked", band=0),
    ]))
    result = await grade_fluency([("b1", "Migrated the checkout database.")], provider)
    assert set(result) == {"b1"}


@pytest.mark.asyncio
async def test_a_provider_that_raises_returns_empty_and_never_propagates():
    provider = make_mock_provider()
    provider.complete_structured.side_effect = RuntimeError("boom")
    result = await grade_fluency([("b1", "Migrated the checkout database.")], provider)
    assert result == {}


@pytest.mark.asyncio
async def test_points_with_empty_or_whitespace_text_are_excluded_from_the_payload():
    provider = make_mock_provider(FluencyGradeOutput(grades=[]))
    await grade_fluency(
        [("b1", "Migrated the checkout database."), ("b2", ""), ("b3", "   ")],
        provider,
    )
    sent_user = provider.complete_structured.call_args.args[1]
    payload = json.loads(sent_user)
    assert [b["bullet_id"] for b in payload["bullets"]] == ["b1"]


def test_the_grader_prompt_contains_no_job_description_or_mapping_vocabulary():
    prompt = _build_fluency_grader_system().lower()
    for leaked_term in ("job description", "keyword", "mapping_plan"):
        assert leaked_term not in prompt


# ── grade_point(): pairs the LLM band with deterministic deductions ────────

def test_grade_point_composes_a_clean_bullet_with_a_perfect_band():
    grade, fired = grade_point(5, CLEAN)
    assert grade == 5.0
    assert fired == {}


def test_grade_point_composes_a_defective_bullet_with_its_band_and_deductions():
    text = "Helped a dynamic team was built for two million users."
    grade, fired = grade_point(3, text)
    assert fired == deductions(text)
    assert grade == compose(3, deductions(text))


# ── uplift_fluency(): best-effort rewrite, mirroring grade_fluency's contract ─

@pytest.mark.asyncio
async def test_uplift_fluency_with_no_items_makes_no_provider_call_and_returns_empty():
    provider = make_mock_provider()
    result = await uplift_fluency([], provider)
    assert result == {}
    provider.complete_structured.assert_not_called()


@pytest.mark.asyncio
async def test_a_normal_batch_returns_one_uplift_entry_per_asked_id_keyed_by_bullet_id():
    provider = make_mock_provider(FluencyUpliftOutput(uplifted=[
        FluencyUpliftEntry(bullet_id="b1", rewritten_text="Migrated the checkout database to PostgreSQL."),
        FluencyUpliftEntry(bullet_id="b2", rewritten_text="Managed a team of five engineers."),
    ]))
    result = await uplift_fluency(
        [UpliftRequest(bullet_id="b1", current_text="Migrate the checkout database to PostgreSQL.", target_band=4),
         UpliftRequest(bullet_id="b2", current_text="Manages a team of five engineers.", target_band=4)],
        provider,
    )
    assert set(result) == {"b1", "b2"}
    assert result["b1"].rewritten_text == "Migrated the checkout database to PostgreSQL."
    assert result["b2"].rewritten_text == "Managed a team of five engineers."


@pytest.mark.asyncio
async def test_the_uplift_call_is_made_with_the_documented_tier_name_and_token_ceiling():
    provider = make_mock_provider(FluencyUpliftOutput(uplifted=[]))
    await uplift_fluency(
        [UpliftRequest(bullet_id="b1", current_text="Manages a team.", target_band=4)], provider,
    )
    kwargs = provider.complete_structured.call_args.kwargs
    assert kwargs["model_tier"] == "premium"
    assert kwargs["call_name"] == "fluency_uplift"
    assert kwargs["max_output_tokens"] == _MAX_TOKENS_FLUENCY_UPLIFT


@pytest.mark.asyncio
async def test_the_uplift_schema_is_passed_positionally_as_the_third_argument():
    provider = make_mock_provider(FluencyUpliftOutput(uplifted=[]))
    await uplift_fluency(
        [UpliftRequest(bullet_id="b1", current_text="Manages a team.", target_band=4)], provider,
    )
    assert provider.complete_structured.call_args.args[2] is FluencyUpliftOutput


@pytest.mark.asyncio
async def test_an_uplift_entry_for_a_bullet_id_never_asked_about_is_dropped():
    provider = make_mock_provider(FluencyUpliftOutput(uplifted=[
        FluencyUpliftEntry(bullet_id="b1", rewritten_text="Managed a team of five engineers."),
        FluencyUpliftEntry(bullet_id="never_asked", rewritten_text="Something else entirely."),
    ]))
    result = await uplift_fluency(
        [UpliftRequest(bullet_id="b1", current_text="Manages a team of five engineers.", target_band=4)], provider,
    )
    assert set(result) == {"b1"}


@pytest.mark.asyncio
async def test_a_provider_that_raises_during_uplift_returns_empty_and_never_propagates():
    provider = make_mock_provider()
    provider.complete_structured.side_effect = RuntimeError("boom")
    result = await uplift_fluency(
        [UpliftRequest(bullet_id="b1", current_text="Manages a team.", target_band=4)], provider,
    )
    assert result == {}


@pytest.mark.asyncio
async def test_an_uplift_entry_with_empty_or_whitespace_rewritten_text_is_dropped():
    provider = make_mock_provider(FluencyUpliftOutput(uplifted=[
        FluencyUpliftEntry(bullet_id="b1", rewritten_text="Managed a team of five engineers."),
        FluencyUpliftEntry(bullet_id="b2", rewritten_text=""),
        FluencyUpliftEntry(bullet_id="b3", rewritten_text="   "),
    ]))
    result = await uplift_fluency(
        [UpliftRequest(bullet_id="b1", current_text="Manages a team of five engineers.", target_band=4),
         UpliftRequest(bullet_id="b2", current_text="Something.", target_band=4),
         UpliftRequest(bullet_id="b3", current_text="Something else.", target_band=4)],
        provider,
    )
    assert set(result) == {"b1"}
    assert "b2" not in result
    assert "b3" not in result


@pytest.mark.asyncio
async def test_the_uplift_payload_carries_target_band_and_structural_deficiency():
    provider = make_mock_provider(FluencyUpliftOutput(uplifted=[]))
    await uplift_fluency(
        [UpliftRequest(
            bullet_id="b1", current_text="Helped build things.",
            target_band=4, structural_deficiency="no_outcome",
        )],
        provider,
    )
    sent_user = provider.complete_structured.call_args.args[1]
    payload = json.loads(sent_user)
    assert payload["points"] == [{
        "bullet_id": "b1", "current_text": "Helped build things.",
        "target_band": 4, "structural_deficiency": "no_outcome",
    }]


def test_the_uplift_prompt_contains_no_job_description_or_mapping_vocabulary():
    prompt = _build_fluency_uplift_system().lower()
    for leaked_term in ("job description", "keyword", "mapping_plan"):
        assert leaked_term not in prompt


def test_the_uplift_prompt_states_the_verbatim_preservation_rule():
    assert "verbatim" in _build_fluency_uplift_system()


def test_the_uplift_prompt_states_no_minimum_word_count():
    prompt = _build_fluency_uplift_system()
    # "15-35" was the old (buggy) floor-and-ceiling range. The literal "15"
    # alone isn't a safe marker: the output section's own "<=15 words" cap on
    # reasoning legitimately contains it. "15-35" pins the specific floor bug
    # without colliding with that unrelated field.
    assert "15-35" not in prompt
    assert "There is no minimum" in prompt


# ── _keywords_lost(): the ats._exact_pattern guard on an uplift rewrite ─────

def test_a_benign_tense_fix_survives_the_guard():
    # benign tense fix: "Own" -> "Owned" is exactly what an uplift rewrite
    # is supposed to do, and _exact_pattern's verb-form matching means it
    # still scores — so it must not be reported as lost.
    before = "Own the platform roadmap for 3 squads"
    after = "Owned the platform roadmap for 3 squads"
    assert _keywords_lost(before, after, ["own the platform roadmap"]) == []


def test_a_reorder_is_reported_as_lost():
    # reorder: the keyword's words survive individually but not in the
    # phrase's order, so the pattern no longer matches and it must be
    # reported as lost.
    before = "Drove roadmap prioritisation with product"
    after = "Drove prioritisation of the roadmap with product"
    assert _keywords_lost(before, after, ["roadmap prioritisation"]) == [
        "roadmap prioritisation"
    ]


def test_a_substitution_is_reported_as_lost():
    # substitution: the rewrite replaces the keyword's distinctive words
    # outright, so it must be reported as lost.
    before = "Automated CI/CD pipelines"
    after = "Automated the deployment pipelines"
    assert _keywords_lost(before, after, ["CI/CD pipelines"]) == ["CI/CD pipelines"]


def test_a_phrase_absent_from_before_is_ignored_even_if_also_absent_from_after():
    before = "Migrated the checkout database to PostgreSQL."
    after = "Migrated the checkout database to PostgreSQL with zero downtime."
    assert _keywords_lost(before, after, ["own the platform roadmap"]) == []


def test_an_empty_keyword_list_returns_empty_and_does_no_work():
    assert _keywords_lost("Owned the platform roadmap.", "Owned it.", []) == []


def test_result_preserves_input_order_and_dedupes_a_repeated_phrase():
    before = "Automated CI/CD pipelines and drove roadmap prioritisation with product."
    after = "Automated the deployment pipelines and drove prioritisation of the roadmap with product."
    result = _keywords_lost(
        before, after,
        ["CI/CD pipelines", "roadmap prioritisation", "CI/CD pipelines"],
    )
    assert result == ["CI/CD pipelines", "roadmap prioritisation"]


# ── PointGrade.as_dict(): JSON-safe round trip ───────────────────────────────

def test_an_uplifted_point_grade_round_trips_through_json_dumps():
    grade = PointGrade(
        bullet_id="b1",
        grade_before=2.0,
        grade_after=4.0,
        target=3.5,
        llm_band_before=3,
        llm_band_after=5,
        deductions_before={"passive_voice": 1.0},
        deductions_after={},
        outcome="reached_target",
    )
    dumped = json.dumps(grade.as_dict())
    reloaded = json.loads(dumped)
    assert reloaded["bullet_id"] == "b1"
    assert reloaded["grade_after"] == 4.0
    assert reloaded["llm_band_after"] == 5
    assert reloaded["outcome"] == "reached_target"


def test_a_not_graded_point_grade_round_trips_through_json_dumps():
    # grade_before/llm_band_before are None here, not 0.0/0: None means "no
    # judgment was ever made"; 0.0/band 0 would mean "judged, and found
    # unintelligible" — a real verdict on the grader's own scale. The two
    # must not collapse into each other.
    grade = PointGrade(
        bullet_id="b2",
        grade_before=None,
        grade_after=None,
        target=3.5,
        llm_band_before=None,
        llm_band_after=None,
        deductions_before={},
        deductions_after={},
        outcome="not_graded",
    )
    dumped = json.dumps(grade.as_dict())
    reloaded = json.loads(dumped)
    assert reloaded["bullet_id"] == "b2"
    assert reloaded["grade_before"] is None
    assert reloaded["llm_band_before"] is None
    assert reloaded["grade_after"] is None
    assert reloaded["llm_band_after"] is None
    assert reloaded["deductions_after"] == {}
    assert reloaded["outcome"] == "not_graded"


# ── grade_and_uplift(): the step 4b orchestrator ─────────────────────────────

class _SequencedProvider:
    """A fake provider whose complete_structured() dispatches on *schema*
    (the 3rd positional argument, exactly as grade_fluency/uplift_fluency
    call it). FluencyGradeOutput answers are consumed in order from
    *grade_outputs* — one per call — so a test can make the re-grade call
    return something different from the first grade call. A single
    *uplift_output* answers every FluencyUpliftOutput call (grade_and_uplift
    only ever makes one uplift call per run). An entry that is a raised
    exception instance is re-raised instead of returned, to exercise
    grade_fluency/uplift_fluency's own best-effort try/except.

    grade_calls / uplift_calls count how many times each schema was asked
    for, so a test can assert "the uplift was never called" or "the re-grade
    never happened" without reaching for AsyncMock's own call-tracking.
    """

    def __init__(self, grade_outputs, uplift_output=None):
        self._grade_outputs = list(grade_outputs)
        self._uplift_output = (
            uplift_output if uplift_output is not None
            else FluencyUpliftOutput(uplifted=[])
        )
        self.grade_calls = 0
        self.uplift_calls = 0

    async def complete_structured(self, system, user, schema, **kwargs):
        if schema is FluencyGradeOutput:
            idx = self.grade_calls
            self.grade_calls += 1
            if idx >= len(self._grade_outputs):
                return FluencyGradeOutput(grades=[])
            out = self._grade_outputs[idx]
            if isinstance(out, BaseException):
                raise out
            return out
        if schema is FluencyUpliftOutput:
            self.uplift_calls += 1
            if isinstance(self._uplift_output, BaseException):
                raise self._uplift_output
            return self._uplift_output
        raise AssertionError(f"unexpected schema passed to complete_structured: {schema!r}")


def make_sequenced_provider(grade_outputs, uplift_output=None):
    """complete_structured dispatches on the schema (3rd positional arg, as
    the real code passes it); FluencyGradeOutput answers are consumed in
    order so a test can make the re-grade differ from the first grade."""
    return _SequencedProvider(grade_outputs, uplift_output)


# Case 1: already_at_target. A clean 15+ word past-tense bullet with no
# banned phrase, judged at band 5, composes to exactly grade_before == 5.0;
# target_for(5.0) == 5.0 too, so `grade_before >= target` is true — and
# under the corrected precedence (target checked BEFORE NO_HEADROOM_AT) that
# is what classifies it, not no_headroom. 5.0 is genuinely AT its target
# (nothing left to chase), which is a different fact from 4.5 merely being
# capped by the judge's resolution (see the no_headroom test below) — the
# two are no longer folded together.
@pytest.mark.asyncio
async def test_a_point_already_at_target_is_not_uplifted():
    assert deductions(CLEAN) == {}
    grade_before = compose(5, deductions(CLEAN))
    assert grade_before == 5.0
    target = target_for(grade_before)
    assert target == 5.0
    assert grade_before >= target

    provider = make_sequenced_provider(
        [FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=5)])],
    )
    final_text_by_id, grades_by_id = await grade_and_uplift([("b1", CLEAN)], provider)

    assert grades_by_id["b1"].outcome == "already_at_target"
    assert grades_by_id["b1"].grade_before == 5.0
    assert "b1" not in final_text_by_id
    assert provider.uplift_calls == 0


# Case 2: no_headroom, exactly as the coordinator's fixture specifies.
@pytest.mark.asyncio
async def test_a_grade_in_the_no_headroom_zone_skips_uplift_even_though_below_target():
    text = "Handled the migration of twelve services to Kubernetes across three regions."
    assert deductions(text) == {"weak_opener": 0.5}
    grade_before = compose(5, deductions(text))
    assert grade_before == 4.5
    target = target_for(grade_before)
    assert target == 5.0
    # The crux: grade_before < target here, so a plain `grade_before >=
    # target` test would be False and would NOT skip the uplift — only the
    # separate NO_HEADROOM_AT check does. If the two checks are ever
    # collapsed into one `grade_before >= target` test, this fails.
    assert not (grade_before >= target)
    assert grade_before >= NO_HEADROOM_AT

    provider = make_sequenced_provider(
        [FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=5)])],
    )
    final_text_by_id, grades_by_id = await grade_and_uplift([("b1", text)], provider)

    assert grades_by_id["b1"].outcome == "no_headroom"
    assert "b1" not in final_text_by_id
    assert provider.uplift_calls == 0


# Case 3: below target, the re-grade clears it.
@pytest.mark.asyncio
async def test_below_target_point_reaches_target_after_a_successful_uplift():
    original = "Helped manage a small project for the team."
    assert deductions(original) == {"weak_opener": 0.5}
    rewritten = "Managed a small project for the team."
    assert deductions(rewritten) == {}

    provider = make_sequenced_provider(
        [
            FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=2)]),
            FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=5)]),
        ],
        uplift_output=FluencyUpliftOutput(uplifted=[
            FluencyUpliftEntry(bullet_id="b1", rewritten_text=rewritten),
        ]),
    )
    final_text_by_id, grades_by_id = await grade_and_uplift([("b1", original)], provider)

    pg = grades_by_id["b1"]
    assert pg.target == 3.5
    assert pg.outcome == "reached_target"
    assert pg.grade_after == 5.0
    assert pg.llm_band_after == 5
    assert final_text_by_id["b1"] == rewritten
    assert provider.grade_calls == 2
    assert provider.uplift_calls == 1


# Case 4: below target, the re-grade still falls short — shortfall_reason
# comes from the UPLIFT entry, never re-derived from the re-grade's band.
@pytest.mark.asyncio
async def test_below_target_point_still_short_keeps_the_uplift_entrys_shortfall_reason():
    original = "Helped manage a small project for the team."
    rewritten = "Managed a project for the team."
    assert deductions(rewritten) == {}

    provider = make_sequenced_provider(
        [
            FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=2)]),
            FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=3)]),
        ],
        uplift_output=FluencyUpliftOutput(uplifted=[
            FluencyUpliftEntry(
                bullet_id="b1", rewritten_text=rewritten,
                shortfall_reason="insufficient_detail",
            ),
        ]),
    )
    final_text_by_id, grades_by_id = await grade_and_uplift([("b1", original)], provider)

    pg = grades_by_id["b1"]
    assert pg.target == 3.5
    assert pg.grade_after == compose(3, deductions(rewritten))
    assert pg.grade_after < pg.target
    assert pg.outcome == "shortfall"
    assert pg.shortfall_reason == "insufficient_detail"
    # The text still changed and survived the keyword guard, so it is still
    # patched in even though the target wasn't reached.
    assert final_text_by_id["b1"] == rewritten


# Case 5: the grader simply omits the point.
@pytest.mark.asyncio
async def test_a_point_the_grader_omits_is_not_graded_and_never_uplifted():
    provider = make_sequenced_provider([FluencyGradeOutput(grades=[])])
    final_text_by_id, grades_by_id = await grade_and_uplift(
        [("b1", "Migrated the checkout database to PostgreSQL with zero downtime.")],
        provider,
    )
    pg = grades_by_id["b1"]
    assert pg.outcome == "not_graded"
    # None, not 0.0/0: no judgment was ever made for this point, which is a
    # different fact from the grader judging it unintelligible (band 0).
    assert pg.grade_before is None
    assert pg.llm_band_before is None
    assert pg.grade_after is None
    assert pg.llm_band_after is None
    assert pg.deductions_before == {}
    assert pg.deductions_after == {}
    assert "b1" not in final_text_by_id
    assert provider.uplift_calls == 0


# Case 6: the keyword guard fires and reverts.
@pytest.mark.asyncio
async def test_keyword_guard_reverts_a_rewrite_that_drops_a_keyword():
    original = "Drove roadmap prioritisation with product teams this quarter."
    rewritten = "Drove prioritisation of the roadmap with product teams this quarter."
    assert _keywords_lost(original, rewritten, ["roadmap prioritisation"]) == [
        "roadmap prioritisation"
    ]

    provider = make_sequenced_provider(
        [FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=2)])],
        uplift_output=FluencyUpliftOutput(uplifted=[
            FluencyUpliftEntry(bullet_id="b1", rewritten_text=rewritten),
        ]),
    )
    final_text_by_id, grades_by_id = await grade_and_uplift(
        [("b1", original)], provider,
        keywords_by_id={"b1": ["roadmap prioritisation"]},
    )

    pg = grades_by_id["b1"]
    assert pg.outcome == "reverted_keyword_loss"
    assert "roadmap prioritisation" in pg.shortfall_reason
    assert "b1" not in final_text_by_id
    assert pg.grade_after == pg.grade_before
    assert pg.llm_band_after == pg.llm_band_before
    # Reverted points are never re-graded: only the initial grade call ran.
    assert provider.grade_calls == 1


# Case 7: the keyword guard tolerates a benign tense fix.
@pytest.mark.asyncio
async def test_keyword_guard_tolerates_a_benign_tense_fix():
    original = "Own the platform roadmap for 3 squads each quarter."
    rewritten = "Owned the platform roadmap for 3 squads each quarter."
    assert _keywords_lost(original, rewritten, ["own the platform roadmap"]) == []

    provider = make_sequenced_provider(
        [
            FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=2)]),
            FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=5)]),
        ],
        uplift_output=FluencyUpliftOutput(uplifted=[
            FluencyUpliftEntry(bullet_id="b1", rewritten_text=rewritten),
        ]),
    )
    final_text_by_id, grades_by_id = await grade_and_uplift(
        [("b1", original)], provider,
        keywords_by_id={"b1": ["own the platform roadmap"]},
    )

    pg = grades_by_id["b1"]
    assert pg.outcome != "reverted_keyword_loss"
    assert "b1" in final_text_by_id
    assert final_text_by_id["b1"] == rewritten


# Case 8: the cost rule — an uplift that returns the input unchanged is
# never re-graded.
@pytest.mark.asyncio
async def test_an_uplift_that_returns_identical_text_is_not_re_graded():
    original = "Helped manage a small project for the team."
    provider = make_sequenced_provider(
        [FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=2)])],
        uplift_output=FluencyUpliftOutput(uplifted=[
            FluencyUpliftEntry(bullet_id="b1", rewritten_text=original),
        ]),
    )
    final_text_by_id, grades_by_id = await grade_and_uplift([("b1", original)], provider)

    pg = grades_by_id["b1"]
    assert pg.grade_after == pg.grade_before
    assert pg.llm_band_after == pg.llm_band_before
    assert pg.deductions_after == pg.deductions_before
    assert "b1" not in final_text_by_id
    assert provider.uplift_calls == 1
    assert provider.grade_calls == 1  # not 2 — nothing changed to re-grade


# Case 9: the first grade call itself raises.
@pytest.mark.asyncio
async def test_a_raising_first_grade_call_leaves_every_point_not_graded():
    provider = make_sequenced_provider([RuntimeError("boom")])
    final_text_by_id, grades_by_id = await grade_and_uplift(
        [
            ("b1", "Migrated the checkout database to PostgreSQL with zero downtime."),
            ("b2", "Remediated WCAG accessibility issues flagged across client audits."),
        ],
        provider,
    )
    assert final_text_by_id == {}
    assert grades_by_id["b1"].outcome == "not_graded"
    assert grades_by_id["b2"].outcome == "not_graded"
    assert grades_by_id["b1"].grade_before is None
    assert grades_by_id["b1"].llm_band_before is None
    assert grades_by_id["b2"].grade_before is None
    assert grades_by_id["b2"].llm_band_before is None
    assert provider.uplift_calls == 0


# ── approve_uplift: the billing seam ─────────────────────────────────────────
# grade_and_uplift's own callers never see a DB or a credit; approve_uplift
# is the one hook that lets a caller gate the uplift batch without this
# module learning what a credit is. These tests cover its contract: asked
# exactly once, only when there is something to buy, with the batch size as
# its argument; declining is success, not failure.

@pytest.mark.asyncio
async def test_declining_approve_uplift_skips_the_uplift_call_and_marks_every_batched_point_unaffordable():
    original = "Helped manage a small project for the team."
    provider = make_sequenced_provider(
        [FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=2)])],
    )
    final_text_by_id, grades_by_id = await grade_and_uplift(
        [("b1", original)], provider, approve_uplift=lambda n: _async_false(),
    )

    pg = grades_by_id["b1"]
    assert pg.outcome == "uplift_unaffordable"
    assert final_text_by_id == {}
    # The uplift_fluency provider call (schema FluencyUpliftOutput) was
    # never made at all — declining must pre-empt the call, not merely
    # discard its result.
    assert provider.uplift_calls == 0


async def _async_false():
    return False


async def _async_true():
    return True


@pytest.mark.asyncio
async def test_an_approving_approve_uplift_behaves_identically_to_passing_none():
    original = "Helped manage a small project for the team."
    rewritten = "Managed a small project for the team."
    assert deductions(rewritten) == {}

    def make_provider():
        return make_sequenced_provider(
            [
                FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=2)]),
                FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=5)]),
            ],
            uplift_output=FluencyUpliftOutput(uplifted=[
                FluencyUpliftEntry(bullet_id="b1", rewritten_text=rewritten),
            ]),
        )

    provider_with_none = make_provider()
    final_none, grades_none = await grade_and_uplift(
        [("b1", original)], provider_with_none, approve_uplift=None,
    )

    provider_with_true = make_provider()
    final_true, grades_true = await grade_and_uplift(
        [("b1", original)], provider_with_true, approve_uplift=lambda n: _async_true(),
    )

    assert final_none == final_true
    assert grades_none["b1"].outcome == grades_true["b1"].outcome
    assert grades_none["b1"].grade_after == grades_true["b1"].grade_after
    assert grades_none["b1"].llm_band_after == grades_true["b1"].llm_band_after


@pytest.mark.asyncio
async def test_approve_uplift_is_awaited_exactly_once_with_the_batch_length():
    calls: list[int] = []

    async def recorder(n):
        calls.append(n)
        return True

    rewritten = "Managed a small project for the team."
    provider = make_sequenced_provider(
        [
            FluencyGradeOutput(grades=[
                FluencyGradeEntry(bullet_id="b1", band=2),
                FluencyGradeEntry(bullet_id="b2", band=2),
            ]),
            FluencyGradeOutput(grades=[
                FluencyGradeEntry(bullet_id="b1", band=5),
                FluencyGradeEntry(bullet_id="b2", band=5),
            ]),
        ],
        uplift_output=FluencyUpliftOutput(uplifted=[
            FluencyUpliftEntry(bullet_id="b1", rewritten_text=rewritten),
            FluencyUpliftEntry(bullet_id="b2", rewritten_text=rewritten),
        ]),
    )
    await grade_and_uplift(
        [
            ("b1", "Helped manage a small project for the team."),
            ("b2", "Helped manage another small project for the team."),
        ],
        provider,
        approve_uplift=recorder,
    )

    assert calls == [2]


@pytest.mark.asyncio
async def test_approve_uplift_is_never_called_when_no_point_needs_uplifting():
    calls: list[int] = []

    async def recorder(n):
        calls.append(n)
        return True

    provider = make_sequenced_provider(
        [FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=5)])],
    )
    final_text_by_id, grades_by_id = await grade_and_uplift(
        [("b1", CLEAN)], provider, approve_uplift=recorder,
    )

    assert grades_by_id["b1"].outcome == "already_at_target"
    assert calls == []
    assert provider.uplift_calls == 0


@pytest.mark.asyncio
async def test_declining_leaves_already_at_target_and_no_headroom_outcomes_untouched():
    clean = CLEAN
    no_headroom_text = (
        "Handled the migration of twelve services to Kubernetes across three regions."
    )
    shortfall_text = "Helped manage a small project for the team."

    provider = make_sequenced_provider(
        [FluencyGradeOutput(grades=[
            FluencyGradeEntry(bullet_id="clean", band=5),
            FluencyGradeEntry(bullet_id="no_headroom", band=5),
            FluencyGradeEntry(bullet_id="shortfall", band=2),
        ])],
    )
    final_text_by_id, grades_by_id = await grade_and_uplift(
        [
            ("clean", clean),
            ("no_headroom", no_headroom_text),
            ("shortfall", shortfall_text),
        ],
        provider,
        approve_uplift=lambda n: _async_false(),
    )

    assert grades_by_id["clean"].outcome == "already_at_target"
    assert grades_by_id["no_headroom"].outcome == "no_headroom"
    assert grades_by_id["shortfall"].outcome == "uplift_unaffordable"
    assert final_text_by_id == {}
    assert provider.uplift_calls == 0


def test_an_uplift_unaffordable_point_grade_round_trips_through_json_dumps():
    grade = PointGrade(
        bullet_id="b1",
        grade_before=2.0,
        grade_after=None,
        target=3.5,
        llm_band_before=2,
        llm_band_after=None,
        deductions_before={},
        deductions_after={},
        outcome="uplift_unaffordable",
    )
    dumped = json.dumps(grade.as_dict())
    reloaded = json.loads(dumped)
    assert reloaded["bullet_id"] == "b1"
    assert reloaded["outcome"] == "uplift_unaffordable"
    assert reloaded["grade_after"] is None
    assert reloaded["llm_band_after"] is None


# ── author_band() / target_for_resume(): the résumé-level match target ──────
# Added for the "write every point at the author's own level" change: today
# target_for() lifts each point half a point above wherever it graded;
# author_band()/target_for_resume() instead compute ONE number for a whole
# résumé so every point can be uplifted to the SAME target and the result
# reads as one person's writing, not a patchwork of different polish levels.

from app.services.fluency_grader import (  # noqa: E402  (append-only: kept local to this section rather than edited into the top-of-file import)
    LIFT_TARGET, MATCH_FLOOR, author_band, target_for_resume,
)

_WEAK = (
    "Helped redesign the checkout pipeline to cut latency by 40% for two "
    "million users each quarter."
)
_PASSIVE = (
    "The checkout pipeline was redesigned to cut latency by 40% for two "
    "million users each quarter."
)


def test_author_band_is_the_mean_of_three_hand_computed_composite_grades():
    # Hand-computed with grade_point() -- the same function author_band()
    # itself calls, never reimplemented: grade_point(5, CLEAN) == 5.0 (no
    # deductions), grade_point(4, _WEAK) == 3.5 (weak_opener -0.5),
    # grade_point(3, _PASSIVE) == 2.0 (passive_voice -1.0). The mean of
    # 5.0, 3.5, and 2.0 is exactly 3.5.
    assert grade_point(5, CLEAN) == (5.0, {})
    assert grade_point(4, _WEAK) == (3.5, {"weak_opener": 0.5})
    assert grade_point(3, _PASSIVE) == (2.0, {"passive_voice": 1.0})

    points = [("b1", CLEAN), ("b2", _WEAK), ("b3", _PASSIVE)]
    grades = {
        "b1": FluencyGradeEntry(bullet_id="b1", band=5),
        "b2": FluencyGradeEntry(bullet_id="b2", band=4),
        "b3": FluencyGradeEntry(bullet_id="b3", band=3),
    }
    assert author_band(points, grades) == 3.5


def test_author_band_excludes_a_point_absent_from_grades_rather_than_counting_it_as_zero():
    # b4 is in points but the grader never returned an entry for it. Folding
    # it in as a 0.0 would drag the mean down to (5.0+3.5+2.0+0.0)/4 = 2.625
    # (rounds to 2.6); correctly excluding it keeps the mean at 3.5, exactly
    # as if b4 were never in points at all.
    points = [
        ("b1", CLEAN), ("b2", _WEAK), ("b3", _PASSIVE),
        ("b4", "Something the grader never returned an entry for."),
    ]
    grades = {
        "b1": FluencyGradeEntry(bullet_id="b1", band=5),
        "b2": FluencyGradeEntry(bullet_id="b2", band=4),
        "b3": FluencyGradeEntry(bullet_id="b3", band=3),
    }
    assert author_band(points, grades) == 3.5


def test_author_band_is_none_for_empty_points():
    assert author_band([], {"b1": FluencyGradeEntry(bullet_id="b1", band=5)}) is None


def test_author_band_is_none_for_empty_grades():
    assert author_band([("b1", CLEAN)], {}) is None


def test_author_band_pulls_the_mean_down_by_the_expected_amount_when_a_deduction_fires():
    points_clean = [("b1", CLEAN), ("b2", CLEAN)]
    grades_band5 = {
        "b1": FluencyGradeEntry(bullet_id="b1", band=5),
        "b2": FluencyGradeEntry(bullet_id="b2", band=5),
    }
    assert author_band(points_clean, grades_band5) == 5.0

    # b2's text now earns a weak_opener deduction (-0.5) at the same band:
    # grade_point(5, _WEAK) == (4.5, {"weak_opener": 0.5}), so the mean of
    # 5.0 and 4.5 is 4.75, which rounds (round-half-to-even) to 4.8 -- down
    # from the all-clean 5.0 by exactly the deduction's contribution to the
    # mean (0.5 / 2 points == 0.25, landing on the 4.75 the rounding then
    # resolves to 4.8).
    assert grade_point(5, _WEAK) == (4.5, {"weak_opener": 0.5})
    points_with_one_deduction = [("b1", CLEAN), ("b2", _WEAK)]
    assert author_band(points_with_one_deduction, grades_band5) == 4.8


def test_target_for_resume_none_lifts_to_the_floor_target():
    assert target_for_resume(None) == LIFT_TARGET
    assert target_for_resume(None) == 3.5


def test_target_for_resume_below_the_match_floor_lifts_to_three_point_five():
    assert target_for_resume(0.0) == 3.5
    assert target_for_resume(2.9) == 3.5


def test_target_for_resume_at_or_above_the_match_floor_caps_at_the_band_itself():
    assert target_for_resume(MATCH_FLOOR) == 3.0
    assert target_for_resume(3.0) == 3.0
    assert target_for_resume(4.1) == 4.1
    assert target_for_resume(5.0) == 5.0


# ── grade_and_uplift(resume_target=...): every point shares one target ──────

@pytest.mark.asyncio
async def test_resume_target_above_grade_before_is_already_at_target_with_the_shared_target():
    # Same no-headroom text the existing suite already uses: band 5,
    # weak_opener -0.5, grade_before == 4.5. With no resume_target this
    # would classify "no_headroom" (target_for(4.5) == 5.0, which 4.5 can't
    # reach) -- but a resume_target of 4.0 is BELOW 4.5, so this point is
    # now already at (above) its shared target instead.
    text = "Handled the migration of twelve services to Kubernetes across three regions."
    assert deductions(text) == {"weak_opener": 0.5}
    assert compose(5, deductions(text)) == 4.5

    provider = make_sequenced_provider(
        [FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=5)])],
    )
    final_text_by_id, grades_by_id = await grade_and_uplift(
        [("b1", text)], provider, resume_target=4.0,
    )

    pg = grades_by_id["b1"]
    assert pg.outcome == "already_at_target"
    assert pg.target == 4.0
    assert "b1" not in final_text_by_id
    assert provider.uplift_calls == 0


@pytest.mark.asyncio
async def test_resume_target_below_grade_before_enters_the_uplift_batch_with_the_shared_target_band():
    original = "Helped manage a small project for the team."
    assert grade_point(2, original) == (1.5, {"weak_opener": 0.5})

    provider = make_sequenced_provider(
        [FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=2)])],
        uplift_output=FluencyUpliftOutput(uplifted=[]),
    )
    real_complete_structured = provider.complete_structured
    captured_uplift_payloads = []

    async def spy(system, user, schema, **kwargs):
        if schema is FluencyUpliftOutput:
            captured_uplift_payloads.append(json.loads(user))
        return await real_complete_structured(system, user, schema, **kwargs)

    provider.complete_structured = spy

    final_text_by_id, grades_by_id = await grade_and_uplift(
        [("b1", original)], provider, resume_target=4.0,
    )

    pg = grades_by_id["b1"]
    assert pg.target == 4.0
    assert provider.uplift_calls == 1
    # The model reasons in integers (target_band); target itself stays the
    # Python-side float (4.0) that classified this point. math.ceil(4.0) is
    # 4, written here as a literal since this is the only test that needs
    # math at all.
    assert captured_uplift_payloads[0]["points"][0]["target_band"] == 4


@pytest.mark.asyncio
async def test_resume_target_none_behaves_identically_to_omitting_the_argument():
    original = "Helped manage a small project for the team."
    rewritten = "Managed a small project for the team."

    def make_provider():
        return make_sequenced_provider(
            [
                FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=2)]),
                FluencyGradeOutput(grades=[FluencyGradeEntry(bullet_id="b1", band=5)]),
            ],
            uplift_output=FluencyUpliftOutput(uplifted=[
                FluencyUpliftEntry(bullet_id="b1", rewritten_text=rewritten),
            ]),
        )

    provider_omitted = make_provider()
    final_omitted, grades_omitted = await grade_and_uplift(
        [("b1", original)], provider_omitted,
    )

    provider_none = make_provider()
    final_none, grades_none = await grade_and_uplift(
        [("b1", original)], provider_none, resume_target=None,
    )

    assert final_omitted == final_none
    assert grades_omitted["b1"].target == grades_none["b1"].target == 3.5
    assert grades_omitted["b1"].outcome == grades_none["b1"].outcome
    assert grades_omitted["b1"].grade_after == grades_none["b1"].grade_after


@pytest.mark.asyncio
async def test_resume_target_is_used_for_the_not_graded_placeholder_target():
    provider = make_sequenced_provider([FluencyGradeOutput(grades=[])])
    final_text_by_id, grades_by_id = await grade_and_uplift(
        [("b1", "Migrated the checkout database to PostgreSQL with zero downtime.")],
        provider, resume_target=4.2,
    )
    pg = grades_by_id["b1"]
    assert pg.outcome == "not_graded"
    assert pg.target == 4.2


@pytest.mark.asyncio
async def test_not_graded_placeholder_target_falls_back_to_three_point_five_when_resume_target_is_none():
    provider = make_sequenced_provider([FluencyGradeOutput(grades=[])])
    final_text_by_id, grades_by_id = await grade_and_uplift(
        [("b1", "Migrated the checkout database to PostgreSQL with zero downtime.")],
        provider,
    )
    assert grades_by_id["b1"].outcome == "not_graded"
    assert grades_by_id["b1"].target == 3.5
