import json
import uuid
from datetime import datetime
from typing import Annotated, Literal
from pydantic import BaseModel, Field, field_validator
from app.schemas.resume import _validate_content_size

_MAX_PRIORITY_SKILLS = 20
_MAX_PROFILE_JSON_BYTES = 200_000

# Ids the review screen sends back: "exp0_b2", or fix_slug's "skill:<60 chars>".
_ReviewId = Annotated[str, Field(max_length=100)]
# The candidate's own bullet, as long as the Rewrite box takes one.
_BulletText = Annotated[str, Field(max_length=3000)]


class TailorRequest(BaseModel):
    resume_id: uuid.UUID
    jd_id: uuid.UUID
    humanize_level: int = Field(default=50, ge=0, le=100)
    company_name: str | None = Field(default=None, max_length=200)
    # Keywords the user explicitly picked from the JD's "Not Matched" list —
    # these take precedence over the AI's own plausible_skills_to_add logic.
    # Empty by default: the AI decides on its own, same as before this field existed.
    priority_skills: list[str] = Field(default_factory=list)
    # True skips reuse of an identical earlier run — "Try another version".
    fresh: bool = False

    @field_validator("priority_skills")
    @classmethod
    def _cap_priority_skills(cls, value: list[str]) -> list[str]:
        cleaned = [s.strip()[:200] for s in value if s and s.strip()]
        return cleaned[:_MAX_PRIORITY_SKILLS]


class AnalyzeRequest(BaseModel):
    resume_id: uuid.UUID
    jd_id: uuid.UUID
    company_name: str | None = Field(default=None, max_length=200)
    # Optional unsaved-content override — same pattern as PdfGenerateRequest.
    # Lets the bullet-review screen re-score the resume as currently edited
    # (accepted/rejected/humanized bullets) without persisting anything or
    # requiring resume_id's stored content to already reflect those edits.
    content: dict | None = None

    _check_content_size = field_validator("content")(_validate_content_size)


class AnalyzeOut(BaseModel):
    ats_score: int
    matched_skills: list[str]
    missing_skills: list[str]
    company_keywords: list[str] = []
    # "" when the JD had no extractable title, else matched|partial|missing —
    # lets the UI explain a score driven down by title mismatch.
    title_match: str = ""
    importance: dict[str, str] = {}  # {jd_term_lowercased: "high"|"medium"|"low"}


class PrepFollowupOut(BaseModel):
    id: uuid.UUID
    position: int
    question: str
    # Null until the user asks (and pays) for it.
    answer: str | None = None
    model_config = {"from_attributes": True}


class PrepQuestionOut(BaseModel):
    id: uuid.UUID
    session_id: uuid.UUID
    topic: str
    question: str
    # Sets made before likely answers; "" on newer ones.
    answer_framework: str
    # "Label: text" lines in a coaching voice; null on older sets.
    likely_answer: str | None = None
    # What the question tests, at what level; null on older sets.
    interviewer_intent: str | None = None
    # The follow-up chain, in order. Only the last one can be unanswered.
    followups: list[PrepFollowupOut] = []
    is_gap_based: bool
    # "requirement" | "overlap" | "gap" — see PrepQuestion.source in models.py.
    source: str
    # Short grounding shown to the user (e.g. "Kubernetes (matched)") —
    # see PrepQuestion.basis.
    basis: str
    order_index: int
    practiced_at: datetime | None = None
    model_config = {"from_attributes": True}


class PrepQuestionWithJdOut(PrepQuestionOut):
    jd_id: uuid.UUID
    jd_title: str
    # The JD's saved résumé has been edited since this set was written from
    # it. False when unknown (older sets, or the saved résumé is gone).
    resume_changed: bool = False


class LearningItemIn(BaseModel):
    skill: str = Field(min_length=1, max_length=255)
    source_jd_title: str | None = Field(default=None, max_length=255)


class LearningItemOut(BaseModel):
    id: uuid.UUID
    skill: str
    source_jd_title: str | None
    status: str
    created_at: datetime
    model_config = {"from_attributes": True}


class RewriteBulletRequest(BaseModel):
    bullet_text: str = Field(max_length=3000)
    mode: str = Field(pattern="^(rewrite|humanize|custom|add_number)$")
    jd_context: str = Field(default="", max_length=8000)
    humanize_level: int = Field(default=50, ge=0, le=100)
    # "custom" mode's free-text instructions — required for that mode only,
    # enforced in the route handler rather than here since Pydantic can't
    # express "required if mode == X" declaratively without a validator.
    custom_instruction: str = Field(default="", max_length=1000)
    # "add_number" mode: the candidate's own figure for the point ("40%",
    # "about 2,000 users") and the question it answers. Required for that
    # mode only (checked in the route). A number reaches a point only this
    # way — the AI never assumes one.
    figure: str = Field(default="", max_length=120)
    question: str = Field(default="", max_length=300)
    # Changes prompt framing (single-line bullet vs. a 100-word-cap flowing
    # paragraph) and applies the word cap backstop — see resume_spec.py
    # HARD_LIMITS["summary"], the same limit the Summary tab's textarea
    # already enforces when the user types directly.
    field: str = Field(default="bullet", pattern="^(bullet|summary)$")


class WriteSummaryRequest(BaseModel):
    # The résumé as the Builder holds it (saved or not). Read for facts only;
    # contact details are never sent to the model.
    content: dict
    # The review's "Rewrite for this job": the tailoring run whose job the
    # summary is written for. Absent in the Builder and Profile.
    session_id: uuid.UUID | None = None
    # A résumé or profile with no summary: the page adds the draft itself, so
    # one that fails its facts isn't returned (and isn't charged).
    auto: bool = False
    # The review's Humanize and "tell the AI how to rewrite it": rework the
    # summary on the card (`current`) instead of writing a new one, under
    # the same rules and checks. Absent for a fresh summary.
    rework: str | None = Field(default=None, pattern="^(humanize|custom)$")
    current: str = Field(default="", max_length=3000)
    instruction: str = Field(default="", max_length=1000)
    humanize_level: int = Field(default=50, ge=0, le=100)

    _check_content_size = field_validator("content")(_validate_content_size)


class WriteSummaryOut(BaseModel):
    summary: str
    # Why the draft can't be used as it stands (a number the résumé lacks,
    # a level the candidate doesn't hold…). Empty when every check passed.
    problems: list[str] = []


class CheckSummaryRequest(BaseModel):
    # The résumé as the page holds it, for the career stage (years from the
    # job dates, titles held). Nothing is sent to a model.
    content: dict
    summary: str = Field(default="", max_length=4000)

    _check_content_size = field_validator("content")(_validate_content_size)


class CheckSummaryOut(BaseModel):
    # Where the summary departs from the research's rules ("uses filler
    # words: passionate"); empty when it keeps to them.
    problems: list[str] = []
    min_words: int
    max_words: int


class RewriteBulletOut(BaseModel):
    rewritten_text: str
    # Non-empty when the deterministic fact-lock flagged the rewrite (a number
    # the original lacks, an invented ending, over the word limit…).
    # rewritten_text is still the new wording; the UI shows these reasons so
    # the candidate decides whether to keep it. Name kept for compatibility.
    #
    # Deliberately NOT extended with fluency information: see fluency_grade/
    # fluency_outcome/fluency_shortfall below. A fluency shortfall is not a
    # factual risk and must not be folded into the same array the UI uses to
    # decide accept/reject.
    reverted_reasons: list[str] = []
    # The four fields below describe fluency_grader.grade_and_uplift's verdict
    # on the FINAL text returned above (after any uplift it bought). All four
    # default so existing clients — which don't read them — are unaffected.
    #
    # The final 0-5 grade: grade_after when an uplift ran, else grade_before.
    # None only when the point was never graded at all (outcome
    # "not_graded" — the grader's response omitted this point); see
    # PointGrade's own docstring for why None and 0.0 are different facts.
    fluency_grade: float | None = None
    # The grade this point needed to clear — fluency_grader.target_for()'s
    # output. None alongside fluency_grade when ungraded.
    fluency_target: float | None = None
    # PointGrade.outcome verbatim ("already_at_target", "no_headroom",
    # "reached_target", "shortfall", "reverted_keyword_loss", "not_graded",
    # "uplift_unaffordable"). "" only when grading was never attempted at all
    # (should not happen on this path; kept as the Pydantic default rather
    # than Optional so the field is always a string for the UI to switch on).
    fluency_outcome: str = ""
    # Why the point fell short of its target, if it did — PointGrade.
    # shortfall_reason verbatim. "" when the point met its target or was
    # never graded.
    fluency_shortfall: str = ""


class RestructureNotesRequest(BaseModel):
    # What the user typed into the notes canvas. Whitespace-only text is
    # refused in the handler — Field can't say "not just spaces".
    text: str = Field(min_length=1, max_length=2000)


class MiscPointOut(BaseModel):
    text: str
    # One of services/misc_notes.MISC_SECTIONS.
    section: str
    # Fact-lock flags, e.g. a number the user never wrote. Shown in the
    # preview; the user decides whether to keep the point.
    flags: list[str] = []
    # A question for a detail the notes didn't give that would strengthen
    # the point — asked rather than invented. "" when nothing is missing.
    ask: str = ""


class RestructureNotesOut(BaseModel):
    points: list[MiscPointOut]


class TailorStartOut(BaseModel):
    session_id: uuid.UUID
    status: str
    # True when an identical earlier run was handed back: no credit spent.
    reused: bool = False


class TailorOut(BaseModel):
    session_id: uuid.UUID
    ats_score: int
    matched_skills: list[str]
    missing_skills: list[str]
    tailored_content: dict
    questions: list[PrepQuestionOut]
    company_keywords: list[str] = []
    suggested_skills: list[str] = []


class GenerateResumeRequest(BaseModel):
    candidate_type: str = Field(pattern="^(fresher|experienced)$")
    # Raw, unbounded candidate profile — same general shape as resume content
    # (contact/experience/projects/education/skills/...) but with no per-
    # section caps; the generator selects the strongest subset itself.
    profile: dict
    target_role: str = Field(default="", max_length=200)
    jd_text: str | None = Field(default=None, max_length=20000)
    template_id: str = Field(default="ats_clean")
    # When set, overwrites this existing resume row instead of creating a new one.
    resume_id: uuid.UUID | None = None
    title: str | None = Field(default=None, max_length=255)

    @field_validator("profile")
    @classmethod
    def _cap_profile_size(cls, value: dict) -> dict:
        if len(json.dumps(value)) > _MAX_PROFILE_JSON_BYTES:
            raise ValueError(f"profile exceeds the maximum allowed size of {_MAX_PROFILE_JSON_BYTES} bytes")
        return value


class GenerateResumeOut(BaseModel):
    resume_id: uuid.UUID
    content: dict
    template_id: str
    valid: bool
    violations: list[dict]
    # True when the finished resume renders on a single page and leaves a
    # visible empty band at the bottom — the frontend shows a "too few points,
    # resume is shorter than a page" advisory. Advisory only; the resume is
    # still created and valid may still be True.
    underfilled: bool = False


# The steps "+N from tailoring" is broken into, in the order the review adds
# them: each is the résumé with that kind of change added on top of the steps
# before it ("start" is the résumé with none of them).
ScorePartKey = Literal["start", "headline", "summary", "reworded", "ai_points", "skills", "misc"]


class ScorePart(BaseModel):
    key: ScorePartKey
    content: dict
    accepted_bullet_ids: list[_ReviewId] = Field(default_factory=list, max_length=500)
    accepted_fix_ids: list[_ReviewId] = Field(default_factory=list, max_length=500)

    _check_content_size = field_validator("content")(_validate_content_size)


class ProjectScoreRequest(BaseModel):
    session_id: uuid.UUID
    accepted_fix_ids: list[_ReviewId] = Field(default_factory=list, max_length=500)
    # The résumé exactly as the review screen currently shows it — accepted /
    # rejected bullet rewrites, chosen skills, per-fix role overrides and
    # inline edits already merged in by the client. When present this IS the
    # content to score and accepted_fix_ids is ignored (the client already
    # applied them). Omitted, the endpoint falls back to scoring the session's
    # stored tailored_content with accepted_fix_ids applied server-side —
    # which silently ignored every bullet the user rejected.
    content: dict | None = None
    # Bullet ids ("exp0_b2") whose rewrite the user is keeping. Given, each
    # earns its after-tailoring verdicts; omitted, the old scoring applies.
    accepted_bullet_ids: list[_ReviewId] | None = Field(default=None, max_length=500)
    # The candidate's own text for each rewritten bullet, by the same id. The
    # session stores only the tailored side, so without this the endpoint
    # cannot score "this rewrite turned off" and the rewrite badges stay
    # frozen at their pipeline values. Omitted by older clients, in which case
    # no rewrite deltas come back.
    original_bullets: dict[_ReviewId, _BulletText] | None = Field(default=None, max_length=500)
    # The review's gain broken into steps (ScorePartKey). Each is scored like
    # `content`; the differences between them are what each kind of change
    # added. Omitted by older clients: no breakdown comes back.
    parts: list[ScorePart] | None = Field(default=None, max_length=7)

    _check_content_size = field_validator("content")(_validate_content_size)


class PointTarget(BaseModel):
    """A JD item a review point targets, for the point's chips."""
    term: str
    key: str  # lowercased; the job title is "\x00title"
    importance: Literal["high", "medium", "low"]
    weight: float


class ProjectScoreOut(BaseModel):
    projected_score: int
    # The JD match score to one decimal, kept points' evidence included
    # (services/ats.with_evidence) — what the review shows.
    projected_score_exact: float | None = None
    # What each fix is worth GIVEN the current selection, keyed by fix id: the
    # points adding it would give, or (if it is already on) the points removing
    # it would cost. Recomputed every tick, because a value measured once
    # against a state the user has left is not a value. One decimal.
    fix_deltas: dict[str, float] = {}
    # The same, for each rewritten bullet, keyed by review id ("exp0_b2").
    bullet_deltas: dict[str, float] = {}
    # Each requested part's score, by key (ProjectScoreRequest.parts).
    part_scores: dict[str, float] = {}
    # The JD items each point targets (rewrites by review id, AI fixes as
    # "fix:<id>"), with importance and weight — the cards' chips and impact.
    point_targets: dict[str, list[PointTarget]] = {}
