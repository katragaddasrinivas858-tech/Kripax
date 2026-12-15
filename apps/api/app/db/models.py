import uuid
from datetime import datetime, timezone
from sqlalchemy import String, Integer, Boolean, Text, ARRAY, ForeignKey, Float, UniqueConstraint, Index, text
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.dialects.postgresql import UUID, JSONB, TIMESTAMP
from app.db.session import Base


def utcnow():
    return datetime.now(timezone.utc)


class Resume(Base):
    __tablename__ = "resumes"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    content: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    template_id: Mapped[str] = mapped_column(String(50), nullable=False, default="ats_clean")
    # PDF rendering preferences — see services/pdf.py generate_pdf. Same
    # persist-on-change pattern as template_id (set via POST /{id}/pdf).
    line_spacing: Mapped[float] = mapped_column(Float, nullable=False, default=1.15)
    paragraph_spacing: Mapped[int] = mapped_column(Integer, nullable=False, default=12)
    font_choice: Mapped[str] = mapped_column(String(20), nullable=False, default="sans")
    # "A4" or "Letter" — the paper the PDF renders on (migration 056).
    page_size: Mapped[str] = mapped_column(
        String(10), nullable=False, default="A4", server_default="A4"
    )
    # Points added to the sizes the template declares, headings and body text
    # independently. 0 is "standard" — the template's own numbers.
    heading_size_delta: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    body_size_delta: Mapped[int] = mapped_column(
        Integer, nullable=False, default=0, server_default="0"
    )
    # NULL = template's own default accent color (see services/pdf.py
    # TEMPLATE_DEFAULT_ACCENT) — every template always renders with some
    # accent color, this just means "the user hasn't overridden it".
    accent_color: Mapped[str | None] = mapped_column(String(7), nullable=True)
    # Stores path in Supabase Storage: resumes/{user_id}/{resume_id}.pdf — NOT a signed URL
    pdf_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Untouched original file the user uploaded (PDF only), stored at
    # resumes/{user_id}/{resume_id}/original.pdf — NOT a signed URL. Null for
    # resumes built from scratch in Studio (no upload). This is the "master
    # copy" Preview shows verbatim — never the AI-parsed/templated version.
    original_file_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    original_file_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # How it was made: "built" (Resume Builder, or generated from the
    # profile), "tailored" (saved to a job) or "uploaded" (migration 061).
    # Copied to resume_deletion_log on delete, so the Dashboard's count of
    # résumés made doesn't drop when one is deleted.
    origin: Mapped[str | None] = mapped_column(String(20), nullable=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow, onupdate=utcnow)

    # No delete cascade here deliberately — a tailoring session's own
    # tailored_content/ats_score/prep-questions are a self-contained
    # snapshot that doesn't need this resume (the input it was originally
    # run against) to still exist. TailoringSession.resume_id is nullable
    # with ON DELETE SET NULL at the DB level (see migration 012); without
    # removing this cascade, SQLAlchemy would still delete every session
    # tied to this resume on `db.delete(resume)` regardless of that DB
    # constraint, silently wiping a JD's saved tailoring/interview-prep
    # work as collateral damage of deleting an unrelated draft resume —
    # exactly what happened before this was caught.
    sessions: Mapped[list["TailoringSession"]] = relationship(back_populates="resume")


class ResumeDeletionLog(Base):
    """Server-side audit trail for resume deletions — written by
    DELETE /resumes/{id} (routers/resumes.py) right before the Resume row
    itself is removed, so there's a durable record of who deleted what and
    when even after the resume is gone. resume_id is deliberately NOT a
    foreign key (the whole point is this row outlives the resume it
    describes)."""

    __tablename__ = "resume_deletion_log"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    resume_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    # Whether career_profiles.master_resume_id pointed at this resume at the
    # moment of deletion — the exact condition behind the 2026-08-23 "my
    # resume disappeared" incident, answerable directly from this log now.
    was_master_resume: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # The résumé's origin (Resume.origin). NULL for deletions before
    # migration 061: not on record, so not counted.
    origin: Mapped[str | None] = mapped_column(String(20), nullable=True)
    deleted_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow)


class JobDescription(Base):
    __tablename__ = "job_descriptions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    parsed: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    # not_applied -> applied -> interview -> final_round -> offer -> accepted, or rejected at any point
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="not_applied")
    # The target company the user saved for this JD (the field beside Tailor),
    # so it prefills next time. Null until saved.
    company_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    # The resume the user explicitly saved (Studio's "Save tailored resume")
    # for this JD, distinct from TailoringSession.resume_id (the resume
    # tailoring was RUN against, i.e. the input). Null until the user saves
    # one; a later save-as-new for the same JD overwrites the resume this
    # points at rather than creating another row — see create_resume in
    # routers/resumes.py. SET NULL (not CASCADE) so deleting that resume
    # doesn't take the JD down with it.
    tailored_resume_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("resumes.id", ondelete="SET NULL"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow)

    sessions: Mapped[list["TailoringSession"]] = relationship(back_populates="jd", cascade="all, delete-orphan")


class TailoringSession(Base):
    __tablename__ = "tailoring_sessions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    # Nullable + SET NULL (not CASCADE) — see the comment on Resume.sessions.
    # This is the resume tailoring was RUN against (the input), distinct
    # from JobDescription.tailored_resume_id (what the user explicitly
    # chose to save/keep for this JD).
    resume_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("resumes.id", ondelete="SET NULL"), nullable=True
    )
    jd_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("job_descriptions.id", ondelete="CASCADE")
    )
    ats_score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # The score the résumé had BEFORE this run; ats_score above is the after.
    # NULL for sessions tailored before this was persisted, which the UI reads
    # as "no lift to show" and falls back to the after-score alone.
    ats_score_before: Mapped[int | None] = mapped_column(Integer, nullable=True)
    matched_skills: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)
    missing_skills: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)
    tailored_content: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    humanize_level: Mapped[int] = mapped_column(Integer, default=50)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    company_keywords: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)
    suggested_skills: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)
    ats_fixes: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    bullet_importance: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    # Rewrites the deterministic fact-lock rejected (services/bullet_guard.py):
    # the bullet kept its original text. NULL for sessions completed before the
    # guard existed, which the frontend reads as "nothing was reverted".
    reverted_bullets: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    # {bullet_id: {"responsibility": str, "keywords": [str]}} — Agent 2's
    # account of why each bullet was transformed, shown on the review screen.
    # NULL for sessions tailored before this was persisted.
    bullet_rationale: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    # {bullet_id: question} asking the candidate for a number each still
    # unquantified bullet could carry. NULL for sessions from before it.
    quantify_prompts: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    # {"points": {bullet_id: {"bullet_id", "grade_before", "grade_after",
    # "target", "llm_band_before", "llm_band_after", "deductions_before",
    # "deductions_after", "outcome", "shortfall_reason"}}, "polish":
    # {"needed", "credits_charged", "skipped"}} from services/fluency_grader.
    # An envelope rather than a flat {bullet_id: ...} map because the
    # per-point records alone can't reconstruct what was actually billed:
    # the polish charge is min(5, ceil(needed/4)) normally, but 0 when the
    # user's balance couldn't cover it, so re-deriving it from "needed" at
    # read time would report a charge that was never made. Keeping
    # credits_charged alongside the grades keeps the billed fact where the
    # grades are, and keeps the web app from duplicating the surcharge
    # formula in TypeScript, where the two would drift. "skipped" is ""
    # normally, or "insufficient_credits". NULL for sessions from before
    # this was persisted.
    fluency_grades: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    # services/tailoring.tailor_fingerprint of this run's inputs. POST
    # /ai/tailor hands back a completed session with a matching fingerprint
    # instead of re-running — the model has no seed, so a re-run rewords.
    # NULL for sessions from before reuse existed; they are never reused.
    input_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    # {"before": {phrase: verdict}, "after": {...}, "jd_analysis": {...}} —
    # the semantic verdicts for the original and the fully tailored résumé,
    # plus the JD parse the run used. POST /ai/project-score credits each
    # accepted rewrite with its after-verdicts (ats.verdicts_with_rewrites),
    # and falls back to this parse when the JD has none cached. NULL for
    # older sessions, which fall back to the JD's cached verdicts.
    score_verdicts: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow)

    resume: Mapped["Resume | None"] = relationship(back_populates="sessions")
    jd: Mapped["JobDescription"] = relationship(back_populates="sessions")
    questions: Mapped[list["PrepQuestion"]] = relationship(back_populates="session", cascade="all, delete-orphan")


class CoverLetter(Base):
    __tablename__ = "cover_letters"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    # Nullable + SET NULL (not CASCADE) — a cover letter's own `content` is a
    # self-contained snapshot that doesn't need the resume it was generated
    # from to still exist. See the comment on Resume.sessions for why this
    # matters: deleting a draft resume must not silently wipe every cover
    # letter ever written from it. (Only PDF export's contact-info lookup
    # degrades gracefully to blank if this is null — regenerating a letter
    # from scratch still needs a real resume, checked at the router level.)
    resume_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("resumes.id", ondelete="SET NULL"), nullable=True
    )
    jd_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("job_descriptions.id", ondelete="CASCADE")
    )
    # Nullable — set when generated from an existing tailoring session (reuses
    # its tailored content); null for a standalone resume+JD generation. When
    # the linked session is deleted, the letter goes with it (CASCADE),
    # mirroring how PrepQuestion cascades off TailoringSession.
    tailoring_session_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tailoring_sessions.id", ondelete="CASCADE"), nullable=True
    )
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    humanize_level: Mapped[int] = mapped_column(Integer, default=50)
    pdf_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="pending")
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow)
    # Null while the letter is a draft: generating one keeps nothing until the
    # user reads it and presses Save. Drafts stay out of the Cover Letters list
    # and the JD's letter.
    saved_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True), nullable=True)
    # Named after its JD when written; the user can rename it.
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)


class PrepQuestion(Base):
    __tablename__ = "prep_questions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tailoring_sessions.id", ondelete="CASCADE"), index=True
    )
    topic: Mapped[str] = mapped_column(String(255), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    # What a strong answer covers — sets made before likely answers. New
    # sets leave it "" and fill likely_answer instead.
    answer_framework: Mapped[str] = mapped_column(Text, nullable=False)
    # A tailored answer this candidate could give, in a coaching voice: short
    # "Label: text" lines, built from the résumé, hedged ("for example…")
    # where the résumé is silent. Written with the question set.
    likely_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    # What the question tests and at what level, shown as "What they're
    # testing". Null on sets made before it was kept (migration 052).
    interviewer_intent: Mapped[str | None] = mapped_column(Text, nullable=True)
    # sha256 of the saved résumé's content the set was written from — see
    # services/prep_questions.resume_fingerprint. Null on older sets.
    resume_fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_gap_based: Mapped[bool] = mapped_column(Boolean, default=True)
    # "requirement" (seeded from a JD core_responsibilities entry) |
    # "overlap" (seeded from a matched_skill + real resume evidence) |
    # "gap" (seeded from a missing_skill, reframed to bridge from a related
    # skill the candidate does have — never raw trivia on the gap itself).
    # See tailoring.py's InterviewQuestionData / _agent4_generate_interview_questions.
    source: Mapped[str] = mapped_column(String(20), nullable=False, default="requirement")
    # Short, human-readable grounding — the specific responsibility/skill
    # this question was generated from (e.g. "Owns checkout flow
    # reliability" or "Kubernetes (matched)") — surfaced to the user so a
    # personalized question visibly IS personalized, not just claimed to be.
    basis: Mapped[str] = mapped_column(Text, nullable=False, default="")
    order_index: Mapped[int] = mapped_column(Integer, nullable=False)
    practiced_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True), nullable=True)

    session: Mapped["TailoringSession"] = relationship(back_populates="questions")


class PrepFollowup(Base):
    """One step of a question's follow-up chain. The interviewer's next
    question is shown free; its likely answer is written only when the user
    asks (and pays) for it, and writing it adds the next follow-up — so the
    chain goes as deep as the user keeps asking."""
    __tablename__ = "prep_followups"
    __table_args__ = (UniqueConstraint("question_id", "position", name="uq_prep_followups_question_position"),)

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    question_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("prep_questions.id", ondelete="CASCADE"), index=True
    )
    # 1 for the follow-up to the question itself, then 2, 3, …
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    # Null until the user asks for it.
    answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Set while an answer is being written, so a double click or a second tab
    # can't charge twice. A claim older than a few minutes is stale (the
    # request died) and may be taken over.
    claimed_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow)


class LearningItem(Base):
    __tablename__ = "learning_items"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    skill: Mapped[str] = mapped_column(String(255), nullable=False)
    # Which JD this was flagged from, if any — informational only, JD may be deleted later.
    source_jd_title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="not_started")
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow)


class Subscription(Base):
    """One row per user — their plan, credit balance, and (for paid plans)
    billing cycle. Credits are spent by app.core.credits.spend_credits at the
    top of metered endpoints (tailor / cover letter / bullet rewrite)."""

    __tablename__ = "subscriptions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, unique=True, index=True)
    plan: Mapped[str] = mapped_column(String(20), nullable=False, default="free")
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="active")
    credits_remaining: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    credits_allotment: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    current_period_start: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow)
    # NULL = a one-time grant that never refills (the free plan). When set,
    # it's the end of the current monthly cycle: on/after it, credits refill
    # to credits_allotment and this advances by 30 days. Paid plans set it.
    current_period_end: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True), nullable=True)
    # "razorpay" while the current Premium period was paid for
    # (app.core.billing): it ends at current_period_end and the account moves
    # to Free. NULL is Premium set by hand (admin), which refills every 30
    # days as before (the user's choice, 2026-12-08).
    provider: Mapped[str | None] = mapped_column(String(20), nullable=True)
    # The Razorpay payment id behind the current paid period - a full refund
    # of that payment ends it.
    provider_subscription_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow, onupdate=utcnow)


class Payment(Base):
    """One row per Premium order (app.routers.billing). Created with the
    Razorpay order, before the customer pays; Premium is added only by
    app.core.billing.grant_premium, once Razorpay confirms the payment was
    captured for exactly this order's amount and currency - granted_at says
    it happened, and is set once.

    What the Privacy Policy says is stored: a payment reference, the plan,
    the amount, the currency and the status. No card details ever reach us.
    No foreign key to anything, and account deletion leaves it: payment
    records are kept 8 years for Indian tax law (Privacy Policy, Section 8).
    """

    __tablename__ = "payments"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    provider: Mapped[str] = mapped_column(String(20), nullable=False, default="razorpay")
    plan: Mapped[str] = mapped_column(String(20), nullable=False, default="premium")
    # Smallest unit (paise), as Razorpay takes it.
    amount: Mapped[int] = mapped_column(Integer, nullable=False)
    currency: Mapped[str] = mapped_column(String(3), nullable=False)
    order_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    payment_id: Mapped[str | None] = mapped_column(String(64), nullable=True, unique=True)
    # created -> paid | failed; paid -> refunded (a full refund).
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="created")
    refunded_amount: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    granted_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow, onupdate=utcnow)
    # "test" or "live", from the Razorpay key the order was made with: test
    # payments get their own invoice series (app.core.invoicing).
    mode: Mapped[str] = mapped_column(String(4), nullable=False, default="test", server_default="test")
    # Who the invoice is to, as given when the order was made.
    billing_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    billing_email: Mapped[str | None] = mapped_column(String(320), nullable=True)
    billing_gstin: Mapped[str | None] = mapped_column(String(15), nullable=True)
    billing_business_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    # A chargeback against this payment (app.core.billing.settle_dispute):
    # None, "open", "won", "lost" (final) or "closed".
    dispute_status: Mapped[str | None] = mapped_column(String(20), nullable=True)


class DuplicatePayment(Base):
    """A second payment Razorpay captured on an order that another payment
    had already made Premium (a bank confirming an earlier attempt late):
    the customer paid twice and got one period. Recorded by
    app.core.billing.note_duplicate and shown on Admin, where the owner
    refunds it from the Razorpay Dashboard: nothing here moves money (the
    user, 2026-12-09). A refund webhook for the payment marks it refunded.
    Kept after account deletion, like payments."""

    __tablename__ = "duplicate_payments"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # The order's row in payments (the one whose other payment added Premium).
    order_row_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("payments.id"), nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    order_id: Mapped[str] = mapped_column(String(64), nullable=False)
    payment_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    amount: Mapped[int] = mapped_column(Integer, nullable=False)
    currency: Mapped[str] = mapped_column(String(3), nullable=False)
    mode: Mapped[str] = mapped_column(String(4), nullable=False)
    detected_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow, nullable=False)
    refunded_amount: Mapped[int] = mapped_column(Integer, nullable=False, default=0, server_default="0")
    # Set when refunded in full (webhook) or closed by hand on Admin.
    resolved_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True), nullable=True)
    resolution_note: Mapped[str | None] = mapped_column(Text, nullable=True)


class SupportRequest(Base):
    """A question or issue a signed-in customer raised from "Need help?"
    (app.routers.support), and the reply from Admin, which the customer
    reads in the same panel. Deleted with the account, like feedback."""

    __tablename__ = "support_requests"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    # The sign-in email when it was sent, so a reply by email is possible.
    email: Mapped[str | None] = mapped_column(String(320), nullable=True)
    # "payment" | "account" | "credits" | "bug" | "other"
    category: Mapped[str] = mapped_column(String(20), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    page: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # "open" -> "answered" (a reply was sent) -> "closed"; reopened as "open".
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="open", index=True)
    reply: Mapped[str | None] = mapped_column(Text, nullable=True)
    replied_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True), nullable=True)
    # When the customer last opened their requests after a reply.
    reply_seen_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow, onupdate=utcnow, nullable=False)


class Invoice(Base):
    """A GST tax invoice (one per payment) or credit note (one per refund),
    issued by app.core.invoicing and never changed afterwards: everything
    printed on it is stored here as it was issued. Kept after account
    deletion, like payments."""

    __tablename__ = "invoices"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    payment_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("payments.id"), nullable=False)
    kind: Mapped[str] = mapped_column(String(12), nullable=False)  # "invoice" | "credit_note"
    number: Mapped[str] = mapped_column(String(16), nullable=False, unique=True)
    refers_to: Mapped[str | None] = mapped_column(String(16), nullable=True)
    issued_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), nullable=False)
    customer_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    customer_email: Mapped[str | None] = mapped_column(String(320), nullable=True)
    customer_gstin: Mapped[str | None] = mapped_column(String(15), nullable=True)
    customer_business_name: Mapped[str | None] = mapped_column(String(200), nullable=True)
    supply_state_code: Mapped[str] = mapped_column(String(2), nullable=False)
    description: Mapped[str] = mapped_column(String(200), nullable=False)
    sac: Mapped[str | None] = mapped_column(String(8), nullable=True)
    # Smallest unit (paise).
    base: Mapped[int] = mapped_column(Integer, nullable=False)
    fee: Mapped[int] = mapped_column(Integer, nullable=False)
    taxable: Mapped[int] = mapped_column(Integer, nullable=False)
    cgst: Mapped[int] = mapped_column(Integer, nullable=False)
    sgst: Mapped[int] = mapped_column(Integer, nullable=False)
    igst: Mapped[int] = mapped_column(Integer, nullable=False)
    total: Mapped[int] = mapped_column(Integer, nullable=False)
    currency: Mapped[str] = mapped_column(String(3), nullable=False)

    __table_args__ = (
        Index("uq_invoices_one_per_payment", "payment_id", unique=True, postgresql_where=text("kind = 'invoice'")),
    )


class InvoiceCounter(Base):
    """The last number issued in each invoice series ("KX/26-27"), so the
    next is one more, with no gaps: taken in the same transaction as the
    invoice it numbers."""

    __tablename__ = "invoice_counters"

    series: Mapped[str] = mapped_column(String(24), primary_key=True)
    last: Mapped[int] = mapped_column(Integer, nullable=False)


class PolicyAcceptance(Base):
    """One row per user — the Terms of Service / Privacy Policy version they
    most recently agreed to and when. Written by PUT /me/policy-acceptance:
    by (auth)/callback/route.ts after a sign-in that carried the login/register
    checkbox's marker cookie, or by the in-app PolicyUpdatePrompt. This is
    deliberately evidence of acceptance, not just a UI checkbox state."""

    __tablename__ = "policy_acceptances"

    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    terms_version: Mapped[str] = mapped_column(String(20), nullable=False)
    privacy_version: Mapped[str] = mapped_column(String(20), nullable=False)
    accepted_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow, onupdate=utcnow)


class FreeGrantLedger(Base):
    """The free credits a deleted account had left, keyed by a keyed one-way
    fingerprint of its email (app.core.free_grant), never the email itself.
    A new account with the same email resumes this balance instead of a fresh
    free grant. Kept 12 months after the deletion."""

    __tablename__ = "free_grant_ledger"

    email_fingerprint: Mapped[str] = mapped_column(String(64), primary_key=True)
    credits_remaining: Mapped[int] = mapped_column(Integer, nullable=False)
    deleted_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow, nullable=False)


class CompanyIntelCache(Base):
    """Agent 0's live web research on one company, kept so it is looked up
    once a month rather than on every run. company_key is the name
    lowercased with spaces collapsed. Shared across users: it describes the
    company, not anyone's résumé."""

    __tablename__ = "company_intel_cache"

    company_key: Mapped[str] = mapped_column(String(200), primary_key=True)
    intel: Mapped[dict] = mapped_column(JSONB, nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow, nullable=False)


class AiUsageEvent(Base):
    """Append-only ledger — one row per LLM API call, written from the
    provider via app.core.usage.record_ai_usage(). Powers per-user cost
    analytics and the POST /ai/tailor quota check. No foreign keys on
    purpose: it must outlive the session / resume / JD it describes."""

    __tablename__ = "ai_usage_events"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    # The user-facing action this call was part of: "tailor" | "analyze" |
    # "rewrite_bullet" | "cover_letter" | "parse_resume" | "create_jd" | "prep_questions"
    action: Mapped[str] = mapped_column(String(40), nullable=False)
    call_name: Mapped[str] = mapped_column(String(60), nullable=False)  # e.g. "agent2_semantic_map"
    model: Mapped[str] = mapped_column(String(80), nullable=False, default="")
    model_tier: Mapped[str] = mapped_column(String(20), nullable=False, default="")
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    reasoning_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow, index=True)


class AiRun(Base):
    """One AI action that called the model - a tailor, an analysis, a cover
    letter, a set of interview questions and so on - and whether it
    delivered (the user, 2026-12-09: "how many is very important"; credits
    alone don't say, since a failed run is refunded but the model was still
    paid for). Written by app.core.usage.record_ai_usage when the action's
    model calls end; a refund of the same action in the same request marks
    it failed (app.core.usage.mark_run_failed). Counts only: no user, so it
    is kept when an account is deleted and holds nothing personal."""

    __tablename__ = "ai_runs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    action: Mapped[str] = mapped_column(String(40), nullable=False)
    # "delivered" | "failed"
    outcome: Mapped[str] = mapped_column(String(12), nullable=False)
    calls: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # What its model calls cost in USD at list prices (ai_budget.price_of),
    # failed runs included: they were paid for. NULL for runs recorded
    # before migration 068. Admin shows it for parsing (the user,
    # 2026-12-10: "money and count for parsing", counts for the rest).
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow, nullable=False, index=True)


class Feedback(Base):
    """In-app rating + comment, submitted via the floating feedback widget.
    No admin role table — GET /feedback is gated by settings.admin_emails
    against the requester's JWT email claim instead."""

    __tablename__ = "feedback"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), nullable=False, index=True)
    rating: Mapped[int] = mapped_column(Integer, nullable=False)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Path the widget was opened from (e.g. "/dashboard") — informational only.
    page: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow, index=True)


class DeletionRequest(Base):
    """A request to delete someone's personal data, sent from the public
    /data-deletion page. It's for people who can't use Account -> Delete
    account: former users locked out of their Google account, and people
    who aren't users but whose details someone else entered. Anyone can send
    one, so nothing is deleted automatically: an admin verifies who is
    asking, acts, and records the outcome here.

    Kept as evidence that the request was handled. It holds only what the
    requester wrote, never the data that was deleted."""

    __tablename__ = "deletion_requests"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    # "account_holder" (has or had an account) or "not_a_user".
    requester_type: Mapped[str] = mapped_column(String(20), nullable=False)
    details: Mapped[str | None] = mapped_column(Text, nullable=True)
    # "open" -> "completed" or "declined".
    status: Mapped[str] = mapped_column(String(20), nullable=False, default="open", index=True)
    resolution_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP(timezone=True), default=utcnow, index=True)
    resolved_at: Mapped[datetime | None] = mapped_column(TIMESTAMP(timezone=True), nullable=True)
