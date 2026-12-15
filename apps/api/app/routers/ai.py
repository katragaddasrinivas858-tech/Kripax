import hashlib
import logging
import uuid
from datetime import datetime, timedelta, timezone
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, update
from sqlalchemy.orm import attributes
from app.db.session import get_db, AsyncSessionLocal, read_from_one_snapshot
from app.db.models import Resume, JobDescription, TailoringSession, PrepQuestion, PrepFollowup
from app.core.security import get_current_user
from app.core.rate_limit import ai_global_limit, limiter
from app.core.usage import record_ai_usage
from app.core.credits import (
    spend_credits, refund_credits, spend_extra_credits, refund_extra_credits, polish_surcharge,
)
from app.schemas.ai import (
    TailorRequest, TailorStartOut, PrepQuestionOut, PrepQuestionWithJdOut, PrepFollowupOut, AnalyzeRequest, AnalyzeOut,
    RewriteBulletRequest, RewriteBulletOut,
    RestructureNotesRequest, RestructureNotesOut,
    WriteSummaryRequest, WriteSummaryOut, CheckSummaryRequest, CheckSummaryOut,
    ProjectScoreRequest, ProjectScoreOut,
)
from app.services.ai_engine.factory import get_ai_provider
from app.services.jd_requirements import JdRequirements
from app.services.tailoring import (
    run_tailoring_pipeline, analyze_jd_match, JDAnalysis,
    build_single_bullet_system, tailor_fingerprint, _bullet_text,
)
from app.services.bullet_guard import guard_rewrite, missing_figure
from app.services.fluency_grader import grade_and_uplift
from app.services.plain_text import plain_deep, plain_text
from app.services.prep_questions import (
    answer_followup_for_user, followups_by_question, latest_with_questions_per_jd, resume_fingerprint,
)
from app.services.misc_notes import NOTES_SYSTEM, NotesDraft, clean_points
from app.services.summary_writer import facts_hold, Rework, rework_request, style_problems, summary_facts, write_summary
from app.services.ats import (
    fix_deltas, bullet_deltas, evidence_score, point_targets,
    build_resume_text, apply_fixes, AtsFix,
    verdicts_with_rewrites, with_carried_terms, review_score,
)

from app.services.job_reading import company_slot, job_company, reading, shown_reading

router = APIRouter(prefix="/ai", tags=["ai"])
logger = logging.getLogger("app")


# Agent 1's parse and the semantic verdicts, cached on the JD row: the plain
# parse under "agent1"/"semantic", one parsed with a company's research under
# "by_company"[company_key]. A company's version used to be re-run on every
# analyze and tailor, ~20s of a tailor that must finish in 80-90s (the user's
# limit, 2026-12-08); its research is itself stored (company intel cache), so
# re-parsing only re-rolled the same inputs.
_MAX_CACHED_COMPANIES = 5

# The single point id /ai/rewrite-bullet hands to grade_and_uplift. This
# endpoint rewrites exactly one bullet per call — there is no résumé-wide id
# scheme to reuse here the way tailoring.py's pipeline has one for every
# point it grades — so a fixed placeholder id is all grade_and_uplift's
# (bullet_id, text) shape needs; it never leaves this function and is never
# persisted anywhere.
_REWORD_POINT_ID = "bullet"


def _company_slot(company_name: str | None) -> str | None:
    return company_slot(company_name)


def _jd_cache(parsed: dict | None, company_name: str | None) -> tuple[dict | None, dict | None]:
    """(agent1, semantic) stored for this JD with this company, or (None, None)."""
    return reading(parsed, company_name)


def _store_jd_cache(
    existing: dict, company_name: str | None, agent1: dict | None = None, semantic: dict | None = None,
) -> bool:
    """Merge into *existing* (the JD's parsed dict) in place. A stored parse is
    never replaced: the score on screen was computed from it. True if changed."""
    slot = _company_slot(company_name)
    by = dict(existing.get("by_company") or {})
    target = existing if slot is None else dict(by.get(slot) or {})
    changed = False
    if agent1 is not None and not target.get("agent1"):
        target["agent1"] = agent1
        changed = True
    if semantic is not None:
        target["semantic"] = semantic
        changed = True
    if slot is not None and changed:
        by[slot] = target
        while len(by) > _MAX_CACHED_COMPANIES:
            by.pop(next(iter(by)))
        existing["by_company"] = by
    return changed


@router.post("/analyze", response_model=AnalyzeOut)
@limiter.limit("20/minute")
@ai_global_limit
async def analyze_jd(
    request: Request,
    body: AnalyzeRequest,
    user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Read-only JD match analysis — the "Analyze Description" step. Does not
    touch the resume, create a tailoring session, or generate prep questions;
    that only happens when the user explicitly clicks "Tailor Resume"."""
    uid = uuid.UUID(user["sub"])
    resume_row = (
        await db.execute(select(Resume).where(Resume.id == body.resume_id, Resume.user_id == uid))
    ).scalar_one_or_none()
    jd_row = (
        await db.execute(select(JobDescription).where(JobDescription.id == body.jd_id, JobDescription.user_id == uid))
    ).scalar_one_or_none()
    if not resume_row or not jd_row:
        raise HTTPException(status_code=404, detail="Resume or JD not found")

    provider = get_ai_provider()

    content_for_analysis = body.content if body.content is not None else resume_row.content
    resume_fp = (
        hashlib.sha1(build_resume_text(content_for_analysis)[0].encode("utf-8")).hexdigest()
        if isinstance(content_for_analysis, dict)
        else None
    )

    # Reuse a previously cached Agent 1 parse — the JD text hasn't changed, so
    # re-parsing it produces the same logical output but with random LLM
    # variation. A company's version is cached under its name (_jd_cache).
    #
    # The semantic-verdict cache is keyed by a fingerprint of the resume text
    # (it depends on both resume and JD): a repeat analyze of an unchanged
    # resume reuses the stored verdicts instead of re-hitting the model, so the
    # score doesn't jitter between clicks.
    cached_jd_analysis: JDAnalysis | None = None
    cached_semantic_verdicts: dict[str, str] | None = None
    # One reading per job (services/job_reading): the company typed for this
    # analysis, else the job's saved one. The job page sends none, and used
    # to score the plain reading while the Studio scored the company's.
    company = job_company(body.company_name, jd_row.company_name)
    raw_cached, sem_cache = _jd_cache(jd_row.parsed, company)
    if raw_cached:
        try:
            cached_jd_analysis = JDAnalysis(**raw_cached)
        except Exception:
            cached_jd_analysis = None  # corrupt cache — fall back to re-parsing
    if sem_cache and resume_fp and sem_cache.get("fingerprint") == resume_fp:
        cached_semantic_verdicts = sem_cache.get("verdicts") or {}

    # Charged only when a model actually runs. A repeat analysis of the same
    # JD and résumé comes from the caches above (the JD pages re-run it on
    # every visit), so it reserves nothing and works even at 0 credits.
    # Anything else reserves the cost up front — atomically, so simultaneous
    # requests can't share the same credits — committed before the model
    # call, and refunded if no model ran after all or the call failed.
    email = user.get("email")
    fully_cached = cached_jd_analysis is not None and cached_semantic_verdicts is not None
    reserved = False
    if not fully_cached:
        await spend_credits(db, uid, "analyze", email=email)
        await db.commit()
        reserved = True
    try:
        async with record_ai_usage(uid, "analyze") as calls:
            analysis = await analyze_jd_match(
                content_for_analysis,
                jd_row.raw_text,
                provider,
                company_name=company,
                cached_jd_analysis=cached_jd_analysis,
                cached_semantic_verdicts=cached_semantic_verdicts,
            )
    except Exception:
        if reserved:
            await refund_credits(db, uid, "analyze", email=email)
            await db.commit()
        raise
    if reserved and not calls:
        await refund_credits(db, uid, "analyze", email=email)
        await db.commit()
    elif calls and not reserved:
        # The caches didn't cover everything after all — charge for the run,
        # if the balance holds it (the work is done either way).
        try:
            await spend_credits(db, uid, "analyze", email=email)
            await db.commit()
        except HTTPException:
            await db.rollback()
            logger.warning("analyze ran a model on a cached path with no credits left (user %s)", uid)

    # Persist Agent 1 + semantic verdicts so future analyses (per company,
    # see _jd_cache) are deterministic (same JD text → same skill list, same resume → same score).
    # Merged into the cache as it is now, under the JD's row lock — not
    # written back from the copy read before the model ran. Two analyses
    # (two tabs) or an analysis and a tailor finishing together each
    # wrote their stale copy whole, so the later one replaced the cached
    # Agent 1 parse the first had stored: the parse the displayed score
    # was computed from, which is never to be overwritten.
    jd_row = (
        await db.execute(
            select(JobDescription).where(JobDescription.id == jd_row.id).with_for_update()
            .execution_options(populate_existing=True)
        )
    ).scalar_one()
    existing = dict(jd_row.parsed) if jd_row.parsed else {}
    changed = _store_jd_cache(
        existing, company,
        agent1=analysis.jd_analysis.model_dump(),
        semantic=(
            {"fingerprint": resume_fp, "verdicts": analysis.semantic_verdicts}
            if resume_fp and cached_semantic_verdicts is None else None
        ),
    )
    if changed:
        jd_row.parsed = existing
        attributes.flag_modified(jd_row, "parsed")
    # A company typed for this analysis becomes the job's: the next visit to
    # the job page reads the post the same way.
    if company and company != jd_row.company_name:
        jd_row.company_name = company
    await db.commit()  # writes it, or just lets the lock go

    return AnalyzeOut(
        ats_score=analysis.ats_score,
        matched_skills=analysis.matched_skills,
        missing_skills=analysis.missing_skills,
        company_keywords=analysis.company_keywords,
        title_match=analysis.title_match,
        importance=analysis.jd_analysis.importance,
    )


async def _run_tailoring_background(
    session_id: uuid.UUID,
    user_id: uuid.UUID,
    resume_content: dict,
    jd_text: str,
    humanize_level: int,
    provider,
    company_name: str | None,
    priority_skills: list[str],
    cached_jd_analysis: JDAnalysis | None,
    user_email: str | None = None,
    cached_semantic_verdicts: dict[str, str] | None = None,
) -> None:
    """Runs the AI tailoring pipeline off the request path.

    Render's free-tier proxy returns a response with no CORS headers if the
    app doesn't answer within ~60s, which browsers then misreport as a CORS
    error. This pipeline chains 3 pro-model LLM calls and routinely takes
    30-90s+, especially on a cold start — well past that limit. POST
    /ai/tailor returns immediately with a pending session; this function
    does the actual work afterward and writes the result back onto it. Uses
    its own DB session (the request-scoped one may already be closed by the
    time this runs) — same pattern as _persist_pdf_to_storage in
    routers/resumes.py.
    """
    async with AsyncSessionLocal() as session_db:
        # How much polish was actually charged this run, so the except block
        # below can give it back and the success path can record it. Starts
        # at 0 (nothing charged) and is only ever raised by approve_uplift
        # itself — never guessed at from result.fluency_grades["polish"]
        # ["needed"], which is merely what grade_and_uplift asked for, not
        # proof that spend_extra_credits actually took it.
        charged_polish = 0

        async def approve_uplift(n: int) -> bool:
            nonlocal charged_polish
            amount = polish_surcharge(n)
            # session_db, not the request session POST /ai/tailor used: that
            # session charged the base 10 credits and committed before this
            # background task was even queued (the whole point of queuing —
            # see this function's own docstring on Render's proxy timeout).
            # It's long gone by the time this runs, so the surcharge has to
            # ride whichever session is actually open right now.
            if not await spend_extra_credits(session_db, user_id, amount, "tailor", email=user_email):
                return False
            # Commit before returning True: the uplift model call runs
            # immediately after this callback returns, and an uncommitted
            # deduction would hold the Subscription row's lock across that
            # call — blocking every other paid request this user makes until
            # it finishes. spend_credits's own docstring warns of exactly
            # this ("commit it before a long model call ... or the row stays
            # locked").
            await session_db.commit()
            charged_polish = amount
            return True

        try:
            async with record_ai_usage(user_id, "tailor"):
                result = await run_tailoring_pipeline(
                    resume_content,
                    jd_text,
                    humanize_level,
                    provider,
                    db=session_db,
                    company_name=company_name,
                    priority_skills=priority_skills,
                    cached_jd_analysis=cached_jd_analysis,
                    cached_semantic_verdicts=cached_semantic_verdicts,
                    # action="tailor", not a new label: ENFORCED_ACTIONS is
                    # `set(CREDIT_COSTS)` (credits.py), so a label absent from
                    # CREDIT_COSTS would make _exempt() return True and the
                    # surcharge would silently never be charged to anyone.
                    # The polish isn't an independent action, it's more of
                    # one tailor — billing it under "tailor" also keeps
                    # Admin Analytics' grouping and record_ai_usage's nesting
                    # correct for free.
                    approve_uplift=approve_uplift,
                )
        except Exception:
            logger.exception("Tailoring pipeline failed for session %s", session_id)
            row_result = await session_db.execute(
                select(TailoringSession).where(TailoringSession.id == session_id)
            )
            row = row_result.scalar_one_or_none()
            if row:
                row.status = "failed"
            # A surcharge taken but never delivered must come back too, or it
            # is orphaned — spent, but refund_credits below cannot see it.
            # refund_credits derives its amount from CREDIT_COSTS["tailor"],
            # so it can only ever give back the base 10 and is structurally
            # incapable of returning a variable surcharge; that's why this is
            # a second, separate call rather than folded into one.
            if charged_polish:
                await refund_extra_credits(session_db, user_id, charged_polish, "tailor", email=user_email)
            # spend_credits already charged for this run before the background
            # job started — give it back since the pipeline never delivered a
            # tailored resume.
            await refund_credits(session_db, user_id, "tailor", email=user_email)
            await session_db.commit()
            return

        row_result = await session_db.execute(
            select(TailoringSession).where(TailoringSession.id == session_id)
        )
        row = row_result.scalar_one_or_none()
        if not row:
            return  # session row is gone — nothing to update

        # The pipeline leaves "credits_charged": 0 and "skipped": "" as
        # placeholders (tailoring.py) — it is deliberately ignorant of
        # credits, the same reason grade_and_uplift takes a callback instead
        # of a price, so only this router, which actually ran approve_uplift
        # and knows what it charged, can fill either in. {} means grading
        # failed open (grade_and_uplift never raises, but a failure upstream
        # of it can still leave this empty) — there is nothing to overwrite
        # or to have charged, so it is persisted exactly as the pipeline left
        # it rather than reaching into a "polish" key that doesn't exist.
        fluency_grades = result.fluency_grades
        # Shape-checked rather than merely truthy, and read with .get(): this
        # runs on the SUCCESS path, outside the try above, so a KeyError here
        # would escape _run_tailoring_background uncaught and leave the
        # session "pending" forever on a run the user already paid for. The
        # envelope's contract makes both keys present, but the cost of not
        # trusting it is one isinstance and one .get(), against a failure
        # mode that silently eats a paid tailor.
        if isinstance(fluency_grades, dict) and isinstance(fluency_grades.get("polish"), dict):
            polish = {**fluency_grades["polish"], "credits_charged": charged_polish}
            # "insufficient_credits" means the polish was needed but nothing
            # was charged for it — approve_uplift ran and spend_extra_credits
            # returned False. Needed-and-charged and not-needed-at-all both
            # leave this "". NOTE an account on UNLIMITED_CREDIT_EMAILS also
            # lands in the needed-and-"charged" branch: spend_extra_credits
            # returns True via _exempt without deducting, so charged_polish
            # is non-zero and this record over-reports what it actually took.
            # Cosmetic, and only ever for those QA accounts — a real user is
            # never on that allowlist.
            polish["skipped"] = (
                "insufficient_credits" if polish.get("needed", 0) > 0 and charged_polish == 0 else ""
            )
            fluency_grades = {**fluency_grades, "polish": polish}

        row.ats_score = result.ats_score
        row.ats_score_before = result.ats_score_before
        row.matched_skills = result.matched_skills
        row.missing_skills = result.missing_skills
        row.tailored_content = plain_deep(result.tailored_content)
        row.company_keywords = result.company_keywords
        row.suggested_skills = result.suggested_skills
        row.ats_fixes = [plain_deep(f.model_dump()) for f in result.ats_fixes]
        row.bullet_importance = result.bullet_importance
        row.reverted_bullets = result.reverted_bullets
        row.bullet_rationale = result.bullet_rationale
        row.quantify_prompts = result.quantify_prompts
        # Not plain_deep'd, unlike tailored_content/ats_fixes above: this
        # column holds grades (floats), counts and a handful of
        # machine-vocabulary outcome strings ("already_at_target",
        # "uplift_unaffordable", "insufficient_credits", ...) — never
        # candidate-facing prose. PointGrade.as_dict() (fluency_grader.py)
        # doesn't even include the one free-text field (`reasoning`) grading
        # produces internally, so there is no keyboard-text/typography
        # concern here for plain_deep to fix.
        row.fluency_grades = fluency_grades
        row.score_verdicts = result.score_verdicts or None
        row.status = "completed"

        # Cache Agent 1's parse onto the JD, exactly as /ai/analyze does.
        # Tailoring used to only READ this cache, so a JD tailored without
        # being analyzed first never got one — and POST /ai/project-score
        # 409s without it, which silently froze the review screen's live
        # score (the client's refresh swallows the error). Never overwrite an
        # existing cache: it is what the user's displayed score was computed
        # from, and replacing it would make the number jump for no reason.
        if result.jd_analysis is not None:
            # Locked: an analysis finishing at the same moment checks and
            # writes the same cache (see analyze_jd above).
            jd_row = (
                await session_db.execute(
                    select(JobDescription).where(JobDescription.id == row.jd_id).with_for_update()
                )
            ).scalar_one_or_none()
            if jd_row is not None:
                parsed = dict(jd_row.parsed) if jd_row.parsed else {}
                if _store_jd_cache(parsed, company_name, agent1=result.jd_analysis.model_dump()):
                    jd_row.parsed = parsed
                    attributes.flag_modified(jd_row, "parsed")

        session_db.add_all(
            [
                PrepQuestion(
                    session_id=row.id,
                    topic=q.topic,
                    question=q.question,
                    answer_framework=q.answer_framework,
                    likely_answer=q.likely_answer or None,
                    is_gap_based=q.is_gap_based,
                    source=q.source,
                    basis=q.basis,
                    order_index=q.order_index,
                )
                for q in result.prep_questions
            ]
        )
        await session_db.commit()


# How long a pending tailor counts as still running: well past the longest
# run (a long résumé with a company's first research, ~110s), under the
# time a lost run would hold the button.
_RUNNING_WINDOW = timedelta(minutes=6)


@router.post("/tailor", response_model=TailorStartOut, status_code=202)
@limiter.limit("10/minute")
@ai_global_limit
async def tailor_resume(
    request: Request,
    body: TailorRequest,
    background_tasks: BackgroundTasks,
    user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    uid = uuid.UUID(user["sub"])
    resume_row = (
        await db.execute(select(Resume).where(Resume.id == body.resume_id, Resume.user_id == uid))
    ).scalar_one_or_none()
    jd_row = (
        await db.execute(select(JobDescription).where(JobDescription.id == body.jd_id, JobDescription.user_id == uid))
    ).scalar_one_or_none()
    if not resume_row or not jd_row:
        raise HTTPException(status_code=404, detail="Resume or JD not found")
    # One reading per job (services/job_reading): the company typed for this
    # run, else the job's saved one. Resolved before the fingerprint, so a
    # run reused is one made with the same company.
    company = job_company(body.company_name, jd_row.company_name)

    # Reproducibility: the model takes no temperature or seed, so re-running
    # identical inputs rewords every time. Hand back the last completed run
    # with the same inputs instead — before the credit gate, so it is free.
    # "Try another version" sends fresh=True to skip this on purpose.
    fingerprint = tailor_fingerprint(
        resume_content=resume_row.content,
        jd_text=jd_row.raw_text,
        humanize_level=body.humanize_level,
        priority_skills=body.priority_skills,
        company_name=company,
    )
    # The same run still going (the page stopped waiting, or a second tab):
    # pick it up rather than start and charge another. A row older than the
    # window is a run the server lost (a restart mid-job), not one to wait on.
    running = (
        await db.execute(
            select(TailoringSession)
            .where(
                TailoringSession.user_id == uid,
                TailoringSession.input_fingerprint == fingerprint,
                TailoringSession.status == "pending",
                TailoringSession.created_at > datetime.now(timezone.utc) - _RUNNING_WINDOW,
            )
            .order_by(TailoringSession.created_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if running is not None:
        return TailorStartOut(session_id=running.id, status="pending")

    if not body.fresh:
        previous = (
            await db.execute(
                select(TailoringSession)
                .where(
                    TailoringSession.user_id == uid,
                    TailoringSession.input_fingerprint == fingerprint,
                    TailoringSession.status == "completed",
                )
                .order_by(TailoringSession.created_at.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if previous is not None:
            return TailorStartOut(session_id=previous.id, status="completed", reused=True)

    # Credit gate — the cost guardrail behind a paid plan. Tailoring is by
    # far the most expensive action; spend_credits deducts CREDIT_COSTS
    # ["tailor"] here (flushed, committed together with the session row
    # below) or raises 402. Free plan = a one-time grant.
    await spend_credits(db, uid, "tailor", email=user.get("email"))

    provider = get_ai_provider()

    # Reuse cached Agent 1 output (same logic as /analyze) so tailoring uses
    # the same skill list as a prior analysis — consistent ATS score throughout.
    # The analyzer's semantic verdicts too, when they were computed for this
    # exact résumé text: without them the "before" score re-ran that model
    # call and could land ~10 points from what the analyzer just showed.
    cached_for_tailor: JDAnalysis | None = None
    semantic_for_tailor: dict[str, str] | None = None
    raw_cached, sem_cache = _jd_cache(jd_row.parsed, company)
    if raw_cached:
        try:
            cached_for_tailor = JDAnalysis(**raw_cached)
        except Exception:
            cached_for_tailor = None
    if isinstance(resume_row.content, dict) and sem_cache:
        resume_fp = hashlib.sha1(
            build_resume_text(resume_row.content)[0].encode("utf-8")
        ).hexdigest()
        if sem_cache.get("fingerprint") == resume_fp:
            semantic_for_tailor = sem_cache.get("verdicts") or {}

    session = TailoringSession(
        user_id=uid,
        resume_id=body.resume_id,
        jd_id=body.jd_id,
        humanize_level=body.humanize_level,
        status="pending",
        input_fingerprint=fingerprint,
    )
    db.add(session)
    # A company typed for this run becomes the job's, committed with the
    # session: the job page then reads the post the way this run did.
    if company and company != jd_row.company_name:
        jd_row.company_name = company
    await db.commit()
    await db.refresh(session)

    background_tasks.add_task(
        _run_tailoring_background,
        session.id,
        uid,
        # Keyboard text in, so a rewrite never differs from its original by a
        # curly quote alone (services/plain_text.py).
        plain_deep(resume_row.content),
        jd_row.raw_text,
        body.humanize_level,
        provider,
        company,
        body.priority_skills,
        cached_for_tailor,
        user.get("email"),
        cached_semantic_verdicts=semantic_for_tailor,
    )

    return TailorStartOut(session_id=session.id, status="pending")


@router.post("/rewrite-bullet", response_model=RewriteBulletOut)
@limiter.limit("30/minute")
@ai_global_limit
async def rewrite_bullet(
    request: Request,
    body: RewriteBulletRequest,
    user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Rewrite, humanize, or custom-instruction-rewrite a single bullet.
    The summary is not rewritten here: Humanize and custom rewrites of it go
    through /ai/write-summary, the summary writer with its fact checks
    (2026-11-24, the user's call) — this one-call path never checked a
    summary's numbers, tools or levels."""
    if body.field == "summary":
        raise HTTPException(
            status_code=422,
            detail="The summary is rewritten with /ai/write-summary.",
        )
    if body.mode == "custom" and not body.custom_instruction.strip():
        raise HTTPException(status_code=422, detail="custom_instruction is required for mode=custom")
    figure = plain_text(body.figure).strip()
    if body.mode == "add_number" and not figure:
        raise HTTPException(status_code=422, detail="figure is required for mode=add_number")

    uid = uuid.UUID(user["sub"])
    await spend_credits(db, uid, "rewrite_bullet", email=user.get("email"))
    await db.commit()

    provider = get_ai_provider()
    format_rule = "Return a single resume bullet, one line."

    if body.mode in ("custom", "add_number"):
        system = (
            "You are an expert resume writer. Rewrite this bullet following the user's instructions "
            "exactly. Keep every factual claim, metric, and skill truthful to the original — never "
            f"invent experience that isn't there. {format_rule} "
            "Return ONLY the rewritten text — no quotes, no preamble, no explanation."
        )
        if body.mode == "custom":
            instruction = body.custom_instruction
        else:
            # The review's "Add my number": the candidate typed the real
            # figure and it is fitted into the point. Same system prompt as a
            # custom rewrite; the request rides in the user message.
            asked = plain_text(body.question).strip()
            instruction = (
                f"Add the candidate's own figure to this bullet: {figure}"
                + (f" (their answer to: {asked})" if asked else "")
                + ". Use the figure exactly as given, attached to what it measures. Keep "
                "everything else the bullet says, and add no other number."
            )
        user_msg = f"Original bullet:\n{body.bullet_text}\n\nInstructions:\n{instruction}"
    elif body.mode == "humanize":
        tone = (
            "Make this bullet sound natural and human. Reduce keyword density while keeping "
            "the meaning, metrics, and impact intact. The reader should feel it was written "
            "by a person, not an ATS optimiser."
            if body.humanize_level < 50
            else "Rewrite this bullet in fluent, confident prose — clear impact, reads like a "
            "senior professional wrote it naturally."
        )
        system = (
            f"You are an expert resume writer. {tone} {format_rule} "
            "Return ONLY the rewritten text — no quotes, no preamble, no explanation."
        )
        user_msg = f"Bullet:\n{body.bullet_text}"
    else:  # rewrite a bullet — same rule set the pipeline's Agent 3 uses
        # This endpoint used to carry a two-sentence prompt while Agent 3 carried
        # ~1300 words plus a fact-lock, so clicking "Rewrite" on a
        # pipeline-written bullet reliably made it worse.
        system = build_single_bullet_system(body.humanize_level)
        jd_block = f"\n\n<job_description>\n{body.jd_context}\n</job_description>" if body.jd_context else ""
        user_msg = f"<original_bullet>\n{body.bullet_text}\n</original_bullet>{jd_block}"

    # Small, fixed-shape output (one bullet) — a tight ceiling avoids giving
    # the reasoning model unneeded headroom to burn extra (billed) reasoning
    # tokens. See tailoring.py's per-call token-ceiling comment /
    # docs/ai-pipeline.md.
    try:
        async with record_ai_usage(uid, "rewrite_bullet"):
            rewritten = await provider.complete(
                system, user_msg, model_tier="premium", max_output_tokens=1200, call_name="rewrite_bullet"
            )
            # Keyboard text (services/plain_text.py), then strip surrounding quotes
            # if the model wrapped the output — curly ones are straight by now.
            rewritten = plain_text(rewritten).strip().strip('"').strip("'").strip()

            # Fluency grade-and-polish, run on the model's output BEFORE the fact-lock
            # below, not after. guard_rewrite's own docstring is explicit that "the
            # rewrite always comes back as written" (bullet_guard.py:151) — it only
            # ever returns REASONS, it never edits rewritten itself. That means the
            # fact lock has to run LAST, against the final text, or an uplift rewrite
            # from grade_and_uplift would reach the candidate with no fact-lock
            # coverage at all. One guard, run once, last, straight against
            # body.bullet_text — the candidate's own words, the only baseline either
            # check can trust — covers both the model's first draft and anything the
            # polish pass changed afterward.
            #
            # keywords_by_id is deliberately None: that argument exists so an uplift
            # can be reverted if it drops a JD phrase Agent 2 planted verbatim, but
            # this endpoint has no Agent-2 mapping plan behind it — the request
            # carries only free-text jd_context, never parsed keyword terms. The
            # fluency keyword-loss guard is therefore a deliberate no-op on this
            # path, not an oversight to "fix" later.
            #
            # Why spend_extra_credits above, not spend_credits: the base credit
            # (charged up front, ~line 506) already bought a usable rewrite the
            # candidate has in hand by this point. Failing the whole request with a
            # 402 because the OPTIONAL polish is unaffordable would throw away work
            # already paid for — so the polish is best-effort, and "can't afford it"
            # just means "ship the rewrite as-is", exactly like declining any other
            # optional add-on.
            #
            # No refund exists for that second credit, and none is added here: it
            # buys an ATTEMPT at a polish, the same contract the tailor's own
            # surcharge has. grade_and_uplift, grade_fluency and uplift_fluency are
            # all documented best-effort and never raise (fluency_grader.py), so
            # there is no exception path here for a refund to hang off — unlike the
            # base credit's `except` block below, which already existed and is
            # unchanged.
            async def approve_uplift(n: int) -> bool:
                if not await spend_extra_credits(db, uid, 1, "rewrite_bullet", email=user.get("email")):
                    return False
                # Commit before returning: the uplift model call runs next, and an
                # uncommitted deduction would hold the Subscription row's lock across
                # it — blocking this user's other paid requests. spend_credits's own
                # docstring warns of exactly this. Committing here, nested inside
                # record_ai_usage's block above, is safe: record_ai_usage opens its
                # own session for telemetry (see its docstring) and never shares the
                # caller's transaction, so this commit cannot interfere with what it
                # is recording.
                await db.commit()
                return True

            polished, grades = await grade_and_uplift(
                [(_REWORD_POINT_ID, rewritten)], provider, None, approve_uplift,
            )
            rewritten = polished.get(_REWORD_POINT_ID, rewritten)
            grade = grades.get(_REWORD_POINT_ID)
    except Exception:
        # spend_credits already charged above — give it back since no
        # rewritten text was ever delivered. grade_and_uplift is documented
        # never to raise (fluency_grader.py), so in practice this still only
        # ever fires for the provider.complete call above — but folding the
        # grading step into this same try/record_ai_usage block is deliberate,
        # not incidental: an unexpected failure there means no usable rewrite
        # ever reached the caller either, and should be refunded exactly the
        # same way the model call's own failure is.
        await refund_credits(db, uid, "rewrite_bullet", email=user.get("email"))
        await db.commit()
        raise

    # Same deterministic fact-lock the pipeline applies to Agent 3: a rewrite
    # that invents a number, pads an ending or overruns comes back WITH the
    # reasons, and the review leaves it for the candidate to confirm.
    # Numbers the candidate typed (their figure, or a custom instruction)
    # are theirs, not invented.
    own = figure if body.mode == "add_number" else body.custom_instruction if body.mode == "custom" else ""
    rewritten, reverted_reasons = guard_rewrite(body.bullet_text, rewritten, own_numbers=own)
    if body.mode == "add_number":
        left_out = missing_figure(rewritten, figure)
        if left_out:
            reverted_reasons = [*reverted_reasons, f"leaves out your number: {', '.join(left_out)}"]
    # reverted_reasons does NOT carry the fluency shortfall, deliberately.
    # apps/web/components/builder/ReviewShell.tsx:224 does
    # `setBulletDecision(key, flags.length > 0 ? "reject" : "accept")` —
    # folding a fluency note into this array would silently un-tick points
    # the fact-lock was perfectly happy with. A point that merely reads
    # awkwardly is not a factual risk and must not be gated like one; the
    # fluency_* fields below carry that information to the UI separately.
    return RewriteBulletOut(
        rewritten_text=rewritten,
        reverted_reasons=reverted_reasons,
        fluency_grade=(grade.grade_after if grade.grade_after is not None else grade.grade_before) if grade else None,
        fluency_target=grade.target if grade else None,
        fluency_outcome=grade.outcome if grade else "not_graded",
        fluency_shortfall=grade.shortfall_reason if grade else "",
    )


@router.post("/restructure-notes", response_model=RestructureNotesOut)
@limiter.limit("20/minute")
@ai_global_limit
async def restructure_notes(
    request: Request,
    body: RestructureNotesRequest,
    user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Tidy what the user typed into the notes canvas into résumé-ready
    points, each tagged with the section it fits. Saves nothing: the browser
    shows the points, the user edits and confirms, and only then are they
    written to the profile's Miscellaneous section."""
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Write something to save first.")

    uid = uuid.UUID(user["sub"])
    await spend_credits(db, uid, "restructure_notes", email=user.get("email"))
    await db.commit()

    provider = get_ai_provider()
    try:
        async with record_ai_usage(uid, "restructure_notes"):
            draft = await provider.complete_structured(
                NOTES_SYSTEM, f"<notes>\n{text}\n</notes>", NotesDraft,
                model_tier="fast", max_output_tokens=2000, call_name="restructure_notes",
            )
        points = clean_points(draft.points, text)
    except Exception:
        # Charged above — give it back, nothing was delivered.
        await refund_credits(db, uid, "restructure_notes", email=user.get("email"))
        await db.commit()
        raise
    if not points:
        await refund_credits(db, uid, "restructure_notes", email=user.get("email"))
        await db.commit()
        raise HTTPException(
            status_code=422,
            detail="Couldn't find a point to save in that - your credit was returned.",
        )
    return RestructureNotesOut(points=points)


async def _completed_session_jd(
    db: AsyncSession, uid: uuid.UUID, session_id: uuid.UUID,
) -> "tuple[TailoringSession, JobDescription | None, JDAnalysis]":
    """The user's completed tailoring session, its JD row and the job's
    parse. 404 when the session isn't theirs or isn't done; 409 when no
    parse of the job is stored."""
    session = (
        await db.execute(
            select(TailoringSession).where(
                TailoringSession.id == session_id,
                TailoringSession.user_id == uid,
            )
        )
    ).scalar_one_or_none()
    if not session or session.status != "completed" or not session.tailored_content:
        raise HTTPException(status_code=404, detail="Completed session not found")

    # Queried, not `session.jd`: that relationship is lazy, and async
    # SQLAlchemy cannot lazy-load (MissingGreenlet) — every re-score 500'd.
    jd_row = (
        await db.execute(select(JobDescription).where(JobDescription.id == session.jd_id))
    ).scalar_one_or_none()
    # The parse this run scored with, else the JD's cached one (a session
    # stored before runs kept their parse). Never the JD's cache first: a run
    # with a company name parses the post again with the company's research,
    # so the JD's no-company parse is a different term list. The run's
    # verdicts are keyed on its own terms; scored against the other list,
    # half of them found nothing and a review opened at 36 for a résumé
    # that started at 57 (session 1bca085e, 2026-12-07).
    agent1 = (session.score_verdicts or {}).get("jd_analysis") or (
        shown_reading(jd_row.parsed, jd_row.company_name) if jd_row else None
    )
    if not agent1:
        raise HTTPException(status_code=409, detail="Session JD has no cached analysis")
    return session, jd_row, JDAnalysis(**agent1)


@router.post("/write-summary", response_model=WriteSummaryOut)
@limiter.limit("10/minute")
@ai_global_limit
async def write_resume_summary(
    request: Request,
    body: WriteSummaryRequest,
    user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """"Generate / Regenerate with KripaX" (Builder, Profile) and the review's
    "Rewrite for this job", Humanize and custom rewrite: a professional summary to the same rules and
    checks as the one every tailoring run writes
    (services/summary_writer.py). With session_id it is written for that
    run's job; without, from the résumé alone. Saves nothing — the page
    shows it and the user chooses to use it."""
    content = plain_deep(body.content)
    if not any(content.get(k) for k in ("experience", "projects", "education")):
        raise HTTPException(
            status_code=422,
            detail="Add your experience, projects or education first - the summary is written from them.",
        )

    rework = None
    if body.rework:
        current = " ".join(plain_text(body.current).split())
        if not current:
            raise HTTPException(status_code=422, detail="There is no summary to rework yet.")
        instruction = " ".join(plain_text(body.instruction).split())
        if body.rework == "custom" and not instruction:
            raise HTTPException(status_code=422, detail="Say how the summary should be rewritten.")
        rework = Rework(current, rework_request(body.rework, body.humanize_level, instruction))

    uid = uuid.UUID(user["sub"])
    # Before charging: a session that isn't the user's, or has no job parse,
    # is refused for free.
    jd = (await _completed_session_jd(db, uid, body.session_id))[2] if body.session_id else None
    await spend_credits(db, uid, "write_summary", email=user.get("email"))
    await db.commit()

    async with record_ai_usage(uid, "write_summary"):
        result = await write_summary(content, get_ai_provider(), jd, rework=rework)
    if not result.text or (body.auto and not facts_hold(result)):
        # write_summary never raises; an empty result means the model failed.
        await refund_credits(db, uid, "write_summary", email=user.get("email"))
        await db.commit()
        raise HTTPException(
            status_code=503,
            detail="Couldn't write a summary just now - your credits were returned. Try again.",
        )
    return WriteSummaryOut(summary=result.text, problems=result.problems)


@router.post("/check-summary", response_model=CheckSummaryOut)
# Runs as the user types (debounced) and is pure code — no model call, so
# no credits (charge only when a model ran).
@limiter.limit("120/minute")
async def check_resume_summary(
    request: Request,
    body: CheckSummaryRequest,
    user=Depends(get_current_user),
):
    """The summary in the Builder or Profile box, checked against the
    research's rules (services/summary_writer.style_problems): the length
    for the candidate's career stage, filler words, "I"/"my", long
    sentences, one paragraph."""
    facts = summary_facts(plain_deep(body.content))
    text = " ".join(plain_text(body.summary).split())
    return CheckSummaryOut(
        problems=style_problems(text, facts, own=True), min_words=facts.min_words, max_words=facts.max_words,
    )

@router.post("/project-score", response_model=ProjectScoreOut)
# Fires on every tick in the review (debounced 400ms) and is pure scoring —
# no model call — so a user working through a list must never hit the cap.
@limiter.limit("120/minute")
async def project_score(
    request: Request,
    body: ProjectScoreRequest,
    user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Re-score a completed tailoring session's résumé. Pure computation — no
    model call.

    Two shapes, see ProjectScoreRequest.content:
      - body.content given  — score exactly that (the review screen's current
        merged state, fixes already applied client-side).
      - body.content absent — score the stored tailored_content with
        body.accepted_fix_ids applied here.
    """
    uid = uuid.UUID(user["sub"])
    session, jd_row, jd_analysis = await _completed_session_jd(db, uid, body.session_id)
    stored = session.score_verdicts or {}
    # The run's own before-verdicts, keyed on the terms of the parse above.
    # The JD's cached verdicts only for a session stored before runs kept
    # them: those belong to whichever analysis last ran on the JD.
    verdicts = stored.get("before")
    if verdicts is None:
        verdicts = ((jd_row.parsed if jd_row else None) or {}).get("semantic", {}).get("verdicts", {}) or {}

    # With the session's before/after verdicts and the list of kept
    # rewrites, credit each kept rewrite for what it targeted. Without them
    # (older sessions, older clients) fall back to the verdicts above.
    # The soft skills / years / degree this run's scores counted. A session
    # from before they existed has none and is re-scored without them, so
    # its projection stays on the footing of its own "before".
    if stored.get("requirements") is not None:
        jd_analysis = jd_analysis.model_copy(
            update={"requirements": JdRequirements(**stored["requirements"])}
        )
    # Every rewrite on screen, with the JD terms its original matched word
    # for word ("carried"): a kept rewrite that rewords one keeps its credit
    # if the after-check found it still there, and loses it only if it
    # really went. Computed here from the originals the client sends, so
    # sessions stored before this get it too.
    rationale = session.bullet_rationale or {}
    if body.original_bullets:
        rationale = with_carried_terms(rationale, body.original_bullets, jd_analysis)
    if body.accepted_bullet_ids is not None and stored.get("before") is not None:
        verdicts = verdicts_with_rewrites(
            stored.get("before") or {}, stored.get("after") or {},
            rationale, body.accepted_bullet_ids,
        )

    all_fixes = [AtsFix(**f) for f in (session.ats_fixes or [])]
    accepted = set(body.accepted_fix_ids)
    fixes = [f for f in all_fixes if f.id in accepted]
    if body.content is not None:
        # The client already applied the fixes into the content it sent, but
        # accepted_fix_ids still names WHICH gaps those fixes close — which is
        # what the verdicts below need.
        merged = body.content
    else:
        merged = apply_fixes(session.tailored_content, fixes)
    # Credit each accepted fix for its own gap. Without this the stored
    # verdicts still say "missing" for a gap the user just closed, so a
    # naturally-worded gap bullet moved the projected score by nothing while a
    # bullet that parroted the JD phrase moved it — the number argued for
    # keyword stuffing. See ats.verdicts_with_fixes.
    # Only fixes whose text actually reached the merged résumé close their
    # gap. The cap can silently drop one, and crediting it anyway scored the
    # résumé for a keyword it does not contain.
    # Every rewrite badge, measured against the selections on screen rather
    # than the pipeline's all-accepted hypothetical.
    rewrite_deltas: dict[str, float] = {}
    if body.original_bullets and body.accepted_bullet_ids is not None and stored.get("before") is not None:
        tailored_by_id = {
            bid: text
            for bid in rationale
            if (text := _bullet_text(session.tailored_content, bid)) is not None
        }
        rewrite_deltas = bullet_deltas(
            merged, jd_analysis, stored.get("before") or {}, stored.get("after") or {},
            rationale, body.accepted_bullet_ids, tailored_by_id, body.original_bullets, fixes,
        )

    # The gain in steps, each scored exactly as the projected score is: kept
    # rewrites earn their terms, accepted fixes close their gaps. A point's
    # own badge is what turning that one point off would change, so points
    # covering the same terms each show ±0 — testers saw +81 with one +39
    # badge and nothing saying where the rest came from.
    part_scores: dict[str, float] = {}
    if body.parts and body.accepted_bullet_ids is not None and stored.get("before") is not None:
        for part in body.parts:
            part_fixes = [f for f in all_fixes if f.id in set(part.accepted_fix_ids)]
            part_scores[part.key] = review_score(
                part.content, jd_analysis, stored.get("before") or {}, stored.get("after") or {},
                rationale, part.accepted_bullet_ids, part_fixes,
            )

    # Every kept point is evidence for what it targets (ats.with_evidence):
    # the rewrites the client says it kept, and the accepted fixes.
    kept_bullets = body.accepted_bullet_ids or []
    exact = evidence_score(merged, jd_analysis, verdicts, rationale, kept_bullets, fixes)
    return ProjectScoreOut(
        projected_score=round(exact),
        projected_score_exact=exact,
        fix_deltas=fix_deltas(
            merged, jd_analysis, verdicts, all_fixes, fixes,
            rationale=rationale, accepted_bullet_ids=kept_bullets,
        ),
        bullet_deltas=rewrite_deltas,
        part_scores=part_scores,
        point_targets=point_targets(jd_analysis, rationale, list(rationale), all_fixes),
    )


@router.get("/sessions/latest")
async def get_latest_session(
    jd_id: uuid.UUID | None = None,
    user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Most recent completed tailoring session for this user, across every
    JD — used by Interview Center to resolve real, JD-specific questions on
    load instead of falling back to the unfiltered cross-user question bank
    just because the in-memory tailoring store (which only tracks the most
    recently *active* session, not the most recent one overall) is empty,
    e.g. after a page reload or navigating in directly.

    With jd_id, the latest for that one JD — the Studio's "Choose points"
    offers the AI-written points that job's run suggested.

    Registered before /sessions/{session_id} — "latest" would otherwise be
    parsed as that route's session_id and 422 on the UUID conversion.
    """
    uid = uuid.UUID(user["sub"])
    query = select(TailoringSession).where(
        TailoringSession.user_id == uid, TailoringSession.status == "completed"
    )
    if jd_id is not None:
        query = query.where(TailoringSession.jd_id == jd_id)
    result = await db.execute(query.order_by(TailoringSession.created_at.desc()).limit(1))
    session = result.scalars().first()
    if not session:
        return {"session_id": None}
    # Runs saved before services/plain_text.py still hold model typography;
    # the review compares this with the (cleaned) résumé, so it's cleaned too.
    return plain_deep({
        "session_id": str(session.id),
        # None once the input resume has since been deleted — tailored_content
        # below is a self-contained snapshot and doesn't depend on it.
        "resume_id": str(session.resume_id) if session.resume_id else None,
        "jd_id": str(session.jd_id),
        "status": session.status,
        "tailored_content": session.tailored_content,
        "ats_score": session.ats_score,
        "ats_score_before": session.ats_score_before,
        "matched_skills": session.matched_skills,
        "missing_skills": session.missing_skills,
        "company_keywords": session.company_keywords,
        "suggested_skills": session.suggested_skills,
        "ats_fixes": session.ats_fixes or [],
        "bullet_importance": session.bullet_importance or {},
        "reverted_bullets": session.reverted_bullets or [],
        "bullet_rationale": session.bullet_rationale or {},
        "quantify_prompts": session.quantify_prompts or {},
        # The fluency envelope: {"points": {bullet_id: ...}, "polish": {...}}.
        # {} for every session tailored before migration 069, which the web
        # app reads as "no grades, show nothing" rather than as an error.
        "fluency_grades": session.fluency_grades or {},
    })


@router.get("/sessions/{session_id}")
async def get_session(session_id: uuid.UUID, user=Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    """Return a tailoring session's stored output so the frontend can reload a
    previous tailored resume without re-running the AI, or poll a pending one
    started by POST /ai/tailor."""
    result = await db.execute(
        select(TailoringSession).where(
            TailoringSession.id == session_id,
            TailoringSession.user_id == uuid.UUID(user["sub"]),
        )
    )
    session = result.scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    # Runs saved before services/plain_text.py still hold model typography;
    # the review compares this with the (cleaned) résumé, so it's cleaned too.
    return plain_deep({
        "session_id": str(session.id),
        # None once the input resume has since been deleted — tailored_content
        # below is a self-contained snapshot and doesn't depend on it.
        "resume_id": str(session.resume_id) if session.resume_id else None,
        "jd_id": str(session.jd_id),
        "status": session.status,
        "tailored_content": session.tailored_content,
        "ats_score": session.ats_score,
        "ats_score_before": session.ats_score_before,
        "matched_skills": session.matched_skills,
        "missing_skills": session.missing_skills,
        "company_keywords": session.company_keywords,
        "suggested_skills": session.suggested_skills,
        "ats_fixes": session.ats_fixes or [],
        "bullet_importance": session.bullet_importance or {},
        "reverted_bullets": session.reverted_bullets or [],
        "bullet_rationale": session.bullet_rationale or {},
        "quantify_prompts": session.quantify_prompts or {},
        # The fluency envelope: {"points": {bullet_id: ...}, "polish": {...}}.
        # {} for every session tailored before migration 069, which the web
        # app reads as "no grades, show nothing" rather than as an error.
        "fluency_grades": session.fluency_grades or {},
    })


@router.get("/sessions/{session_id}/questions", response_model=list[PrepQuestionOut])
async def get_questions(session_id: uuid.UUID, user=Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    """Interview-prep questions for a session — a plain read. They are made
    when the tailored résumé is saved to its JD (services/prep_questions.py),
    never by viewing them: this used to generate on first view, which only
    the per-session page ever triggered, so the Interview Center (which
    lists, never generates) showed nothing for new runs."""
    await read_from_one_snapshot(db)
    uid = uuid.UUID(user["sub"])
    session = (
        await db.execute(
            select(TailoringSession).where(
                TailoringSession.id == session_id, TailoringSession.user_id == uid
            )
        )
    ).scalar_one_or_none()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    questions = (
        await db.execute(
            select(PrepQuestion)
            .where(PrepQuestion.session_id == session_id)
            .order_by(PrepQuestion.order_index)
        )
    ).scalars().all()
    chains = await followups_by_question(db, [q.id for q in questions])
    return [_question_out(q, chains.get(q.id, [])) for q in questions]


def _question_out(q: PrepQuestion, followups: list[PrepFollowup]) -> PrepQuestionOut:
    return PrepQuestionOut(
        id=q.id,
        session_id=q.session_id,
        topic=q.topic,
        question=q.question,
        answer_framework=q.answer_framework,
        likely_answer=q.likely_answer,
        interviewer_intent=q.interviewer_intent,
        followups=[PrepFollowupOut.model_validate(f) for f in followups],
        is_gap_based=q.is_gap_based,
        source=q.source,
        basis=q.basis,
        order_index=q.order_index,
        practiced_at=q.practiced_at,
    )


@router.get("/questions/mine", response_model=list[PrepQuestionWithJdOut])
async def get_my_questions(user=Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    """Every prep question generated for this user, one JD's worth at a
    time — from each JD's most recent completed run that has questions, so
    re-tailoring the same JD doesn't pile up duplicate/stale sets under its
    name, and a later run that was never saved (so has none) doesn't hide
    the set that exists. Powers Interview Center's "categorize by JD"
    grouping and its JD filter; both are computed client-side off this one
    list rather than a separate endpoint per JD."""
    await read_from_one_snapshot(db)
    uid = uuid.UUID(user["sub"])

    latest_per_jd = latest_with_questions_per_jd(uid)
    sessions_result = await db.execute(
        select(
            TailoringSession.id, TailoringSession.jd_id, JobDescription.title,
            JobDescription.tailored_resume_id,
        )
        .join(
            latest_per_jd,
            (TailoringSession.jd_id == latest_per_jd.c.jd_id)
            & (TailoringSession.created_at == latest_per_jd.c.latest_created_at),
        )
        .join(JobDescription, TailoringSession.jd_id == JobDescription.id)
        .where(TailoringSession.user_id == uid, TailoringSession.status == "completed")
    )
    session_rows = sessions_result.all()
    session_jd = {row.id: (row.jd_id, row.title) for row in session_rows}
    if not session_jd:
        return []

    # Each JD's saved résumé as it is now, to tell whether it was edited
    # after its questions were written from it.
    saved_ids = {row.tailored_resume_id for row in session_rows if row.tailored_resume_id}
    saved_content = {}
    if saved_ids:
        saved_content = {
            r.id: r.content
            for r in (
                await db.execute(
                    select(Resume.id, Resume.content).where(Resume.id.in_(saved_ids), Resume.user_id == uid)
                )
            ).all()
        }
    current_fingerprint = {
        row.id: resume_fingerprint(saved_content[row.tailored_resume_id])
        for row in session_rows
        if row.tailored_resume_id in saved_content
    }

    questions = (
        await db.execute(
            select(PrepQuestion)
            .where(PrepQuestion.session_id.in_(session_jd.keys()))
            .order_by(PrepQuestion.order_index)
        )
    ).scalars().all()
    chains = await followups_by_question(db, [q.id for q in questions])
    return [
        PrepQuestionWithJdOut(
            **_question_out(q, chains.get(q.id, [])).model_dump(),
            jd_id=session_jd[q.session_id][0],
            jd_title=session_jd[q.session_id][1],
            resume_changed=(
                q.resume_fingerprint is not None
                and q.session_id in current_fingerprint
                and q.resume_fingerprint != current_fingerprint[q.session_id]
            ),
        )
        for q in questions
    ]


@router.patch("/questions/{question_id}/practice", response_model=PrepQuestionOut)
async def mark_question_practiced(
    question_id: uuid.UUID, user=Depends(get_current_user), db: AsyncSession = Depends(get_db)
):
    # One statement: the user's own question, marked, or nothing. Read then
    # written, a set replaced in another tab in between (Regenerate) made the
    # write fail on a row that was gone — an error instead of a 404.
    question = (
        await db.execute(
            update(PrepQuestion)
            .where(
                PrepQuestion.id == question_id,
                PrepQuestion.session_id.in_(
                    select(TailoringSession.id).where(TailoringSession.user_id == uuid.UUID(user["sub"]))
                ),
            )
            .values(practiced_at=datetime.now(timezone.utc))
            .returning(PrepQuestion)
            .execution_options(synchronize_session=False)
        )
    ).scalar_one_or_none()
    if not question:
        raise HTTPException(status_code=404, detail="Question not found")
    await db.commit()
    chains = await followups_by_question(db, [question.id])
    return _question_out(question, chains.get(question.id, []))


@router.post("/followups/{followup_id}/answer", response_model=list[PrepFollowupOut])
@limiter.limit("20/minute")
@ai_global_limit
async def answer_prep_followup(
    request: Request,
    followup_id: uuid.UUID,
    user=Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """The likely answer to one follow-up, written on request, and the next
    follow-up after it. Charged once per answer ("followup_answer"); asking
    again for one already written returns it free. Returns the question's
    whole follow-up chain."""
    chain = await answer_followup_for_user(db, uuid.UUID(user["sub"]), user.get("email"), followup_id)
    return [PrepFollowupOut.model_validate(f) for f in chain]
