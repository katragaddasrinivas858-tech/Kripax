"""Per-user credit balance — the cost cap behind a paid plan.

`spend_credits(db, user_id, action)` runs before every model call. It
resolves (and lazily creates) the user's `subscriptions` row, rolls a paid
plan's credits over when its cycle has ended, then deducts the action's
cost or raises HTTP 402. Work that may turn out free (a cached analysis,
questions that already exist) spends first and `refund_credits` if no
model ran.

Safe under concurrency — two tabs, a double tap, a script firing requests
at once. Every change to the balance is one atomic UPDATE, never a read
then a write: a spend is `... SET credits = credits - cost WHERE credits >=
cost`, so Postgres itself refuses an overdraw however requests interleave.
The first-touch insert and the period refill are conditional the same way.
tests/test_credits_concurrency.py proves this against a real Postgres.
"""
import logging
import math
from datetime import timedelta

from fastapi import HTTPException
from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.models import Subscription, utcnow

logger = logging.getLogger("app")


def _is_unlimited_credit_email(email: str | None) -> bool:
    """True for QA/test accounts named in UNLIMITED_CREDIT_EMAILS — exempt
    from all credit metering so they never hit a 402 or spend a balance."""
    if not email:
        return False
    allowlist = {e.strip().lower() for e in settings.unlimited_credit_emails.split(",") if e.strip()}
    return email.strip().lower() in allowlist

# Credits charged per user-initiated action - every action that calls a
# model is metered (2026-10-09). One credit is worth ~$0.0083 on the US$5 /
# 600-credit plan. Back to the prices from before 2026-12-07 with gpt-6-luna
# on every step (the user, 2026-12-09), measured that day at $0.10 / $0.50
# per 1M tokens (see app.core.ai_budget):
#   tailor     ~$0.010 for a 23-point résumé with a fresh JD read; the
#              first run for a company adds its web research, cached after.
#   analyze    ~$0.001.
#   questions  ~$0.003 a set.
# Every price below clears its action's cost many times over.
CREDIT_COSTS: dict[str, int] = {
    # 10 credits = $0.083.
    "tailor": 10,
    # Three model calls: relevance filter, writer, compressor (light model).
    "generate_resume": 3,
    "cover_letter": 3,
    # Two calls: the main model writes up to 15 questions, then each one's
    # likely answer and first follow-up. 5 credits = $0.042.
    "prep_questions": 5,
    # The likely answer to one follow-up, on request, with the next
    # follow-up.
    "followup_answer": 3,
    "rewrite_bullet": 1,
    # The Builder's "Write summary": one main-model call (a second only when
    # the first draft fails the checks), priced by the user (2026-11-23).
    "write_summary": 3,
    # The notes canvas: one light-model call that tidies what the user typed
    # into points for the profile's Miscellaneous section.
    "restructure_notes": 1,
    # Charged only when a model actually runs - a repeat analysis of the
    # same JD and résumé is served from cache, and pages re-run it on view.
    # Two main-model calls: reading the JD, then checking its terms against
    # the résumé.
    "analyze": 1,
    # Reading an uploaded PDF into résumé fields.
    "parse_resume": 1,
}

# What each action is called in an out-of-credits message.
ACTION_LABELS: dict[str, str] = {
    "tailor": "Tailoring a résumé",
    "generate_resume": "Generating a résumé",
    "cover_letter": "A cover letter",
    "prep_questions": "Interview questions",
    "followup_answer": "A follow-up answer",
    "rewrite_bullet": "A rewrite",
    "write_summary": "Writing a summary",
    "restructure_notes": "Tidying your notes",
    "analyze": "Analyzing a job description",
    "parse_resume": "Reading an uploaded résumé",
}

# Starting balance per plan. "free" is a ONE-TIME grant (current_period_end
# stays NULL -> never refills). Paid "premium" lasts 30 days and ends
# (provider "razorpay"); Premium set by hand refills every 30 days.
PLAN_CREDITS: dict[str, int] = {"free": 50, "premium": 600}


def _all_in(base: int, fee_percent: int, gst_percent: int) -> int:
    """A price in the smallest unit (paise, cents) with the payment
    processing fee added, then GST on the whole (GST is due on everything
    the customer pays, the fee included). Each step rounds to the unit."""
    with_fee = base + (base * fee_percent + 50) // 100
    return with_fee + (with_fee * gst_percent + 50) // 100


# Premium, all-in, in the smallest unit: what checkout charges and what
# every page shows (apps/web/lib/pricing.ts must agree - a test checks).
# India: Rs 499 + 2% processing (Rs 9.98) + 18% GST (Rs 91.62) = Rs 600.60.
# Outside India: US$5 + 3% international processing (US$0.15) = US$5.15.
# What makes up the INR price: the base, the processing fee on it, and GST
# on both (app.core.invoicing prints each line).
PREMIUM_INR_BASE_PAISE = 49_900
PREMIUM_INR_FEE_PERCENT = 2
GST_PERCENT = 18
PREMIUM_INR_PAISE = _all_in(PREMIUM_INR_BASE_PAISE, PREMIUM_INR_FEE_PERCENT, GST_PERCENT)
PREMIUM_USD_CENTS = _all_in(500, 3, 0)

def _covers(credits: int) -> list[str]:
    """What a credit allowance covers, per action on its own — worked out
    from CREDIT_COSTS so a price change can never leave the page wrong."""
    return [
        f"{credits // CREDIT_COSTS['tailor']} résumé tailoring runs",
        f"{credits // CREDIT_COSTS['cover_letter']} cover letters",
        f"{credits // CREDIT_COSTS['analyze']} job description analyses",
    ]


# Static catalog served by GET /plans and rendered by the pricing UI.
# Credit amounts come from PLAN_CREDITS above so there's one number to change.
# A feature ending in ":" is a section heading over the items after it
# (rendered without a tick), so each card reads in labelled sections.
PLANS: list[dict] = [
    {
        "id": "free",
        "name": "Free",
        "tagline": "Get started with résumé tailoring.",
        "price_usd": 0,
        "price_inr": 0,
        "period": None,
        "credits": PLAN_CREDITS["free"],
        "refills": False,
        "features": [
            "Includes:",
            "Résumé tailoring with an ATS match score",
            "Cover letters, interview questions and bullet rewrites",
            "Credits cover up to:",
            *_covers(PLAN_CREDITS["free"]),
        ],
    },
    {
        "id": "premium",
        "name": "Premium",
        "tagline": "For an active, ongoing job search.",
        # All-in prices. Customers in India pay in rupees; everyone else in
        # US dollars.
        "price_usd": PREMIUM_USD_CENTS / 100,
        "price_inr": PREMIUM_INR_PAISE / 100,
        # One payment buys 30 days; it doesn't renew.
        "period": "30 days",
        "credits": PLAN_CREDITS["premium"],
        "refills": False,
        "features": [
            "Everything in Free, plus:",
            "30 days of Premium per payment",
            "No automatic renewal",
            "Priority support",
            "Credits cover up to:",
            *_covers(PLAN_CREDITS["premium"]),
        ],
    },
]

BILLING_PERIOD = timedelta(days=30)

# A subscription's status while a chargeback against one of its payments is
# open (app.core.billing.settle_dispute): every metered action is refused.
PAUSED = "paused"
PAUSED_DETAIL = "Paid features are paused while a payment dispute on this account is open."

# Every priced action is enforced: anything that calls a model is metered.
ENFORCED_ACTIONS = set(CREDIT_COSTS)


def _out_of_credits(action: str, cost: int, remaining: int) -> HTTPException:
    label = ACTION_LABELS.get(action, action)
    unit = "credit" if cost == 1 else "credits"
    return HTTPException(
        status_code=402,
        detail=f"Out of credits: {label} costs {cost} {unit} and you have {remaining}.",
    )


async def _load(db: AsyncSession, user_id) -> Subscription | None:
    """The row as it is in the database now — never a stale copy from this
    session's identity map."""
    return (
        await db.execute(
            select(Subscription)
            .where(Subscription.user_id == user_id)
            .execution_options(populate_existing=True)
        )
    ).scalar_one_or_none()


async def resolve_subscription(db: AsyncSession, user_id, email: str | None = None) -> Subscription:
    """Return the user's subscription, creating a default free row on first
    touch and rolling a paid plan's credits over if its period has elapsed.

    The first-touch row's balance is the free grant for *email*: the full
    grant, or what that address had left when an earlier account of theirs
    was deleted (app.core.free_grant), so deleting and re-registering never
    hands out the free credits twice.

    The first-touch insert is ON CONFLICT DO NOTHING, so a new user's first
    requests arriving together make one row (it used to be two inserts and a
    crash). The refill applies only if the period it ends is still the
    current one, so a second refill — or a spend in between — is never
    overwritten with the full allotment again."""
    sub = await _load(db, user_id)
    if sub is None:
        now = utcnow()
        from app.core.free_grant import free_grant_for

        await db.execute(
            pg_insert(Subscription)
            .values(
                user_id=user_id,
                plan="free",
                status="active",
                credits_remaining=await free_grant_for(db, email, PLAN_CREDITS["free"]),
                credits_allotment=PLAN_CREDITS["free"],
                current_period_start=now,
                current_period_end=None,
            )
            .on_conflict_do_nothing(index_elements=[Subscription.user_id])
        )
        return await _load(db, user_id)

    if sub.current_period_end is not None and sub.provider == "razorpay":
        # A paid period doesn't renew (Terms, Refund policy): at its end the
        # account moves to Free and the period's unused credits expire.
        # Conditional on the period it ends, like the refill below.
        now = utcnow()
        if now >= sub.current_period_end:
            await db.execute(
                update(Subscription)
                .where(Subscription.user_id == user_id, Subscription.current_period_end == sub.current_period_end)
                .values(
                    plan="free",
                    credits_allotment=PLAN_CREDITS["free"],
                    credits_remaining=0,
                    current_period_start=now,
                    current_period_end=None,
                )
                .execution_options(synchronize_session=False)
            )
            sub = await _load(db, user_id)
    elif sub.current_period_end is not None:
        # Premium set by hand (provider NULL) refills every 30 days, as it
        # always has (the user's choice, 2026-12-08).
        now = utcnow()
        if now >= sub.current_period_end:
            ended = sub.current_period_end
            start_at, end_at = sub.current_period_start, sub.current_period_end
            while end_at <= now:
                start_at, end_at = end_at, end_at + BILLING_PERIOD
            await db.execute(
                update(Subscription)
                .where(Subscription.user_id == user_id, Subscription.current_period_end == ended)
                .values(
                    current_period_start=start_at,
                    current_period_end=end_at,
                    credits_remaining=Subscription.credits_allotment,
                )
                .execution_options(synchronize_session=False)
            )
            sub = await _load(db, user_id)
    return sub


def _exempt(action: str, cost: int, email: str | None) -> bool:
    return cost <= 0 or action not in ENFORCED_ACTIONS or _is_unlimited_credit_email(email)


async def spend_credits(db: AsyncSession, user_id, action: str, email: str | None = None) -> Subscription:
    """Deduct `action`'s cost from the user's balance, or raise 402.

    One conditional UPDATE: it only takes the credits if the subscription is
    active and the balance still covers the cost at that instant, so
    simultaneous requests can't both spend the same credits — the row lock
    makes the second wait, then re-check against the new balance.

    No deduction for un-metered actions (cost 0), actions not in
    ENFORCED_ACTIONS, or an email on the UNLIMITED_CREDIT_EMAILS allowlist
    (QA/test accounts) — but the subscription row is still resolved/created
    so a first metered call always has a balance to read.

    The deduction is part of the caller's transaction: commit it before a
    long model call (and refund_credits if that fails), or the row stays
    locked — and the user's other paid requests wait — until it ends.
    """
    sub = await resolve_subscription(db, user_id, email)
    cost = CREDIT_COSTS.get(action, 0)
    if _exempt(action, cost, email):
        return sub

    taken = (
        await db.execute(
            update(Subscription)
            .where(
                Subscription.user_id == user_id,
                Subscription.status == "active",
                Subscription.credits_remaining >= cost,
            )
            .values(credits_remaining=Subscription.credits_remaining - cost)
            .returning(Subscription.id)
            .execution_options(synchronize_session=False)
        )
    ).first()
    sub = await _load(db, user_id)
    if taken is None:
        if sub.status == PAUSED:
            raise HTTPException(status_code=402, detail=PAUSED_DETAIL)
        if sub.status != "active":
            raise HTTPException(status_code=402, detail="Your subscription is not active.")
        raise _out_of_credits(action, cost, sub.credits_remaining)
    return sub


async def refund_credits(db: AsyncSession, user_id, action: str, email: str | None = None) -> None:
    """Give back `action`'s cost when spend_credits charged it but nothing was
    delivered — the model call failed, or (for work that may be free) no
    model ran after all. One atomic UPDATE, so it can't erase a spend
    happening at the same moment. Capped at credits_allotment so repeated
    refunds can't drift a balance above the plan's actual grant. No-op for
    an UNLIMITED_CREDIT_EMAILS account — nothing was deducted to give back.

    Every refund means the action delivered nothing, so the run it was for
    counts as failed in Admin's Analytics (whoever the account is)."""
    from app.core.usage import mark_run_failed

    await mark_run_failed(action)
    cost = CREDIT_COSTS.get(action, 0)
    if _exempt(action, cost, email):
        return
    await db.execute(
        update(Subscription)
        .where(Subscription.user_id == user_id)
        .values(
            credits_remaining=func.least(
                Subscription.credits_remaining + cost, Subscription.credits_allotment
            )
        )
        .execution_options(synchronize_session=False)
    )


POLISH_SURCHARGE_MAX = 5
POLISH_POINTS_PER_CREDIT = 4


def polish_surcharge(points_below_target: int) -> int:
    """Credits the fluency polish costs for *points_below_target* points.

    Pure arithmetic, no I/O — the caller already knows how far a draft sits
    below its fluency target before it decides whether to spend anything.
    One credit buys POLISH_POINTS_PER_CREDIT points of polish, rounded up so
    a partial point still costs a whole credit, and the total is capped at
    POLISH_SURCHARGE_MAX so a very rough draft can't run away to an
    unbounded bill."""
    if points_below_target <= 0:
        return 0
    return min(POLISH_SURCHARGE_MAX, math.ceil(points_below_target / POLISH_POINTS_PER_CREDIT))


# No new CREDIT_COSTS key for the polish surcharge. ENFORCED_ACTIONS is
# `set(CREDIT_COSTS)` (above), so adding one would make the polish an
# action in its own right — independently spendable, with its own 402
# message and its own row in Admin's Analytics. It isn't: it's more of
# whichever action already paid the base cost. Callers pass the base
# action's own name ("tailor" or "rewrite_bullet", both already priced),
# so `_exempt` still says no and the surcharge is charged exactly like the
# rest of that action's cost.
async def spend_extra_credits(db: AsyncSession, user_id, amount: int, action: str,
                              email: str | None = None) -> bool:
    """Take *amount* MORE credits for an action already charged its base cost.

    For add-on work a caller decides to do only sometimes (the fluency
    polish, priced by how far short a draft fell) — spend_credits already
    ran for the base action, so the subscription row exists. True if the
    extra was taken; False if the balance couldn't cover it — this never
    raises 402, because the add-on is optional: a caller that gets False
    just skips the extra work and ships the base result it already paid for.

    Deliberately does NOT call resolve_subscription. The base spend already
    created the row (or this call has no business running before it did),
    and an optional add-on must never have the side effect of creating a
    subscription on its own. If somehow there's no row, the UPDATE below
    matches nothing, `taken` is None, and this returns False — safe by
    construction, no separate check needed.

    Same atomic single-UPDATE shape as spend_credits, for the same reason:
    only one caller's UPDATE can win the row lock, so two simultaneous
    extras can't both take credits that aren't there.
    """
    if amount <= 0:
        return True
    if _exempt(action, amount, email):
        return True

    taken = (
        await db.execute(
            update(Subscription)
            .where(
                Subscription.user_id == user_id,
                Subscription.status == "active",
                Subscription.credits_remaining >= amount,
            )
            .values(credits_remaining=Subscription.credits_remaining - amount)
            .returning(Subscription.id)
            .execution_options(synchronize_session=False)
        )
    ).first()
    return taken is not None


async def refund_extra_credits(db: AsyncSession, user_id, amount: int, action: str,
                               email: str | None = None) -> None:
    """Give back a surcharge when the work it bought later failed.

    Mirrors refund_credits's cap at credits_allotment, for the same reason:
    repeated refunds (retries, races) can't drift a balance above the
    plan's actual grant.

    Deliberately does NOT call mark_run_failed. The caller's own
    refund_credits for the base action already called it, and mark_run_failed
    pops its run id — a second call here would be a no-op at best. This
    surcharge never opened its own record_ai_usage block (it rides on the
    base action's), so it has no ai_runs row of its own to flip to failed.
    """
    if amount <= 0:
        return
    if _is_unlimited_credit_email(email):
        return
    await db.execute(
        update(Subscription)
        .where(Subscription.user_id == user_id)
        .values(
            credits_remaining=func.least(
                Subscription.credits_remaining + amount, Subscription.credits_allotment
            )
        )
        .execution_options(synchronize_session=False)
    )


def subscription_public(sub: Subscription) -> dict:
    """Shape returned by GET /me/subscription."""
    return {
        "plan": sub.plan,
        "status": sub.status,
        "credits_remaining": sub.credits_remaining,
        "credits_allotment": sub.credits_allotment,
        "current_period_end": (
            sub.current_period_end.isoformat() if sub.current_period_end else None
        ),
        # Refills by itself only when set by hand; a paid period ends.
        "renews": sub.current_period_end is not None and sub.provider != "razorpay",
        "paid": sub.provider == "razorpay" and sub.current_period_end is not None,
        "costs": CREDIT_COSTS,
    }
