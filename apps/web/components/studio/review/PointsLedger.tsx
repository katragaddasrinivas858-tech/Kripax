"use client";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowCounterClockwise,
  ArrowsClockwise,
  CaretRight,
  Checks,
  Hash,
  PencilSimple,
  Sparkle,
  WarningCircle,
  X,
} from "@phosphor-icons/react";
import type { ResumeContent } from "@career-copilot/types";
import type { AtsFix, BulletRationale, PointTarget, RevertedBullet } from "@/lib/api-client";
import type { BulletChange } from "@/stores/tailoring-store";
import { classifyChange } from "@/lib/point-kind";
import { coveredItems, IMPACT_LABEL, impactTiers, shortLabel, strongestFirst, type Impact } from "@/lib/point-impact";
import { FOCUS_RING, PRESS } from "@/lib/focus";
import { BulletDiff } from "./BulletDiff";

type Decision = "accept" | "reject";
type Filter = "all" | "reworded" | "adds_terms" | "ai" | "unchanged";
type Provenance = "reworded" | "adds_terms" | "ai" | "profile" | "unchanged";
/** What a point's card is waiting on: a Rewrite, a Humanize, or fitting
 * the candidate's own number in. */
export type PointBusy = "rewrite" | "humanize" | "number" | null;

/** The quiet, informational copy for one point's fluency note: `outcome`
 * drives presentation (the Sparkle icon on "reached_target"), `note` is the
 * sentence to show. */
export type FluencyNote = { outcome: string; note: string };

/** The question for a point that carries no number yet, or undefined. Asked
 * on the card so the figure comes from the candidate — never assumed. */
export function numberQuestion(
  text: string,
  questions: Readonly<Record<string, string>> | undefined,
  key: string,
): string | undefined {
  const q = questions?.[key]?.trim();
  return q && !/\d/.test(text) ? q : undefined;
}

/** The candidate's own headline rewritten for the post without a new claim:
 * the same job in the post's words, side terms the résumé already shows. The
 * API marks it grounded and starts it on; every other headline fix (another
 * job, a term the résumé lacks) is a new claim. */
export function isHeadlineRename(f: AtsFix): boolean {
  return f.type === "headline" && f.grounded;
}

/** Auto-select: every point built on the user's own bullets, a renamed
 * headline, and every AI-written point the user has confirmed ("I have
 * actually done this"). An unconfirmed one is left off — it needs the
 * user's word, not a click. */
export function autoSelectDecisions(
  changes: BulletChange[],
  /** Rewrites the fact-lock flagged. Like AI-written points, each needs its
   * own yes: a bulk click must not switch on a number nobody checked. */
  flagged: ReadonlySet<string> = new Set(),
  /** Each rewrite's points as its badge shows them. One worth less than
   * nothing (it drops a keyword from the job) is never switched on in bulk —
   * a button that lowers the score isn't an "auto-select". */
  points: Readonly<Record<string, number | undefined>> = {},
  /** Every AI fix: a headline rename is switched on, and so is any the user
   * confirmed in `vouched`. */
  fixes: AtsFix[] = [],
  /** AI fixes the user confirmed, by fix id. */
  vouched: Readonly<Record<string, boolean>> = {},
): Record<string, Decision> {
  return {
    ...Object.fromEntries(
      changes
        .filter((c) => !flagged.has(c.key) && (points[c.key] ?? 0) >= 0)
        .map((c) => [c.key, "accept" as const]),
    ),
    ...Object.fromEntries(
      fixes.filter((f) => isHeadlineRename(f) || vouched[f.id]).map((f) => [`fix:${f.id}`, "accept" as const]),
    ),
  };
}

/** AI-written points still waiting for "I have actually done this" — the
 * ones Auto-select leaves off. A headline rename needs no confirmation. */
export function unconfirmedAi(fixes: AtsFix[], vouched: Readonly<Record<string, boolean>>): AtsFix[] {
  return fixes.filter((f) => !isHeadlineRename(f) && !vouched[f.id]);
}

/** Each rewrite's points as its badge shows them: the live re-score's value,
 * else the one the tailoring run measured. */
export function pointsByChange(
  rationale: Readonly<Record<string, { score_delta?: number }>>,
  live: Readonly<Record<string, number>> | undefined,
): Record<string, number | undefined> {
  const out: Record<string, number | undefined> = {};
  for (const [key, r] of Object.entries(rationale ?? {})) out[key] = r?.score_delta;
  return { ...out, ...(live ?? {}) };
}

/** Clear all: every point off, AI-written and the profile's Miscellaneous
 * points included, and the summary back to the user's own (or none). With
 * all of it off, Apply gives back the résumé as it was. The summary written
 * for the job used to stay on, so "everything off" still added a summary —
 * the résumé came out longer, not shorter. */
export function clearDecisions(
  changes: BulletChange[],
  aiFixes: AtsFix[],
  miscIds: string[] = [],
): Record<string, Decision> {
  return {
    summary: "reject",
    ...Object.fromEntries(changes.map((c) => [c.key, "reject" as const])),
    ...Object.fromEntries(aiFixes.map((f) => [`fix:${f.id}`, "reject" as const])),
    ...Object.fromEntries(miscIds.map((id) => [`misc:${id}`, "reject" as const])),
  };
}

export function countPointsOn(
  changes: BulletChange[],
  aiFixes: AtsFix[],
  decisions: Record<string, string>,
): number {
  return (
    changes.filter((c) => decisions[c.key] !== "reject").length +
    aiFixes.filter((f) => decisions[`fix:${f.id}`] === "accept").length
  );
}

/**
 * Every point tailoring produced, sorted by where it came from — the review's
 * one real question is "is this still true of me?", and the answer differs by
 * provenance:
 *
 *   Reworded       your facts, new words              → start on
 *   Adds a JD term your bullet + a term you never used → start off
 *   Written by AI  not in your résumé at all          → off until you
 *                                                       confirm you did it
 *
 * Within a group the strongest points come first — by what the job weighs
 * the items they target (lib/point-impact) — in an order set by the run:
 * selecting a point never moves it or any other. Each card names its job
 * items with their importance and an impact level; an item another kept
 * point already covers is struck through. One that is on is lifted by its
 * shadow, one that is off sits flat and faded.
 */
export function PointsLedger({
  changes,
  decisions,
  rationale,
  original,
  jdTerms = [],
  skills = [],
  aiFixes,
  roles,
  fixExperienceIndex,
  liveDeltas,
  liveBulletDeltas,
  unchanged = [],
  targets = {},
  vouched: vouchedProp = {},
  onVouch,
  showAiRequest = 0,
  onAutoSelect,
  reverted = [],
  busy,
  rewriteErrors,
  revertedReasons,
  fluencyNotes,
  polish,
  questions,
  fixBusy,
  fixErrors,
  fixFlags,
  miscIds = [],
  bulkActionsClassName = "",
  onDecide,
  onBulk,
  onFixDecide,
  onFixRole,
  onRewrite,
  onEdit,
  onAddNumber,
  onFixAddNumber,
}: {
  changes: BulletChange[];
  /** bulletDecisions: rewrites by change key, AI fixes under `fix:${id}`. */
  decisions: Record<string, Decision>;
  rationale: Record<string, BulletRationale>;
  original: ResumeContent;
  /** Every phrase the JD is scored on — see classifyChange. */
  jdTerms?: string[];
  /** The skills the résumé will list with the current picks. */
  skills?: string[];
  /** The AI-written fixes: new bullets and the headline. */
  aiFixes: AtsFix[];
  /** "Title · Company" per experience entry, for placing a new bullet. */
  roles: string[];
  fixExperienceIndex: Record<string, number>;
  /** What each fix is worth GIVEN what is currently selected, by fix id.
   * AtsFix.score_delta is measured once at pipeline time against a single
   * hypothetical — every rewrite on, no fixes — so it is wrong as soon as the
   * user changes anything. Absent until the first live score lands, and the
   * pipeline value stands in until then. */
  liveDeltas?: Record<string, number>;
  /** The same for each rewritten bullet, by review key. The pipeline measures
   * a rewrite as a leave-one-out from the all-accepted state, so with other
   * rewrites off it understates what this one is worth. */
  liveBulletDeltas?: Record<string, number>;
  /** Bullets tailoring left as written (deriveUnchangedBullets): shown under
   * "Not changed" so the whole résumé is in view. Nothing to decide. */
  unchanged?: BulletChange[];
  /** The JD items each point targets, from the re-score: rewrites by review
   * key, AI fixes as "fix:<id>". Empty until the first re-score lands. */
  targets?: Record<string, PointTarget[]>;
  /** AI fixes the user confirmed, by fix id (the store's vouchedFixes). */
  vouched?: Record<string, boolean>;
  onVouch?: (fixId: string, yes: boolean) => void;
  /** Bumped to bring the unconfirmed AI-written points into view. */
  showAiRequest?: number;
  /** Auto-select, owned by the caller (it asks about unconfirmed AI-written
   * points first — AutoSelectDialog). Without it the toolbar selects here. */
  onAutoSelect?: () => void;
  /** Rewrites the fact-lock flagged during tailoring (a number the original
   * lacks, an invented ending…). Kept, started unticked, and shown with the
   * reasons so the candidate decides. Stored under its old name. */
  reverted?: RevertedBullet[];
  busy?: Record<string, PointBusy>;
  /** Why an inline Rewrite/Humanize failed, by change key. */
  rewriteErrors?: Record<string, string>;
  /** Fact-lock flags from an inline Rewrite/Humanize, by change key. */
  revertedReasons?: Record<string, string[]>;
  /** This run's fluency-polish note per point, by review key (see
   * fluencyNoteFor) - a different concern from revertedReasons above, and
   * shown alongside it, never in place of it. */
  fluencyNotes?: Record<string, FluencyNote>;
  /** What the run's fluency polish cost, from the session's fluency_grades
   * envelope. Undefined (pre-feature sessions) and `needed === 0` both
   * render nothing. `author_band`/`resume_target`/`mode` are absent on
   * sessions tailored before the match/lift split shipped. */
  polish?: {
    needed: number;
    credits_charged: number;
    skipped: string;
    author_band?: number | null;
    resume_target?: number;
    mode?: string;
  };
  /** A question asking for the real figure, by review key (rewrites) or
   * `fix:${id}` (AI-written points) — the run's quantify prompts. */
  questions?: Record<string, string>;
  /** An AI-written point waiting on "Add to point", by fix id. */
  fixBusy?: Record<string, boolean>;
  /** Why fitting a number into an AI-written point failed, by fix id. */
  fixErrors?: Record<string, string>;
  /** Fact-lock flags from fitting a number into an AI-written point. */
  fixFlags?: Record<string, string[]>;
  /** The profile's Miscellaneous points shown beside the ledger, so its
   * "Clear all" turns them off too. */
  miscIds?: string[];
  /** e.g. "lg:hidden" when a rail elsewhere carries the same actions. */
  bulkActionsClassName?: string;
  onDecide: (key: string, d: Decision) => void;
  /** Many decisions in one update (and one re-score). */
  onBulk: (decisions: Record<string, Decision>) => void;
  onFixDecide: (id: string, d: Decision) => void;
  onFixRole: (id: string, experienceIndex: number) => void;
  onRewrite: (change: BulletChange, mode: "rewrite" | "humanize") => void;
  onEdit: (change: BulletChange, text: string) => void;
  /** Fit the candidate's own figure into a rewrite (a credit). */
  onAddNumber?: (change: BulletChange, figure: string, question: string) => void;
  /** The same for an AI-written point. */
  onFixAddNumber?: (fix: AtsFix, figure: string, question: string) => void;
}) {
  const [filter, setFilter] = useState<Filter>("all");
  // Held here as well as by the caller (the store's vouchedFixes): a card
  // unmounts when its group is filtered out, and its confirmation must not
  // vanish with it.
  const [localVouched, setLocalVouched] = useState<Record<string, boolean>>({});
  const vouched = { ...localVouched, ...vouchedProp };
  const aiGroupRef = useRef<HTMLDivElement>(null);
  // "N AI-written points need your confirmation" (here or in the rail).
  useEffect(() => {
    if (!showAiRequest) return;
    setFilter("ai");
    requestAnimationFrame(() => aiGroupRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }));
  }, [showAiRequest]);

  const { reworded, addsTerms } = useMemo(() => {
    const pts = (c: BulletChange) => rationale[c.key]?.score_delta ?? 0;
    const reworded: BulletChange[] = [];
    const addsTerms: { change: BulletChange; newTerms: string[] }[] = [];
    for (const change of changes) {
      const { kind, newTerms } = classifyChange(change, rationale[change.key], original, jdTerms);
      if (kind === "reworded") reworded.push(change);
      else addsTerms.push({ change, newTerms });
    }
    // The run's own order until its job items are known, then strongest
    // first; both fixed for the run.
    reworded.sort((a, b) => pts(b) - pts(a));
    addsTerms.sort((a, b) => pts(b.change) - pts(a.change));
    return {
      reworded: strongestFirst(reworded, (c) => c.key, targets),
      addsTerms: strongestFirst(addsTerms, (a) => a.change.key, targets),
    };
  }, [changes, rationale, original, jdTerms, targets]);

  const renames = useMemo(() => aiFixes.filter(isHeadlineRename), [aiFixes]);
  const sortedAi = useMemo(
    () =>
      strongestFirst(
        aiFixes.filter((f) => !isHeadlineRename(f)).sort((a, b) => b.score_delta - a.score_delta),
        (f) => `fix:${f.id}`,
        targets,
      ),
    [aiFixes, targets],
  );
  const impact = useMemo(() => impactTiers(targets), [targets]);

  const total = reworded.length + addsTerms.length + aiFixes.length;
  if (total === 0) {
    return (
      <div className="flex flex-col gap-md">
        <div className="rounded-3xl border border-dashed border-outline-variant/50 p-xl text-center">
          <p className="text-body-md text-on-surface-variant">
            No bullets were rewritten. That is not a verdict on fit - the score says how
            well you match; the skills below are how to raise it.
          </p>
        </div>
      </div>
    );
  }

  const tabs: { id: Filter; label: string; count: number }[] = [
    { id: "all", label: "All", count: total },
    { id: "reworded", label: "Reworded", count: reworded.length + renames.length },
    { id: "adds_terms", label: "Adds JD terms", count: addsTerms.length },
    { id: "ai", label: "Written by AI", count: sortedAi.length },
    { id: "unchanged", label: "Not changed", count: unchanged.length },
  ];
  const show = (f: Filter) => filter === "all" || filter === f;
  const onCount = countPointsOn(changes, aiFixes, decisions);
  const isVouched = (f: AtsFix) => vouched[f.id] ?? decisions[`fix:${f.id}`] === "accept";
  const waiting = sortedAi.filter((f) => !isVouched(f)).length;
  // Every point in the order shown, for "already covered by".
  const order = [
    ...renames.map((f) => `fix:${f.id}`),
    ...reworded.map((c) => c.key),
    ...addsTerms.map((a) => a.change.key),
    ...sortedAi.map((f) => `fix:${f.id}`),
  ];
  const isOn = (key: string) => (key.startsWith("fix:") ? decisions[key] === "accept" : decisions[key] !== "reject");
  const covered = coveredItems(order, targets, isOn);
  const textOf: Record<string, string> = Object.fromEntries([
    ...changes.map((c) => [c.key, c.tailored]),
    ...aiFixes.map((f) => [`fix:${f.id}`, f.text]),
  ]);
  const chipsFor = (key: string, newTerms: string[] = []) => (
    <TargetChips
      targets={targets[key] ?? []}
      newTerms={newTerms}
      coveredBy={Object.fromEntries(
        Object.entries(covered[key] ?? {}).map(([item, by]) => [item, shortLabel(textOf[by] ?? "")]),
      )}
    />
  );
  const modeLine = polish ? polishModeLine(polish.mode, polish.author_band) : null;
  // The pipeline's flags, by review key; an inline Rewrite's own flags win.
  const flags: Record<string, string[]> = Object.fromEntries(reverted.map((r) => [r.bullet_id, r.reasons]));
  const flaggedKeys = new Set(
    changes.map((c) => c.key).filter((k) => (revertedReasons?.[k] ?? flags[k] ?? []).length > 0),
  );

  const cardFor = (change: BulletChange, provenance: Provenance, newTerms?: string[]) => (
    <ChangeCard
      key={change.key}
      change={change}
      provenance={provenance}
      newTerms={newTerms}
      inSkills={newTerms?.filter((t) => skills.some((s) => s.trim().toLowerCase() === t.trim().toLowerCase()))}
      impact={impact[change.key]}
      lowers={(liveBulletDeltas?.[change.key] ?? 0) < 0}
      chips={chipsFor(change.key, newTerms)}
      // Same rule as buildMergedContent: a rewrite with no decision yet is
      // applied, so it must show as on (runTailoring seeds every key).
      on={decisions[change.key] !== "reject"}
      busy={busy?.[change.key] ?? null}
      error={rewriteErrors?.[change.key]}
      flags={revertedReasons?.[change.key] ?? flags[change.key]}
      fluencyNote={fluencyNotes?.[change.key]}
      onToggle={(on) => onDecide(change.key, on ? "accept" : "reject")}
      onRewrite={(m) => onRewrite(change, m)}
      onEdit={(t) => onEdit(change, t)}
      question={onAddNumber ? numberQuestion(change.tailored, questions, change.key) : undefined}
      onAddNumber={(figure, q) => onAddNumber?.(change, figure, q)}
    />
  );

  return (
    <section aria-label="Tailored points" className="flex flex-col gap-lg">
      <div className="flex flex-col gap-sm rounded-2xl border border-outline-variant/30 bg-surface-container-low p-xs sm:flex-row sm:items-center sm:justify-between">
        <div role="group" aria-label="Show" className="-mx-xs flex gap-1 overflow-x-auto px-xs [scrollbar-width:none] sm:flex-wrap">
          {tabs.map((t) => (
            <button
              key={t.id}
              type="button"
              aria-pressed={filter === t.id}
              disabled={t.id !== "all" && t.count === 0}
              onClick={() => setFilter(t.id)}
              className={`shrink-0 whitespace-nowrap rounded-xl px-md py-xs text-label-sm disabled:cursor-not-allowed disabled:opacity-40 ${PRESS} ${FOCUS_RING} ${
                filter === t.id
                  ? "bg-surface-container-lowest font-semibold text-on-surface shadow-sm"
                  : "text-on-surface-variant hover:bg-surface-container hover:text-on-surface"
              }`}
            >
              {t.label}{" "}
              <span className={`tabular ${filter === t.id ? "text-primary" : "opacity-70"}`}>{t.count}</span>
            </button>
          ))}
        </div>
        <div className={`flex items-center gap-xs px-xs ${bulkActionsClassName}`}>
          <span className="tabular text-caption text-on-surface-variant">
            {onCount} of {total} on
          </span>
          <button
            type="button"
            onClick={() =>
              onAutoSelect
                ? onAutoSelect()
                : onBulk(
                    autoSelectDecisions(
                      changes, flaggedKeys, pointsByChange(rationale, liveBulletDeltas), aiFixes,
                      Object.fromEntries(aiFixes.map((f) => [f.id, isVouched(f)])),
                    ),
                  )
            }
            title={AUTO_SELECT_TITLE}
            className={`flex items-center gap-1 rounded-xl bg-primary px-md py-xs text-label-sm font-semibold text-on-primary active:brightness-90 ${PRESS} ${FOCUS_RING}`}
          >
            <Checks size={14} weight="bold" /> Auto-select
          </button>
          <button
            type="button"
            onClick={() => onBulk(clearDecisions(changes, aiFixes, miscIds))}
            className={`flex items-center gap-1 rounded-xl px-md py-xs text-label-sm text-on-surface-variant hover:bg-surface-container hover:text-on-surface active:bg-surface-container-high ${PRESS} ${FOCUS_RING}`}
          >
            <X size={14} /> Clear all
          </button>
        </div>
      </div>

      {polish && polish.needed > 0 && (
        <p
          data-testid="fluency-polish-summary"
          className="rounded-xl bg-surface-container px-sm py-xs text-caption text-on-surface-variant"
        >
          {polish.skipped === "insufficient_credits"
            ? polishSkippedLine(polish.needed)
            : polishedLine(polish.needed, polish.credits_charged)}
        </p>
      )}

      {polish && polish.needed > 0 && modeLine && (
        <p
          data-testid="fluency-polish-mode"
          className="rounded-xl bg-surface-container px-sm py-xs text-caption text-on-surface-variant"
        >
          {modeLine}
        </p>
      )}

      {waiting > 0 && (
        <button
          type="button"
          data-testid="ai-confirm-needed"
          onClick={() => {
            setFilter("ai");
            requestAnimationFrame(() => aiGroupRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }));
          }}
          className={`flex items-center gap-xs self-start rounded-xl px-sm py-xs text-label-sm text-on-surface-variant hover:bg-surface-container hover:text-on-surface ${PRESS} ${FOCUS_RING}`}
        >
          <WarningCircle size={14} className="text-tertiary" />
          {confirmLine(waiting)}
          <CaretRight size={12} />
        </button>
      )}

      {show("reworded") && reworded.length + renames.length > 0 && (
        <Group title="Reworded from your résumé" hint="Same facts, new words - safe to accept">
          {renames.map((fix) => (
            <HeadlineRenameCard
              key={fix.id}
              fix={fix}
              was={original.headline ?? ""}
              impact={impact[`fix:${fix.id}`]}
              lowers={(liveDeltas?.[fix.id] ?? 0) < 0}
              chips={chipsFor(`fix:${fix.id}`)}
              on={decisions[`fix:${fix.id}`] === "accept"}
              onToggle={(on) => onFixDecide(fix.id, on ? "accept" : "reject")}
            />
          ))}
          {reworded.map((c) => cardFor(c, "reworded"))}
        </Group>
      )}

      {show("adds_terms") && addsTerms.length > 0 && (
        <Group
          title="Adds a job-description term"
          hint="Your work, plus a term your résumé never uses - turn on only if it is true"
        >
          {addsTerms.map(({ change, newTerms }) => cardFor(change, "adds_terms", newTerms))}
        </Group>
      )}

      {show("ai") && sortedAi.length > 0 && (
        <div ref={aiGroupRef} className="scroll-mt-lg">
        <Group
          title="Written by AI - not in your résumé"
          hint="Add only what you have actually done; you will be asked about it"
        >
          {sortedAi.map((fix) => (
            <AiCard
              key={fix.id}
              fix={fix}
              impact={impact[`fix:${fix.id}`]}
              chips={chipsFor(`fix:${fix.id}`)}
              roles={roles}
              role={fixExperienceIndex[fix.id] ?? fix.experience_index ?? 0}
              on={decisions[`fix:${fix.id}`] === "accept"}
              vouched={isVouched(fix)}
              onVouch={(yes) => {
                setLocalVouched((v) => ({ ...v, [fix.id]: yes }));
                onVouch?.(fix.id, yes);
                // Confirming is the decision to add it; withdrawing the
                // confirmation withdraws the claim.
                onFixDecide(fix.id, yes ? "accept" : "reject");
              }}
              onToggle={(on) => onFixDecide(fix.id, on ? "accept" : "reject")}
              onRole={(i) => onFixRole(fix.id, i)}
              question={
                onFixAddNumber && fix.type === "bullet"
                  ? numberQuestion(fix.text, questions, `fix:${fix.id}`)
                  : undefined
              }
              busy={!!fixBusy?.[fix.id]}
              error={fixErrors?.[fix.id]}
              flags={fixFlags?.[fix.id]}
              onAddNumber={(figure, q) => onFixAddNumber?.(fix, figure, q)}
            />
          ))}
        </Group>
        </div>
      )}

      {show("unchanged") && unchanged.length > 0 && (
        <Group title="Not changed" hint="Kept exactly as you wrote them - nothing to decide">
          {unchanged.map((b) => (
            <UnchangedCard key={b.key} bullet={b} onEdit={(t) => onEdit(b, t)} />
          ))}
        </Group>
      )}

    </section>
  );
}

export function Group({ title, hint, children }: { title: string; hint: string; children: React.ReactNode }) {
  return (
    <section aria-label={title} className="flex flex-col gap-md">
      <header className="flex flex-wrap items-baseline justify-between gap-x-md gap-y-xs px-xs">
        <h3 className="text-label-md font-semibold text-on-surface">{title}</h3>
        <p className="text-caption text-on-surface-variant">{hint}</p>
      </header>
      <ul className="flex flex-col gap-md">{children}</ul>
    </section>
  );
}

const PROVENANCE: Record<Provenance, { label: string; dot: string; bar: string }> = {
  reworded: { label: "Reworded", dot: "bg-success", bar: "bg-success" },
  adds_terms: {
    label: "Adds JD term",
    dot: "bg-tertiary",
    // Dotted: a solid line broken where something new was put in.
    bar: "bg-[repeating-linear-gradient(to_bottom,var(--color-tertiary)_0_4px,transparent_4px_8px)]",
  },
  ai: { label: "Written by AI", dot: "bg-outline", bar: "" },
  profile: { label: "From your profile", dot: "bg-secondary", bar: "bg-secondary" },
  unchanged: { label: "Not changed", dot: "bg-outline-variant", bar: "" },
};

export const AUTO_SELECT_TITLE =
  "Turns on every point built on your own bullets, then the skills your résumé backs, biggest gain first. AI-written points need your confirmation; other skills wait for your tick.";

/** "1 AI-written point needs your confirmation" / "3 … points need …". */
export function confirmLine(n: number): string {
  return n === 1
    ? "1 AI-written point needs your confirmation"
    : `${n} AI-written points need your confirmation`;
}

/** The billing receipt for the run's fluency polish: what it raised and
 * what it cost. Shown only when `needed > 0` (PointsLedger). */
export function polishedLine(needed: number, creditsCharged: number): string {
  const points = needed === 1 ? "1 point" : `${needed} points`;
  const credits = creditsCharged === 1 ? "1 credit" : `${creditsCharged} credits`;
  return `Polished ${points} for better English (+${credits}).`;
}

/** The same receipt when the polish was priced out — nothing was charged,
 * so the points below-target stay as the pipeline first wrote them. */
export function polishSkippedLine(needed: number): string {
  return needed === 1
    ? "1 point could read better - not enough credits to polish it."
    : `${needed} points could read better - not enough credits to polish them.`;
}

/** What the run's polish target means for this résumé: every point was
 * matched to the candidate's own English level, or raised to a fixed floor
 * because that level was below it (or never judged). `undefined` mode
 * (pre-this-change sessions) renders nothing - the caller shows no line.
 * A missing `authorBand` is never printed as a band of 0 - that would claim
 * a judgement the grader never made. */
export function polishModeLine(
  mode: string | undefined,
  authorBand: number | null | undefined,
): string | null {
  const band = typeof authorBand === "number" ? authorBand : null;
  if (mode === "match" && band !== null) {
    return `Matched to your own English (band ${band.toFixed(1)} of 5).`;
  }
  if (mode === "lift") {
    return band !== null
      ? `Your résumé graded ${band.toFixed(1)} of 5 - every point was raised to 3.5.`
      : "Every point was raised to a minimum standard of English.";
  }
  return null;
}

/** Why a shortfall remains, named from the uplift model's own structural
 * read — never invented, never a generic "try again". "" (the model made
 * no change and gave no reason) falls back to a plain readability note. */
const SHORTFALL_REASON_LABEL: Record<string, string> = {
  no_object: "it doesn't say what the work was on",
  no_scope: "it doesn't say the scope",
  no_outcome: "it doesn't say the outcome",
  no_method: "it doesn't say how it was done",
  fragment: "it reads as a sentence fragment",
  insufficient_detail: "it needs more detail to read well",
};

/** The quiet per-point fluency note (b): a win named ("Polished for
 * fluency.") so the bill above reads as earned, or a neutral line naming
 * what still falls short. `undefined` for every outcome that needs no
 * comment - already at target, no room to chase, never graded, or reverted
 * for losing a keyword (see PointGrade.outcome). */
export function fluencyNoteFor(
  grade: { outcome: string; shortfall_reason: string } | undefined,
): FluencyNote | undefined {
  if (!grade) return undefined;
  if (grade.outcome === "reached_target") {
    return { outcome: grade.outcome, note: "Polished for fluency." };
  }
  if (grade.outcome === "shortfall") {
    const reason = SHORTFALL_REASON_LABEL[grade.shortfall_reason];
    return {
      outcome: grade.outcome,
      note: reason ? `Still reads below target - ${reason}.` : "Still reads below target for English fluency.",
    };
  }
  if (grade.outcome === "uplift_unaffordable") {
    return {
      outcome: grade.outcome,
      note: "This point could read better, but there weren't enough credits to polish it.",
    };
  }
  return undefined;
}

const IMPACT_HINT =
  "How much the job weighs what this point shows. Every point you keep raises the JD match score; a higher-impact point raises it more.";

/** ●●● / ●●○ / ●○○ — the point's impact (lib/point-impact). */
export function ImpactDots({ impact }: { impact: Impact }) {
  return (
    <span
      data-testid="impact"
      data-impact={impact}
      title={IMPACT_HINT}
      className="flex shrink-0 items-center gap-1 rounded-full bg-primary/10 px-sm py-0.5 text-caption font-medium text-primary"
    >
      <span aria-hidden className="flex gap-0.5">
        {[1, 2, 3].map((i) => (
          <span key={i} className={`h-1.5 w-1.5 rounded-full ${i <= impact ? "bg-primary" : "bg-primary/25"}`} />
        ))}
      </span>
      {/* "High impact" on a laptop; "High" on a phone, where the card's
          header also holds the switch. */}
      {IMPACT_LABEL[impact].split(" ")[0]}
      <span className="hidden sm:inline">{" impact"}</span>
    </span>
  );
}

const IMPORTANCE_LABEL: Record<PointTarget["importance"], string> = { high: "High", medium: "Medium", low: "Low" };
const IMPORTANCE_TONE: Record<PointTarget["importance"], string> = {
  high: "bg-primary/10 text-primary",
  medium: "bg-surface-container text-on-surface",
  low: "bg-surface-container text-on-surface-variant",
};

/** The job items a point targets, each with its importance to the job. One
 * another kept point already covers is struck through, naming that point:
 * this one then adds only extra evidence for it. A term the résumé never
 * used before reads "adds: …". */
export function TargetChips({
  targets,
  newTerms = [],
  coveredBy = {},
}: {
  targets: readonly PointTarget[];
  newTerms?: string[];
  /** Item key → the covering point's short text. */
  coveredBy?: Record<string, string>;
}) {
  const fresh = new Set(newTerms.map((t) => t.trim().toLowerCase()));
  const shown = new Set(targets.map((t) => t.term.trim().toLowerCase()));
  const extra = newTerms.filter((t) => !shown.has(t.trim().toLowerCase()));
  if (targets.length === 0 && extra.length === 0) return null;
  return (
    <div role="group" aria-label="Job items this point shows" className="flex flex-wrap gap-xs">
      {targets.map((t) => {
        const by = coveredBy[t.key];
        const isNew = fresh.has(t.term.trim().toLowerCase());
        return (
          <span
            key={t.key}
            data-testid="target-chip"
            data-covered={by ? "true" : undefined}
            title={by ? `Already covered by “${by}”` : `${IMPORTANCE_LABEL[t.importance]} importance to this job`}
            className={`flex items-center gap-1 rounded-md px-sm py-0.5 text-caption ${
              by ? "bg-surface-container text-on-surface-variant" : isNew ? "bg-tertiary-container text-on-tertiary-container" : IMPORTANCE_TONE[t.importance]
            }`}
          >
            <span className={`font-medium ${by ? "line-through" : ""}`}>{isNew ? `adds: ${t.term}` : t.term}</span>
            <span className="opacity-70">· {IMPORTANCE_LABEL[t.importance]}</span>
            {by && <span className="sr-only">(already covered by “{by}”)</span>}
          </span>
        );
      })}
      {extra.map((t) => (
        <span
          key={`new-${t}`}
          className="rounded-md bg-tertiary-container px-sm py-0.5 text-caption font-medium text-on-tertiary-container"
        >
          adds: {t}
        </span>
      ))}
    </div>
  );
}

/** True for a moment after `on` changes — the card's switch flash. */
function useFlash(on: boolean): boolean {
  const first = useRef(true);
  const [flashing, setFlashing] = useState(false);
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    setFlashing(true);
    const t = setTimeout(() => setFlashing(false), 600);
    return () => clearTimeout(t);
  }, [on]);
  return flashing;
}

/** The card shell: lifted with a primary ring when on, flat and faded when
 * off. `draft` gives the dashed outline of an unconfirmed AI point. */
export function Card({
  on,
  provenance,
  draft = false,
  children,
}: {
  on: boolean;
  provenance: Provenance;
  draft?: boolean;
  children: React.ReactNode;
}) {
  const flashing = useFlash(on);
  const bar = PROVENANCE[provenance].bar;
  return (
    <li
      data-on={on}
      className={`relative overflow-hidden rounded-3xl transition-all duration-200 motion-reduce:transition-none ${
        flashing ? "point-flash" : ""
      } ${
        draft
          ? "border border-dashed border-outline-variant bg-transparent"
          : on
            ? "border border-primary/30 bg-surface-container-lowest shadow-[0_10px_30px_-14px_rgba(27,58,143,0.45)] ring-1 ring-primary/20"
            : "border border-outline-variant/40 bg-surface-container-low/60 shadow-none"
      }`}
    >
      {bar && <span aria-hidden className={`absolute inset-y-0 left-0 w-1.5 ${bar} ${on ? "" : "opacity-40"}`} />}
      <div className={`flex flex-col gap-sm p-md pl-lg transition-opacity sm:p-lg sm:pl-xl ${on || draft ? "" : "opacity-60"}`}>
        {children}
      </div>
    </li>
  );
}

export function CardHeader({
  provenance,
  where,
  impact,
  lowers = false,
  children,
}: {
  provenance: Provenance;
  where?: string;
  /** The point's impact; absent until the first re-score names its items. */
  impact?: Impact;
  /** Keeping it lowers the score: it drops a keyword from the job that the
   * original had. Said in place of the impact. */
  lowers?: boolean;
  children: React.ReactNode;
}) {
  const p = PROVENANCE[provenance];
  return (
    <div className="flex items-start justify-between gap-sm">
      <div className="flex min-w-0 flex-wrap items-center gap-x-sm gap-y-xs">
        <span className="flex shrink-0 items-center gap-1.5 rounded-full bg-surface-container px-sm py-0.5 text-caption font-medium text-on-surface">
          <span aria-hidden className={`h-1.5 w-1.5 rounded-full ${p.dot}`} />
          {p.label}
        </span>
        {where && <span className="truncate text-caption text-on-surface-variant">{where}</span>}
      </div>
      <div className="flex shrink-0 items-center gap-sm">
        {lowers ? (
          // A rewrite can cost score — usually it dropped a keyword from the
          // job that the original had.
          <span
            data-testid="lowers-score"
            title="Keeping this lowers your score - it drops a keyword from the job that your original had."
            className="rounded-full bg-error/10 px-sm py-0.5 text-caption font-semibold text-error"
          >
            Lowers score
          </span>
        ) : (
          impact !== undefined && <ImpactDots impact={impact} />
        )}
        {children}
      </div>
    </div>
  );
}

export function Switch({
  on,
  disabled,
  label,
  onChange,
}: {
  on: boolean;
  disabled?: boolean;
  label: string;
  onChange: (on: boolean) => void;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={on}
      aria-label={label}
      disabled={disabled}
      onClick={() => onChange(!on)}
      className={`relative h-7 w-12 shrink-0 rounded-full transition-colors duration-200 active:scale-95 motion-reduce:transition-none disabled:cursor-not-allowed disabled:opacity-40 ${FOCUS_RING} ${
        on ? "bg-primary hover:bg-primary/90" : "bg-outline-variant hover:bg-outline"
      }`}
    >
      <span
        aria-hidden
        className={`absolute left-1 top-1 flex h-5 w-5 items-center justify-center rounded-full bg-surface-container-lowest shadow transition-transform duration-200 motion-reduce:transition-none ${
          on ? "translate-x-5" : ""
        }`}
      >
        {on && <Checks size={11} weight="bold" className="text-primary" />}
      </span>
    </button>
  );
}

function ChangeCard({
  change,
  provenance,
  newTerms = [],
  inSkills = [],
  impact,
  lowers,
  chips,
  on,
  busy,
  error,
  flags,
  fluencyNote,
  question,
  onToggle,
  onRewrite,
  onEdit,
  onAddNumber,
}: {
  change: BulletChange;
  provenance: Provenance;
  newTerms?: string[];
  /** Of newTerms, the ones the skills list already carries. */
  inSkills?: string[];
  impact?: Impact;
  lowers?: boolean;
  /** Its job items (TargetChips). */
  chips?: React.ReactNode;
  on: boolean;
  busy: PointBusy;
  error?: string;
  /** What the candidate should confirm before keeping this rewrite. A
   * truth-claim the fact-lock raised - never the same concern as
   * fluencyNote below, so both can show on one card. */
  flags?: string[];
  /** This run's fluency-polish note for this point (fluencyNoteFor) -
   * informational only, nothing here needs confirming. */
  fluencyNote?: FluencyNote;
  /** Asks for the real figure when the point carries none. */
  question?: string;
  onToggle: (on: boolean) => void;
  onRewrite: (mode: "rewrite" | "humanize") => void;
  onEdit: (text: string) => void;
  onAddNumber: (figure: string, question: string) => void;
}) {
  const [showWas, setShowWas] = useState(false);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(change.tailored);
  const where = [change.company, change.jobTitle].filter(Boolean).join(" · ");

  function commit() {
    setEditing(false);
    const next = draft.trim();
    if (next && next !== change.tailored) onEdit(next);
  }

  return (
    <Card on={on} provenance={provenance}>
      <CardHeader provenance={provenance} where={where} impact={impact} lowers={lowers}>
        <Switch on={on} label={`Use this rewrite: ${change.tailored}`} onChange={onToggle} />
      </CardHeader>

      {chips}
      {/* The score counts each term once for coverage. When the skills list
          already carries every term this point adds, the point adds only
          its evidence for them, and the card says so. */}
      {newTerms.length > 0 && inSkills.length === newTerms.length && (
        <p className="text-caption text-on-surface-variant">
          {inSkills.join(", ")} {inSkills.length === 1 ? "is" : "are"} already counted from your skills list, so this
          point adds only a little on top.
        </p>
      )}

      {editing ? (
        <textarea
          autoFocus
          aria-label="Edit rewrite"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Escape") setEditing(false);
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) e.currentTarget.blur();
          }}
          rows={3}
          className="w-full resize-none rounded-2xl border border-primary/50 bg-surface px-md py-sm text-body-md leading-relaxed focus:outline-none focus:ring-2 focus:ring-primary/30"
        />
      ) : (
        <p className={`text-body-md leading-relaxed text-on-surface transition-opacity ${busy ? "opacity-50" : ""}`}>
          <NewTermMarks text={change.tailored} original={change.original} terms={newTerms} changeKey={change.key} />
        </p>
      )}

      {showWas && (
        <p className="rounded-2xl bg-surface-container px-md py-sm text-body-sm leading-relaxed text-on-surface-variant">
          <span className="mr-xs text-label-caps">Original</span>
          <BulletDiff
            original={change.original}
            tailored={change.tailored}
            side="removed"
            testId={`bullet-diff-removed-${change.key}`}
          />
        </p>
      )}
      {!on && <KeptOriginalNote text={change.original} />}

      {question && !editing && (
        <NumberAsk
          id={`number-${change.key}`}
          question={question}
          busy={busy === "number"}
          disabled={!!busy}
          onSubmit={(figure) => onAddNumber(figure, question)}
        />
      )}

      {(flags?.length ?? 0) > 0 && (
        <p
          data-testid={`fact-check-${change.key}`}
          className="flex items-start gap-xs rounded-xl bg-tertiary-container/60 px-sm py-xs text-caption text-on-tertiary-container"
        >
          <WarningCircle size={14} weight="fill" className="mt-0.5 shrink-0" />
          <span>
            Check before you keep this - it {flags!.join("; ")}. Only switch it on if that&apos;s true.
          </span>
        </p>
      )}

      {fluencyNote && (
        <p
          data-testid={`fluency-note-${change.key}`}
          className="flex items-start gap-xs rounded-xl bg-surface-container px-sm py-xs text-caption text-on-surface-variant"
        >
          {fluencyNote.outcome === "reached_target" && (
            <Sparkle size={14} weight="fill" className="mt-0.5 shrink-0 text-tertiary" />
          )}
          <span>{fluencyNote.note}</span>
        </p>
      )}

      {error && (
        <p role="alert" className="flex items-center gap-xs rounded-xl bg-error-container px-sm py-xs text-caption text-on-error-container">
          <WarningCircle size={14} weight="fill" /> {error}
        </p>
      )}

      <div className="-ml-xs flex flex-wrap items-center gap-1 border-t border-outline-variant/20 pt-xs">
        <CardAction onClick={() => setShowWas((v) => !v)} pressed={showWas}>
          <CaretRight size={12} className={`transition-transform ${showWas ? "rotate-90" : ""}`} />
          {showWas ? "Hide original" : "Show original"}
        </CardAction>
        <KeepOriginalAction on={on} onToggle={onToggle} />
        <CardAction
          onClick={() => {
            setDraft(change.tailored);
            setEditing(true);
          }}
          pressed={editing}
        >
          <PencilSimple size={12} /> Edit
        </CardAction>
        <CardAction onClick={() => onRewrite("rewrite")} disabled={!!busy} title="Rewrite this point again - uses a credit">
          <ArrowsClockwise size={12} className={busy === "rewrite" ? "animate-spin" : ""} />
          {busy === "rewrite" ? "Rewriting…" : "Rewrite"}
        </CardAction>
        <CardAction onClick={() => onRewrite("humanize")} disabled={!!busy} title="Make it sound more natural - uses a credit">
          <Sparkle size={12} className={busy === "humanize" ? "animate-pulse" : ""} />
          {busy === "humanize" ? "Humanizing…" : "Humanize"}
        </CardAction>
      </div>
    </Card>
  );
}

/** The rewrite, with changed words tinted and every added JD term marked
 * with a wavy underline — the words the candidate is newly vouching for. */
function NewTermMarks({
  text,
  original,
  terms,
  changeKey,
}: {
  text: string;
  original: string;
  terms: string[];
  changeKey: string;
}) {
  if (terms.length === 0) {
    return <BulletDiff original={original} tailored={text} side="added" testId={`bullet-diff-added-${changeKey}`} />;
  }
  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const parts = text.split(new RegExp(`(${escaped.join("|")})`, "gi"));
  const lower = new Set(terms.map((t) => t.toLowerCase()));
  return (
    <>
      {parts.map((p, i) =>
        lower.has(p.toLowerCase()) ? (
          <mark
            key={i}
            className="bg-transparent font-medium text-on-surface underline decoration-tertiary decoration-wavy decoration-2 underline-offset-4"
          >
            {p}
          </mark>
        ) : (
          <span key={i}>{p}</span>
        ),
      )}
    </>
  );
}

/** The headline rewritten for the post: same job, the résumé's own terms, so
 * it sits with the reworded points and needs no "I have done this". */
function HeadlineRenameCard({
  fix,
  was,
  impact,
  lowers,
  chips,
  on,
  onToggle,
}: {
  fix: AtsFix;
  was: string;
  impact?: Impact;
  lowers?: boolean;
  chips?: React.ReactNode;
  on: boolean;
  onToggle: (on: boolean) => void;
}) {
  const [showWas, setShowWas] = useState(false);
  return (
    <Card on={on} provenance="reworded">
      <CardHeader
        provenance="reworded"
        where="Headline · rewritten for this job"
        impact={impact}
        lowers={lowers}
      >
        <Switch on={on} label={`Use this headline: ${fix.text}`} onChange={onToggle} />
      </CardHeader>
      {chips}
      <p className="text-body-md leading-relaxed text-on-surface">
        {was ? (
          <BulletDiff original={was} tailored={fix.text} side="added" testId={`headline-diff-added-${fix.id}`} />
        ) : (
          fix.text
        )}
      </p>
      {showWas && was && (
        <p className="rounded-2xl bg-surface-container px-md py-sm text-body-sm leading-relaxed text-on-surface-variant">
          <span className="mr-xs text-label-caps">Original</span>
          <BulletDiff original={was} tailored={fix.text} side="removed" testId={`headline-diff-removed-${fix.id}`} />
        </p>
      )}
      {was && !on && <KeptOriginalNote text={was} />}
      {was && (
        <div className="-ml-xs flex flex-wrap items-center gap-1 border-t border-outline-variant/20 pt-xs">
          <CardAction onClick={() => setShowWas((v) => !v)} pressed={showWas}>
            <CaretRight size={12} className={`transition-transform ${showWas ? "rotate-90" : ""}`} />
            {showWas ? "Hide original" : "Show original"}
          </CardAction>
          <KeepOriginalAction on={on} onToggle={onToggle} />
        </div>
      )}
    </Card>
  );
}

function AiCard({
  fix,
  impact,
  chips,
  roles,
  role,
  on,
  vouched,
  onVouch,
  onToggle,
  onRole,
  question,
  busy = false,
  error,
  flags,
  onAddNumber,
}: {
  fix: AtsFix;
  impact?: Impact;
  /** Its job items (TargetChips). */
  chips?: React.ReactNode;
  roles: string[];
  role: number;
  on: boolean;
  vouched: boolean;
  onVouch: (yes: boolean) => void;
  onToggle: (on: boolean) => void;
  onRole: (i: number) => void;
  /** Asks for the real figure when the point carries none. */
  question?: string;
  busy?: boolean;
  error?: string;
  /** What fitting the number in got wrong (left it out, added another). */
  flags?: string[];
  onAddNumber?: (figure: string, question: string) => void;
}) {
  const label = fix.type === "headline" ? "New headline" : "New bullet";

  return (
    <Card on={on} provenance="ai" draft={!vouched}>
      <CardHeader
        provenance="ai"
        where={label}
        impact={impact}
      >
        <Switch
          on={on}
          disabled={!vouched}
          label={`Add this ${label.toLowerCase()}: ${fix.text}`}
          onChange={onToggle}
        />
      </CardHeader>
      {chips}
      <p
        className={`text-body-md leading-relaxed transition-opacity ${
          vouched ? "text-on-surface" : "text-on-surface-variant"
        } ${busy ? "opacity-50" : ""}`}
      >
        {fix.text}
      </p>
      {question && onAddNumber && (
        <NumberAsk
          id={`number-fix-${fix.id}`}
          question={question}
          busy={busy}
          disabled={busy}
          onSubmit={(figure) => onAddNumber(figure, question)}
        />
      )}
      {(flags?.length ?? 0) > 0 && (
        <p
          data-testid={`fact-check-fix-${fix.id}`}
          className="flex items-start gap-xs rounded-xl bg-tertiary-container/60 px-sm py-xs text-caption text-on-tertiary-container"
        >
          <WarningCircle size={14} weight="fill" className="mt-0.5 shrink-0" />
          <span>Check before you keep this - it {flags!.join("; ")}.</span>
        </p>
      )}
      {error && (
        <p
          role="alert"
          className="flex items-center gap-xs rounded-xl bg-error-container px-sm py-xs text-caption text-on-error-container"
        >
          <WarningCircle size={14} weight="fill" /> {error}
        </p>
      )}
      <div className="flex flex-wrap items-center justify-between gap-sm border-t border-outline-variant/20 pt-xs">
        <label
          className={`flex cursor-pointer items-center gap-xs rounded-xl px-sm py-xs text-label-sm ${PRESS} ${
            vouched ? "bg-primary/10 text-primary" : "text-on-surface hover:bg-surface-container"
          }`}
        >
          <input
            type="checkbox"
            checked={vouched}
            onChange={(e) => onVouch(e.target.checked)}
            className={`h-4 w-4 accent-primary ${FOCUS_RING}`}
          />
          I have actually done this
        </label>
        {fix.type === "bullet" && roles.length > 0 && (
          <select
            aria-label="Add to role"
            value={role}
            onChange={(e) => onRole(Number(e.target.value))}
            className={`max-w-[16rem] truncate rounded-xl border border-outline-variant/50 bg-surface px-sm py-xs text-caption text-on-surface ${FOCUS_RING}`}
          >
            {roles.map((r, i) => (
              <option key={i} value={i}>
                Add to: {r}
              </option>
            ))}
          </select>
        )}
      </div>
    </Card>
  );
}

/** A bullet tailoring left as written. Editing it makes it the candidate's
 * changed wording: it moves to Reworded, with a switch and Keep original to
 * go back, and is scored like any other point. */
function UnchangedCard({ bullet, onEdit }: { bullet: BulletChange; onEdit: (text: string) => void }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(bullet.tailored);

  function commit() {
    setEditing(false);
    const next = draft.trim();
    if (next && next !== bullet.tailored.trim()) onEdit(next);
  }

  return (
    <Card on provenance="unchanged">
      <CardHeader provenance="unchanged" where={[bullet.company, bullet.jobTitle].filter(Boolean).join(" · ")}>
        {null}
      </CardHeader>
      {editing ? (
        <textarea
          autoFocus
          aria-label="Edit point"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => {
            if (e.key === "Escape") {
              setDraft(bullet.tailored);
              setEditing(false);
            }
            if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) e.currentTarget.blur();
          }}
          rows={3}
          className="w-full resize-none rounded-2xl border border-primary/50 bg-surface px-md py-sm text-body-md leading-relaxed focus:outline-none focus:ring-2 focus:ring-primary/30"
        />
      ) : (
        <p className="text-body-md leading-relaxed text-on-surface">{bullet.tailored}</p>
      )}
      <div className="-ml-xs flex flex-wrap items-center gap-1 border-t border-outline-variant/20 pt-xs">
        <CardAction
          onClick={() => {
            setDraft(bullet.tailored);
            setEditing(true);
          }}
          pressed={editing}
          title="Once edited, this point moves to Reworded, where Keep original brings your wording back"
        >
          <PencilSimple size={12} /> Edit
        </CardAction>
      </div>
    </Card>
  );
}

/** "Keep original" beside the card's other actions: the same choice as the
 * switch, said plainly — off keeps the candidate's own text on the résumé.
 * Once kept, it offers the rewrite back. */
function KeepOriginalAction({ on, onToggle }: { on: boolean; onToggle: (on: boolean) => void }) {
  return (
    <CardAction
      onClick={() => onToggle(!on)}
      pressed={!on}
      title={on ? "Use your original instead of this rewrite" : "Use the rewrite instead of your original"}
    >
      <ArrowCounterClockwise size={12} />
      {on ? "Keep original" : "Use rewrite"}
    </CardAction>
  );
}

/** Said on a card whose rewrite is off: what the résumé will carry. */
function KeptOriginalNote({ text }: { text: string }) {
  return (
    <p data-testid="kept-original" className="text-caption text-on-surface-variant">
      Keeping your original: <span className="text-on-surface">{text}</span>
    </p>
  );
}

/**
 * The question for a point with no number, and a box for the candidate's
 * real figure. "Add to point" fits that figure in (a credit); a number never
 * reaches a point any other way.
 */
function NumberAsk({
  id,
  question,
  busy,
  disabled,
  onSubmit,
}: {
  id: string;
  question: string;
  busy: boolean;
  disabled: boolean;
  onSubmit: (figure: string) => void;
}) {
  const [figure, setFigure] = useState("");
  const ready = figure.trim().length > 0 && !disabled;
  return (
    <form
      data-testid={id}
      onSubmit={(e) => {
        e.preventDefault();
        if (ready) onSubmit(figure.trim());
      }}
      className="flex flex-col gap-xs rounded-2xl bg-primary/5 px-sm py-sm sm:px-md"
    >
      <label htmlFor={`${id}-input`} className="flex items-start gap-xs text-body-sm font-medium text-primary">
        <Hash size={14} weight="bold" className="mt-0.5 shrink-0" />
        {question}
      </label>
      <div className="flex gap-xs">
        <input
          id={`${id}-input`}
          value={figure}
          onChange={(e) => setFigure(e.target.value)}
          maxLength={120}
          autoComplete="off"
          placeholder="Your real figure"
          className={`min-w-0 flex-1 rounded-xl border border-outline-variant/50 bg-surface px-sm py-xs text-body-sm text-on-surface placeholder:text-on-surface-variant/70 ${FOCUS_RING}`}
        />
        <button
          type="submit"
          disabled={!ready}
          title="Fits your figure into this point. Uses a credit."
          className={`shrink-0 rounded-xl bg-primary px-md py-xs text-label-sm font-semibold text-on-primary disabled:cursor-not-allowed disabled:opacity-40 ${PRESS} ${FOCUS_RING}`}
        >
          {busy ? "Adding…" : "Add to point"}
        </button>
      </div>
      <p className="text-caption text-on-surface-variant">
        Numbers are never assumed. Leave it empty if the real figure is not known.
      </p>
    </form>
  );
}

function CardAction({
  children,
  onClick,
  disabled,
  pressed,
  title,
}: {
  children: React.ReactNode;
  onClick: () => void;
  disabled?: boolean;
  pressed?: boolean;
  title?: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      aria-pressed={pressed}
      title={title}
      className={`flex items-center gap-1 rounded-lg px-sm py-1 text-caption disabled:cursor-not-allowed disabled:opacity-40 ${PRESS} ${FOCUS_RING} ${
        pressed
          ? "bg-primary/10 text-primary"
          : "text-on-surface-variant hover:bg-surface-container hover:text-on-surface active:bg-surface-container-high"
      }`}
    >
      {children}
    </button>
  );
}
