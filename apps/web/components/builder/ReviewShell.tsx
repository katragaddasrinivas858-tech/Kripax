"use client";
import { useEffect, useMemo, useState } from "react";
import { ArrowLeft, ArrowsClockwise, WarningCircle } from "@phosphor-icons/react";
import { useQuery } from "@tanstack/react-query";
import { useResumeStore } from "@/stores/resume-store";
import {
  useTailoringStore, deriveBulletChanges, deriveUnchangedBullets, buildMergedContent, MAX_BULLETS_PER_ROLE,
  type BulletChange,
} from "@/stores/tailoring-store";
import { apiClient, type AtsFix } from "@/lib/api-client";
import { queryClient } from "@/lib/query-client";
import { getCareerProfile } from "@/lib/career-profile-client";
import { SummaryCard } from "@/components/studio/review/SummaryCard";
import {
  PointsLedger,
  autoSelectDecisions,
  pointsByChange,
  clearDecisions,
  countPointsOn,
  unconfirmedAi,
  fluencyNoteFor,
  type PointBusy,
  type FluencyNote,
} from "@/components/studio/review/PointsLedger";
import { formatScore, signedScore } from "@/components/studio/review/ScoreRail";
import { bestAiPicks, impactTiers, strongestFirst } from "@/lib/point-impact";
import { SkillsCard } from "@/components/studio/review/SkillsCard";
import {
  autoSelectSkillDecisions, resumeText, skillCandidates, skillsToConfirm,
  type SkillCandidate, type SkillPickInput,
} from "@/lib/auto-select-skills";
import { AutoSelectDialog } from "@/components/studio/review/AutoSelectDialog";
import { ProfilePoints } from "@/components/studio/review/ProfilePoints";
import { MiscNotesCanvas } from "@/components/misc/MiscNotesCanvas";
import { WordingChecks } from "@/components/studio/review/WordingChecks";
import { findRepetition, listBullets, numberGaps, quantifiedShare } from "@/lib/wording-checks";
import { ScoreRail, ScoreDock, RunAgain, ScoreBreakdown, type ScoreRailProps } from "@/components/studio/review/ScoreRail";
import { SourcePanel } from "@/components/studio/canvas/SourcePanel";
import { TailoringProgress } from "./TailoringProgress";
import { FOCUS_RING, PRESS } from "@/lib/focus";

/**
 * The tailoring review: the whole of the JD path between "Tailor Resume" and
 * the Studio.
 *
 * Laid out as a cockpit: on desktop a sticky rail keeps the live score and
 * the Apply button in view while you work through the points; on phones the
 * same answer is pinned to the bottom edge. The points are reviewed in
 * PointsLedger, grouped by where each came from — reworded, adds a JD term,
 * or written by AI — because whether a point is safe to accept depends on
 * exactly that.
 *
 * Deliberately not the Builder's six sections: arriving from the JD Analyzer
 * you have already said what you want, and being walked through Contact and
 * Education first is work you did not ask for.
 */
export function ReviewShell({
  onBack,
  onApply,
  onTryAnother,
  onRetry,
}: {
  onBack: () => void;
  onApply: () => void;
  /** Re-run tailoring for new wording, skipping reuse of the identical run. */
  onTryAnother: () => void;
  /** Run tailoring again after it failed. */
  onRetry: () => void;
}) {
  const originalContent = useResumeStore((s) => s.content);

  const pendingContent = useTailoringStore((s) => s.pendingContent);
  const bulletDecisions = useTailoringStore((s) => s.bulletDecisions);
  const setBulletDecision = useTailoringStore((s) => s.setBulletDecision);
  const applyBulletDecisions = useTailoringStore((s) => s.applyBulletDecisions);
  const updatePendingBullet = useTailoringStore((s) => s.updatePendingBullet);
  const updateFixText = useTailoringStore((s) => s.updateFixText);
  const setFixDecision = useTailoringStore((s) => s.setFixDecision);
  const setFixExperienceIndex = useTailoringStore((s) => s.setFixExperienceIndex);
  const fixExperienceIndex = useTailoringStore((s) => s.fixExperienceIndex);
  const reusedRun = useTailoringStore((s) => s.reusedRun);
  const refreshProjectedScore = useTailoringStore((s) => s.refreshProjectedScore);
  const atsScore = useTailoringStore((s) => s.atsScore);
  const atsScoreBefore = useTailoringStore((s) => s.atsScoreBefore);
  const scoreBreakdown = useTailoringStore((s) => s.scoreBreakdown);
  const projectedAtsScore = useTailoringStore((s) => s.projectedAtsScore);
  const projectedScoreStale = useTailoringStore((s) => s.projectedScoreStale);
  const isProjecting = useTailoringStore((s) => s.isProjecting);
  const suggestedSkills = useTailoringStore((s) => s.suggestedSkills);
  const matchedSkills = useTailoringStore((s) => s.matchedSkills);
  const missingSkills = useTailoringStore((s) => s.missingSkills);
  const bulletRationale = useTailoringStore((s) => s.bulletRationale);
  const revertedBullets = useTailoringStore((s) => s.revertedBullets);
  const rewriteSummaryForJob = useTailoringStore((s) => s.rewriteSummaryForJob);
  const atsFixes = useTailoringStore((s) => s.atsFixes);
  const fixDeltas = useTailoringStore((s) => s.fixDeltas);
  const bulletDeltas = useTailoringStore((s) => s.bulletDeltas);
  const shownFixDeltas = useTailoringStore((s) => s.shownFixDeltas);
  const pointTargets = useTailoringStore((s) => s.pointTargets);
  const vouchedFixes = useTailoringStore((s) => s.vouchedFixes);
  const setVouched = useTailoringStore((s) => s.setVouched);
  const exactScoreBefore = useTailoringStore((s) => s.exactScoreBefore);
  // Bumped to bring the AI-written points that need a yes into view.
  const [showAiRequest, setShowAiRequest] = useState(0);
  // Auto-select asks about unconfirmed AI-written points, and skills the
  // résumé doesn't back, first: what it would ask, worked out on the click.
  const [autoSelectAsk, setAutoSelectAsk] = useState<null | { skills: SkillCandidate[]; picked: string[] }>(null);
  const humanizeLevel = useTailoringStore((s) => s.humanizeLevel);
  const quantifyPrompts = useTailoringStore((s) => s.quantifyPrompts);
  const fluencyGrades = useTailoringStore((s) => s.fluencyGrades);
  // Subscribed, not read via getState(): SourcePanel creates the JD row and
  // sets jdId, and this must re-render when it does.
  const jdText = useTailoringStore((s) => s.jdText);
  const jdId = useTailoringStore((s) => s.jdId);
  const isLoading = useTailoringStore((s) => s.isLoading);
  const hasJd = !!jdId || !!jdText.trim();
  const error = useTailoringStore((s) => s.error);
  const miscPoints = useTailoringStore((s) => s.miscPoints);
  const miscDestinations = useTailoringStore((s) => s.miscDestinations);
  const setMiscPoints = useTailoringStore((s) => s.setMiscPoints);
  const setMiscDestination = useTailoringStore((s) => s.setMiscDestination);

  // The profile's Miscellaneous points, kept in step with the career profile
  // — including a point saved from the notes canvas below, which writes the
  // fresh profile into this same query.
  const { data: careerProfile } = useQuery({ queryKey: ["careerProfile"], queryFn: getCareerProfile });
  useEffect(() => {
    setMiscPoints(careerProfile?.miscellaneous ?? []);
  }, [careerProfile, setMiscPoints]);
  const miscIds = useMemo(() => miscPoints.map((p) => p.id), [miscPoints]);

  const [bulletLoading, setBulletLoading] = useState<Record<string, PointBusy>>({});
  // "Add to point" on an AI-written point, by fix id.
  const [fixBusy, setFixBusy] = useState<Record<string, boolean>>({});
  const [fixErrors, setFixErrors] = useState<Record<string, string>>({});
  const [fixFlags, setFixFlags] = useState<Record<string, string[]>>({});
  const [rewriteReverted, setRewriteReverted] = useState<Record<string, string[]>>({});
  const [rewriteErrors, setRewriteErrors] = useState<Record<string, string>>({});
  const [summaryLoading, setSummaryLoading] = useState<"rewrite" | "humanize" | "custom" | null>(null);
  const [summaryPrompt, setSummaryPrompt] = useState("");
  const [summaryError, setSummaryError] = useState<string | null>(null);
  // The checks on a summary "Rewrite for this job" wrote, with its text.
  const [summaryRewriteFlags, setSummaryRewriteFlags] = useState<{ text: string; reasons: string[] } | null>(null);

  const bulletChanges = useMemo<BulletChange[]>(
    () => deriveBulletChanges(pendingContent, originalContent),
    [pendingContent, originalContent],
  );
  const unchangedBullets = useMemo<BulletChange[]>(
    () => deriveUnchangedBullets(pendingContent, originalContent),
    [pendingContent, originalContent],
  );
  // Every phrase the JD is scored on: what "adds a JD term" is checked against.
  const jdTerms = useMemo(() => [...matchedSkills, ...missingSkills], [matchedSkills, missingSkills]);

  // JD-gap skills come through as `type:"skill"` fixes and render inside the
  // single SkillsCard, so drop any plain suggestion with the same name —
  // each skill is chosen once.
  const skillFixes = useMemo(() => atsFixes.filter((f) => f.type === "skill"), [atsFixes]);
  // New bullets and the headline are text the AI wrote from nothing — they
  // are reviewed as points, not as skills.
  const aiFixes = useMemo(() => atsFixes.filter((f) => f.type !== "skill"), [atsFixes]);
  const roles = useMemo(
    () =>
      (pendingContent?.experience ?? []).map((e) =>
        [e.title, e.company].filter(Boolean).join(" · ") || "Untitled role",
      ),
    [pendingContent],
  );
  // The résumé exactly as the current picks would produce it — what a
  // checker would read — for the numbers and repetition checks.
  const merged = useMemo(
    () =>
      pendingContent && originalContent
        ? buildMergedContent(
            pendingContent, originalContent, bulletDecisions, suggestedSkills, atsFixes, fixExperienceIndex,
            { points: miscPoints, destinations: miscDestinations },
            // No JD ordering here: these checks pair points by their review
            // key ("exp0_p1_b2"), which is the position before ordering.
          )
        : null,
    [pendingContent, originalContent, bulletDecisions, suggestedSkills, atsFixes, fixExperienceIndex, miscPoints, miscDestinations],
  );
  const finalBullets = useMemo(() => (merged ? listBullets(merged) : []), [merged]);
  // The skills the résumé will list: a point adding a term already here
  // earns nothing for it, since the score counts each term once.
  const mergedSkills = useMemo(() => merged?.skills ?? [], [merged]);
  const repetition = useMemo(() => findRepetition(finalBullets), [finalBullets]);
  // A point with a card above asks for its number there; the panel below
  // keeps only the points tailoring left as they were.
  const gaps = useMemo(() => {
    const carded = new Set(bulletChanges.map((c) => c.key));
    return numberGaps(finalBullets, quantifyPrompts).filter((g) => !carded.has(g.key));
  }, [finalBullets, quantifyPrompts, bulletChanges]);
  // Per-point fluency notes for PointsLedger, derived from the run's
  // fluency_grades envelope - {} on sessions tailored before it shipped, so
  // this is {} too and every card below renders exactly as it did before.
  const fluencyNotes = useMemo(() => {
    const out: Record<string, FluencyNote> = {};
    for (const [key, grade] of Object.entries(fluencyGrades.points ?? {})) {
      const note = fluencyNoteFor(grade);
      if (note) out[key] = note;
    }
    return out;
  }, [fluencyGrades]);

  function handleSaveOwnBullet(key: string, text: string) {
    // The user's own words: kept, switched on, and no longer flagged.
    updatePendingBullet(key, text);
    setBulletDecision(key, "accept");
    setRewriteReverted((prev) => ({ ...prev, [key]: [] }));
  }

  const dedupedSuggestedSkills = useMemo(() => {
    const taken = new Set(skillFixes.map((f) => f.text.toLowerCase()));
    return suggestedSkills.filter((s) => !taken.has(s.toLowerCase()));
  }, [suggestedSkills, skillFixes]);

  async function handleRewriteBullet(change: BulletChange, mode: "rewrite" | "humanize") {
    setBulletLoading((prev) => ({ ...prev, [change.key]: mode }));
    setRewriteErrors((prev) => {
      const next = { ...prev };
      delete next[change.key];
      return next;
    });
    try {
      const { rewritten_text, reverted_reasons } = await apiClient.rewriteBullet({
        bullet_text: change.tailored,
        mode,
        jd_context: mode === "rewrite" ? jdText : undefined,
        humanize_level: humanizeLevel,
      });
      // The server's fact-lock flags what the candidate must confirm (an
      // invented number, an added ending…). The new wording is kept, shown
      // with the reasons, and left off until they switch it on.
      const flags = reverted_reasons ?? [];
      setRewriteReverted((prev) => ({ ...prev, [change.key]: flags }));
      updatePendingBullet(change.key, rewritten_text);
      setBulletDecision(change.key, flags.length > 0 ? "reject" : "accept");
      // A rewrite spends a credit — keep the meter honest.
      queryClient.invalidateQueries({ queryKey: ["subscription"] });
    } catch (err) {
      // Used to be swallowed: the button spun, then nothing — the most
      // "unresponsive" thing on the screen. Say what happened instead.
      const message = err instanceof Error ? err.message : "";
      setRewriteErrors((prev) => ({
        ...prev,
        [change.key]: `Couldn't ${mode} this point${message ? ` - ${message}` : ""}. Your text is unchanged; try again.`,
      }));
    } finally {
      setBulletLoading((prev) => ({ ...prev, [change.key]: null }));
    }
  }

  // "Add to point": the candidate's own figure, fitted into the point (a
  // credit). The server checks the result carries that figure and no other
  // new number; if not, the reasons show and the point waits for a yes.
  async function handleAddNumber(change: BulletChange, figure: string, question: string) {
    setBulletLoading((prev) => ({ ...prev, [change.key]: "number" }));
    setRewriteErrors((prev) => {
      const next = { ...prev };
      delete next[change.key];
      return next;
    });
    try {
      const { rewritten_text, reverted_reasons } = await apiClient.rewriteBullet({
        bullet_text: change.tailored,
        mode: "add_number",
        figure,
        question,
      });
      const flags = reverted_reasons ?? [];
      setRewriteReverted((prev) => ({ ...prev, [change.key]: flags }));
      updatePendingBullet(change.key, rewritten_text);
      setBulletDecision(change.key, flags.length > 0 ? "reject" : "accept");
      queryClient.invalidateQueries({ queryKey: ["subscription"] });
    } catch (err) {
      const message = err instanceof Error ? err.message : "";
      setRewriteErrors((prev) => ({
        ...prev,
        [change.key]: `Couldn't add the number${message ? ` - ${message}` : ""}. The point is unchanged; try again.`,
      }));
    } finally {
      setBulletLoading((prev) => ({ ...prev, [change.key]: null }));
    }
  }

  // The same for an AI-written point. Its switch still waits for "I have
  // actually done this" — a real number does not make the claim true.
  async function handleFixAddNumber(fix: AtsFix, figure: string, question: string) {
    setFixBusy((prev) => ({ ...prev, [fix.id]: true }));
    setFixErrors((prev) => {
      const next = { ...prev };
      delete next[fix.id];
      return next;
    });
    try {
      const { rewritten_text, reverted_reasons } = await apiClient.rewriteBullet({
        bullet_text: fix.text,
        mode: "add_number",
        figure,
        question,
      });
      setFixFlags((prev) => ({ ...prev, [fix.id]: reverted_reasons ?? [] }));
      updateFixText(fix.id, rewritten_text);
      queryClient.invalidateQueries({ queryKey: ["subscription"] });
    } catch (err) {
      const message = err instanceof Error ? err.message : "";
      setFixErrors((prev) => ({
        ...prev,
        [fix.id]: `Couldn't add the number${message ? ` - ${message}` : ""}. The point is unchanged; try again.`,
      }));
    } finally {
      setFixBusy((prev) => ({ ...prev, [fix.id]: false }));
    }
  }

  async function handleRewriteSummary(mode: "rewrite" | "humanize" | "custom") {
    const currentSummary = (pendingContent?.summary || originalContent?.summary || "").trim();
    if (mode === "custom" && !summaryPrompt.trim()) return;
    setSummaryLoading(mode);
    setSummaryError(null);
    try {
      // All three go through the summary writer for this run's job, with
      // its checks (3 credits): Rewrite writes a new one, Humanize and a
      // custom instruction rework the one on the card.
      if (mode !== "rewrite" && !currentSummary) return;
      const { summary, problems } = await rewriteSummaryForJob(
        mode === "rewrite"
          ? undefined
          : {
              mode,
              current: currentSummary,
              instruction: mode === "custom" ? summaryPrompt.trim() : undefined,
              humanizeLevel,
            },
      );
      setSummaryRewriteFlags({ text: summary, reasons: problems });
      if (mode === "custom") setSummaryPrompt("");
    } catch (err) {
      setSummaryError(
        `Couldn't rewrite the summary${err instanceof Error && err.message ? ` - ${err.message}` : ""}. Your text is unchanged; try again.`,
      );
    } finally {
      setSummaryLoading(null);
    }
  }

  // The run's checks on the summary it wrote, shown while that draft is the
  // one on the card (a Rewrite replaces it).
  const summaryFlag = summaryRewriteFlags
    ? { rejected_text: summaryRewriteFlags.text, reasons: summaryRewriteFlags.reasons }
    : revertedBullets.find((r) => r.bullet_id === "summary");
  const summaryFlags =
    summaryFlag && summaryFlag.rejected_text === (pendingContent?.summary ?? "") ? summaryFlag.reasons : undefined;

  function handleApply() {
    // Recording the decisions is not enough: the Studio renders resume-store,
    // so the merged résumé has to be written there or it shows the original.
    if (!useTailoringStore.getState().commitReview()) return;
    onApply();
  }

  // Rewrites the fact-lock flagged — an inline Rewrite's own verdict wins.
  const flaggedKeys = new Set(
    bulletChanges
      .map((c) => c.key)
      .filter((k) =>
        (rewriteReverted[k] ?? revertedBullets.find((r) => r.bullet_id === k)?.reasons ?? []).length > 0,
      ),
  );

  const before = exactScoreBefore ?? atsScoreBefore ?? atsScore;
  const after = projectedAtsScore ?? atsScore;
  // Confirmed = ticked "I have actually done this", or already switched on.
  const vouched = Object.fromEntries(
    aiFixes.map((f) => [f.id, vouchedFixes[f.id] ?? bulletDecisions[`fix:${f.id}`] === "accept"]),
  );
  const waitingAi = strongestFirst(unconfirmedAi(aiFixes, vouched), (f) => `fix:${f.id}`, pointTargets);
  const impactByPoint = impactTiers(pointTargets);
  const roleOf = (id: string) =>
    fixExperienceIndex[id] ?? aiFixes.find((f) => f.id === id)?.experience_index ?? 0;
  // Room left in each role: its bullets, plus the AI bullets already on.
  const roleRoom: Record<number, number> = Object.fromEntries(
    (pendingContent?.experience ?? []).map((job, i) => [
      i,
      MAX_BULLETS_PER_ROLE -
        (job.bullets?.length ?? 0) -
        aiFixes.filter((f) => f.type === "bullet" && bulletDecisions[`fix:${f.id}`] === "accept" && roleOf(f.id) === i).length,
    ]),
  );
  /** The points Auto-select takes: every point built on the user's
   * bullets, the headline rename, every confirmed AI point, and
   * `confirmNow` (confirmed in AutoSelectDialog). */
  const autoSelectPoints = (confirmNow: string[]) =>
    autoSelectDecisions(
      bulletChanges, flaggedKeys, pointsByChange(bulletRationale, bulletDeltas), aiFixes,
      { ...vouched, ...Object.fromEntries(confirmNow.map((id) => [id, true])) },
    );
  /** What the skills are picked from, given the points being taken: the
   * résumé as those points make it, read again for skills it now shows. */
  const skillPickInput = (points: Record<string, string>): SkillPickInput | null => {
    if (!pendingContent || !originalContent) return null;
    const after = buildMergedContent(
      pendingContent, originalContent, { ...bulletDecisions, ...points } as typeof bulletDecisions,
      suggestedSkills, atsFixes, fixExperienceIndex,
      { points: miscPoints, destinations: miscDestinations },
    );
    return {
      original: originalContent.skills ?? [],
      matched: matchedSkills,
      candidates: skillCandidates({
        originalSkills: originalContent.skills ?? [],
        suggestedSkills: dedupedSuggestedSkills,
        skillFixes,
        liveDeltas: fixDeltas,
        shownDeltas: shownFixDeltas,
      }),
      decisions: bulletDecisions,
      text: resumeText(after),
    };
  };
  /** The points, then the skills (the user, 2026-12-09): the best ones, as
   * Add strongest first orders them, those the résumé doesn't back only if
   * confirmed in the dialog (`skillKeys`); one listed there and left
   * unticked stays off. One apply, one re-score. */
  const autoSelect = (confirmNow: string[], skillKeys: string[] = [], listed: string[] = []) => {
    for (const id of confirmNow) setVouched(id, true);
    const points = autoSelectPoints(confirmNow);
    const input = skillPickInput(points);
    if (!input) return applyBulletDecisions(points);
    const confirmed = new Set(skillKeys);
    const skills = autoSelectSkillDecisions({
      ...input,
      confirmed,
      declined: new Set(listed.filter((k) => !confirmed.has(k))),
    });
    applyBulletDecisions({ ...points, ...skills });
  };
  const handleAutoSelect = () => {
    // Skills asked about: judged against the résumé with the user's own
    // points only, since every AI point waits for the same yes.
    const input = skillPickInput(autoSelectPoints([]));
    const ask = input ? skillsToConfirm(input) : { skills: [], picked: [] };
    if (waitingAi.length > 0 || ask.skills.length > 0) setAutoSelectAsk(ask);
    else autoSelect([]);
  };
  const skillsAdded =
    skillFixes.filter((f) => bulletDecisions[`fix:${f.id}`] === "accept").length +
    dedupedSuggestedSkills.filter((s) => bulletDecisions[`skill_add:${s}`] === "accept").length;

  const rail: ScoreRailProps = {
    breakdown: scoreBreakdown,
    before,
    after,
    updating: isProjecting,
    stale: projectedScoreStale,
    onRetryScore: refreshProjectedScore,
    pointsOn:
      countPointsOn(bulletChanges, aiFixes, bulletDecisions) +
      miscIds.filter((id) => bulletDecisions[`misc:${id}`] === "accept").length,
    pointsTotal: bulletChanges.length + aiFixes.length + miscIds.length,
    skillsAdded,
    onAutoSelect: handleAutoSelect,
    unconfirmedAi: waitingAi.length,
    onShowUnconfirmed: () => setShowAiRequest((n) => n + 1),
    onClear: () => applyBulletDecisions(clearDecisions(bulletChanges, aiFixes, miscIds)),
    onApply: handleApply,
    canApply: !!pendingContent && !!originalContent,
    onTryAnother,
    reusedRun,
  };
  const reviewing = !!pendingContent && !isLoading;

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <header className="flex shrink-0 items-center gap-md border-b border-outline-variant/30 bg-surface px-md py-sm sm:gap-lg sm:px-lg sm:py-md">
        <button
          type="button"
          onClick={onBack}
          aria-label="Back to Analyzer"
          className={`flex shrink-0 items-center gap-xs rounded-xl px-sm py-xs text-label-md text-on-surface-variant hover:bg-surface-container hover:text-on-surface active:bg-surface-container-high ${PRESS} ${FOCUS_RING}`}
        >
          <ArrowLeft size={16} />
          <span className="hidden sm:inline">Back to Analyzer</span>
        </button>
        <span aria-hidden className="h-4 w-px shrink-0 bg-outline-variant/40" />
        <h1 className="truncate text-body-lg font-semibold text-on-surface sm:text-headline-md">
          {hasJd ? "Review your tailored résumé" : "Tailor this résumé"}
        </h1>
      </header>

      <div className="flex-1 overflow-y-auto overscroll-y-contain">
        <div
          className={`mx-auto grid w-full gap-xl px-md py-lg sm:px-lg lg:py-xl ${
            reviewing
              ? "max-w-6xl lg:grid-cols-[300px_minmax(0,1fr)] xl:max-w-[88rem] xl:grid-cols-[300px_minmax(0,1fr)_320px]"
              : "max-w-3xl"
          }`}
        >
          {reviewing && (
            <aside className="hidden lg:block">
              <div className="sticky top-0">
                <ScoreRail {...rail} />
              </div>
            </aside>
          )}

          <main className="flex min-w-0 flex-col gap-xl">
            {/* Path B's entry: with no JD chosen there is nothing to review
                yet, and this is where you paste one. SourcePanel calls
                runTailoring itself, so the review appears here when it
                returns. */}
            {!hasJd && !isLoading && <SourcePanel />}

            {isLoading && <TailoringProgress />}

            {error && !isLoading && (
              <div
                role="alert"
                className="flex flex-col gap-sm rounded-3xl border border-error/30 bg-error-container/60 p-lg sm:flex-row sm:items-center"
              >
                <WarningCircle size={22} weight="fill" className="shrink-0 text-error" />
                <p className="flex-1 text-body-md text-on-error-container">{error}</p>
                {hasJd && (
                  <button
                    type="button"
                    onClick={onRetry}
                    className={`flex shrink-0 items-center justify-center gap-xs rounded-xl bg-error px-md py-sm text-label-md font-semibold text-on-error active:brightness-90 ${PRESS} ${FOCUS_RING}`}
                  >
                    <ArrowsClockwise size={16} /> Try again
                  </button>
                )}
              </div>
            )}

            {reviewing && (
              <>
                {/* Phones have no rail: the breakdown folds above the points. */}
                {scoreBreakdown && before !== null && after !== null && (
                  <details className="rounded-2xl border border-outline-variant/30 bg-surface-container-lowest px-md py-sm lg:hidden">
                    <summary className="cursor-pointer text-label-md font-semibold text-on-surface">
                      {/* There from the first score on: shown only once the score
                          moved, it pushed every point down on the first tick. */}
                      {formatScore(after) === formatScore(before)
                        ? "Where the score comes from"
                        : `Where the ${signedScore(after - before)} comes from`}
                    </summary>
                    <ScoreBreakdown rows={scoreBreakdown} className="mt-sm" />
                  </details>
                )}
                {originalContent && (
                  <PointsLedger
                    changes={bulletChanges}
                    decisions={bulletDecisions as Record<string, "accept" | "reject">}
                    rationale={bulletRationale}
                    original={originalContent}
                    jdTerms={jdTerms}
                    skills={mergedSkills}
                    aiFixes={aiFixes}
                    roles={roles}
                    fixExperienceIndex={fixExperienceIndex}
                    liveDeltas={fixDeltas}
                    liveBulletDeltas={bulletDeltas}
                    unchanged={unchangedBullets}
                    targets={pointTargets}
                    vouched={vouched}
                    onVouch={setVouched}
                    showAiRequest={showAiRequest}
                    onAutoSelect={handleAutoSelect}
                    reverted={revertedBullets}
                    busy={bulletLoading}
                    rewriteErrors={rewriteErrors}
                    revertedReasons={rewriteReverted}
                    fluencyNotes={fluencyNotes}
                    polish={fluencyGrades.polish}
                    questions={quantifyPrompts}
                    fixBusy={fixBusy}
                    fixErrors={fixErrors}
                    fixFlags={fixFlags}
                    miscIds={miscIds}
                    bulkActionsClassName="lg:hidden"
                    onDecide={setBulletDecision}
                    onBulk={applyBulletDecisions}
                    onFixDecide={setFixDecision}
                    onFixRole={setFixExperienceIndex}
                    onRewrite={handleRewriteBullet}
                    onAddNumber={handleAddNumber}
                    onFixAddNumber={handleFixAddNumber}
                    onEdit={(change, text) => {
                      // Hand-edited: the user's own words, so no longer flagged.
                      updatePendingBullet(change.key, text);
                      setRewriteReverted((prev) => ({ ...prev, [change.key]: [] }));
                    }}
                  />
                )}

                {originalContent && (
                  <ProfilePoints
                    points={miscPoints}
                    content={originalContent}
                    decisions={bulletDecisions}
                    destinations={miscDestinations}
                    onDecide={(id, d) => setBulletDecision(`misc:${id}`, d)}
                    onDestination={setMiscDestination}
                  />
                )}

                <WordingChecks
                  gaps={gaps}
                  quantified={quantifiedShare(finalBullets)}
                  repetition={repetition}
                  onSaveBullet={handleSaveOwnBullet}
                />

                <SkillsCard
                  originalSkills={originalContent?.skills ?? []}
                  suggestedSkills={dedupedSuggestedSkills}
                  skillFixes={skillFixes}
                  liveDeltas={fixDeltas}
                  shownDeltas={shownFixDeltas}
                  matchedSkills={matchedSkills}
                  decisions={bulletDecisions}
                  onDecide={setBulletDecision}
                  onFixDecision={setFixDecision}
                  onApply={applyBulletDecisions}
                />

                <SummaryCard
                  original={originalContent?.summary ?? ""}
                  tailored={pendingContent?.summary ?? ""}
                  decision={bulletDecisions["summary"] as "accept" | "reject" | undefined}
                  busy={summaryLoading}
                  error={summaryError}
                  prompt={summaryPrompt}
                  setPrompt={setSummaryPrompt}
                  onDecide={(d) => setBulletDecision("summary", d)}
                  onRewrite={handleRewriteSummary}
                  flags={summaryFlags}
                />

                {/* Below xl there is no room for a third column, so the notes
                    canvas closes the list; from xl it has its own (below). */}
                <div className="xl:hidden">
                  <MiscNotesCanvas />
                </div>

                <RunAgain onTryAnother={onTryAnother} reusedRun={reusedRun} className="lg:hidden" />
              </>
            )}
          </main>

          {/* The notes canvas beside the points, in view while you work
              through them — a thought tends to come mid-list, not after it. */}
          {reviewing && (
            <aside className="hidden xl:block">
              <div className="sticky top-0 max-h-[calc(100dvh-7rem)] overflow-y-auto">
                <MiscNotesCanvas />
              </div>
            </aside>
          )}
        </div>
      </div>

      {reviewing && (
        <footer className="shrink-0 border-t border-outline-variant/30 bg-surface/95 px-md pt-sm pb-[max(8px,env(safe-area-inset-bottom))] backdrop-blur lg:hidden">
          <ScoreDock {...rail} />
        </footer>
      )}

      {autoSelectAsk && (
        <AutoSelectDialog
          fixes={waitingAi}
          {...bestAiPicks(waitingAi, pointTargets, impactByPoint, roleOf, roleRoom)}
          impact={impactByPoint}
          skills={autoSelectAsk.skills}
          pickedSkills={autoSelectAsk.picked}
          onCancel={() => setAutoSelectAsk(null)}
          onSelect={(ids, skillKeys) => {
            const listed = autoSelectAsk.skills.map((c) => c.key);
            setAutoSelectAsk(null);
            autoSelect(ids, skillKeys, listed);
          }}
        />
      )}
    </div>
  );
}
