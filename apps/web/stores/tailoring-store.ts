import { skillKey, uniqueSkills } from "@/lib/skill-identity";
import { create } from "zustand";
import { isResumeLimitCancelled } from "@/stores/resume-limit-store";
import { apiClient, type AtsFix, type RevertedBullet, type BulletRationale, type FluencyGrades, type SummaryRework, type PointTarget } from "@/lib/api-client";
import { queryClient } from "@/lib/query-client";
import { useResumeStore } from "@/stores/resume-store";
import type { ResumeContent, WorkProject } from "@career-copilot/types";
import { orderProjectsForJd, projectLine } from "@/lib/work-projects";
import { plainText } from "@/lib/plain-text";
import type { ImportanceLevel } from "@/components/resume/ImportanceBadge";
import { classifyChange } from "@/lib/point-kind";
import {
  LIST_SECTIONS, defaultDestination, type ListSection, type MiscDestination, type MiscPoint,
} from "@/lib/misc-points";

// A company typed for an analysis or a tailor is saved onto the job by the
// server (one reading per job: services/job_reading.py), so the cached job
// reloads and its company box shows the company as saved.
function refreshJobCompany(jdId: string | null | undefined, companyName: string | null | undefined) {
  if (!jdId || !companyName?.trim()) return;
  queryClient.invalidateQueries({ queryKey: ["jds"] });
  queryClient.invalidateQueries({ queryKey: ["jd", jdId] });
}

// Bullet-per-role ceiling — mirrors HARD_LIMITS["experience_bullets_per_role"]
// ["max"] on the backend (resume_spec.py). A gap-filler bullet fix past this
// for its role is dropped rather than pushing the role over the limit.
export const MAX_BULLETS_PER_ROLE = 7;

// Debounce for the running "Projected ATS" re-score — every accept/reject on a
// fix would otherwise fire a /ai/project-score call per click.
let _projectScoreTimer: ReturnType<typeof setTimeout> | null = null;
// Increments per re-score request; only the newest may write its result, so
// a slow earlier response can never overwrite the number for later clicks.
let _projectScoreSeq = 0;

const _bulletTokens = (t: string) =>
  new Set(
    t
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, " ")
      .split(" ")
      .filter((w) => w.length > 2),
  );

// Mirrors the backend's bullet_already_present (ats.py): true if `text` just
// restates a bullet already in `existing` — exact after normalisation, or
// ≥ 80% word overlap. Stops an accepted gap-filler bullet from landing next
// to a near-identical one the résumé already has.
export function bulletAlreadyPresent(existing: string[], text: string): boolean {
  const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
  const target = norm(text);
  if (!target) return false;
  const newTokens = _bulletTokens(text);
  for (const b of existing) {
    if (norm(b) === target) return true;
    if (newTokens.size === 0) continue;
    const bTokens = _bulletTokens(b);
    if (bTokens.size === 0) continue;
    let inter = 0;
    for (const w of newTokens) if (bTokens.has(w)) inter++;
    const union = newTokens.size + bTokens.size - inter;
    if (union > 0 && inter / union >= 0.8) return true;
  }
  return false;
}

// 'accept' = use tailored version, 'reject' = keep original
export type BulletDecision = "accept" | "reject";

// The from-scratch generator's 36 (resume_spec.py HARD_LIMITS:
// skill_categories.max(6) x skills_per_category.max(6)) assumes skills are
// CATEGORIZED — up to 6 labeled rows ("Languages: ...", "Cloud: ...") of up
// to 6 items each, so 36 total reads as organized, not crowded. This app's
// ResumeContent.skills is always a flat list, and every PDF template renders
// it as one unbroken comma-joined line/paragraph (see e.g.
// templates/ats_clean.html's render_skills() macro) — 36 items in a single
// line is keyword-stuffing, not a curated skills section. 20 is the
// standard ATS-resume guidance for a flat skills line: enough for a
// multi-domain candidate, short of looking padded.
export const MAX_MERGED_SKILLS = 20;

// Whether an existing skill is kept by default, absent an explicit
// "skill_keep" decision. Under the cap, there's no scarcity to force a
// choice over, so every existing skill stays kept as it always has. Over
// the cap, defaulting to "keep everything" would silently pick the first
// MAX_MERGED_SKILLS for the user (via the trailing slice) — an auto-select
// in disguise. So once the resume already has more skills than fit, none
// are kept until the user explicitly picks which ones matter for this JD.
export function defaultSkillKeepDecision(originalSkillsCount: number): BulletDecision {
  return originalSkillsCount <= MAX_MERGED_SKILLS ? "accept" : "reject";
}

/** The skills a review starts with on, all within MAX_MERGED_SKILLS, in
 *  this order:
 *
 *   1. the résumé's skills the job asks for;
 *   2. skills the job asks for that the person has: a skill fix the run
 *      vouched for (default_accept — evidenced by the résumé, or picked by
 *      the person), biggest ATS gain first;
 *   3. the résumé's other skills, in its own order;
 *   4. the run's other suggestions.
 *
 *  So when the 20 slots run out, what is left off is a skill this job
 *  doesn't ask for — never one it does that the person has (the user,
 *  2026-12-05). The résumé's own skills used to take every slot first, and
 *  an evidenced JD skill on an 18-skill résumé started off, or on but
 *  dropped by the merge. A JD skill nothing evidences starts off whatever
 *  the room: it waits for the person's yes.
 *
 *  Over the cap, the review once started with none kept until the user
 *  picked; "before" counts every skill, so the score fell. Order 1 keeps
 *  that from coming back. Returns a decision for every skill_keep, skill
 *  fix and skill_add it is given. */
export function startingSkillDecisions({
  original,
  matched,
  fixes,
  additions,
}: {
  original: string[];
  matched: string[];
  /** The run's skill fixes (type "skill"). */
  fixes: AtsFix[];
  /** Plain suggestions not on the résumé, in the run's order. */
  additions: string[];
}): Record<string, BulletDecision> {
  const isMatched = new Set(matched.map((m) => m.trim().toLowerCase()));
  const taken = new Set<string>();
  const out: Record<string, BulletDecision> = {};
  let room = MAX_MERGED_SKILLS;
  const offer = (key: string, name: string) => {
    const k = name.trim().toLowerCase();
    if (taken.has(k)) {
      out[key] = "reject";
      return;
    }
    taken.add(k);
    out[key] = room > 0 ? "accept" : "reject";
    if (room > 0) room--;
  };
  for (const s of original) if (isMatched.has(s.trim().toLowerCase())) offer(`skill_keep:${s}`, s);
  const vouched = fixes.filter((f) => f.default_accept).sort((a, b) => b.score_delta - a.score_delta);
  for (const f of vouched) offer(`fix:${f.id}`, f.text);
  for (const s of original) if (!isMatched.has(s.trim().toLowerCase())) offer(`skill_keep:${s}`, s);
  // A suggestion that is also a fix is the fix's chip (buildMergedContent).
  const fixNames = new Set(fixes.map((f) => f.text.trim().toLowerCase()));
  for (const s of additions) {
    if (fixNames.has(s.trim().toLowerCase())) out[`skill_add:${s}`] = "reject";
    else offer(`skill_add:${s}`, s);
  }
  for (const f of fixes) if (!(`fix:${f.id}` in out)) out[`fix:${f.id}`] = "reject";
  return out;
}

export interface BulletChange {
  key: string; // e.g. "exp0_b2", "exp0_p1_b0" or "skills"
  jobIdx: number; // -1 for skills
  bulletIdx: number; // -1 for skills
  /** The project inside the role, for a project's point; else undefined. */
  projectIdx?: number;
  jobTitle: string;
  company: string;
  original: string;
  tailored: string;
}

// "exp0_b2" / "exp0_p1_b0" / "proj1_b0" -> which section, which entry, which
// project inside a role (if any), which bullet. Mirrors _BULLET_ID_RE and
// _bullet_lists in apps/api/app/services/tailoring.py.
const _BULLET_KEY_RE = /^(exp|proj)(\d+)(?:_p(\d+))?_b(\d+)$/;

export interface BulletRef {
  section: "experience" | "projects";
  entryIdx: number;
  /** A project inside role `entryIdx`; null for the role's own points. */
  projectIdx: number | null;
  bulletIdx: number;
}

export function parseBulletKey(key: string): BulletRef | null {
  const m = _BULLET_KEY_RE.exec(key);
  if (!m || (m[1] === "proj" && m[3] !== undefined)) return null;
  return {
    section: m[1] === "exp" ? "experience" : "projects",
    entryIdx: Number(m[2]),
    projectIdx: m[3] === undefined ? null : Number(m[3]),
    bulletIdx: Number(m[4]),
  };
}

/** The bullet list a key points into, or undefined. */
function bulletList(content: ResumeContent, ref: BulletRef): string[] | undefined {
  const entry = content[ref.section]?.[ref.entryIdx] as { bullets?: string[]; projects?: WorkProject[] } | undefined;
  if (!entry) return undefined;
  return ref.projectIdx === null ? entry.bullets : entry.projects?.[ref.projectIdx]?.bullets;
}

/** `content` with the bullet `key` names set to `text` — a copy; unchanged
 * when the key doesn't resolve. */
export function withBulletText(content: ResumeContent, key: string, text: string): ResumeContent {
  const ref = parseBulletKey(key);
  if (!ref || bulletList(content, ref)?.[ref.bulletIdx] === undefined) return content;
  const swap = (bullets: string[]) => bullets.map((b, i) => (i === ref.bulletIdx ? text : b));
  if (ref.section === "projects") {
    return { ...content, projects: content.projects!.map((p, i) => (i === ref.entryIdx ? { ...p, bullets: swap(p.bullets) } : p)) };
  }
  return {
    ...content,
    experience: content.experience.map((role, i) => {
      if (i !== ref.entryIdx) return role;
      if (ref.projectIdx === null) return { ...role, bullets: swap(role.bullets) };
      return { ...role, projects: role.projects!.map((p, j) => (j === ref.projectIdx ? { ...p, bullets: swap(p.bullets) } : p)) };
    }),
  };
}

// Every bullet the tailoring pass actually rewrote, in the order the review
// screen lists them: each role's own points, then that role's projects',
// then the standalone projects' — the order of _bullet_lists in
// apps/api/app/services/tailoring.py. A rewritten bullet missing from this
// list is one that ships without the user ever seeing it, so every list must
// be walked here.
export function deriveBulletChanges(
  pendingContent: ResumeContent | null,
  originalContent: ResumeContent | null,
): BulletChange[] {
  return bulletPairs(pendingContent, originalContent).filter((p) => p.changed).map(({ changed: _, ...c }) => c);
}

/** The bullets tailoring left exactly as written — the review's "Not
 * changed" tab. They stay on the résumé; there is nothing to decide. */
export function deriveUnchangedBullets(
  pendingContent: ResumeContent | null,
  originalContent: ResumeContent | null,
): BulletChange[] {
  return bulletPairs(pendingContent, originalContent)
    .filter((p) => !p.changed && p.tailored.trim())
    .map(({ changed: _, ...c }) => c);
}

/** Every bullet of the tailored résumé beside the candidate's own, by review
 * key, and whether tailoring changed it. */
function bulletPairs(
  pendingContent: ResumeContent | null,
  originalContent: ResumeContent | null,
): (BulletChange & { changed: boolean })[] {
  if (!pendingContent || !originalContent) return [];
  const out: (BulletChange & { changed: boolean })[] = [];

  const walk = (
    bullets: string[] | undefined,
    originals: string[] | undefined,
    stem: string,
    at: { jobIdx: number; projectIdx?: number; jobTitle: string; company: string },
  ) => {
    (bullets ?? []).forEach((bullet, bulletIdx) => {
      const original = originals?.[bulletIdx] ?? "";
      // Compared as keyboard text: a point that differs only by a curly
      // quote or a long dash (typed before it was saved) wasn't rewritten.
      const changed = plainText(bullet.trim()) !== plainText(original.trim());
      out.push({ key: `${stem}_b${bulletIdx}`, bulletIdx, original, tailored: bullet, changed, ...at });
    });
  };

  (pendingContent.experience ?? []).forEach((job, i) => {
    const orig = originalContent.experience?.[i];
    const company = job?.company || orig?.company || "";
    walk(job.bullets, orig?.bullets, `exp${i}`, { jobIdx: i, jobTitle: job?.title || orig?.title || "Unknown Role", company });
    // A project's points say where they are: the role's company, then the
    // line the project prints ("Barclays · Banking · Module Lead").
    (job.projects ?? []).forEach((proj, j) => {
      const origProj = orig?.projects?.[j];
      walk(proj.bullets, origProj?.bullets, `exp${i}_p${j}`, {
        jobIdx: i, projectIdx: j, company,
        jobTitle: projectLine(proj) || (origProj ? projectLine(origProj) : "") || "Project",
      });
    });
  });
  (pendingContent.projects ?? []).forEach((proj, i) => {
    const orig = originalContent.projects?.[i];
    // Projects have no company — the name carries the grouping label, and an
    // empty company keeps the review screen's "Title · Company" join clean.
    walk(proj.bullets, orig?.bullets, `proj${i}`, { jobIdx: i, jobTitle: proj?.name || orig?.name || "Project", company: "" });
  });

  return out;
}

// Merge accepted bullet decisions into the original content — shared by
// generatePreview (renders a PDF from this) and reanalyzePreview (scores
// this against the JD). Never written to the resume store or backend.
// Exported for the review's wording checks, which must read exactly the
// résumé the user's current picks would produce.
export function buildMergedContent(
  pendingContent: ResumeContent,
  originalContent: ResumeContent,
  bulletDecisions: Record<string, BulletDecision>,
  suggestedSkills: string[],
  atsFixes: AtsFix[] = [],
  fixExperienceIndex: Record<string, number> = {},
  misc: MiscMerge = NO_MISC,
  /** The JD the résumé is tailored to: each role's projects that fit it
   *  best go first (orderProjectsForJd). Omitted, their order is kept. */
  jd?: { terms: readonly string[]; text?: string },
): ResumeContent {
  // Merge: use tailored bullet unless user rejected it. The keys mirror
  // _bullet_lists in apps/api/app/services/tailoring.py — every list the
  // pipeline rewrites (a role's points, its projects', a standalone
  // project's), since a rewrite the user can't reject ships silently.
  const merge = (bullets: string[], originals: string[] | undefined, stem: string) =>
    bullets.map((bullet, k) =>
      (bulletDecisions[`${stem}_b${k}`] ?? "accept") === "reject" ? (originals?.[k] ?? "") : bullet,
    );

  const mergedExperience = (pendingContent.experience ?? []).map((job, i) => {
    const orig = originalContent.experience?.[i];
    return {
      ...job,
      bullets: merge(job.bullets, orig?.bullets, `exp${i}`),
      ...(job.projects
        ? { projects: job.projects.map((p, j) => ({ ...p, bullets: merge(p.bullets, orig?.projects?.[j]?.bullets, `exp${i}_p${j}`) })) }
        : {}),
    };
  });
  const mergedProjects = pendingContent.projects?.map((p, i) => ({
    ...p,
    bullets: merge(p.bullets, originalContent.projects?.[i]?.bullets, `proj${i}`),
  }));

  // Summary: every tailoring run writes one (services/summary_writer.py),
  // and Rewrite/Humanize/a custom instruction in the review replace it.
  // Starts "accept" when it passed every check, "reject" when the run
  // flagged it (runTailoring). "reject" keeps the user's own text.
  const mergedSummary =
    (bulletDecisions["summary"] ?? "accept") === "reject"
      ? originalContent.summary
      : pendingContent.summary;

  // Skills: fully user-curated, both directions. "skill_keep" decisions
  // (see defaultSkillKeepDecision) let the user drop existing skills —
  // needed for a resume parsed/uploaded with more skills than
  // MAX_MERGED_SKILLS, where keeping literally everything would either
  // silently overflow the cap or (the previous bug) silently truncate the
  // user's own content. "skill_add" decisions (default reject) are the
  // opt-in suggested additions. The trailing slice is a backstop only —
  // the UI disables further selection once the shared budget is spent, so
  // this shouldn't normally trigger.
  const keepDefault = defaultSkillKeepDecision(originalContent.skills.length);
  const keptOriginalSkills = originalContent.skills.filter(
    (s) => (bulletDecisions[`skill_keep:${s}`] ?? keepDefault) === "accept",
  );
  // The same skill in other wording counts as kept (lib/skill-identity):
  // "jQuery" picked beside the résumé's "JQuery" listed it twice.
  const keptKeys = new Set(keptOriginalSkills.map(skillKey));
  // A suggestion that is also a skill fix is decided by the fix alone — the
  // review shows one chip for it, wired to `fix:${id}`. Counting its
  // `skill_add:` seed too meant deselecting the chip changed nothing.
  const fixSkillNames = new Set(
    atsFixes.filter((f) => f.type === "skill").map((f) => f.text.toLowerCase()),
  );
  const userSelectedSkills = suggestedSkills.filter(
    (s) =>
      bulletDecisions[`skill_add:${s}`] === "accept" &&
      !keptKeys.has(skillKey(s)) &&
      !fixSkillNames.has(s.toLowerCase()),
  );
  const mergedSkills = uniqueSkills([...keptOriginalSkills, ...userSelectedSkills]).slice(0, MAX_MERGED_SKILLS);

  // Fold in the accepted "gap → fix" items last, on top of the already-merged
  // pieces: a skill fix appends (under the cap, no dupes), a bullet fix
  // appends to its role (under the per-role cap), a headline fix replaces.
  const acceptedFixes = atsFixes.filter((f) => bulletDecisions[`fix:${f.id}`] === "accept");

  let headline = pendingContent.headline;
  const skillsWithFixes = [...mergedSkills];
  const expWithFixes = mergedExperience.map((e) => ({ ...e, bullets: [...e.bullets] }));

  for (const f of acceptedFixes) {
    if (f.type === "skill") {
      if (
        !skillsWithFixes.some((s) => skillKey(s) === skillKey(f.text)) &&
        skillsWithFixes.length < MAX_MERGED_SKILLS
      ) {
        skillsWithFixes.push(f.text);
      }
    } else if (f.type === "headline") {
      headline = f.text;
    } else if (f.type === "bullet") {
      // User's per-fix role pick wins; else the fix's own index; else the
      // most-recent role. A speculative bullet always lands somewhere now,
      // unless it just restates a bullet that role already has.
      const idx = fixExperienceIndex[f.id] ?? f.experience_index ?? 0;
      if (
        expWithFixes[idx] &&
        expWithFixes[idx].bullets.length < MAX_BULLETS_PER_ROLE &&
        !bulletAlreadyPresent(expWithFixes[idx].bullets, f.text)
      ) {
        expWithFixes[idx].bullets.push(f.text);
      }
    }
  }

  const merged: ResumeContent = {
    ...pendingContent,
    headline,
    experience: expWithFixes,
    // Only set when the résumé actually has projects — spreading
    // pendingContent already carries `projects: undefined` through otherwise,
    // and writing an explicit undefined key would change the JSON we POST.
    ...(mergedProjects ? { projects: mergedProjects } : {}),
    skills: skillsWithFixes,
    summary: mergedSummary,
  };
  // The profile's Miscellaneous points go in last, and only the ones ticked.
  const withMisc = applyMiscPoints(merged, misc, bulletDecisions);
  return jd ? orderProjectsForJd(withMisc, jd.terms, jd.text) : withMisc;
}

/** The profile's Miscellaneous points as buildMergedContent takes them. */
export interface MiscMerge {
  points: MiscPoint[];
  /** This review's destination picks by point id; absent = defaultDestination. */
  destinations: Record<string, MiscDestination>;
}
const NO_MISC: MiscMerge = { points: [], destinations: {} };

/** Folds the ticked (`misc:<id>` = "accept") Miscellaneous points into
 * `content` where each is headed: a bullet under its role or project (under
 * the per-role cap, and not if that entry already says it), an item in its
 * list section, or a skill (under the skills cap, no duplicates). A point
 * with no destination chosen goes nowhere. Returns `content` itself when
 * nothing is ticked, so a review that ignores them changes nothing. */
export function applyMiscPoints(
  content: ResumeContent,
  misc: MiscMerge,
  decisions: Record<string, BulletDecision>,
): ResumeContent {
  const ticked = misc.points.filter((p) => decisions[`misc:${p.id}`] === "accept");
  if (ticked.length === 0) return content;
  const out: ResumeContent = {
    ...content,
    experience: content.experience.map((e) => ({ ...e, bullets: [...e.bullets] })),
    ...(content.projects ? { projects: content.projects.map((p) => ({ ...p, bullets: [...p.bullets] })) } : {}),
    skills: [...content.skills],
  };
  const same = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase();
  for (const point of ticked) {
    const text = point.text.trim();
    const dest = misc.destinations[point.id] ?? defaultDestination(point, content);
    if (!text || !dest) continue;
    if (dest.startsWith("exp:") || dest.startsWith("proj:")) {
      const [kind, idx] = dest.split(":");
      const entry = (kind === "exp" ? out.experience : out.projects)?.[Number(idx)];
      if (entry && entry.bullets.length < MAX_BULLETS_PER_ROLE && !bulletAlreadyPresent(entry.bullets, text)) {
        entry.bullets.push(text);
      }
    } else if (dest === "skills") {
      if (out.skills.length < MAX_MERGED_SKILLS && !out.skills.some((s) => skillKey(s) === skillKey(text))) out.skills.push(text);
    } else if ((LIST_SECTIONS as readonly string[]).includes(dest)) {
      const key = dest as ListSection;
      const list = [...(out[key] ?? [])];
      if (!list.some((x) => same(x, text))) list.push(text);
      out[key] = list;
    }
  }
  return out;
}

/** The JD the review is tailoring to, for ordering each role's projects
 * by fit (buildMergedContent): its terms, and its text for the domain. */
export function jdForOrdering(s: { matchedSkills: string[]; missingSkills: string[]; jdText: string }) {
  return { terms: [...s.matchedSkills, ...s.missingSkills], text: s.jdText };
}

/** The steps "+N from tailoring" is broken into, in order. */
export const SCORE_STEPS = ["start", "headline", "summary", "reworded", "ai_points", "skills", "misc"] as const;
export type ScoreStepKey = (typeof SCORE_STEPS)[number];

export interface ScoreStep {
  key: ScoreStepKey;
  content: ResumeContent;
  accepted_bullet_ids: string[];
  accepted_fix_ids: string[];
}

/**
 * The review's résumé built up one kind of change at a time, for the score
 * breakdown: "start" has none of them (every rewrite off, no AI point, the
 * user's own summary and skills, no Miscellaneous point), then each step adds
 * the user's current choices for one kind — the headline, the summary for
 * the job, the reworded points, the AI-written points, skills, Miscellaneous
 * points. Each is built by buildMergedContent, so the last is exactly the
 * résumé being scored. A point's own badge is what turning that one point
 * off would change, so points sharing a job term each show ±0 — these steps
 * are what say where the rest of the gain came from.
 */
export function scoreSteps(
  pendingContent: ResumeContent,
  originalContent: ResumeContent,
  decisions: Record<string, BulletDecision>,
  suggestedSkills: string[],
  atsFixes: AtsFix[],
  fixExperienceIndex: Record<string, number>,
  misc: MiscMerge,
  jd?: { terms: readonly string[]; text?: string },
): ScoreStep[] {
  const rewriteKeys = deriveBulletChanges(pendingContent, originalContent).map((c) => c.key);
  const fixKeys = (type: AtsFix["type"]) => atsFixes.filter((f) => f.type === type).map((f) => `fix:${f.id}`);
  const groups: Record<Exclude<ScoreStepKey, "start">, string[]> = {
    headline: fixKeys("headline"),
    summary: ["summary"],
    reworded: rewriteKeys,
    ai_points: fixKeys("bullet"),
    skills: [
      ...fixKeys("skill"),
      ...suggestedSkills.map((s) => `skill_add:${s}`),
      ...originalContent.skills.map((s) => `skill_keep:${s}`),
    ],
    misc: misc.points.map((p) => `misc:${p.id}`),
  };
  // Nothing on: the résumé as the user wrote it.
  let stage: Record<string, BulletDecision> = {
    summary: "reject",
    ...Object.fromEntries(rewriteKeys.map((k) => [k, "reject" as const])),
    ...Object.fromEntries(atsFixes.map((f) => [`fix:${f.id}`, "reject" as const])),
    ...Object.fromEntries(suggestedSkills.map((s) => [`skill_add:${s}`, "reject" as const])),
    ...Object.fromEntries(originalContent.skills.map((s) => [`skill_keep:${s}`, "accept" as const])),
    ...Object.fromEntries(misc.points.map((p) => [`misc:${p.id}`, "reject" as const])),
  };
  const step = (key: ScoreStepKey, d: Record<string, BulletDecision>): ScoreStep => ({
    key,
    content: buildMergedContent(pendingContent, originalContent, d, suggestedSkills, atsFixes, fixExperienceIndex, misc, jd),
    accepted_bullet_ids: rewriteKeys.filter((k) => (d[k] ?? "accept") !== "reject"),
    accepted_fix_ids: atsFixes.filter((f) => d[`fix:${f.id}`] === "accept").map((f) => f.id),
  });
  const out: ScoreStep[] = [step("start", stage)];
  for (const key of SCORE_STEPS.slice(1) as Exclude<ScoreStepKey, "start">[]) {
    // The user's own choice for each of this kind, or the merge's default
    // where they made none.
    stage = { ...stage };
    for (const k of groups[key]) {
      if (k in decisions) stage[k] = decisions[k];
      else delete stage[k];
    }
    out.push(step(key, stage));
  }
  return out;
}

/** Rounded to one decimal, the precision the review shows the score at. */
export const tenth = (n: number) => Math.round(n * 10) / 10;

/** The review's "before" to one decimal. The JD page stores whole numbers;
 * the "start" step is the same score unrounded, so it stands in when the
 * two agree — otherwise "+0.2 from tailoring" would show with nothing on. */
export function preciseBefore(
  partScores: Partial<Record<ScoreStepKey, number>>,
  before: number | null,
): number | null {
  const start = partScores.start;
  if (before === null) return null;
  return start !== undefined && Math.round(start) === Math.round(before) ? tenth(start) : before;
}

/** What each step added: its score less the one before it, to one decimal.
 * The first is "start" less the review's own "before" — zero unless the two
 * disagree. */
export function scoreStepDeltas(
  partScores: Partial<Record<ScoreStepKey, number>>,
  before: number | null,
): { key: ScoreStepKey; delta: number }[] | null {
  if (before === null || SCORE_STEPS.some((k) => partScores[k] === undefined)) return null;
  return SCORE_STEPS.map((key, i) => ({
    key,
    delta: tenth(partScores[key]! - (i === 0 ? before : partScores[SCORE_STEPS[i - 1]]!)),
  }));
}

/** The numbers shown, after a re-score: kept as they are, except a point not
 * measured yet, or whose text changed since. */
export function holdDeltas(
  shown: Record<string, number>,
  live: Record<string, number>,
  edited: Record<string, true>,
): Record<string, number> {
  const out = { ...live, ...shown };
  for (const key of Object.keys(live)) if (key in edited) out[key] = live[key]!;
  return out;
}

/** The current review's Miscellaneous state, for buildMergedContent. */
function miscMerge(s: { miscPoints: MiscPoint[]; miscDestinations: Record<string, MiscDestination> }): MiscMerge {
  return { points: s.miscPoints, destinations: s.miscDestinations };
}

interface TailoringState {
  jdId: string | null;
  jdText: string;
  companyName: string;
  sessionId: string | null;
  /** The résumé saved in the profile, measured against this JD — what the JD
   * Analyzer's "Profile Match & Keywords" shows.
   *
   * Separate from atsScore, matchedSkills and missingSkills, which track the
   * *tailored* résumé through the review and are overwritten the moment a
   * tailoring run completes. Sharing one slot meant tailoring silently moved
   * the analyzer's gauge: it reported the tailored résumé's score as the
   * profile's, for a tailored résumé that had never been saved. Written only
   * by an analysis of the saved résumé; a tailoring run never touches it. */
  profileAnalysis: {
    atsScore: number;
    matchedSkills: string[];
    missingSkills: string[];
  } | null;
  atsScore: number | null;
  /** The score before tailoring ran. Paired with atsScore this is the
   * lift — the product's core claim, and previously never returned. */
  atsScoreBefore: number | null;
  /** True when the last re-score attempt failed, so the projected number
   * on screen no longer describes the current selections. Any failure
   * used to be swallowed, leaving a stale figure looking authoritative. */
  projectedScoreStale: boolean;
  /** What each fix is worth GIVEN everything currently selected, keyed by
   * fix id — the points ticking it would add, or (if already on) the points
   * unticking it would cost. Recomputed on every tick.
   *
   * AtsFix.score_delta is the pipeline-time value, measured once against one
   * fixed hypothetical: every rewrite accepted and no fixes applied. It stops
   * being true the moment the user changes anything, which is why two fixes
   * closing the same gap each advertised the full points and only the first
   * delivered. Empty until the first re-score lands. */
  fixDeltas: Record<string, number>;
  /** The same, for each rewritten bullet, keyed by review id ("exp0_b2").
   * The pipeline measures a rewrite as a leave-one-out from the all-accepted
   * state, so with other rewrites off it understates what this one is worth —
   * a bullet badged +8 moved the score +18. */
  bulletDeltas: Record<string, number>;
  /** The "+N pts" on each card, by fix id and by review id: the values the
   * first re-score of the run measured, held from then on. Recomputing them
   * on every tick changed the numbers on points nobody had touched. The live
   * values above still rank, auto-select and say when a point's gap has been
   * covered by another. A point whose text changes is measured again. */
  shownFixDeltas: Record<string, number>;
  shownBulletDeltas: Record<string, number>;
  /** The JD items each point targets, with importance and weight, from the
   * re-score: rewrites by review key, AI fixes as "fix:<id>". The cards'
   * chips, impact dots and order come from these. */
  pointTargets: Record<string, PointTarget[]>;
  /** AI-written points the user confirmed ("I have actually done this"), by
   * fix id. Auto-select switches these on; the rest wait for a yes. */
  vouchedFixes: Record<string, boolean>;
  setVouched: (fixId: string, yes: boolean) => void;
  /** Points whose text changed since their number was measured, by the same
   * ids: the next re-score gives them a new one. */
  deltasToRefresh: Record<string, true>;
  /** True from the moment a re-score is scheduled until it lands or fails —
   * the review shows the number as updating rather than settled. */
  isProjecting: boolean;
  matchedSkills: string[];
  missingSkills: string[];
  companyKeywords: string[];
  // Per-JD term importance from POST /ai/analyze, keyed by the lowercased
  // term. Drives the High/Medium/Low marks on the matched/missing chips.
  jdImportance: Record<string, ImportanceLevel>;
  suggestedSkills: string[];  // skills Agent 2 suggests — user opts in per chip
  // Post-tailor "gap → fix" list: accept/reject entries for skills to add,
  // proposed bullets, and a headline. Empty for sessions tailored before this
  // shipped. Each fix's decision lives in bulletDecisions under `fix:${id}`.
  atsFixes: AtsFix[];
  // {original_bullet_id: "high"|"medium"|"low"} — importance mark for each
  // existing résumé bullet, shown in the bullet review list.
  bulletImportance: Record<string, ImportanceLevel>;
  /** Rewrites the server's fact-lock rejected; those bullets kept their
   * original text. Shown in review so a bullet left unchanged reads as a
   * deliberate, explained decision rather than the pipeline doing nothing. */
  revertedBullets: RevertedBullet[];
  /** Why each bullet was transformed, keyed by bullet id. Shown per bullet in
   * review so a rewrite reads as a reasoned change rather than "trust me". */
  bulletRationale: Record<string, BulletRationale>;
  /** For bullets that still carry no number: a question asking the user for
   * one, keyed by bullet id. The AI may never invent a figure; this is how
   * the résumé gets quantified with real ones. */
  quantifyPrompts: Record<string, string>;
  /** This run's English-fluency grading (by bullet id) and what polishing
   * below-target points cost. `{}` on sessions tailored before it shipped,
   * or on sessions from before this field was added to the store. */
  fluencyGrades: Partial<FluencyGrades>;
  // Running JD match score for the résumé with the current picks, to one
  // decimal — pure server re-score (POST /ai/project-score), null until
  // computed. Every kept point moves it (services/ats.with_evidence).
  projectedAtsScore: number | null;
  /** The review's "before" to one decimal: the résumé re-scored with nothing
   * on, when that is the same score as atsScoreBefore (only finer). */
  exactScoreBefore: number | null;
  /** What each kind of change added to the score, in order (scoreSteps);
   *  null until a re-score with the breakdown lands. */
  scoreBreakdown: { key: ScoreStepKey; delta: number }[] | null;
  // Per-bullet-fix role override: {fixId: experienceIndex}. Set by the review
  // screen's role dropdown; buildMergedContent places the bullet there.
  fixExperienceIndex: Record<string, number>;
  humanizeLevel: number;
  isLoading: boolean;
  isAnalyzing: boolean;
  isApplying: boolean;
  isReanalyzing: boolean;
  error: string | null;

  // Pending review state — populated after tailoring, cleared after save/discard
  pendingContent: ResumeContent | null;
  bulletDecisions: Record<string, BulletDecision>;
  /** The profile's Miscellaneous points, offered in the review under
   * `misc:<id>` decisions that start off. ReviewShell keeps this in step
   * with the career profile; it outlives a review, since it is profile data. */
  miscPoints: MiscPoint[];
  /** This review's destination picks for those points, by id. */
  miscDestinations: Record<string, MiscDestination>;
  // The merged (accepted-bullets-applied) content behind the current preview —
  // this is what a later "Save" would persist. Never written to the resume
  // store or backend until the user explicitly saves.
  mergedContent: ResumeContent | null;
  previewPdfUrl: string | null;

  setJd: (id: string, text: string) => void;
  setCompanyName: (name: string) => void;
  /** Hydrate analysis results directly — used when navigating from the JD
   * detail page (which runs its own react-query analysis) to the studio. */
  setAnalysisResults: (results: {
    atsScore: number | null;
    matchedSkills: string[];
    missingSkills: string[];
    companyKeywords: string[];
    jdImportance?: Record<string, ImportanceLevel>;
  }) => void;
  setHumanizeLevel: (n: number) => void;
  setBulletDecision: (key: string, decision: BulletDecision) => void;
  setMiscPoints: (points: MiscPoint[]) => void;
  /** Where a Miscellaneous point goes on this résumé. */
  setMiscDestination: (id: string, destination: MiscDestination) => void;
  /** Accept/reject a single "gap → fix" item (stored under `fix:${id}`) and
   * kick off a debounced projected-score re-score. */
  setFixDecision: (id: string, decision: BulletDecision) => void;
  /** Pick which experience entry a bullet fix should be added under. */
  setFixExperienceIndex: (id: string, experienceIndex: number) => void;
  /** Re-run the debounced projected-score re-score for the current accepted
   * fixes — for callers that change fix decisions in bulk (e.g. Auto-select). */
  refreshProjectedScore: () => void;
  setAllBulletDecisions: (changes: BulletChange[], decision: BulletDecision) => void;
  applyBulletDecisions: (decisions: Record<string, BulletDecision>) => void;
  /** Replace one bullet's text, addressed by its review key ("exp0_b2",
   * "proj1_b0"). Keyed, not by bare index — a project and an experience
   * entry can share an index, and addressing by index sent a project
   * bullet's rewrite into the wrong section. */
  updatePendingBullet: (key: string, text: string) => void;
  /** Replace an AI-written point's text — after "Add my number" fitted the
   * candidate's own figure into it. */
  updateFixText: (id: string, text: string) => void;
  updatePendingSummary: (text: string) => void;
  /** The review's "Rewrite for this job": the summary writer for this run's
   * job (3 credits), from the résumé as the user wrote it. The new summary
   * goes on the card, switched off when a check failed; returns the
   * checks' problems. Throws when it couldn't be written. With `rework`
   * (Humanize, a custom instruction) it reworks the card's summary instead,
   * under the same rules and checks. */
  rewriteSummaryForJob: (rework?: SummaryRework) => Promise<{ summary: string; problems: string[] }>;
  runAnalysis: (resumeId: string) => Promise<void>;
  /** fresh skips the server's reuse of an identical earlier run and
   * spends a credit on new wording — "Try another version". */
  runTailoring: (resumeId: string, opts?: { fresh?: boolean }) => Promise<void>;
  /** True when the last run was an identical earlier one handed back by the
   * server (same résumé, JD and settings): no credit spent, same wording. */
  reusedRun: boolean;
  /** Renders a PDF preview of the accepted changes. Does NOT touch the
   * resume store or persist anything — the original resume is untouched
   * until saveTailoredResume is explicitly called. */
  generatePreview: (resumeId: string) => Promise<void>;
  /** The review's "Apply": folds every accepted rewrite, skill and fix into
   * the résumé and loads it into resume-store as an unsaved draft for the JD
   * (startDraft), so the source résumé is never autosaved over. Returns false
   * when there is no review, no résumé loaded, or no JD to save it to. */
  commitReview: () => boolean;
  /** Re-scores the resume exactly as currently shown in review (accepted/
   * rejected/humanized bullets, still unsaved) against the JD. Updates
   * atsScore/matchedSkills/missingSkills/companyKeywords in place; persists
   * nothing. */
  reanalyzePreview: (resumeId: string) => Promise<void>;
  /** Persists the previewed content — either overwriting the original resume
   * ("update") or creating a brand-new resume record ("new"), the user's
   * explicit choice. Returns the id of the resume the content now lives in. */
  saveTailoredResume: (
    resumeId: string,
    mode: "update" | "new",
    newTitle?: string
  ) => Promise<string>;
  discardPending: () => void;
  resetStore: () => void;
}

export const useTailoringStore = create<TailoringState>((set, get) => ({
  reusedRun: false,
  isProjecting: false,
  jdId: null,
  jdText: "",
  companyName: "",
  sessionId: null,
  atsScore: null,
  profileAnalysis: null,
  matchedSkills: [],
  missingSkills: [],
  companyKeywords: [],
  jdImportance: {},
  suggestedSkills: [],
  atsFixes: [],
  bulletImportance: {},
  revertedBullets: [],
  bulletRationale: {},
  quantifyPrompts: {},
  fluencyGrades: {},
  atsScoreBefore: null,
  projectedScoreStale: false,
  fixDeltas: {},
  bulletDeltas: {},
  shownFixDeltas: {},
  shownBulletDeltas: {},
  deltasToRefresh: {},
  pointTargets: {},
  vouchedFixes: {},
  exactScoreBefore: null,
  projectedAtsScore: null,
  scoreBreakdown: null,
  fixExperienceIndex: {},
  humanizeLevel: 50,
  isLoading: false,
  isAnalyzing: false,
  isApplying: false,
  isReanalyzing: false,
  error: null,
  pendingContent: null,
  bulletDecisions: {},
  miscPoints: [],
  miscDestinations: {},
  mergedContent: null,
  previewPdfUrl: null,

  setJd: (id, text) => {
    const current = get();
    // Only reset analysis results if setting a genuinely different JD
    const isDifferentJd = (id !== "" && id !== current.jdId) || text.trim() !== current.jdText.trim();
    set({
      jdId: id,
      jdText: text,
      // Only a move to another JD clears the company. Typing or pasting into
      // a JD box calls setJd("", text) per keystroke, and clearing on that
      // wiped a company entered before the JD was pasted. ("" and the initial
      // null are both "no saved JD".)
      companyName: (id || null) !== (current.jdId || null) ? "" : current.companyName,
      profileAnalysis: isDifferentJd ? null : current.profileAnalysis,
      atsScore: isDifferentJd ? null : current.atsScore,
      matchedSkills: isDifferentJd ? [] : current.matchedSkills,
      missingSkills: isDifferentJd ? [] : current.missingSkills,
      companyKeywords: isDifferentJd ? [] : current.companyKeywords,
      jdImportance: isDifferentJd ? {} : current.jdImportance,
      suggestedSkills: isDifferentJd ? [] : current.suggestedSkills,
      atsFixes: isDifferentJd ? [] : current.atsFixes,
      bulletImportance: isDifferentJd ? {} : current.bulletImportance,
      projectedAtsScore: isDifferentJd ? null : current.projectedAtsScore,
      scoreBreakdown: isDifferentJd ? null : current.scoreBreakdown,
      fixExperienceIndex: isDifferentJd ? {} : current.fixExperienceIndex,
      pendingContent: null,
      sessionId: isDifferentJd ? null : current.sessionId,
      bulletDecisions: {},
      miscDestinations: {},
      mergedContent: null,
      previewPdfUrl: null,
      error: null,
    });
  },
  setCompanyName: (name) => set({ companyName: name }),
  setHumanizeLevel: (n) => set({ humanizeLevel: n }),
  // Both callers pass an analysis of the *saved* résumé — the JD detail
  // page's own query, and the analyzer re-seeding after setJd cleared it — so
  // this records the profile analysis as well as the review's context.
  setAnalysisResults: ({ atsScore, matchedSkills, missingSkills, companyKeywords, jdImportance }) =>
    set({
      // A null score is "no analysis", not an analysis scoring nothing.
      ...(atsScore !== null ? { profileAnalysis: { atsScore, matchedSkills, missingSkills } } : {}),
      atsScore,
      matchedSkills,
      missingSkills,
      companyKeywords,
      jdImportance: jdImportance ?? {},
    }),
  // Any edit made after a preview was already rendered invalidates that
  // preview — it was built from a snapshot of pendingContent/bulletDecisions
  // at generatePreview time, so a later Humanize/Rewrite/accept-reject/skill
  // toggle would otherwise leave the visible PDF (and, worse, whatever
  // saveTailoredResume would persist) silently out of sync with what's on
  // screen. Clearing previewPdfUrl flips the review panel back to offering
  // "Preview Tailored Resume" so the user has an obvious way to regenerate.
  setVouched: (fixId, yes) => set((s) => ({ vouchedFixes: { ...s.vouchedFixes, [fixId]: yes } })),
  setBulletDecision: (key, decision) => {
    set((s) => ({ bulletDecisions: { ...s.bulletDecisions, [key]: decision }, previewPdfUrl: null }));
    useResumeStore.getState().setPdfSignedUrl(null);
    // Accepting or rejecting a rewrite changes the résumé being scored, so
    // the projected number has to move with it — not only with fix toggles.
    get().refreshProjectedScore();
  },
  setMiscPoints: (points) => {
    const { miscPoints, bulletDecisions } = get();
    if (JSON.stringify(points) === JSON.stringify(miscPoints)) return;
    set({ miscPoints: points });
    // Only a ticked point being edited or removed changes the résumé scored.
    if (miscPoints.some((p) => bulletDecisions[`misc:${p.id}`] === "accept")) get().refreshProjectedScore();
  },
  setMiscDestination: (id, destination) => {
    set((s) => ({ miscDestinations: { ...s.miscDestinations, [id]: destination }, previewPdfUrl: null }));
    useResumeStore.getState().setPdfSignedUrl(null);
    if (get().bulletDecisions[`misc:${id}`] === "accept") get().refreshProjectedScore();
  },
  refreshProjectedScore: () => {
    const {
      sessionId, atsFixes, bulletDecisions, pendingContent,
      suggestedSkills, fixExperienceIndex, atsScoreBefore, atsScore,
    } = get();
    if (!sessionId) return;
    const acceptedIds = atsFixes
      .map((f) => f.id)
      .filter((fid) => bulletDecisions[`fix:${fid}`] === "accept");
    // Score the résumé as the review screen actually shows it — accepted /
    // rejected rewrites, chosen skills, role overrides and inline edits all
    // folded in. Falls back to the server-side (all-accepted + fix ids) path
    // when there's nothing merged yet to send.
    const originalContent = useResumeStore.getState().content;
    const merged =
      pendingContent && originalContent
        ? buildMergedContent(
            pendingContent, originalContent, bulletDecisions,
            suggestedSkills, atsFixes, fixExperienceIndex, miscMerge(get()), jdForOrdering(get()),
          )
        : undefined;
    if (_projectScoreTimer) clearTimeout(_projectScoreTimer);
    set({ isProjecting: true });
    _projectScoreTimer = setTimeout(async () => {
      const seq = ++_projectScoreSeq;
      // As they stand when this is sent: a point edited while it is out
      // waits for the next.
      const edited = get().deltasToRefresh;
      try {
        const changes =
          pendingContent && originalContent
            ? deriveBulletChanges(pendingContent, originalContent)
            : [];
        const acceptedBulletIds =
          pendingContent && originalContent
            ? changes
                .filter((c) => (bulletDecisions[c.key] ?? "accept") !== "reject")
                .map((c) => c.key)
            : undefined;
        // The candidate's own text per rewrite: the session keeps only the
        // tailored side, so this is what lets the server price "turned off".
        const originalBullets = Object.fromEntries(changes.map((c) => [c.key, c.original]));
        // The same résumé built up one kind of change at a time, so the
        // review can say what each kind added (scoreSteps).
        const steps =
          pendingContent && originalContent
            ? scoreSteps(
                pendingContent, originalContent, bulletDecisions, suggestedSkills, atsFixes,
                fixExperienceIndex, miscMerge(get()), jdForOrdering(get()),
              )
            : undefined;
        const { projected_score, projected_score_exact, fix_deltas, bullet_deltas, part_scores, point_targets } =
          await apiClient.projectScore(
          sessionId, acceptedIds, merged, acceptedBulletIds, originalBullets, steps,
        );
        if (seq !== _projectScoreSeq) return;
        set((s) => ({
          projectedAtsScore: projected_score_exact ?? projected_score,
          projectedScoreStale: false,
          ...(point_targets ? { pointTargets: point_targets } : {}),
          exactScoreBefore: preciseBefore(part_scores ?? {}, atsScoreBefore ?? atsScore),
          isProjecting: false,
          // Kept as they were if the server sent none (an older deploy), so
          // the badges fall back to the pipeline values rather than to zero.
          ...(fix_deltas ? { fixDeltas: fix_deltas } : {}),
          ...(bullet_deltas ? { bulletDeltas: bullet_deltas } : {}),
          ...(fix_deltas ? { shownFixDeltas: holdDeltas(s.shownFixDeltas, fix_deltas, edited) } : {}),
          ...(bullet_deltas ? { shownBulletDeltas: holdDeltas(s.shownBulletDeltas, bullet_deltas, edited) } : {}),
          deltasToRefresh: s.deltasToRefresh === edited
            ? {}
            : Object.fromEntries(Object.entries(s.deltasToRefresh).filter(([k]) => !(k in edited))),
          scoreBreakdown: scoreStepDeltas(part_scores ?? {}, preciseBefore(part_scores ?? {}, atsScoreBefore ?? atsScore)),
        }));
      } catch (e) {
        // Keep the last number (better than blanking the UI) but mark it stale
        // so the screen can say so. Swallowing this is what made a failing
        // re-score look like a score that simply never moves.
        console.warn("projected score refresh failed", e);
        if (seq !== _projectScoreSeq) return;
        set({ projectedScoreStale: true, isProjecting: false });
      }
    }, 400);
  },
  setFixDecision: (id, decision) => {
    set((s) => ({
      bulletDecisions: { ...s.bulletDecisions, [`fix:${id}`]: decision },
      previewPdfUrl: null,
    }));
    useResumeStore.getState().setPdfSignedUrl(null);
    get().refreshProjectedScore();
  },
  setFixExperienceIndex: (id, experienceIndex) => {
    set((s) => ({
      fixExperienceIndex: { ...s.fixExperienceIndex, [id]: experienceIndex },
      previewPdfUrl: null,
    }));
    useResumeStore.getState().setPdfSignedUrl(null);
  },
  setAllBulletDecisions: (changes, decision) => {
    const decisions: Record<string, BulletDecision> = {};
    for (const c of changes) decisions[c.key] = decision;
    set((s) => ({ bulletDecisions: { ...s.bulletDecisions, ...decisions }, previewPdfUrl: null }));
    useResumeStore.getState().setPdfSignedUrl(null);
    get().refreshProjectedScore();
  },
  // Merges an arbitrary key→decision map in one update — for bulk actions
  // that set a MIX of accept/reject in a single click (e.g. "auto-select
  // top N skills": some skills flip to accept, others flip to reject, all
  // at once), unlike setAllBulletDecisions above which applies one uniform
  // decision to a list of keys.
  applyBulletDecisions: (decisions) => {
    set((s) => ({ bulletDecisions: { ...s.bulletDecisions, ...decisions }, previewPdfUrl: null }));
    useResumeStore.getState().setPdfSignedUrl(null);
    get().refreshProjectedScore();
  },

  updatePendingBullet: (key, text) => {
    const { pendingContent } = get();
    if (!pendingContent) return;
    const updated = withBulletText(pendingContent, key, text);
    if (updated === pendingContent) return;
    set((s) => ({
      pendingContent: updated,
      previewPdfUrl: null,
      deltasToRefresh: { ...s.deltasToRefresh, [key]: true },
    }));
    useResumeStore.getState().setPdfSignedUrl(null);
    get().refreshProjectedScore();
  },

  updateFixText: (id, text) => {
    set((s) => ({
      atsFixes: s.atsFixes.map((f) => (f.id === id ? { ...f, text } : f)),
      previewPdfUrl: null,
      deltasToRefresh: { ...s.deltasToRefresh, [id]: true },
    }));
    useResumeStore.getState().setPdfSignedUrl(null);
    get().refreshProjectedScore();
  },

  rewriteSummaryForJob: async (rework) => {
    const original = useResumeStore.getState().content;
    const { sessionId } = get();
    if (!original || !sessionId) throw new Error("this tailoring run isn't loaded");
    const out = await apiClient.writeSummary(original, sessionId, rework);
    get().updatePendingSummary(out.summary);
    get().setBulletDecision("summary", out.problems.length > 0 ? "reject" : "accept");
    queryClient.invalidateQueries({ queryKey: ["subscription"] });
    return out;
  },

  updatePendingSummary: (text) => {
    const { pendingContent } = get();
    if (!pendingContent) return;
    set({ pendingContent: { ...pendingContent, summary: text }, previewPdfUrl: null });
    useResumeStore.getState().setPdfSignedUrl(null);
    get().refreshProjectedScore();
  },

  // Helper to ensure job description is saved to backend if not already persisted
  runAnalysis: async (resumeId: string) => {
    // Identity token for this call — unlike runTailoring's isLoading guard,
    // setJd() doesn't reset isAnalyzing, so a stale response has no flag to
    // check against. jdText changes on every keystroke once the JD Analyzer
    // textarea's content diverges from what's stored, so it's a reliable
    // "is this still the JD I was asked to analyze" check even for an
    // unsaved JD (jdId "" the whole time).
    const startedForJdText = get().jdText;
    let { jdId } = get();
    const { jdText, companyName } = get();

    if (!jdId) {
      if (!jdText.trim()) {
        set({ error: "No job description selected" });
        return;
      }
      try {
        const title = jdText.trim().split("\n")[0].slice(0, 120) || "Untitled JD";
        // The company typed with a pasted JD is saved to it, so it prefills next time.
        const jd = await apiClient.createJd({
          title, raw_text: jdText, ...(companyName.trim() ? { company_name: companyName.trim() } : {}),
        });
        if (get().jdText !== startedForJdText) return;
        jdId = jd.id;
        set({ jdId });
      } catch (e: unknown) {
        if (get().jdText !== startedForJdText) return;
        set({ error: e instanceof Error ? e.message : "Failed to save job description" });
        return;
      }
    }

    set({
      isAnalyzing: true,
      error: null,
      atsScore: null,
      profileAnalysis: null,
      matchedSkills: [],
      missingSkills: [],
      companyKeywords: [],
      jdImportance: {},
      sessionId: null,
    });
    try {
      const result = await apiClient.analyzeJd(resumeId, jdId, companyName || undefined);
      // A fresh analysis costs a credit (a cached one is free).
      queryClient.invalidateQueries({ queryKey: ["subscription"] });
      refreshJobCompany(jdId, companyName);
      if (get().jdText !== startedForJdText) return;
      set({
        // Recorded twice on purpose: profileAnalysis is the analyzer's own
        // record, which nothing else may overwrite, while the flat fields
        // seed the review's context until a tailoring run replaces them.
        profileAnalysis: {
          atsScore: result.ats_score,
          matchedSkills: result.matched_skills,
          missingSkills: result.missing_skills,
        },
        atsScore: result.ats_score,
        matchedSkills: result.matched_skills,
        missingSkills: result.missing_skills,
        companyKeywords: result.company_keywords ?? [],
        jdImportance: (result.importance ?? {}) as Record<string, ImportanceLevel>,
        isAnalyzing: false,
      });
    } catch (e: unknown) {
      if (get().jdText !== startedForJdText) return;
      set({
        error: e instanceof Error ? e.message : "Analysis failed",
        isAnalyzing: false,
      });
    }
  },

  runTailoring: async (resumeId: string, opts?: { fresh?: boolean }) => {
    // One run at a time, claimed before the first await: a second call while
    // one is starting (a double click, two buttons) would start — and pay
    // 10 credits for — a second run. The button's own `disabled` only
    // catches up after a render.
    if (get().isLoading) return;
    set({ isLoading: true });

    let { jdId } = get();
    const { jdText, humanizeLevel, companyName } = get();

    if (!jdId) {
      if (!jdText.trim()) {
        set({ error: "No job description selected", isLoading: false });
        return;
      }
      try {
        const title = jdText.trim().split("\n")[0].slice(0, 120) || "Untitled JD";
        // The company typed with a pasted JD is saved to it, so it prefills next time.
        const jd = await apiClient.createJd({
          title, raw_text: jdText, ...(companyName.trim() ? { company_name: companyName.trim() } : {}),
        });
        jdId = jd.id;
        set({ jdId });
      } catch (e: unknown) {
        set({ error: e instanceof Error ? e.message : "Failed to save job description", isLoading: false });
        return;
      }
    }

    set({
      isLoading: true,
      error: null,
      atsScore: null,
      matchedSkills: [],
      missingSkills: [],
      companyKeywords: [],
      jdImportance: {},
      suggestedSkills: [],
      atsFixes: [],
      bulletImportance: {},
  revertedBullets: [],
  bulletRationale: {},
  quantifyPrompts: {},
  fluencyGrades: {},
  atsScoreBefore: null,
  projectedScoreStale: false,
  fixDeltas: {},
  bulletDeltas: {},
  shownFixDeltas: {},
  shownBulletDeltas: {},
  deltasToRefresh: {},
  pointTargets: {},
  vouchedFixes: {},
  exactScoreBefore: null,
      projectedAtsScore: null,
      scoreBreakdown: null,
      fixExperienceIndex: {},
      sessionId: null,
      pendingContent: null,
      reusedRun: false,
      bulletDecisions: {},
      miscDestinations: {},
      mergedContent: null,
      previewPdfUrl: null,
    });

    let started: { session_id: string; status: string; reused?: boolean };
    try {
      started = await apiClient.tailorResume(
        resumeId,
        jdId,
        humanizeLevel,
        companyName || undefined,
        opts?.fresh ?? false,
      );
      refreshJobCompany(jdId, companyName);
    } catch (e: unknown) {
      set({ error: e instanceof Error ? e.message : "Tailoring failed", isLoading: false });
      return;
    }

    // Poll GET /ai/sessions/{id} — the background job on the server can take
    // 30-90s+ (chained LLM calls), well past what a single HTTP request can
    // wait on Render's proxy. See routers/ai.py's _run_tailoring_background
    // for why this exists. The "Tailor Resume" button is disabled while
    // isLoading is true, so this can't overlap with a second call.
    const POLL_INTERVAL_MS = 3000;
    // A tailor takes up to ~90s, a long résumé with a company's first research
    // a little more; the page waits 4 minutes before it stops. Pressing Tailor
    // again picks the same run back up on the server, at no extra credits.
    const MAX_ATTEMPTS = 80;
    const MAX_CONSECUTIVE_FAILURES = 3; // tolerate transient blips (dropped connection, proxy 502)

    let consecutiveFailures = 0;

    for (let attempt = 0; attempt < MAX_ATTEMPTS; attempt++) {
      // Race Condition Guard: If the user reset store or started another operation, abort polling update
      if (!get().isLoading) return;

      let session;
      try {
        session = await apiClient.getSession(started.session_id);
        consecutiveFailures = 0;
      } catch (e: unknown) {
        consecutiveFailures++;
        if (consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) {
          if (get().isLoading) {
            set({ error: e instanceof Error ? e.message : "Tailoring failed", isLoading: false });
          }
          return;
        }
        // Not yet at the limit — treat like a "still pending" tick and retry.
        if (attempt < MAX_ATTEMPTS - 1) {
          await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS));
        }
        continue;
      }

      // Check again if state was reset during async await
      if (!get().isLoading) return;

      if (session.status === "completed") {
        const initialDecisions: Record<string, BulletDecision> = {};
        if (session.tailored_content) {
          const originalContent = useResumeStore.getState().content;
          if (originalContent && Array.isArray(originalContent.experience)) {
            // Every section the pipeline rewrites — see deriveBulletChanges,
            // which decides what the review screen lists off the same keys.
            // A rewrite that only rewords starts accepted; one that puts a JD
            // term into the text the résumé never mentions is a new claim,
            // and starts unticked until the user vouches for it.
            const rationale = (session.bullet_rationale ?? {}) as Record<string, BulletRationale>;
            const jdTerms = [...(session.matched_skills ?? []), ...(session.missing_skills ?? [])];
            // And one the fact-lock flagged (an invented number or ending) is
            // kept for the candidate to judge, so it starts unticked too.
            const flagged = new Set((session.reverted_bullets ?? []).map((r) => r.bullet_id));
            // Tailoring never starts the résumé below where it was: a
            // rewrite that scores lower than the original starts unticked.
            for (const change of deriveBulletChanges(session.tailored_content, originalContent)) {
              const { kind } = classifyChange(change, rationale[change.key], originalContent, jdTerms);
              initialDecisions[change.key] =
                kind === "reworded" && !flagged.has(change.key) && !rationale[change.key]?.lowers_score
                  ? "accept" : "reject";
            }
            // The summary tailoring wrote: on when every check passed, off
            // (the user's own stays) when one failed — the card says why.
            initialDecisions["summary"] = flagged.has("summary") ? "reject" : "accept";
            const originalSkills = originalContent.skills || [];
            const originalSkillsSet = new Set(originalSkills);
            const tailoredSkillsSet = new Set(session.tailored_content.skills || []);
            // suggested_skills are the skills Agent 2 judged plausible from
            // the résumé itself: on while there's room, since with them off
            // the "after" score measured rewording alone. Past the cap the
            // merge drops them anyway, and showing them on misstated the list.
            const additions = [
              ...(session.tailored_content.skills || []),
              ...(session.suggested_skills || []),
            ].filter((s, i, all) => !originalSkillsSet.has(s) && all.indexOf(s) === i);
            // The 20 slots go to the job's skills first — the résumé's and
            // the ones the person has — and a skill this job doesn't ask for
            // is what's left off (startingSkillDecisions).
            Object.assign(initialDecisions, startingSkillDecisions({
              original: originalSkills,
              matched: session.matched_skills ?? [],
              fixes: ((session.ats_fixes ?? []) as AtsFix[]).filter((f) => f.type === "skill"),
              additions,
            }));
            for (const s of originalSkills) {
              if (!tailoredSkillsSet.has(s)) initialDecisions[`skill_rm:${s}`] = "reject";
            }
          }
        }
        // No original to measure room against: suggestions start on, as before.
        for (const s of session.suggested_skills || []) {
          if (!(`skill_add:${s}` in initialDecisions)) initialDecisions[`skill_add:${s}`] = "accept";
        }

        // Seed each gap → fix decision from the backend's default_accept
        // (only grounded bullet fixes pre-accept; everything else starts off).
        const atsFixes = (session.ats_fixes ?? []) as AtsFix[];
        for (const f of atsFixes) {
          // A skill fix is already decided with the skills' room, above.
          if (!(`fix:${f.id}` in initialDecisions)) initialDecisions[`fix:${f.id}`] = f.default_accept ? "accept" : "reject";
        }

        // A completed tailor just spent credits server-side — refresh the
        // cached balance so the credit meter updates now, not on next focus.
        queryClient.invalidateQueries({ queryKey: ["subscription"] });

        set({
          sessionId: session.session_id,
          atsScore: session.ats_score,
          matchedSkills: session.matched_skills ?? [],
          missingSkills: session.missing_skills ?? [],
          companyKeywords: session.company_keywords ?? [],
          suggestedSkills: session.suggested_skills ?? [],
          atsFixes,
          bulletImportance: (session.bullet_importance ?? {}) as Record<string, ImportanceLevel>,
          atsScoreBefore: session.ats_score_before ?? null,
          revertedBullets: session.reverted_bullets ?? [],
          bulletRationale: session.bullet_rationale ?? {},
          quantifyPrompts: session.quantify_prompts ?? {},
          fluencyGrades: session.fluency_grades ?? {},
          projectedAtsScore: session.ats_score ?? null,
          // Another run's numbers: the points keep their ids across runs.
          fixDeltas: {},
          bulletDeltas: {},
          shownFixDeltas: {},
          shownBulletDeltas: {},
          deltasToRefresh: {},
          pointTargets: {},
          vouchedFixes: {},
          exactScoreBefore: null,
          scoreBreakdown: null,
          pendingContent: session.tailored_content,
          bulletDecisions: initialDecisions,
          miscDestinations: {},
          reusedRun: started.reused ?? false,
          isLoading: false,
        });
        // session.ats_score scores the rewrites alone; re-score so the
        // number on screen includes the skills and fixes that start accepted.
        get().refreshProjectedScore();
        return;
      }

      if (session.status === "failed") {
        set({ error: "Tailoring failed - please try again.", isLoading: false });
        return;
      }

      // Still pending — wait before the next check, unless this was the last attempt.
      if (attempt < MAX_ATTEMPTS - 1) {
        await new Promise((resolve) => setTimeout(resolve, POLL_INTERVAL_MS));
      }
    }

    if (get().isLoading) {
      set({
        error: "Tailoring is still running. Try again in a moment to open the result - no extra credits are used.",
        isLoading: false,
      });
    }
  },

  commitReview: () => {
    const { pendingContent, bulletDecisions, suggestedSkills, atsFixes, fixExperienceIndex, jdId } = get();
    const originalContent = useResumeStore.getState().content;
    // runTailoring always creates the JD row, so a review without one has
    // nowhere to save to.
    if (!pendingContent || !originalContent || !jdId) return false;
    const mergedContent = buildMergedContent(
      pendingContent, originalContent, bulletDecisions, suggestedSkills, atsFixes, fixExperienceIndex,
      miscMerge(get()), jdForOrdering(get()),
    );
    set({ mergedContent });
    // A draft, not updateContent: the store's résumé is the one tailoring ran
    // against — usually the master — and updateContent would autosave the
    // tailored version over it. The Studio's "Save to JD" writes it instead.
    useResumeStore.getState().startDraft(mergedContent, jdId);
    return true;
  },

  // Merge accepted bullet decisions into the original content and render a
  // preview PDF from that merged content. This never writes to the resume
  // store or the backend — the original resume stays exactly as it was
  // until the user explicitly calls saveTailoredResume.
  generatePreview: async (resumeId: string) => {
    const { pendingContent, bulletDecisions, suggestedSkills, atsFixes, fixExperienceIndex } = get();
    const originalContent = useResumeStore.getState().content;
    if (!pendingContent || !originalContent) return;

    const mergedContent = buildMergedContent(pendingContent, originalContent, bulletDecisions, suggestedSkills, atsFixes, fixExperienceIndex, miscMerge(get()), jdForOrdering(get()));

    set({ isApplying: true, error: null, mergedContent });
    try {
      const resumeStoreState = useResumeStore.getState();
      const { signed_url, underfilled } = await apiClient.generatePdf(
        resumeId,
        resumeStoreState.templateId,
        mergedContent,
        resumeStoreState.lineSpacing,
        resumeStoreState.paragraphSpacing,
        resumeStoreState.fontChoice,
        resumeStoreState.accentColor,
      );
      set({ previewPdfUrl: signed_url, isApplying: false });
      // "Resume is shorter than a page" advisory — the tailoring review panel
      // and the Studio preview pane both read this off the resume store.
      useResumeStore.getState().setPreviewUnderfilled(underfilled ?? false);
      // Also drive the Studio page's dedicated PDF Preview panel — it reads
      // its own pdfSignedUrl from the resume store, so without this the
      // "Preview Tailored Resume" render would only ever show up inline
      // under the bullet list, never in the preview pane it's supposed to
      // occupy. This does NOT persist anything (setPdfSignedUrl is just
      // display state); saveTailoredResume is still the only write path.
      useResumeStore.getState().setPdfSignedUrl(signed_url);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to generate preview";
      set({ error: msg, isApplying: false });
      throw new Error(msg);
    }
  },

  // Re-score the same merged (accepted/rejected/humanized) content against
  // the JD — surfaced after per-bullet Humanize, since humanizing can lower
  // keyword density and the ATS Score shown otherwise never reflects that
  // until this is called. Never persists anything.
  reanalyzePreview: async (resumeId: string) => {
    const { pendingContent, bulletDecisions, suggestedSkills, atsFixes, fixExperienceIndex, jdId, companyName } = get();
    const originalContent = useResumeStore.getState().content;
    if (!pendingContent || !originalContent || !jdId) return;

    const mergedContent = buildMergedContent(pendingContent, originalContent, bulletDecisions, suggestedSkills, atsFixes, fixExperienceIndex, miscMerge(get()), jdForOrdering(get()));

    set({ isReanalyzing: true, error: null });
    try {
      const result = await apiClient.analyzeJd(resumeId, jdId, companyName, mergedContent);
      queryClient.invalidateQueries({ queryKey: ["subscription"] });
      set({
        atsScore: result.ats_score,
        matchedSkills: result.matched_skills,
        missingSkills: result.missing_skills,
        companyKeywords: result.company_keywords ?? [],
        isReanalyzing: false,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Reanalyze failed";
      set({ error: msg, isReanalyzing: false });
      throw new Error(msg);
    }
  },

  // Explicit, user-initiated persistence of the previewed content. "update"
  // overwrites the original resume; "new" creates a separate resume record
  // so the original is never touched. Only ever called from a save
  // confirmation the user clicked — never automatically.
  saveTailoredResume: async (resumeId, mode, newTitle) => {
    const { mergedContent, jdId } = get();
    const resumeStore = useResumeStore.getState();
    if (!mergedContent) throw new Error("No previewed content to save");

    set({ isApplying: true, error: null });
    try {
      let targetId = resumeId;
      if (mode === "update") {
        await apiClient.updateResume(resumeId, {
          content: mergedContent,
          template_id: resumeStore.templateId,
          font_choice: resumeStore.fontChoice,
          accent_color: resumeStore.accentColor,
          // Refused if another device saved this résumé since it loaded.
          expected_updated_at: resumeStore.resumeId === resumeId ? resumeStore.updatedAt : null,
        });
      } else {
        // jd_id links this save to the JD it was tailored for — the backend
        // overwrites the JD's previously-saved resume (if any) instead of
        // creating a new one, so re-tailoring + saving again doesn't pile
        // up duplicates.
        const created = await apiClient.createResume({
          title: newTitle?.trim() || "Tailored Resume",
          template_id: resumeStore.templateId,
          content: mergedContent,
          font_choice: resumeStore.fontChoice,
          accent_color: resumeStore.accentColor,
          jd_id: jdId ?? undefined,
        });
        targetId = created.id;
      }
      const { signed_url, underfilled, updated_at } = await apiClient.generatePdf(
        targetId,
        resumeStore.templateId,
        undefined,
        resumeStore.lineSpacing,
        resumeStore.paragraphSpacing,
        resumeStore.fontChoice,
        resumeStore.accentColor,
      );
      // Hydrate the resume store with the just-saved content/PDF regardless
      // of mode — for "new" this also points the store at the newly created
      // resume, which matters because whoever navigates to
      // /studio/{targetId} next skips re-hydrating (and so keeps this PDF)
      // only when the store's resumeId already matches.
      resumeStore.setResume(
        targetId,
        mergedContent,
        resumeStore.templateId,
        resumeStore.lineSpacing,
        resumeStore.paragraphSpacing,
        resumeStore.fontChoice,
        resumeStore.accentColor,
        undefined,
        undefined,
        // The version after the export saved its settings, which this
        // device's next autosave has to carry.
        updated_at,
      );
      useResumeStore.getState().setPdfSignedUrl(signed_url);
      useResumeStore.getState().setPreviewUnderfilled(underfilled ?? false);
      set({
        pendingContent: null,
        bulletDecisions: {},
        miscDestinations: {},
        mergedContent: null,
        previewPdfUrl: null,
        isApplying: false,
      });
      return targetId;
    } catch (err) {
      if (isResumeLimitCancelled(err)) {
        set({ isApplying: false });
        throw err;
      }
      const msg = err instanceof Error ? err.message : "Failed to save resume";
      set({ error: msg, isApplying: false });
      throw new Error(msg);
    }
  },

  discardPending: () => {
    set({
      pendingContent: null,
      reusedRun: false,
      bulletDecisions: {},
      miscDestinations: {},
      suggestedSkills: [],
      atsFixes: [],
      bulletImportance: {},
  revertedBullets: [],
  bulletRationale: {},
  quantifyPrompts: {},
  fluencyGrades: {},
  atsScoreBefore: null,
  projectedScoreStale: false,
  fixDeltas: {},
  bulletDeltas: {},
  shownFixDeltas: {},
  shownBulletDeltas: {},
  deltasToRefresh: {},
  pointTargets: {},
  vouchedFixes: {},
  exactScoreBefore: null,
      projectedAtsScore: null,
      scoreBreakdown: null,
      fixExperienceIndex: {},
      mergedContent: null,
      previewPdfUrl: null,
    });
    // The PDF preview panel reads pdfSignedUrl off the resume store, not
    // previewPdfUrl above — without clearing it here too, starting a new
    // tailoring run (same resume, different JD) leaves it showing the last
    // JD's generated preview until the user regenerates one for the new JD.
    useResumeStore.getState().setPdfSignedUrl(null);
  },

  resetStore: () =>
    set({
      jdId: null,
      jdText: "",
      companyName: "",
      sessionId: null,
      atsScore: null,
      profileAnalysis: null,
      matchedSkills: [],
      missingSkills: [],
      companyKeywords: [],
      jdImportance: {},
      suggestedSkills: [],
      atsFixes: [],
      bulletImportance: {},
  revertedBullets: [],
  bulletRationale: {},
  quantifyPrompts: {},
  fluencyGrades: {},
  atsScoreBefore: null,
  projectedScoreStale: false,
  fixDeltas: {},
  bulletDeltas: {},
  shownFixDeltas: {},
  shownBulletDeltas: {},
  deltasToRefresh: {},
  pointTargets: {},
  vouchedFixes: {},
  exactScoreBefore: null,
      projectedAtsScore: null,
      scoreBreakdown: null,
      fixExperienceIndex: {},
      humanizeLevel: 50,
      isLoading: false,
      isAnalyzing: false,
      isApplying: false,
      error: null,
      pendingContent: null,
      reusedRun: false,
      bulletDecisions: {},
      miscDestinations: {},
      mergedContent: null,
      previewPdfUrl: null,
    }),
}));
