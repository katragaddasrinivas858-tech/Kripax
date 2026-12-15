import { createBrowserClient, leaveEndedSession } from "@/lib/supabase";
import { withResumeRoom } from "@/stores/resume-limit-store";
import { confirmHeadline } from "@/stores/headline-confirm-store";
import { reportCreditRefusal } from "@/stores/credits-store";
import { reportPolicyRefusal } from "@/stores/policy-store";
import { saveBlob } from "@/lib/download";
import type {
  AtsCheckOut,
  PageSize,
  Resume,
  UnplacedSection,
  JobDescription,
  JDStatus,
  AnalyzeOut,
  PrepQuestionOut,
  PrepQuestionWithJdOut,
  PrepFollowupOut,
  ResumeContent,
  LearningItem,
  JDDetails,
  CoverLetter,
  CoverLetterStart,
  JDCoverLetter,
  AtsFix,
  Subscription,
  Plan,
  Feedback,
  FeedbackAdmin,
  AdminUser,
  DeletionRequestAdmin,
  DeletionRequestStatus,
  AnalyticsAdmin,
  DuplicatePaymentAdmin,
  SupportCategory,
  SupportRequest,
  SupportRequestAdmin,
  SupportStatus,
  OtherPerson,
  LeftOutText,
} from "@career-copilot/types";

export type { AtsFix } from "@career-copilot/types";

const BASE = process.env.NEXT_PUBLIC_API_URL ?? "";
if (!BASE && typeof window !== "undefined") {
  console.error("NEXT_PUBLIC_API_URL is not set - all API calls will fail");
}

async function getToken(): Promise<string> {
  const supabase = createBrowserClient();
  const {
    data: { session },
  } = await supabase.auth.getSession();
  if (!session) throw new Error("Not authenticated");
  return session.access_token;
}

/** Carries the HTTP status alongside the message, so callers can distinguish
 * "not found" from other failures (network error, auth, server error)
 * instead of just knowing *something* went wrong. */
export class ApiError extends Error {
  status: number;
  /** The server's `detail` as sent — usually the message, but sometimes a
   * structured object (e.g. the résumé limit's list of résumés). */
  detail: unknown;
  constructor(status: number, message: string, detail?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail ?? message;
  }
}

/** The refusal of a save made from an out-of-date copy of a résumé — another
 * device saved it since this one loaded it. Carries that save's updated_at,
 * which "keep mine" sends to save over exactly it. */
export function isResumeChanged(err: unknown): { updated_at: string } | null {
  if (!(err instanceof ApiError) || err.status !== 409) return null;
  const d = err.detail as { code?: unknown; updated_at?: unknown } | null;
  if (!d || typeof d !== "object" || d.code !== "resume_changed" || typeof d.updated_at !== "string") return null;
  return { updated_at: d.updated_at };
}

/** The refusal of a save made from an out-of-date copy of a cover letter —
 * another tab or device saved it since. Carries that save's saved_at, which
 * "keep mine" sends to save over exactly it. */
export function isLetterChanged(err: unknown): { saved_at: string } | null {
  if (!(err instanceof ApiError) || err.status !== 409) return null;
  const d = err.detail as { code?: unknown; saved_at?: unknown } | null;
  if (!d || typeof d !== "object" || d.code !== "letter_changed" || typeof d.saved_at !== "string") return null;
  return { saved_at: d.saved_at };
}

/** A server `detail` as words: itself when it's a string, its `message`
 * when it's a structured one. */
function detailMessage(detail: unknown, fallback: string): string {
  if (typeof detail === "string" && detail) return detail;
  if (detail && typeof detail === "object" && typeof (detail as { message?: unknown }).message === "string") {
    return (detail as { message: string }).message;
  }
  return fallback;
}

/** The API's answer to a token whose sign-in has ended (app/core/security):
 * not "Token expired", which the next refresh fixes. */
function isEndedSession(status: number, detail: unknown): boolean {
  return status === 401 && detail === "Invalid token";
}

/** Shown when the request never got an answer the page can read: the
 * connection dropped, the server was restarting, or the device is offline.
 * The browser's own wording ("Failed to fetch", "Load failed",
 * "NetworkError when attempting to fetch resource") says nothing useful. */
export const NETWORK_ERROR_MESSAGE = "Couldn't reach the server. Check the connection and try again.";

/** `fetch`, with a failed connection as an ApiError (status 0) in words. */
async function send(url: string, init: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init);
  } catch (err) {
    // A cancelled request stays what it is; callers tell it apart.
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(0, NETWORK_ERROR_MESSAGE);
  }
}

async function request<T>(
  method: string,
  path: string,
  body?: unknown
): Promise<T> {
  const token = await getToken();
  const res = await send(`${BASE}${path}`, {
    method,
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    // Out of credits: the app-wide dialog says what to do about it.
    if (res.status === 402) reportCreditRefusal(err.detail);
    // A feature that needs agreement to newer terms: the prompt asks for it.
    if (res.status === 403) reportPolicyRefusal(err.detail);
    // This device's sign-in ended (often: signed in on too many devices).
    if (isEndedSession(res.status, err.detail)) void leaveEndedSession();
    throw new ApiError(res.status, detailMessage(err.detail, "Request failed"), err.detail);
  }
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

/** `request` for a form with a file in it. */
async function postForm<T>(path: string, form: FormData, fallback: string): Promise<T> {
  const token = await getToken();
  const res = await send(`${BASE}${path}`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
    body: form,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    if (res.status === 402) reportCreditRefusal(err.detail);
    if (res.status === 403) reportPolicyRefusal(err.detail);
    if (isEndedSession(res.status, err.detail)) void leaveEndedSession();
    throw new ApiError(res.status, detailMessage(err.detail, fallback), err.detail);
  }
  return res.json() as Promise<T>;
}

/** An upload as read, stored nowhere (readResumeFile). */
export interface ReadUpload {
  title: string;
  content: ResumeContent;
  unplaced: UnplacedSection[];
  other_person?: OtherPerson | null;
  left_out?: LeftOutText[];
  /** The résumé had no professional summary and KripaX wrote this one. */
  summary_written?: boolean;
}

export interface PolicyAcceptance {
  terms_version: string | null;
  privacy_version: string | null;
  accepted_at: string | null;
}

/** Why one bullet was transformed: the JD responsibility the rewrite is meant
 * to demonstrate, and the JD keywords woven in to do it. */
export interface PremiumOrder {
  key_id: string;
  order_id: string;
  amount: number;
  currency: string;
  name: string;
  description: string;
  email: string | null;
}

/** A business's GST details for the tax invoice: both or neither. */
export interface BusinessDetails {
  business_gstin: string;
  business_name: string;
}

/** A GST tax invoice or a credit note against one (GET /billing/invoices). */
export interface BillingDocument {
  id: string;
  kind: "invoice" | "credit_note";
  number: string;
  refers_to: string | null;
  issued_at: string;
  /** Smallest unit (paise). */
  total: number;
  currency: string;
  order_id: string;
}

export interface PaymentStatus {
  /** "paid" | "created" (not confirmed yet) | "failed" | "refunded" */
  status: string;
  subscription: Subscription;
}

export interface ResumesMade {
  built: number;
  tailored: number;
  total: number;
}

export interface BulletRationale {
  responsibility: string;
  keywords: string[];
  /** Points this rewrite adds on its own. Absent on older sessions. */
  score_delta?: number;
  /** Scored JD terms this rewrite brings that the original résumé got no
   * credit for, by the score's own matcher. Absent on older sessions. */
  new_terms?: string[];
  /** Kept, this rewrite scores lower than the original point, so the review
   * starts it switched off. Absent on older sessions. */
  lowers_score?: boolean;
}

/** A JD item a review point targets: its wording, its importance to the job
 * and its weight in the JD match score (POST /ai/project-score). */
export interface PointTarget {
  term: string;
  /** Lowercased; the job title is "\x00title". */
  key: string;
  importance: "high" | "medium" | "low";
  weight: number;
}

/** One rewrite the server's fact-lock flagged, with the reason(s) — e.g. a
 * number the original lacks. The rewrite is kept; the review starts it
 * unticked and shows the reasons. (Named for the old behaviour, when these
 * were reverted; sessions from then carry the original text instead.) */
export interface RevertedBullet {
  bullet_id: string;
  reasons: string[];
  original_text: string;
  rejected_text: string;
}

/** One point's English-fluency grade, before and after the pipeline's
 * "polish" uplift step. `grade_before`/`grade_after`/`llm_band_*` are null
 * when that half was never judged — a different fact from a grade of 0, so
 * never render null as 0. See apps/api/app/services/fluency_grader.py
 * (PointGrade). */
export interface PointGrade {
  bullet_id: string;
  grade_before: number | null;
  grade_after: number | null;
  target: number;
  llm_band_before: number | null;
  llm_band_after: number | null;
  deductions_before: Record<string, number>;
  deductions_after: Record<string, number>;
  outcome:
    | "already_at_target"
    | "no_headroom"
    | "reached_target"
    | "shortfall"
    | "reverted_keyword_loss"
    | "not_graded"
    | "uplift_unaffordable";
  shortfall_reason: string;
}

/** The run's fluency grading, keyed by bullet id, plus what polishing the
 * below-target ones cost. The whole field is `{}` or absent on sessions
 * tailored before this shipped. */
export interface FluencyGrades {
  points: Record<string, PointGrade>;
  polish: {
    /** How many points needed polishing. */
    needed: number;
    /** What was actually charged — 0 if the user couldn't afford it. */
    credits_charged: number;
    /** "" or "insufficient_credits". */
    skipped: string;
    /** The candidate's own English-fluency level, graded from their original
     * bullets, 0-5. Null when that grading failed open — a different fact
     * from a band of 0, so never render null as 0. Absent on sessions from
     * before this was added. */
    author_band?: number | null;
    /** The single level every point was written to. Absent on sessions from
     * before this was added. */
    resume_target?: number;
    /** "match" (every point targets the author's own band) or "lift" (every
     * point was raised to a fixed floor, because the author's band was below
     * it, or because author grading failed open). Absent on sessions from
     * before this was added. */
    mode?: string;
  };
}

/** A rework of the summary on the review card (see apiClient.writeSummary). */
export type SummaryRework = {
  mode: "humanize" | "custom";
  current: string;
  instruction?: string;
  humanizeLevel?: number;
};

export const apiClient = {
  // ── Resumes ──────────────────────────────────────────────────────────────
  getResumes: (): Promise<Resume[]> => request<Resume[]>("GET", "/resumes"),

  /** Premium: a Razorpay order at the server's price (app/routers/billing). */
  createPremiumOrder: (business?: BusinessDetails): Promise<PremiumOrder> =>
    request<PremiumOrder>("POST", "/billing/orders", business),

  /** The account's tax invoices and credit notes, newest first. */
  listInvoices: (): Promise<BillingDocument[]> => request<BillingDocument[]>("GET", "/billing/invoices"),

  /** One of them as a PDF, saved under its number. */
  downloadInvoice: async (doc: Pick<BillingDocument, "id" | "number">): Promise<void> => {
    const token = await getToken();
    const res = await send(`${BASE}/billing/invoices/${encodeURIComponent(doc.id)}/pdf`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new ApiError(res.status, detailMessage(err.detail, "Could not download the invoice."), err.detail);
    }
    saveBlob(await res.blob(), `${doc.number.replace(/\//g, "-")}.pdf`);
  },

  /** The checkout's success handler reports back; the API checks the
   * signature and asks Razorpay before adding anything. */
  verifyPremiumPayment: (body: {
    razorpay_order_id: string;
    razorpay_payment_id: string;
    razorpay_signature: string;
  }): Promise<PaymentStatus> => request<PaymentStatus>("POST", "/billing/verify", body),

  getPremiumOrder: (orderId: string): Promise<PaymentStatus> =>
    request<PaymentStatus>("GET", `/billing/orders/${encodeURIComponent(orderId)}`),

  /** Finishes the account's recent payments nobody reported (a tab closed
   * on the bank's page). The subscription comes back only when one was. */
  reconcilePayments: (): Promise<{ granted: boolean; subscription: Subscription | null }> =>
    request<{ granted: boolean; subscription: Subscription | null }>("POST", "/billing/reconcile"),

  /** Résumés built and tailored, deleted ones included (the Dashboard). */
  getResumesMade: (): Promise<ResumesMade> => request<ResumesMade>("GET", "/resumes/made"),

  getResume: (id: string): Promise<Resume> =>
    request<Resume>("GET", `/resumes/${id}`),

  getOriginalResumeFile: (
    id: string
  ): Promise<{ signed_url: string; file_name: string | null }> =>
    request<{ signed_url: string; file_name: string | null }>(
      "GET",
      `/resumes/${id}/original`
    ),

  /** Signed URL for the most recently generated PDF, if one exists — a
   * cheap storage lookup, not a re-render. Throws an ApiError with
   * status 404 when this resume has never had a PDF generated. */
  getLatestResumePdf: (
    id: string
  ): Promise<{ signed_url: string; file_name: string | null }> =>
    request<{ signed_url: string; file_name: string | null }>(
      "GET",
      `/resumes/${id}/pdf`
    ),

  createResume: (payload: {
    title: string;
    template_id?: string;
    content?: ResumeContent;
    line_spacing?: number;
    paragraph_spacing?: number;
    font_choice?: string;
    accent_color?: string | null;
    heading_size_delta?: number;
    body_size_delta?: number;
    page_size?: PageSize;
    /** When set, saves this as "the tailored resume for this JD" — the
     * backend overwrites the JD's already-linked resume (if any) instead of
     * creating a new row, so re-tailoring + saving again doesn't pile up
     * duplicates. */
    jd_id?: string;
  }): Promise<Resume> =>
    // At the résumé limit the server refuses; this asks the user what to
    // delete (or export) and tries again — see stores/resume-limit-store.
    withResumeRoom(() => request<Resume>("POST", "/resumes", payload)),

  updateResume: (
    id: string,
    payload: Partial<
      Pick<
        Resume,
        | "title" | "template_id" | "content" | "line_spacing" | "paragraph_spacing"
        | "font_choice" | "accent_color" | "heading_size_delta" | "body_size_delta"
        | "page_size"
      >
    > & {
      /** The résumé's updated_at as this device last saw it. If another
       * device has saved since, the server refuses with 409
       * `resume_changed` instead of overwriting — see isResumeChanged. */
      expected_updated_at?: string | null;
    }
  ): Promise<Resume> => request<Resume>("PATCH", `/resumes/${id}`, payload),

  /** The profile's master résumé is refused (409 master_resume) unless
   * `fromProfile`: it is deleted from Profile only. */
  deleteResume: (id: string, opts?: { fromProfile?: boolean }): Promise<void> =>
    request<void>("DELETE", `/resumes/${id}${opts?.fromProfile ? "?from_profile=true" : ""}`),

  /** The rendered document the Studio edits in place.
   *
   * Same template path as generatePdf — the server returns the exact HTML it
   * would hand to WeasyPrint — so what the user edits is what exports. Pure
   * render: it persists and uploads nothing.
   *
   * photo_placeholder: the résumé carries a photo the server could not fetch,
   * so a grey silhouette stands in. The document still renders — the Studio
   * says so rather than let a stand-in reach an export unnoticed. */
  renderResumeHtml: (
    resumeId: string,
    opts?: {
      content?: ResumeContent;
      template_id?: string;
      line_spacing?: number;
      paragraph_spacing?: number;
      font_choice?: string;
      accent_color?: string | null;
      heading_size_delta?: number;
      body_size_delta?: number;
      page_size?: PageSize;
    },
  ): Promise<{ html: string; photo_placeholder?: boolean }> =>
    request<{ html: string; photo_placeholder?: boolean }>(
      "POST",
      `/resumes/${resumeId}/html`,
      opts ?? {},
    ),

  /** What an ATS reads out of this résumé's PDF: the text pulled back out of
   * the exact export (same template, settings and content override as
   * generatePdf), with what the deterministic check found in it. No model
   * runs, so no credits; nothing persists. */
  atsCheck: (
    resumeId: string,
    opts?: {
      content?: ResumeContent;
      template_id?: string;
      line_spacing?: number;
      paragraph_spacing?: number;
      font_choice?: string;
      accent_color?: string | null;
      heading_size_delta?: number;
      body_size_delta?: number;
      page_size?: PageSize;
    },
    /** A job this résumé is for: adds the checks against that job's stored
     *  analysis (skills only listed, the job title nowhere, a repeated
     *  keyword). Still no model call. */
    jdId?: string | null,
  ): Promise<AtsCheckOut> =>
    request<AtsCheckOut>(
      "POST",
      `/resumes/${resumeId}/ats-check${jdId ? `?jd_id=${encodeURIComponent(jdId)}` : ""}`,
      opts ?? {},
    ),

  generatePdf: (
    id: string,
    templateId: string,
    /** Renders this content instead of the resume's saved content, without
     * persisting it — used for previewing unsaved AI tailoring results. */
    contentOverride?: ResumeContent,
    /** Omitted (undefined) means "use the resume's saved value" — passing
     * either persists it onto the resume, same as templateId, unless
     * contentOverride is also set (an unsaved preview never persists). */
    lineSpacing?: number,
    paragraphSpacing?: number,
    fontChoice?: string,
    accentColor?: string | null,
    headingSizeDelta?: number,
    bodySizeDelta?: number,
    pageSize?: PageSize,
    // page_count / page_fill / underfilled: "resume is shorter than a page"
    // advisory. underfilled is true only for a single-page resume that leaves
    // a visible empty band at the bottom.
    // updated_at: the résumé's version after this call — saving the template
    // or spacing moves it, and a device that keeps the old one has its next
    // autosave refused as stale.
  ): Promise<{ signed_url: string; page_count?: number; page_fill?: number; underfilled?: boolean; updated_at?: string | null }> =>
    request<{ signed_url: string; page_count?: number; page_fill?: number; underfilled?: boolean; updated_at?: string | null }>("POST", `/resumes/${id}/pdf`, {
      template_id: templateId,
      ...(contentOverride ? { content: contentOverride } : {}),
      ...(lineSpacing !== undefined ? { line_spacing: lineSpacing } : {}),
      ...(paragraphSpacing !== undefined ? { paragraph_spacing: paragraphSpacing } : {}),
      ...(fontChoice !== undefined ? { font_choice: fontChoice } : {}),
      ...(accentColor !== undefined ? { accent_color: accentColor } : {}),
      ...(headingSizeDelta !== undefined ? { heading_size_delta: headingSizeDelta } : {}),
      ...(bodySizeDelta !== undefined ? { body_size_delta: bodySizeDelta } : {}),
      ...(pageSize !== undefined ? { page_size: pageSize } : {}),
    }),

  parseResumeFile: async (
    file: File,
    templateId: string,
    /** When set, overwrites this existing resume in place instead of
     * creating a new, orphaned one — used by the Profile page's "Replace"
     * flow so re-uploading doesn't leave the old resume dangling around. */
    resumeId?: string
  ): Promise<Resume & { unplaced?: UnplacedSection[]; other_person?: OtherPerson | null; left_out?: LeftOutText[]; summary_written?: boolean }> =>
    // A new résumé (no resumeId) can hit the limit — same ask-and-retry as
    // createResume. Replacing one in place never does.
    withResumeRoom(() => {
      const form = new FormData();
      form.append("file", file);
      form.append("template_id", templateId);
      if (resumeId) form.append("resume_id", resumeId);
      return postForm<Resume & { unplaced?: UnplacedSection[]; other_person?: OtherPerson | null; left_out?: LeftOutText[]; summary_written?: boolean }>(
        "/resumes/parse-upload", form, "Upload failed",
      );
    }).then(
      // Every upload asks the person to check the headline the parser
      // read, so each caller gets the résumé back with it confirmed.
      confirmHeadline
    ),

  /** Reads a PDF with the model (charged) and stores nothing: the Profile
   * fills its form from it and saves the résumé with saveUploadedResume
   * when the profile is saved. `resumeId` is the résumé a save would
   * replace; without it a new one would need room. The headline is asked
   * about as after any upload, kept with the read until the save. */
  readResumeFile: (file: File, resumeId?: string): Promise<ReadUpload> =>
    withResumeRoom(() => {
      const form = new FormData();
      form.append("file", file);
      if (resumeId) form.append("resume_id", resumeId);
      return postForm<ReadUpload>("/resumes/read-upload", form, "Upload failed");
    }).then(async (read) => ({
      ...read,
      content: (
        await confirmHeadline({ id: "", content: read.content, other_person: read.other_person, left_out: read.left_out, summary_written: read.summary_written })
      ).content,
    })),

  /** Stores a read upload: the file as the résumé's original, the content
   * as its fields — replacing `resumeId` in place, or a new résumé. */
  saveUploadedResume: (
    file: File, content: ResumeContent, templateId: string, resumeId?: string,
  ): Promise<Resume> =>
    withResumeRoom(() => {
      const form = new FormData();
      form.append("file", file);
      form.append("content", JSON.stringify(content));
      form.append("template_id", templateId);
      if (resumeId) form.append("resume_id", resumeId);
      return postForm<Resume>("/resumes/save-upload", form, "Couldn't save the résumé");
    }),

  // ── Job Descriptions ──────────────────────────────────────────────────────
  getJds: (): Promise<JobDescription[]> =>
    request<JobDescription[]>("GET", "/jd"),

  getJd: (id: string): Promise<JobDescription> =>
    request<JobDescription>("GET", `/jd/${id}`),

  createJd: (payload: {
    title: string;
    raw_text: string;
    company_name?: string;
  }): Promise<JobDescription> =>
    request<JobDescription>("POST", "/jd", payload),

  updateJdStatus: (id: string, status: JDStatus): Promise<JobDescription> =>
    request<JobDescription>("PATCH", `/jd/${id}/status`, { status }),

  updateJdTitle: (id: string, title: string): Promise<JobDescription> =>
    request<JobDescription>("PATCH", `/jd/${id}/title`, { title }),

  updateJdCompany: (id: string, companyName: string): Promise<JobDescription> =>
    request<JobDescription>("PATCH", `/jd/${id}/company`, { company_name: companyName }),

  getLatestJdSession: (id: string): Promise<{ session_id: string | null }> =>
    request<{ session_id: string | null }>("GET", `/jd/${id}/latest-session`),

  getJdDetails: (id: string): Promise<JDDetails> =>
    request<JDDetails>("GET", `/jd/${id}/details`),

  deleteJd: (id: string): Promise<void> =>
    request<void>("DELETE", `/jd/${id}`),

  // ── Cover Letters ────────────────────────────────────────────────────────
  generateCoverLetter: (
    resumeId: string,
    jdId: string,
    humanizeLevel: number,
    tailoringSessionId?: string,
    companyName?: string
  ): Promise<CoverLetterStart> =>
    request<CoverLetterStart>("POST", "/cover-letters", {
      resume_id: resumeId,
      jd_id: jdId,
      humanize_level: humanizeLevel,
      tailoring_session_id: tailoringSessionId,
      company_name: companyName,
    }),

  getCoverLetter: (id: string): Promise<CoverLetter> =>
    request<CoverLetter>("GET", `/cover-letters/${id}`),

  getCoverLetters: (): Promise<CoverLetter[]> =>
    request<CoverLetter[]>("GET", "/cover-letters"),

  getJdCoverLetter: (jdId: string): Promise<JDCoverLetter> =>
    request<JDCoverLetter>("GET", `/jd/${jdId}/cover-letter`),

  // Save: keeps the letter (and its name, when given).
  /** expectedSavedAt: the saved_at this editor holds. When the letter was
   * saved since (another tab or device) the server refuses with 409
   * `letter_changed` instead of overwriting — see isLetterChanged. */
  updateCoverLetter: (
    id: string, content: string, title?: string, expectedSavedAt?: string | null,
  ): Promise<CoverLetter> =>
    request<CoverLetter>("PATCH", `/cover-letters/${id}`, {
      content,
      ...(title !== undefined ? { title } : {}),
      ...(expectedSavedAt ? { expected_saved_at: expectedSavedAt } : {}),
    }),

  // With `content`, renders that text as is and keeps nothing on the server —
  // how an unsaved draft downloads without being saved.
  generateCoverLetterPdf: (id: string, content?: string): Promise<{ signed_url: string }> =>
    request<{ signed_url: string }>("POST", `/cover-letters/${id}/pdf`, content !== undefined ? { content } : undefined),

  deleteCoverLetter: (id: string): Promise<void> =>
    request<void>("DELETE", `/cover-letters/${id}`),

  // ── AI ────────────────────────────────────────────────────────────────────
  analyzeJd: (
    resumeId: string,
    jdId: string,
    companyName?: string,
    /** Unsaved content to score instead of what's persisted on resumeId —
     * the bullet-review screen's Reanalyze action uses this to re-score the
     * currently accepted/rejected/humanized bullets without saving them. */
    contentOverride?: ResumeContent,
  ): Promise<AnalyzeOut> =>
    request<AnalyzeOut>("POST", "/ai/analyze", {
      resume_id: resumeId,
      jd_id: jdId,
      ...(companyName?.trim() ? { company_name: companyName.trim() } : {}),
      ...(contentOverride ? { content: contentOverride } : {}),
    }),

  tailorResume: (
    resumeId: string,
    jdId: string,
    humanizeLevel: number,
    companyName?: string,
    /** Skip reusing an identical earlier run — "Try another version". */
    fresh = false,
  ): Promise<{ session_id: string; status: string; reused?: boolean }> =>
    request("POST", "/ai/tailor", {
      resume_id: resumeId,
      jd_id: jdId,
      humanize_level: humanizeLevel,
      ...(companyName?.trim() ? { company_name: companyName.trim() } : {}),
      ...(fresh ? { fresh: true } : {}),
    }),

  rewriteBullet: (payload: {
    bullet_text: string;
    mode: "rewrite" | "humanize" | "custom" | "add_number";
    jd_context?: string;
    humanize_level?: number;
    /** Required when mode is "custom" — free-text instructions for how to rewrite the text. */
    custom_instruction?: string;
    /** "add_number": the candidate's own figure, fitted into the point, and
     * the question it answers. The only way a number reaches a point. */
    figure?: string;
    question?: string;
    /** Changes prompt framing: single-line bullet vs. a 100-word-cap paragraph. Defaults to "bullet". */
    field?: "bullet" | "summary";
    /** Non-empty when the server's fact-lock rejected the model's rewrite, in
     * which case rewritten_text is the ORIGINAL, unchanged. */
  }): Promise<{
    rewritten_text: string;
    reverted_reasons?: string[];
    /** The rewrite's fluency grade (after, if it was polished — else
     * before), null when never judged. */
    fluency_grade?: number | null;
    fluency_target?: number | null;
    fluency_outcome?: string;
    fluency_shortfall?: string;
  }> =>
    request<{
      rewritten_text: string;
      reverted_reasons?: string[];
      fluency_grade?: number | null;
      fluency_target?: number | null;
      fluency_outcome?: string;
      fluency_shortfall?: string;
    }>("POST", "/ai/rewrite-bullet", payload),

  /** The notes canvas: tidies what the user typed into résumé points, each
   * tagged with a section (see lib/misc-points). Spends a credit; saves
   * nothing — the canvas writes the points the user confirms. `flags` say
   * what the fact-lock caught, e.g. a number they never wrote. */
  /** "Generate / Regenerate with KripaX" and the review's "Rewrite for
   * this job" (3 credits): a professional summary. Saves nothing. `problems` is non-empty
   * when the draft failed a check (a number the résumé lacks…), so the
   * Builder shows why before the user decides to use it. */
  /** The summary in a Builder or Profile box against the summary guide
   * (length for the career stage, filler words, "I"/"my", long sentences).
   * Free: no model runs. */
  checkSummary: (
    content: ResumeContent,
    summary: string,
  ): Promise<{ problems: string[]; min_words: number; max_words: number }> =>
    request("POST", "/ai/check-summary", { content, summary }),

  writeSummary: (
    content: ResumeContent,
    /** The review's "Rewrite for this job": write it for this run's job. */
    sessionId?: string,
    /** The review's Humanize / "tell the AI how to rewrite it": rework the
     * summary on the card under the same rules and checks (3 credits). */
    rework?: SummaryRework,
    /** The page adds the draft itself (lib/missing-summary): one that fails
     * its facts isn't returned or charged. */
    auto = false,
  ): Promise<{ summary: string; problems: string[] }> =>
    request("POST", "/ai/write-summary", {
      content,
      ...(sessionId ? { session_id: sessionId } : {}),
      ...(auto ? { auto: true } : {}),
      ...(rework
        ? {
            rework: rework.mode,
            current: rework.current,
            instruction: rework.instruction ?? "",
            humanize_level: rework.humanizeLevel ?? 50,
          }
        : {}),
    }),

  restructureNotes: (text: string): Promise<{
    /** `ask`: a question for a detail the note didn't give that would make
     * the point stronger — asked rather than invented. "" when none. */
    points: Array<{ text: string; section: string; flags: string[]; ask?: string }>;
  }> => request("POST", "/ai/restructure-notes", { text }),

  getSession: (sessionId: string): Promise<{
    session_id: string;
    // Null once the input resume this was tailored against has since been
    // deleted — tailored_content below is a self-contained snapshot and
    // doesn't depend on it.
    resume_id: string | null;
    jd_id: string;
    status: "pending" | "completed" | "failed";
    tailored_content: ResumeContent | null;
    ats_score: number | null;
    matched_skills: string[];
    missing_skills: string[];
    company_keywords: string[];
    suggested_skills: string[];
    /** Accept/reject "gap → fix" list from the tailor pipeline. `[]` on
     * sessions tailored before this feature shipped. */
    ats_fixes?: AtsFix[];
    /** {original_bullet_id: "high"|"medium"|"low"} for the résumé's existing
     * bullets. `{}` on pre-feature sessions. */
    bullet_importance?: Record<string, "high" | "medium" | "low">;
    /** Rewrites the server's deterministic fact-lock flagged for the
     * candidate to confirm. `[]` on sessions tailored before the guard
     * shipped. See apps/api/app/services/bullet_guard.py. */
    reverted_bullets?: RevertedBullet[];
    /** {bullet_id: rationale} — Agent 2's account of why each bullet was
     * transformed. `{}` on sessions tailored before it was persisted. */
    bullet_rationale?: Record<string, BulletRationale>;
    /** {bullet_id: question} asking the user for a number each still
     * unquantified bullet could carry. `{}` on older sessions. */
    quantify_prompts?: Record<string, string>;
    /** The score before tailoring ran; `ats_score` is the after. Null on
     * sessions tailored before it was recorded. */
    ats_score_before?: number | null;
    /** This run's English-fluency grading and what polishing below-target
     * points cost. `{}` or absent on sessions tailored before it shipped. */
    fluency_grades?: FluencyGrades;
  }> => request("GET", `/ai/sessions/${sessionId}`),

  // Pure re-score of a completed session's résumé with a chosen subset of its
  // ats_fixes applied — powers the review screen's running "Projected ATS"
  // number. No LLM call server-side.
  projectScore: (
    sessionId: string,
    acceptedFixIds: string[],
    // The résumé exactly as the review screen currently shows it. When given,
    // the server scores this instead of the session's stored (all-accepted)
    // tailored_content, so rejected bullet rewrites actually move the number.
    content?: ResumeContent,
    // Review keys ("exp0_b2") of the rewrites being kept. The server credits
    // each with what it covered, so every tick moves the projected score.
    acceptedBulletIds?: string[],
    // The candidate's own text per rewritten bullet. The session stores only
    // the tailored side, so without this the server cannot score a rewrite
    // turned off, and its badge stays frozen at the pipeline value.
    originalBullets?: Record<string, string>,
    // The same résumé built up one kind of change at a time (scoreSteps):
    // each comes back scored, for the review's score breakdown.
    parts?: { key: string; content: ResumeContent; accepted_bullet_ids: string[]; accepted_fix_ids: string[] }[],
  ): Promise<{
    projected_score: number;
    /** The same to one decimal, with every kept point's evidence. Absent
     * from older deploys. */
    projected_score_exact?: number | null;
    fix_deltas?: Record<string, number>;
    bullet_deltas?: Record<string, number>;
    part_scores?: Record<string, number>;
    /** Each point's JD items: rewrites by review key, AI fixes as "fix:<id>". */
    point_targets?: Record<string, PointTarget[]>;
  }> =>
    request<{ projected_score: number }>("POST", "/ai/project-score", {
      session_id: sessionId,
      accepted_fix_ids: acceptedFixIds,
      ...(content ? { content } : {}),
      ...(acceptedBulletIds ? { accepted_bullet_ids: acceptedBulletIds } : {}),
      ...(originalBullets ? { original_bullets: originalBullets } : {}),
      ...(parts ? { parts } : {}),
    }),

  // Most recent completed session across every JD — resolves Interview
  // Center to real, JD-specific questions on load even when the in-memory
  // tailoring store's sessionId is empty (page reload, direct nav, JD
  // switch), instead of it silently falling back to the unrelated
  // cross-user question bank.
  // With jdId, the latest run for that one JD (the Studio's Choose points).
  getLatestSession: (jdId?: string): Promise<{
    session_id: string | null;
    resume_id?: string | null;
    jd_id?: string;
    status?: "pending" | "completed" | "failed";
    tailored_content?: ResumeContent | null;
    ats_score?: number | null;
    matched_skills?: string[];
    missing_skills?: string[];
    company_keywords?: string[];
    suggested_skills?: string[];
    ats_fixes?: AtsFix[];
  }> => request("GET", jdId ? `/ai/sessions/latest?jd_id=${encodeURIComponent(jdId)}` : "/ai/sessions/latest"),

  getQuestions: (sessionId: string): Promise<PrepQuestionOut[]> =>
    request<PrepQuestionOut[]>(
      "GET",
      `/ai/sessions/${sessionId}/questions`
    ),

  /** Interview prep questions for a JD whose tailored résumé is saved —
   * called straight after Save to JD (with the run that was reviewed), and
   * from the JD page for a JD saved before that. Returns the existing set if
   * there is one; 409 for a JD that was only analyzed. */
  // regenerate: replace the JD's existing set with a new one (charged)
  // instead of getting the existing set back.
  generateJdPrepQuestions: (
    jdId: string,
    tailoringSessionId?: string,
    opts: { regenerate?: boolean } = {},
  ): Promise<{ session_id: string; questions_total: number }> =>
    request("POST", `/jd/${jdId}/prep-questions`, {
      ...(tailoringSessionId ? { tailoring_session_id: tailoringSessionId } : {}),
      ...(opts.regenerate ? { regenerate: true } : {}),
    }),

  // Every prep question generated across all of the user's JDs — one JD's
  // worth at a time, from its latest completed run that has questions — used
  // by Interview Center to categorize questions by JD and filter down to one.
  getMyQuestions: (): Promise<PrepQuestionWithJdOut[]> =>
    request<PrepQuestionWithJdOut[]>("GET", "/ai/questions/mine"),

  markQuestionPracticed: (questionId: string): Promise<PrepQuestionOut> =>
    request<PrepQuestionOut>("PATCH", `/ai/questions/${questionId}/practice`),

  /** The likely answer to one follow-up, written on request (charged once;
   * one already written comes back free), plus the next follow-up. Returns
   * the question's whole chain. 402 when out of credits, 409 while another
   * request is writing the same answer. */
  answerFollowup: (followupId: string): Promise<PrepFollowupOut[]> =>
    request<PrepFollowupOut[]>("POST", `/ai/followups/${followupId}/answer`),

  // ── Learning Path ────────────────────────────────────────────────────────

  getLearningItems: (): Promise<LearningItem[]> =>
    request<LearningItem[]>("GET", "/learning"),

  addLearningItem: (payload: {
    skill: string;
    source_jd_title?: string;
  }): Promise<LearningItem> => request<LearningItem>("POST", "/learning", payload),

  updateLearningItemStatus: (
    id: string,
    status: LearningItem["status"]
  ): Promise<LearningItem> =>
    request<LearningItem>("PATCH", `/learning/${id}`, { status }),

  deleteLearningItem: (id: string): Promise<void> =>
    request<void>("DELETE", `/learning/${id}`),

  // ── Account / credits ────────────────────────────────────────────────────
  getSubscription: (): Promise<Subscription> =>
    request<Subscription>("GET", "/me/subscription"),

  /** The Terms/Privacy versions this user last agreed to (nulls if never). */
  getPolicyAcceptance: (): Promise<PolicyAcceptance> =>
    request<PolicyAcceptance>("GET", "/me/policy-acceptance"),

  acceptPolicies: (terms_version: string, privacy_version: string): Promise<void> =>
    request<void>("PUT", "/me/policy-acceptance", { terms_version, privacy_version }),

  /** Permanently deletes the signed-in user's account, all their data, and
   * the Supabase auth user itself. Irreversible — the caller is responsible
   * for signing out and clearing local state afterwards. */
  deleteAccount: (): Promise<void> => request<void>("DELETE", "/me"),

  getPlans: (): Promise<{ plans: Plan[] }> =>
    request<{ plans: Plan[] }>("GET", "/plans"),

  // ── Feedback ─────────────────────────────────────────────────────────────
  submitFeedback: (payload: {
    rating: number;
    comment?: string;
    page?: string;
  }): Promise<Feedback> => request<Feedback>("POST", "/feedback", payload),

  /** Admin only — the backend returns 403 for any other account. */
  getFeedback: (): Promise<FeedbackAdmin[]> =>
    request<FeedbackAdmin[]>("GET", "/feedback"),

  // ── Admin ────────────────────────────────────────────────────────────────
  /** Admin only — the backend returns 403 for any other account. */
  getAdminUsers: (): Promise<AdminUser[]> =>
    request<AdminUser[]>("GET", "/admin/users"),

  /** Manual override for emergencies — grants the target plan's full credit
   * allotment and resets billing status. Admin only. */
  updateUserPlan: (userId: string, plan: "free" | "premium"): Promise<AdminUser> =>
    request<AdminUser>("PATCH", `/admin/users/${userId}/plan`, { plan }),

  /** Tops the user's credits back up to their plan's full allotment. Admin only. */
  refreshUserCredits: (userId: string): Promise<AdminUser> =>
    request<AdminUser>("POST", `/admin/users/${userId}/credits/refresh`),

  /** Requests to delete someone's data, open ones first. Admin only. */
  getDeletionRequests: (): Promise<DeletionRequestAdmin[]> =>
    request<DeletionRequestAdmin[]>("GET", "/admin/deletion-requests"),

  updateDeletionRequest: (
    id: string,
    status: DeletionRequestStatus,
    resolution_note: string | null,
  ): Promise<DeletionRequestAdmin> =>
    request<DeletionRequestAdmin>("PATCH", `/admin/deletion-requests/${id}`, { status, resolution_note }),

  /** true for an admin; an ApiError 403 for anyone else (GET /admin/access). Never
   * undefined: a query's data can't be. */
  checkAdminAccess: async (): Promise<true> => {
    await request<void>("GET", "/admin/access");
    return true;
  },

  /** A question or issue from "Need help?" (POST /support). */
  raiseSupportRequest: (payload: { category: SupportCategory; message: string; page?: string }): Promise<SupportRequest> =>
    request<SupportRequest>("POST", "/support", payload),

  /** The account's own requests and replies, newest first. */
  getSupportRequests: (): Promise<SupportRequest[]> => request<SupportRequest[]>("GET", "/support"),

  /** Every reply so far has been read. */
  markSupportRepliesSeen: (): Promise<void> => request<void>("POST", "/support/seen"),

  /** Admin only. */
  getSupportRequestsAdmin: (): Promise<SupportRequestAdmin[]> =>
    request<SupportRequestAdmin[]>("GET", "/admin/support-requests"),

  /** Admin only: reply, close or reopen. */
  updateSupportRequest: (id: string, status: SupportStatus, reply: string | null): Promise<SupportRequestAdmin> =>
    request<SupportRequestAdmin>("PATCH", `/admin/support-requests/${id}`, { status, reply }),

  /** Admin only: customers charged twice for one order. */
  /** Admin only: AI runs per action over the last `days` days (0 = all). */
  getAnalyticsAdmin: (days: number): Promise<AnalyticsAdmin> =>
    request<AnalyticsAdmin>("GET", `/admin/analytics?days=${encodeURIComponent(String(days))}`),

  getDuplicatePayments: (): Promise<DuplicatePaymentAdmin[]> =>
    request<DuplicatePaymentAdmin[]>("GET", "/admin/duplicate-payments"),

  /** Admin only: close one with a note, or reopen it. */
  updateDuplicatePayment: (id: string, resolved: boolean, note: string | null): Promise<DuplicatePaymentAdmin> =>
    request<DuplicatePaymentAdmin>("PATCH", `/admin/duplicate-payments/${id}`, { resolved, note }),
};

export interface DeletionRequestInput {
  email: string;
  name: string;
  requester_type: "account_holder" | "not_a_user";
  details: string;
  /** Hidden from people; a bot that fills it is quietly ignored. */
  website: string;
}

/** Sends a deletion request. No sign-in, so no token: the people this is
 *  for often can't sign in. */
export async function submitDeletionRequest(input: DeletionRequestInput): Promise<void> {
  const res = await send(`${BASE}/data-requests/deletion`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(input),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new ApiError(res.status, typeof err.detail === "string" ? err.detail : "Request failed");
  }
}
