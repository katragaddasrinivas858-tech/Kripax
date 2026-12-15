// @vitest-environment jsdom
import { describe, it, expect, vi } from "vitest";
import { cleanup, render, screen, fireEvent, within } from "@testing-library/react";
import { PointsLedger, numberQuestion, polishModeLine } from "@/components/studio/review/PointsLedger";
import type { AtsFix, PointTarget } from "@/lib/api-client";
import type { BulletChange } from "@/stores/tailoring-store";

const ORIGINAL = {
  contact: { name: "Jane" },
  summary: "",
  experience: [{ title: "Engineer", company: "Acme", bullets: ["Managed deploys.", "Wrote Python."] }],
  education: [],
  skills: ["Python"],
} as never;

const reworded: BulletChange = {
  key: "exp0_b1", jobIdx: 0, bulletIdx: 1, jobTitle: "Engineer", company: "Acme",
  original: "Wrote Python.", tailored: "Built Python services.",
};
const addsTerm: BulletChange = {
  key: "exp0_b0", jobIdx: 0, bulletIdx: 0, jobTitle: "Engineer", company: "Acme",
  original: "Managed deploys.", tailored: "Managed Kubernetes deploys.",
};
const aiBullet: AtsFix = {
  id: "bullet:terraform", type: "bullet", gap: "Terraform", importance: "high", grounded: false,
  text: "Provisioned staging with Terraform.", experience_index: 0, score_delta: 6, default_accept: false,
};

const chip = (term: string, importance: PointTarget["importance"], weight: number): PointTarget => ({
  term, key: term.toLowerCase(), importance, weight,
});
// What the re-score says each point targets (POST /ai/project-score).
const TARGETS: Record<string, PointTarget[]> = {
  exp0_b1: [chip("Python", "medium", 1)],
  exp0_b0: [chip("Kubernetes", "high", 1.5)],
  "fix:bullet:terraform": [chip("Terraform", "high", 1.5)],
};

function setup(overrides: Partial<Parameters<typeof PointsLedger>[0]> = {}) {
  const props = {
    changes: [reworded, addsTerm],
    decisions: { exp0_b1: "accept", exp0_b0: "reject" } as Record<string, "accept" | "reject">,
    rationale: {
      exp0_b1: { responsibility: "", keywords: ["Python"], score_delta: 4 },
      exp0_b0: { responsibility: "", keywords: ["Kubernetes"] },
    },
    original: ORIGINAL,
    aiFixes: [aiBullet],
    roles: ["Engineer · Acme"],
    fixExperienceIndex: {},
    onDecide: vi.fn(),
    onBulk: vi.fn(),
    onFixDecide: vi.fn(),
    onFixRole: vi.fn(),
    onRewrite: vi.fn(),
    onEdit: vi.fn(),
    ...overrides,
  };
  render(<PointsLedger {...props} />);
  return props;
}

describe("PointsLedger", () => {
  it("sorts points into reworded, adds-a-term and AI-written groups", () => {
    setup();
    const reworded = screen.getByRole("region", { name: /reworded from your résumé/i });
    expect(within(reworded).getByText(/Built Python services/)).toBeTruthy();
    const adds = screen.getByRole("region", { name: /adds a job-description term/i });
    expect(within(adds).getByText(/adds: Kubernetes/)).toBeTruthy();
    const ai = screen.getByRole("region", { name: /written by ai/i });
    expect(within(ai).getByText(/Provisioned staging with Terraform/)).toBeTruthy();
  });

  // The user's call: no "+N pts" on a point. A point's own number was what
  // turning only it off changed, so overlapping points showed ±0 and the
  // numbers never added up to the score.
  it("shows no points number on any card", () => {
    setup({ targets: TARGETS, liveBulletDeltas: { exp0_b1: 4, exp0_b0: 2 }, liveDeltas: { "bullet:terraform": 6 } });
    expect(screen.queryByText(/pts/)).toBeNull();
    expect(screen.queryByText("±0")).toBeNull();
  });

  it("names each point's job items with their importance to the job", () => {
    setup({ targets: TARGETS });
    const ai = screen.getByRole("region", { name: /written by ai/i });
    const items = within(ai).getByRole("group", { name: /job items this point shows/i });
    expect(items.textContent).toMatch(/Terraform/);
    expect(items.textContent).toMatch(/High/);
    const reworded = screen.getByRole("region", { name: /reworded from your résumé/i });
    expect(within(reworded).getByRole("group", { name: /job items/i }).textContent).toMatch(/Python.*Medium/);
  });

  it("gives each point an impact level from what the job weighs its items", () => {
    setup({
      targets: { ...TARGETS, exp0_b1: [chip("Python", "low", 0.25)] },
    });
    const impact = (region: RegExp) =>
      within(screen.getByRole("region", { name: region })).getByTestId("impact").getAttribute("data-impact");
    expect(impact(/written by ai/i)).toBe("3");
    expect(impact(/reworded from your résumé/i)).toBe("1");
    expect(screen.getAllByTestId("impact")[0].getAttribute("title")).toMatch(/higher-impact point raises it more/i);
  });

  it("keeps the original from the card's actions, and offers the rewrite back", () => {
    const p = setup();
    const reworded = screen.getByRole("region", { name: /reworded from your résumé/i });
    fireEvent.click(within(reworded).getByRole("button", { name: /^keep original$/i }));
    expect(p.onDecide).toHaveBeenCalledWith("exp0_b1", "reject");
    cleanup();
    const q = setup({ decisions: { exp0_b1: "reject", exp0_b0: "reject" } });
    const again = screen.getByRole("region", { name: /reworded from your résumé/i });
    expect(within(again).getByTestId("kept-original").textContent).toMatch(/Keeping your original: Wrote Python\./);
    fireEvent.click(within(again).getByRole("button", { name: /^use rewrite$/i }));
    expect(q.onDecide).toHaveBeenCalledWith("exp0_b1", "accept");
  });

  it("says nothing about the original while the rewrite is on", () => {
    setup();
    const reworded = screen.getByRole("region", { name: /reworded from your résumé/i });
    expect(within(reworded).queryByTestId("kept-original")).toBeNull();
  });

  it("toggles a rewrite with its switch", () => {
    const p = setup();
    fireEvent.click(screen.getByRole("switch", { name: /use this rewrite: Managed Kubernetes/i }));
    expect(p.onDecide).toHaveBeenCalledWith("exp0_b0", "accept");
  });

  it("locks an AI-written point until confirmed, and confirming adds it in one click", () => {
    const p = setup();
    const add = screen.getByRole("switch", { name: /add this new bullet/i }) as HTMLButtonElement;
    expect(add.disabled).toBe(true);
    fireEvent.click(screen.getByRole("checkbox", { name: /i have actually done this/i }));
    expect(add.disabled).toBe(false);
    expect(p.onFixDecide).toHaveBeenCalledWith("bullet:terraform", "accept");
  });

  it("remembers a confirmation when the AI group is filtered away and back", () => {
    setup();
    fireEvent.click(screen.getByRole("checkbox", { name: /i have actually done this/i }));
    fireEvent.click(screen.getByRole("button", { name: /^reworded/i }));
    fireEvent.click(screen.getByRole("button", { name: /^all/i }));
    const vouch = screen.getByRole("checkbox", { name: /i have actually done this/i }) as HTMLInputElement;
    expect(vouch.checked).toBe(true);
  });

  it("puts the points that move the score most first", () => {
    const second: BulletChange = { ...reworded, key: "exp0_b2", bulletIdx: 2, original: "Fixed bugs.", tailored: "Fixed 40 production bugs." };
    setup({
      changes: [reworded, second],
      rationale: {
        exp0_b1: { responsibility: "", keywords: [], score_delta: 2 },
        exp0_b2: { responsibility: "", keywords: [], score_delta: 9 },
      },
    });
    const group = screen.getByRole("region", { name: /reworded from your résumé/i });
    const switches = within(group).getAllByRole("switch");
    expect(switches[0].getAttribute("aria-label")).toMatch(/Fixed 40 production bugs/);
  });

  it("shows no impact until the re-score has named the point's items", () => {
    setup();
    expect(screen.queryByTestId("impact")).toBeNull();
  });

  it("flags a JD term the rewrite added without targeting it", () => {
    setup({
      changes: [{ ...reworded, tailored: "Built Python services on Terraform." }],
      rationale: { exp0_b1: { responsibility: "", keywords: [] } },
      jdTerms: ["Terraform"],
    });
    expect(screen.getByText("adds: Terraform")).toBeTruthy();
  });

  it("files a rewrite under Reworded when the score already credited its term", () => {
    setup({
      rationale: {
        exp0_b1: { responsibility: "", keywords: ["Python"], score_delta: 4 },
        exp0_b0: { responsibility: "", keywords: ["Kubernetes"], new_terms: [] },
      },
      jdTerms: ["Kubernetes"],
    });
    const reworded = screen.getByRole("region", { name: /reworded from your résumé/i });
    expect(within(reworded).getAllByText((_, el) => el?.textContent === "Managed Kubernetes deploys.").length).toBeGreaterThan(0);
    expect(screen.queryByRole("region", { name: /adds a job-description term/i })).toBeNull();
  });

  it("says why an added term earns nothing when the skills list already carries it", () => {
    setup({
      rationale: {
        exp0_b1: { responsibility: "", keywords: ["Python"], score_delta: 4 },
        exp0_b0: { responsibility: "", keywords: ["Kubernetes"], new_terms: ["Kubernetes"], score_delta: 0 },
      },
      skills: ["Python", "Kubernetes"],
    });
    expect(screen.getByText(/Kubernetes is already counted from your skills list, so this point adds only a little/)).toBeTruthy();
  });

  it("shows why a point's rewrite failed", () => {
    setup({ rewriteErrors: { exp0_b1: "Couldn't rewrite this point - Out of credits." } });
    expect(screen.getByRole("alert").textContent).toMatch(/out of credits/i);
  });

  // The fact-lock flags rather than reverts: the rewrite is shown, with what
  // to check, and the candidate decides.
  const FLAG = {
    bullet_id: "exp0_b0", original_text: "x", rejected_text: "y",
    reasons: ["adds a number that isn't in your original: 5"],
  };

  it("shows on the card what a flagged rewrite needs checked", () => {
    setup({ reverted: [FLAG] });
    expect(screen.getByTestId("fact-check-exp0_b0").textContent).toMatch(
      /check before you keep this - it adds a number that isn't in your original: 5/i,
    );
  });

  it("an inline Rewrite's own flags replace the pipeline's", () => {
    setup({ reverted: [FLAG], revertedReasons: { exp0_b0: ["runs to 40 words, over the 35-word limit"] } });
    expect(screen.getByTestId("fact-check-exp0_b0").textContent).toMatch(/40 words/);
    expect(screen.getByTestId("fact-check-exp0_b0").textContent).not.toMatch(/adds a number/);
  });

  it("auto-select leaves a flagged rewrite for the candidate to switch on", () => {
    const p = setup({ reverted: [FLAG], decisions: { exp0_b1: "reject", exp0_b0: "reject" } });
    fireEvent.click(screen.getByRole("button", { name: /auto-select/i }));
    expect(p.onBulk).toHaveBeenCalledWith({ exp0_b1: "accept" });
  });

  it("withdraws an accepted AI point when the confirmation is withdrawn", () => {
    const p = setup({ decisions: { "fix:bullet:terraform": "accept" } });
    fireEvent.click(screen.getByRole("checkbox", { name: /i have actually done this/i }));
    expect(p.onFixDecide).toHaveBeenCalledWith("bullet:terraform", "reject");
  });

  it("filters to one group", () => {
    setup();
    fireEvent.click(screen.getByRole("button", { name: /written by ai/i }));
    expect(screen.queryByRole("region", { name: /reworded from your résumé/i })).toBeNull();
    expect(screen.getByRole("region", { name: /written by ai/i })).toBeTruthy();
  });

  it("auto-selects every point built on the user's bullets, leaving unconfirmed AI-written ones", () => {
    const p = setup({ decisions: { exp0_b1: "reject", exp0_b0: "reject" } });
    fireEvent.click(screen.getByRole("button", { name: /auto-select/i }));
    expect(p.onBulk).toHaveBeenCalledWith({ exp0_b1: "accept", exp0_b0: "accept" });
  });

  it("auto-selects an AI-written point the user has confirmed", () => {
    const p = setup({ decisions: { exp0_b1: "reject", exp0_b0: "reject" }, vouched: { "bullet:terraform": true } });
    fireEvent.click(screen.getByRole("button", { name: /auto-select/i }));
    expect(p.onBulk).toHaveBeenCalledWith({ exp0_b1: "accept", exp0_b0: "accept", "fix:bullet:terraform": "accept" });
  });

  it("says how many AI-written points need a confirmation, and takes the user to them", () => {
    setup();
    const line = screen.getByTestId("ai-confirm-needed");
    expect(line.textContent).toMatch(/^1 AI-written point needs your confirmation/);
    fireEvent.click(line);
    expect(screen.queryByRole("region", { name: /reworded from your résumé/i })).toBeNull();
    expect(screen.getByRole("region", { name: /written by ai/i })).toBeTruthy();
  });

  it("drops the line once every AI-written point is confirmed", () => {
    const p = setup();
    fireEvent.click(screen.getByRole("checkbox", { name: /i have actually done this/i }));
    expect(screen.queryByTestId("ai-confirm-needed")).toBeNull();
    expect(p.onFixDecide).toHaveBeenCalledWith("bullet:terraform", "accept");
  });

  it("tells the caller about a confirmation, so the store keeps it", () => {
    const onVouch = vi.fn();
    setup({ onVouch });
    fireEvent.click(screen.getByRole("checkbox", { name: /i have actually done this/i }));
    expect(onVouch).toHaveBeenCalledWith("bullet:terraform", true);
  });

  // The summary too: left on, "everything off" still added the summary
  // written for the job, and the résumé came out longer.
  it("clears every point, AI-written included, and the summary for the job", () => {
    const p = setup({ decisions: { exp0_b1: "accept", "fix:bullet:terraform": "accept" } });
    fireEvent.click(screen.getByRole("button", { name: /clear all/i }));
    expect(p.onBulk).toHaveBeenCalledWith({
      summary: "reject", exp0_b1: "reject", exp0_b0: "reject", "fix:bullet:terraform": "reject",
    });
  });

  it("counts how many points are on", () => {
    setup();
    expect(screen.getByText("1 of 3 on")).toBeTruthy();
  });

  it("moves an AI bullet to another role", () => {
    const p = setup({ roles: ["Engineer · Acme", "Intern · Beta"] });
    fireEvent.change(screen.getByRole("combobox", { name: /add to role/i }), { target: { value: "1" } });
    expect(p.onFixRole).toHaveBeenCalledWith("bullet:terraform", 1);
  });

  // Ticking a point re-scored the résumé, re-sorted the AI points by the new
  // values and changed every badge: the list jumped under the pointer.
  it("keeps every point and its impact in place while points are selected", () => {
    const go: AtsFix = { ...aiBullet, id: "bullet:go", gap: "Go", text: "Wrote Go services.", score_delta: 1 };
    const kafka: AtsFix = { ...aiBullet, id: "bullet:kafka", gap: "Kafka", text: "Ran Kafka.", score_delta: 4 };
    const base: Parameters<typeof PointsLedger>[0] = {
      changes: [reworded, addsTerm], rationale: { exp0_b1: { responsibility: "", keywords: ["Python"], score_delta: 4 } },
      decisions: { exp0_b1: "accept", exp0_b0: "reject" }, original: ORIGINAL, aiFixes: [go, aiBullet, kafka],
      roles: ["Engineer · Acme"], fixExperienceIndex: {},
      targets: {
        ...TARGETS, "fix:bullet:go": [chip("Go", "low", 0.5)], "fix:bullet:kafka": [chip("Kafka", "medium", 1)],
      },
      liveDeltas: { "bullet:terraform": 6, "bullet:go": 2, "bullet:kafka": 4 }, liveBulletDeltas: { exp0_b1: 5, exp0_b0: 3 },
      onDecide: vi.fn(), onBulk: vi.fn(), onFixDecide: vi.fn(), onFixRole: vi.fn(), onRewrite: vi.fn(), onEdit: vi.fn(),
    };
    const view = render(<PointsLedger {...base} />);
    const cards = () => screen.getAllByRole("listitem").map((li) => [
      li.textContent!.match(/Built Python|Managed Kubernetes|Provisioned|Wrote Go|Ran Kafka/)?.[0],
      within(li).queryByTestId("impact")?.getAttribute("data-impact"),
    ]);
    const before = cards();
    expect(before.slice(-3).map((c) => c[0])).toEqual(["Provisioned", "Ran Kafka", "Wrote Go"]);
    // Every mix of what selecting can do to the live values.
    for (const live of [
      { "bullet:terraform": 0, "bullet:go": 9, "bullet:kafka": 1 },
      { "bullet:terraform": 0.1, "bullet:go": 0.2, "bullet:kafka": 30 },
    ]) {
      view.rerender(<PointsLedger {...base} liveDeltas={live} liveBulletDeltas={{ exp0_b1: 0.1, exp0_b0: 40 }}
        decisions={{ ...base.decisions, "fix:bullet:go": "accept" }} />);
      expect(cards()).toEqual(before);
    }
  });

  it("strikes through an item another kept point already covers, naming that point", () => {
    // Both target Kubernetes; the rewrite is kept, the AI point is off.
    const targets = { ...TARGETS, "fix:bullet:terraform": [chip("Kubernetes", "high", 1.5)] };
    setup({ targets, decisions: { exp0_b1: "accept", exp0_b0: "accept" } });
    const ai = screen.getByRole("region", { name: /written by ai/i });
    const struck = within(ai).getByTestId("target-chip");
    expect(struck.getAttribute("data-covered")).toBe("true");
    expect(struck.getAttribute("title")).toMatch(/already covered by “Managed Kubernetes deploys\.”/i);
    expect(struck.querySelector(".line-through")).toBeTruthy();
    // The first kept point keeps the item; its chip is not struck.
    const adds = screen.getByRole("region", { name: /adds a job-description term/i });
    expect(within(adds).getByTestId("target-chip").getAttribute("data-covered")).toBeNull();
    cleanup();
    // Switched off, the rewrite no longer covers it.
    setup({ targets, decisions: { exp0_b1: "accept", exp0_b0: "reject" } });
    const ai2 = screen.getByRole("region", { name: /written by ai/i });
    expect(within(ai2).getByTestId("target-chip").getAttribute("data-covered")).toBeNull();
  });

  it("gives a card the same box whether it is selected or not", () => {
    // A lift, a wider dashed edge or italics moved the card, or re-wrapped
    // it and moved everything under it.
    for (const decision of ["accept", "reject"] as const) {
      setup({ decisions: { exp0_b1: decision, exp0_b0: "reject", "fix:bullet:terraform": decision } });
      for (const li of screen.getAllByRole("listitem")) {
        expect(li.className).not.toMatch(/translate|border-2/);
        expect(li.className).toMatch(/(^| )border /);
        expect(li.querySelector(".italic")).toBeNull();
      }
      cleanup();
    }
  });

  it("orders the points strongest first, by what the job weighs their items", () => {
    // Both in the adds-a-term group: ordering only applies within a group,
    // and the two default changes are classified into different ones.
    setup({
      rationale: {
        exp0_b1: { responsibility: "", keywords: ["Terraform"], score_delta: 9 },
        exp0_b0: { responsibility: "", keywords: ["Kubernetes"], score_delta: 1 },
      },
      changes: [
        { ...reworded, tailored: "Built Terraform modules." },
        addsTerm,
      ],
      decisions: { exp0_b1: "accept", exp0_b0: "accept" },
      // The run measured Terraform higher; the job weighs Kubernetes more.
      targets: { exp0_b1: [chip("Terraform", "low", 0.5)], exp0_b0: [chip("Kubernetes", "high", 1.5)] },
      liveBulletDeltas: { exp0_b1: 9, exp0_b0: 1 },
    });
    const group = screen.getByRole("region", { name: /adds a job-description term/i });
    const switches = within(group).getAllByRole("switch");
    expect(switches[0].getAttribute("aria-label")).toMatch(/Managed Kubernetes/);
  });

  // Testers: three rewrites on, each badged ±0, score down 4 — each rewrite
  // dropped a keyword from the job that the original had.
  it("says so when keeping a rewrite lowers the score", () => {
    setup({ targets: TARGETS, liveBulletDeltas: { exp0_b1: -3, exp0_b0: 0.4 } });
    const cost = screen.getByTestId("lowers-score");
    expect(cost.getAttribute("title")).toMatch(/lowers your score/i);
    expect(screen.getAllByTestId("lowers-score")).toHaveLength(1);
  });

  it("auto-select never switches on a rewrite that lowers the score", () => {
    const p = setup({
      decisions: { exp0_b1: "reject", exp0_b0: "reject" },
      liveBulletDeltas: { exp0_b1: -2, exp0_b0: 3 },
    });
    fireEvent.click(screen.getByRole("button", { name: /auto-select/i }));
    expect(p.onBulk).toHaveBeenCalledWith({ exp0_b0: "accept" });
  });

  it("auto-select uses the run's own figure before the first live score lands", () => {
    const p = setup({
      decisions: { exp0_b1: "reject", exp0_b0: "reject" },
      rationale: {
        exp0_b1: { responsibility: "", keywords: ["Python"], score_delta: -1 },
        exp0_b0: { responsibility: "", keywords: ["Kubernetes"] },
      },
    });
    fireEvent.click(screen.getByRole("button", { name: /auto-select/i }));
    expect(p.onBulk).toHaveBeenCalledWith({ exp0_b0: "accept" });
  });

  // A headline naming the same job in other words, renamed to the post's
  // title: the candidate's own fact, so it sits with the reworded points.
  const rename: AtsFix = {
    id: "headline:job-title", type: "headline", gap: "job title", importance: "high", grounded: true,
    text: "Software Engineer | Backend", experience_index: null, score_delta: 5, default_accept: true,
  };
  const ORIGINAL_WITH_HEADLINE = { ...(ORIGINAL as object), headline: "Software Developer | Backend" } as never;

  it("shows a renamed headline with the reworded points, switched on without a confirmation", () => {
    const p = setup({
      aiFixes: [rename, aiBullet],
      original: ORIGINAL_WITH_HEADLINE,
      decisions: { exp0_b1: "accept", exp0_b0: "reject", "fix:headline:job-title": "accept" },
    });
    const reworded = screen.getByRole("region", { name: /reworded from your résumé/i });
    const sw = within(reworded).getByRole("switch", { name: /use this headline: Software Engineer \| Backend/i });
    expect(sw.getAttribute("aria-checked")).toBe("true");
    expect((sw as HTMLButtonElement).disabled).toBe(false);
    const ai = screen.getByRole("region", { name: /written by ai/i });
    expect(within(ai).queryByText(/Software Engineer \| Backend/)).toBeNull();
    expect(screen.getByRole("button", { name: /^reworded/i }).textContent).toMatch(/2$/);
    expect(screen.getByRole("button", { name: /written by ai/i }).textContent).toMatch(/1$/);

    fireEvent.click(sw);
    expect(p.onFixDecide).toHaveBeenCalledWith("headline:job-title", "reject");
    // The headline leads the group; each rewrite card has its own button too.
    fireEvent.click(within(reworded).getAllByRole("button", { name: /show original/i })[0]);
    expect(screen.getByTestId("headline-diff-removed-headline:job-title").textContent).toMatch(/Developer/);
  });

  it("keeps a headline for a different job with the AI-written points, locked until confirmed", () => {
    setup({ aiFixes: [{ ...rename, grounded: false, default_accept: false }], original: ORIGINAL_WITH_HEADLINE });
    const ai = screen.getByRole("region", { name: /written by ai/i });
    const add = within(ai).getByRole("switch", { name: /add this new headline/i }) as HTMLButtonElement;
    expect(add.disabled).toBe(true);
  });

  it("auto-select switches on a renamed headline but not an AI-written one", () => {
    const p = setup({
      aiFixes: [rename, aiBullet],
      original: ORIGINAL_WITH_HEADLINE,
      decisions: { exp0_b1: "reject", exp0_b0: "reject", "fix:headline:job-title": "reject" },
    });
    fireEvent.click(screen.getByRole("button", { name: /auto-select/i }));
    expect(p.onBulk).toHaveBeenCalledWith({
      exp0_b1: "accept", exp0_b0: "accept", "fix:headline:job-title": "accept",
    });
  });
});


// A number reaches a point only from the candidate: the card asks for it,
// and "Add to point" hands their figure over — never one the AI assumed.
describe("PointsLedger asks for the real figure on the card", () => {
  const questions = {
    exp0_b1: "How many services did you build?",
    "fix:bullet:terraform": "How many environments did it provision?",
  };

  it("asks on a rewrite with no number and sends the user's own figure", () => {
    const onAddNumber = vi.fn();
    setup({ questions, onAddNumber });
    const ask = screen.getByTestId("number-exp0_b1");
    expect(within(ask).getByText("How many services did you build?")).toBeTruthy();
    const add = within(ask).getByRole("button", { name: /add to point/i }) as HTMLButtonElement;
    expect(add.disabled).toBe(true);
    fireEvent.change(within(ask).getByLabelText(/how many services/i), { target: { value: " 12 services " } });
    fireEvent.click(add);
    expect(onAddNumber).toHaveBeenCalledWith(reworded, "12 services", "How many services did you build?");
  });

  it("asks nothing once the point carries a number", () => {
    setup({
      questions,
      onAddNumber: vi.fn(),
      changes: [{ ...reworded, tailored: "Built 12 Python services." }, addsTerm],
    });
    expect(screen.queryByTestId("number-exp0_b1")).toBeNull();
  });

  it("asks on an AI-written point too, and shows what the check found", () => {
    const onFixAddNumber = vi.fn();
    setup({
      questions,
      onFixAddNumber,
      fixFlags: { "bullet:terraform": ["leaves out your number: 3"] },
    });
    const ask = screen.getByTestId("number-fix-bullet:terraform");
    fireEvent.change(within(ask).getByLabelText(/how many environments/i), { target: { value: "3" } });
    fireEvent.click(within(ask).getByRole("button", { name: /add to point/i }));
    expect(onFixAddNumber).toHaveBeenCalledWith(aiBullet, "3", "How many environments did it provision?");
    expect(screen.getByTestId("fact-check-fix-bullet:terraform").textContent).toMatch(/leaves out your number: 3/);
  });

  it("holds the box while the figure is being added", () => {
    setup({ questions, onAddNumber: vi.fn(), busy: { exp0_b1: "number" } });
    const ask = screen.getByTestId("number-exp0_b1");
    fireEvent.change(within(ask).getByLabelText(/how many services/i), { target: { value: "12" } });
    const add = within(ask).getByRole("button", { name: /adding/i }) as HTMLButtonElement;
    expect(add.disabled).toBe(true);
  });

  it("numberQuestion: only for a point with no digit and a question", () => {
    expect(numberQuestion("Built services.", { k: "How many?" }, "k")).toBe("How many?");
    expect(numberQuestion("Built 4 services.", { k: "How many?" }, "k")).toBeUndefined();
    expect(numberQuestion("Built services.", {}, "k")).toBeUndefined();
    expect(numberQuestion("Built services.", { k: "  " }, "k")).toBeUndefined();
  });

  // A session tailored before match/lift shipped carries `polish` without
  // author_band/resume_target/mode. It must render exactly as it always
  // has: the credit receipt, and nothing else about fluency.
  it("renders only the credit receipt for a pre-change session's polish", () => {
    setup({ polish: { needed: 2, credits_charged: 1, skipped: "" } });
    expect(screen.getByTestId("fluency-polish-summary").textContent).toMatch(/Polished 2 points/);
    expect(screen.queryByTestId("fluency-polish-mode")).toBeNull();
  });

  it("names the run's match/lift mode beside the credit receipt", () => {
    setup({ polish: { needed: 2, credits_charged: 1, skipped: "", mode: "match", author_band: 4.1 } });
    expect(screen.getByTestId("fluency-polish-summary")).toBeTruthy();
    expect(screen.getByTestId("fluency-polish-mode").textContent).toBe(
      "Matched to your own English (band 4.1 of 5).",
    );
  });
});

describe("PointsLedger — Not changed", () => {
  const kept: BulletChange = {
    key: "exp0_b2", jobIdx: 0, bulletIdx: 2, jobTitle: "Engineer", company: "Acme",
    original: "Mentored two juniors.", tailored: "Mentored two juniors.",
  };

  it("lists the bullets tailoring left alone under their own tab, with nothing to switch", () => {
    setup({ unchanged: [kept] });
    const tab = screen.getByRole("button", { name: /^not changed/i });
    expect(tab.textContent).toMatch(/1$/);
    fireEvent.click(tab);
    const group = screen.getByRole("region", { name: /^not changed$/i });
    expect(within(group).getByText("Mentored two juniors.")).toBeTruthy();
    expect(within(group).getByText(/Acme · Engineer/)).toBeTruthy();
    expect(within(group).queryByRole("switch")).toBeNull();
    expect(screen.queryByRole("region", { name: /reworded from your résumé/i })).toBeNull();
  });

  it("edits a point that was not changed through the same edit as a rewrite", () => {
    const p = setup({ unchanged: [kept] });
    fireEvent.click(screen.getByRole("button", { name: /^not changed/i }));
    const group = screen.getByRole("region", { name: /^not changed$/i });
    fireEvent.click(within(group).getByRole("button", { name: /^edit$/i }));
    const box = within(group).getByRole("textbox", { name: /edit point/i });
    fireEvent.change(box, { target: { value: "Mentored two juniors to promotion." } });
    fireEvent.blur(box);
    expect(p.onEdit).toHaveBeenCalledWith(kept, "Mentored two juniors to promotion.");
  });

  it("leaves it alone when the edit is cancelled or changes nothing", () => {
    const p = setup({ unchanged: [kept] });
    fireEvent.click(screen.getByRole("button", { name: /^not changed/i }));
    const group = screen.getByRole("region", { name: /^not changed$/i });
    fireEvent.click(within(group).getByRole("button", { name: /^edit$/i }));
    fireEvent.blur(within(group).getByRole("textbox", { name: /edit point/i }));
    fireEvent.click(within(group).getByRole("button", { name: /^edit$/i }));
    const box = within(group).getByRole("textbox", { name: /edit point/i });
    fireEvent.change(box, { target: { value: "Something else" } });
    fireEvent.keyDown(box, { key: "Escape" });
    expect(p.onEdit).not.toHaveBeenCalled();
    expect(within(group).getByText("Mentored two juniors.")).toBeTruthy();
  });

  it("does not count them as points to decide", () => {
    setup({ unchanged: [kept] });
    expect(screen.getByText("1 of 3 on")).toBeTruthy();
  });

  it("disables the tab when every bullet was changed", () => {
    setup();
    expect((screen.getByRole("button", { name: /^not changed/i }) as HTMLButtonElement).disabled).toBe(true);
  });
});

describe("polishModeLine", () => {
  it("names the author's own band when every point was matched to it", () => {
    expect(polishModeLine("match", 4.1)).toBe("Matched to your own English (band 4.1 of 5).");
  });

  it("names the author's own band when every point was lifted off it", () => {
    expect(polishModeLine("lift", 2.4)).toBe("Your résumé graded 2.4 of 5 - every point was raised to 3.5.");
  });

  it("never invents a band when lift ran with no author grade", () => {
    const line = polishModeLine("lift", null);
    expect(line).toBe("Every point was raised to a minimum standard of English.");
    expect(line).not.toMatch(/null/i);
    expect(line).not.toMatch(/\b0\b/);
  });

  it("also avoids inventing a band when lift's authorBand is simply undefined", () => {
    expect(polishModeLine("lift", undefined)).toBe("Every point was raised to a minimum standard of English.");
  });

  it("renders nothing for a pre-change session with no mode", () => {
    expect(polishModeLine(undefined, null)).toBeNull();
  });
});
