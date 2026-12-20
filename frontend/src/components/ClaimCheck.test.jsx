import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { CLAIM_CHECK } from "../test/fixtures";
import { ClaimCheckResult, ClaimServicesNote } from "./ClaimCheck";

const FACT_CHECK = {
  source: "factcheck",
  title: "Did the city approve 60 million euros?",
  url: "javascript:alert(1)",
  text: "The council approved 60 million euros.",
  similarity: 0.8,
  entailment: 0.9,
  neutral: 0.05,
  contradiction: 0.05,
  relevant: true,
  stance: "CONTRADICTED",
  decisive: true,
  rating: "False",
  publisher: "Example Fact Check",
  claim_implies_reviewed: 0.93,
};

function withClaim(overrides, rest = {}) {
  const claim = { ...CLAIM_CHECK.claims[2], ...overrides };
  return { ...CLAIM_CHECK, claims: [claim], ...rest };
}

describe("ClaimCheckResult", () => {
  it("counts the verdicts and has no overall verdict", () => {
    render(<ClaimCheckResult result={CLAIM_CHECK} />);
    const counts = screen.getByRole("list", { name: "Claims per verdict" });
    expect(within(counts).getAllByRole("listitem").map((li) => li.textContent)).toEqual([
      "Supported1",
      "Contradicted1",
      "Not enough evidence1",
    ]);
    expect(screen.getByText("3 claims checked")).toBeInTheDocument();
    expect(screen.queryByText(/FAKE|REAL/)).not.toBeInTheDocument();
    expect(screen.getByText(/Checked in 8\.3 s/)).toBeInTheDocument();
  });

  it("shows a fact-check with its publisher and rating, and no unsafe link", () => {
    render(<ClaimCheckResult result={withClaim({ verdict: "CONTRADICTED", note: null, evidence: [FACT_CHECK] }, { sources: { wikipedia: true, factcheck: true } })} />);
    expect(screen.getByText("Fact check · Example Fact Check")).toBeInTheDocument();
    expect(screen.getByText("rated “False”")).toBeInTheDocument();
    expect(screen.getByText(FACT_CHECK.title).tagName).toBe("SPAN");
    expect(screen.queryByRole("link")).not.toBeInTheDocument();
    expect(screen.getByText(/P\(the claim implies the reviewed one\) 93\.0%/)).toBeInTheDocument();
    expect(screen.getByText(/checked against Wikipedia and published fact-checks/)).toBeInTheDocument();
  });

  it("marks conflicts, shows both deciding passages and lists warnings", () => {
    const [support, other] = CLAIM_CHECK.claims[0].evidence;
    const against = { ...other, stance: "CONTRADICTED", decisive: true, contradiction: 0.92 };
    render(
      <ClaimCheckResult
        result={withClaim(
          { verdict: "NOT_ENOUGH_EVIDENCE", conflict: true, note: "Some evidence supports the claim and some contradicts it.", evidence: [support, against] },
          { warnings: ["Wikipedia could not be reached; older cached results were used."] },
        )}
      />,
    );
    expect(screen.getByText("Conflicting evidence")).toBeInTheDocument();
    expect(screen.getAllByText("Decided the verdict")).toHaveLength(2);
    expect(screen.queryByText(/All evidence/)).not.toBeInTheDocument();
    expect(within(screen.getByRole("list", { name: "Warnings" })).getByText(/older cached results/)).toBeInTheDocument();
  });

  it("explains when an article has no check-worthy claims", () => {
    render(
      <ClaimCheckResult
        result={{ ...CLAIM_CHECK, claims: [], summary: { ...CLAIM_CHECK.summary, claims_checked: 0, claims_found: 0, supported: 0, contradicted: 0, not_enough_evidence: 0 } }}
      />,
    );
    expect(screen.getByText(/No check-worthy claims found/)).toBeInTheDocument();
    expect(screen.getByText("0 claims checked")).toBeInTheDocument();
  });

  it("says what the number check found, and whether it decided", () => {
    const passage = CLAIM_CHECK.claims[1].evidence[0];
    const check = { kind: "length", property: "height", claim: "6,120 metres", passage: ["8,848.86 m"], decides: true };
    const counted = { ...passage, stance: "CONTRADICTED", decisive: true, number_check: check };
    const shown = { ...passage, decisive: false, number_check: { ...check, decides: false } };
    render(<ClaimCheckResult result={withClaim({ verdict: "CONTRADICTED", note: null, evidence: [counted, shown] })} />);
    expect(
      screen.getByText(
        "Number check (height): the claim says 6,120 metres; this passage says 8,848.86 m. This counts as a contradiction.",
      ),
    ).toBeInTheDocument();
    expect(screen.getByText(/Shown only: on this server the number check does not decide\./)).toBeInTheDocument();
    expect(screen.getByText(/counts as a contradiction, whatever the NLI model says/)).toBeInTheDocument();
    expect(screen.getByText(/for that name alone/)).toBeInTheDocument();
  });

  it("explains only what a saved version 1.0 check did", () => {
    const { search, cleanup, number_check, ...older } = CLAIM_CHECK.versions; // eslint-disable-line no-unused-vars
    render(<ClaimCheckResult result={{ ...CLAIM_CHECK, versions: { ...older, module: "1.0" } }} />);
    expect(screen.queryByText(/number check/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/for that name alone/)).not.toBeInTheDocument();
  });

  it("says when a personal message was read without its framing", () => {
    const { rerender } = render(<ClaimCheckResult result={CLAIM_CHECK} />);
    expect(screen.queryByText(/Read as a personal message/)).not.toBeInTheDocument();
    rerender(<ClaimCheckResult result={{ ...CLAIM_CHECK, summary: { ...CLAIM_CHECK.summary, informal: true } }} />);
    expect(screen.getByText(/Read as a personal message/)).toHaveTextContent("my cousin told me that");
  });

  it("asks to check contradicted verdicts most carefully", () => {
    render(<ClaimCheckResult result={CLAIM_CHECK} />);
    expect(screen.getByText(/often about a different event or detail/)).toBeInTheDocument();
  });

  it("says when only some of the claims were checked", () => {
    render(<ClaimCheckResult result={{ ...CLAIM_CHECK, summary: { ...CLAIM_CHECK.summary, claims_found: 11 } }} />);
    expect(screen.getByText(/at most 8 are checked: those with the most names, numbers and dates/)).toBeInTheDocument();
  });
});

describe("ClaimServicesNote", () => {
  it("names Google only when the server has a key, and hedges while unknown", () => {
    const { rerender } = render(<ClaimServicesNote status={{ sources: { wikipedia: true, factcheck: false } }} />);
    expect(screen.getByText(/to Wikipedia; the article/)).toBeInTheDocument();
    rerender(<ClaimServicesNote status={null} />);
    expect(screen.getByText(/Google Fact Check Tools, if the server has a key/)).toBeInTheDocument();
  });
});
