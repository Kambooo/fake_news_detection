// Helpers for the claim check (POST /verify-claims); the components are in
// components/ClaimCheck.jsx, ClaimVerdict.jsx and ClaimText.jsx.

export const CLAIM_VERDICTS = {
  SUPPORTED: "Supported",
  CONTRADICTED: "Contradicted",
  NOT_ENOUGH_EVIDENCE: "Not enough evidence",
};

/** Why sentences were not checked, as the API counts them in summary.skipped. */
export const SKIP_REASONS = {
  boilerplate: "boilerplate",
  too_short: "too short",
  too_long: "too long",
  question: "question",
  quote: "quote only",
  opinion: "opinion",
  first_person: "first person",
  pronoun: "starts with a pronoun",
  no_signal: "no name, number or date",
  repeated: "repeated",
};

/** "2 opinion, 1 too short" from {opinion: 2, too_short: 1}. */
export function describeSkipped(skipped = {}) {
  return Object.entries(skipped)
    .map(([reason, count]) => `${count} ${SKIP_REASONS[reason] ?? reason.replaceAll("_", " ")}`)
    .join(", ");
}

/**
 * Split an article into plain text and claim sentences. The API's offsets
 * count Unicode code points (Python), so the text is sliced by code point, not
 * by UTF-16 unit; overlapping or out-of-range claims are skipped.
 */
export function claimSegments(text, claims) {
  const chars = Array.from(text);
  const ordered = claims
    .filter((c) => c.start >= 0 && c.end > c.start && c.end <= chars.length)
    .sort((a, b) => a.start - b.start);
  const segments = [];
  let position = 0;
  for (const claim of ordered) {
    if (claim.start < position) continue;
    if (claim.start > position) segments.push({ text: chars.slice(position, claim.start).join("") });
    segments.push({ text: chars.slice(claim.start, claim.end).join(""), claim });
    position = claim.end;
  }
  if (position < chars.length) segments.push({ text: chars.slice(position).join("") });
  return segments;
}

/** Only http(s) links from outside sources (fact-check URLs come from Google). */
export function safeUrl(url) {
  return /^https?:\/\//i.test(url ?? "") ? url : null;
}

/** "3 s" or "1 min 12 s" for the time a check takes. */
export function formatDuration(seconds) {
  const s = Math.round(seconds);
  return s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`;
}

/** The number check of one passage, in words:
 * "Number check (height): the claim says 6,120 metres; this passage says 8,848.86 m." */
export function describeNumberCheck(check) {
  const [name, property] =
    check.kind === "year" ? ["Date check", `\u201c${check.property}\u201d`] : ["Number check", check.property];
  return `${name} (${property}): the claim says ${check.claim}; this passage says ${check.passage.join(", ")}.`;
}
