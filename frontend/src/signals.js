/**
 * How to read the writing-style verdict and the claim check together. The two
 * signals are never merged into one score: this only says, in words, what the
 * combination means and what to look at next.
 *
 * Returns { tone: "caution" | "neutral", title, text }.
 */
export function readBothSignals(prediction, summary) {
  const { supported = 0, contradicted = 0, claims_checked: checked = 0 } = summary ?? {};
  const claims = (n) => `${n} ${n === 1 ? "claim" : "claims"}`;

  if (prediction === "REAL" && contradicted > 0) {
    return {
      tone: "caution",
      title: `Written like a reliable source, but Wikipedia contradicts ${claims(contradicted)}`,
      text:
        "The style models only see how a text is written: a false claim in a news agency's style " +
        "still looks REAL to them. Read the contradicting passage below. If it is about the same " +
        "event, person and date as the claim, the claim is likely false whatever the style says.",
    };
  }
  if (prediction === "FAKE" && supported > 0 && contradicted === 0) {
    return {
      tone: "neutral",
      title: `Written like an unreliable source, but Wikipedia supports ${claims(supported)}`,
      text:
        "Informal or tabloid wording makes the style models say FAKE even when the facts are " +
        "right. The supported claims are evidence for the content; claims that were not " +
        "decided remain open.",
    };
  }
  if (prediction === "FAKE" && contradicted > 0) {
    return {
      tone: "caution",
      title: `Both signals raise doubts: unreliable-source style, and ${claims(contradicted)} contradicted`,
      text:
        "Read the contradicting passage below: on news, a contradiction is often about another " +
        "event or date, so it is a reason to check the claim, not proof that it is false.",
    };
  }
  if (prediction === "REAL" && supported > 0) {
    return {
      tone: "neutral",
      title: `Written like a reliable source, and Wikipedia supports ${claims(supported)}`,
      text:
        "Supported claims are evidence for those claims only; the rest of the article was not " +
        "verified.",
    };
  }
  return {
    tone: "neutral",
    title:
      checked === 0
        ? "No claims could be checked, so only the style verdict remains"
        : "The claim check found no evidence either way, so only the style verdict remains",
    text:
      "The style verdict says how the text is written, not whether it is true. A false claim in " +
      "a news agency's style is judged REAL, and a true one told casually FAKE.",
  };
}
