import { Fragment } from "react";

import { CLAIM_VERDICTS, claimSegments } from "../claims";

// Tint + underline per verdict; the underline style differs too (solid,
// wavy, dotted), so the marks do not rely on colour.
const MARKS = {
  SUPPORTED: "bg-claim-supported/15 decoration-claim-supported",
  CONTRADICTED: "bg-claim-contradicted/15 decoration-claim-contradicted decoration-wavy",
  NOT_ENOUGH_EVIDENCE: "bg-claim-neutral/15 decoration-claim-neutral decoration-dotted",
};

/**
 * The article with each checked claim marked by its character offsets (the
 * API's start/end) and numbered like the claim cards. HighlightedText marks
 * words; this marks exact sentences.
 */
function ClaimText({ text, claims }) {
  return (
    <p className="whitespace-pre-wrap rounded-lg bg-surface-2 p-4 text-sm leading-relaxed">
      {claimSegments(text, claims).map((segment, i) => {
        if (!segment.claim) return <Fragment key={i}>{segment.text}</Fragment>;
        const { index, verdict } = segment.claim;
        return (
          <Fragment key={i}>
            <mark
              className={`rounded px-0.5 text-ink underline decoration-2 underline-offset-4 ${
                MARKS[verdict] ?? MARKS.NOT_ENOUGH_EVIDENCE
              }`}
              title={`Claim ${index + 1}: ${CLAIM_VERDICTS[verdict] ?? verdict}`}
            >
              {segment.text}
            </mark>
            <sup className="ml-0.5 font-semibold">
              <a href={`#claim-${index + 1}`} className="text-accent" aria-label={`Claim ${index + 1}`}>
                {index + 1}
              </a>
            </sup>
          </Fragment>
        );
      })}
    </p>
  );
}

export default ClaimText;
