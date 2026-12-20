import { describeNumberCheck, describeSkipped, formatDuration, safeUrl } from "../claims";
import { formatProbability } from "../format";
import ClaimText from "./ClaimText";
import ClaimVerdict from "./ClaimVerdict";
import { Skeleton } from "./Skeleton";

/** Which outside services receive what; shown next to every "Check claims" button. */
export function ClaimServicesNote({ status, className = "" }) {
  const factcheck =
    status == null
      ? " (and the claims to Google Fact Check Tools, if the server has a key)"
      : status.sources?.factcheck
        ? " and the claims themselves to Google Fact Check Tools"
        : "";
  return (
    <p className={`text-sm muted ${className}`}>
      Runs only when you ask. It sends search terms taken from the article&apos;s claims to
      Wikipedia{factcheck}; the article and the result are saved on this server.
    </p>
  );
}

/** Notice when /health says the module is off; nothing while it is available or unknown. */
export function ClaimCheckUnavailable({ status, className = "" }) {
  if (status?.available !== false) return null;
  return (
    <p className={`notice ${className}`}>
      The claim check is not available on this server: {status.reason}.
    </p>
  );
}

/** While POST /verify-claims runs: a first check can take over a minute. */
export function ClaimCheckProgress({ elapsed, className = "" }) {
  return (
    <div className={`space-y-3 ${className}`}>
      <p className="text-sm">
        <span role="status">Checking claims…</span>{" "}
        <span className="tabular-nums muted">{formatDuration(elapsed)}</span>
      </p>
      <p className="text-xs muted">
        The first check of an article can take over a minute, because Wikipedia limits how many
        requests it answers per minute. Claims checked before come from the cache in seconds.
      </p>
      {Array.from({ length: 3 }, (_, i) => (
        <Skeleton key={i} className="h-16 w-full" />
      ))}
    </div>
  );
}

const SOURCE_NAMES = { wikipedia: "Wikipedia", factcheck: "Fact check" };

function EvidenceItem({ item }) {
  const url = safeUrl(item.url);
  return (
    <li className={`rounded-lg bg-surface-2 p-3 text-sm ${item.relevant ? "" : "opacity-75"}`}>
      <p className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <span className="font-semibold">
          {SOURCE_NAMES[item.source] ?? item.source}
          {item.publisher ? ` · ${item.publisher}` : ""}
        </span>
        {url ? (
          <a href={url} target="_blank" rel="noopener noreferrer" className="text-accent hover:underline">
            {item.title}
          </a>
        ) : (
          <span>{item.title}</span>
        )}
        {item.rating && <span>rated &ldquo;{item.rating}&rdquo;</span>}
        {item.decisive && (
          <span className="rounded border border-line bg-surface px-1.5 text-xs font-semibold">
            Decided the verdict
          </span>
        )}
        {!item.relevant && <span className="text-xs muted">Too far from the claim to decide</span>}
      </p>
      <blockquote className="mt-2 border-l-2 border-line pl-3 leading-relaxed">{item.text}</blockquote>
      {item.number_check && (
        <p className="mt-2">
          {describeNumberCheck(item.number_check)}
          {item.number_check.decides
            ? " This counts as a contradiction."
            : item.relevant && " Shown only: on this server the number check does not decide."}
        </p>
      )}
      <p className="mt-2 text-xs tabular-nums muted">
        P(supports the claim) {formatProbability(item.entailment)} · P(contradicts it){" "}
        {formatProbability(item.contradiction)} · similarity {item.similarity.toFixed(2)}
        {item.claim_implies_reviewed != null &&
          ` · P(the claim implies the reviewed one) ${formatProbability(item.claim_implies_reviewed)}`}
      </p>
    </li>
  );
}

function ClaimCard({ claim }) {
  const number = claim.index + 1;
  const shown = claim.evidence.filter((e) => e.decisive);
  const first = shown.length > 0 ? shown : claim.evidence.slice(0, 1);
  const rest = claim.evidence.filter((e) => !first.includes(e));

  return (
    <li id={`claim-${number}`} className="rounded-xl border border-line p-4">
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-sm font-semibold muted">Claim {number}</span>
        <ClaimVerdict verdict={claim.verdict} />
        {claim.conflict && <span className="text-sm">Conflicting evidence</span>}
      </div>
      <p className="mt-2 leading-relaxed">{claim.text}</p>
      {claim.checked && claim.checked !== claim.text && (
        <p className="mt-1 text-sm muted">Checked: &ldquo;{claim.checked}&rdquo;</p>
      )}
      {claim.note && <p className="mt-1 text-sm muted">{claim.note}</p>}

      {first.length > 0 && (
        <ul className="mt-3 space-y-2" aria-label={`Evidence for claim ${number}`}>
          {first.map((item, i) => (
            <EvidenceItem key={i} item={item} />
          ))}
        </ul>
      )}
      {rest.length > 0 && (
        <details className="mt-2">
          <summary className="cursor-pointer text-sm font-medium text-accent">
            All evidence ({claim.evidence.length})
          </summary>
          <ul className="mt-2 space-y-2">
            {rest.map((item, i) => (
              <EvidenceItem key={i} item={item} />
            ))}
          </ul>
        </details>
      )}
    </li>
  );
}

function Summary({ result }) {
  const { summary, claims, processing_ms: ms, versions } = result;
  const counts = [
    ["SUPPORTED", summary.supported],
    ["CONTRADICTED", summary.contradicted],
    ["NOT_ENOUGH_EVIDENCE", summary.not_enough_evidence],
  ];
  const skipped = describeSkipped(summary.skipped);

  return (
    <div>
      <p className="font-semibold">
        {summary.claims_checked} {summary.claims_checked === 1 ? "claim" : "claims"} checked
      </p>
      <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-2" aria-label="Claims per verdict">
        {counts.map(([verdict, count]) => (
          <li key={verdict} className="flex items-center gap-2">
            <ClaimVerdict verdict={verdict} />
            <span className="font-semibold tabular-nums">{count}</span>
          </li>
        ))}
      </ul>
      <p className="mt-2 text-sm muted">
        {summary.sentences} sentences, {summary.claims_found} check-worthy
        {summary.claims_found > claims.length &&
          ` (at most ${versions.max_claims} are checked: those with the most names, numbers and dates)`}
        {skipped && `; skipped: ${skipped}`}
        {summary.conflicts > 0 && `; ${summary.conflicts} with conflicting evidence`}
        {summary.not_checked > 0 && `; ${summary.not_checked} not checked in time`}. Checked in{" "}
        {(ms / 1000).toFixed(1)} s.
      </p>
    </div>
  );
}

/** The result of POST /verify-claims (or a saved check); `text` adds the marked article. */
export function ClaimCheckResult({ result, text }) {
  const { claims, warnings, sources, versions } = result;
  const against = sources.factcheck ? "Wikipedia and published fact-checks" : "Wikipedia";

  return (
    <div className="space-y-4">
      <Summary result={result} />

      {warnings.length > 0 && (
        <ul className="notice list-inside list-disc space-y-1" aria-label="Warnings">
          {warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      )}

      {result.summary.informal && (
        <p className="text-sm muted">
          Read as a personal message: each claim is what the message states, without the
          framing around it (&ldquo;my cousin told me that &hellip;&rdquo;, &ldquo;lol&rdquo;).
        </p>
      )}

      {text && claims.length > 0 && <ClaimText text={text} claims={claims} />}

      {claims.length === 0 ? (
        <p className="text-sm muted">
          No check-worthy claims found. The claim check looks for sentences with a name, a
          number or a date, and skips questions, quotes, opinions and sentences that start with
          a pronoun.
        </p>
      ) : (
        <ol className="space-y-4" aria-label="Checked claims">
          {claims.map((claim) => (
            <ClaimCard key={claim.index} claim={claim} />
          ))}
        </ol>
      )}

      <p className="text-sm muted">
        Claims are checked against {against}. Recent or local news often has no evidence yet,
        so &ldquo;not enough evidence&rdquo; is common and does not mean the claim is false. A
        verdict points to evidence, it is not a fact-check: the model that compares claim and
        evidence makes mistakes, so read the evidence before relying on it. Check a
        &ldquo;contradicted&rdquo; verdict most carefully: on real news the evidence is often
        about a different event or detail rather than the claim itself.
      </p>

      <details className="text-sm">
        <summary className="cursor-pointer font-medium text-accent">How these verdicts are made</summary>
        <div className="mt-2 space-y-2 leading-relaxed muted">
          <p>
            Sentences with a name, a number or a date are claims; for &ldquo;X said that Y&rdquo;
            only Y is checked. For each claim, Wikipedia is searched for its names
            {versions.search === "subject" &&
              " (when the claim opens with a name and no page with that title is found, for that name alone)"}
            , and the passages most similar to it are compared with the claim by a natural
            language inference model.
          </p>
          <p>
            Only passages with a similarity of at least {versions.thresholds.relevance} can decide.
            A claim is supported if such a passage entails it with P ≥ {versions.thresholds.support},
            and contradicted if one contradicts it with P ≥ {versions.thresholds.contradict}; if
            both happen, the evidence conflicts and there is not enough evidence. A fact-check
            decides only when its rating is clearly true or false and the claims match.
          </p>
          {versions.number_check && versions.number_check !== "off" && (
            <p>
              A number check compares lengths, temperatures and the years of events in the claim
              with the passages about its subject.{" "}
              {versions.number_check === "decide"
                ? "A relevant passage that gives another value of the same quantity counts as a contradiction, whatever the NLI model says."
                : "It shows where a passage gives another value, and decides nothing."}
            </p>
          )}
          <p>
            NLI model {versions.nli_model}; passage ranking {versions.embedder}.
          </p>
        </div>
      </details>
    </div>
  );
}
