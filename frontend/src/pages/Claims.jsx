import { useEffect, useRef, useState } from "react";

import {
  ClaimCheckProgress,
  ClaimCheckResult,
  ClaimCheckUnavailable,
  ClaimServicesNote,
} from "../components/ClaimCheck";
import SavedClaimChecks from "../components/SavedClaimChecks";
import { useClaimCheck } from "../useClaimCheck";
import { useModelStatus } from "../useModelStatus";

function Claims() {
  const [text, setText] = useState("");
  // The text the shown result belongs to: the API's offsets index into it.
  const [checkedText, setCheckedText] = useState("");
  const { claimCheck } = useModelStatus();
  const check = useClaimCheck();
  const unavailable = claimCheck?.available === false;
  // Bumped by "Open" on a saved check. The effect runs once the opened result
  // has rendered and moves focus and the view to it: the list is below the
  // result, so on a phone the result would otherwise open out of sight.
  const [opened, setOpened] = useState(0);
  const resultRef = useRef(null);

  useEffect(() => {
    const section = resultRef.current;
    if (!opened || !section) return;
    section.focus({ preventScroll: true });
    const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    section.scrollIntoView?.({ behavior: reduceMotion ? "auto" : "smooth", block: "start" });
  }, [opened]);

  const runCheck = () => {
    const sent = text.trim();
    if (!sent) return;
    setCheckedText(sent);
    check.run(sent);
  };

  const openSaved = (saved) => {
    setCheckedText(saved.article);
    check.show(saved);
    setOpened((n) => n + 1);
  };

  // A deleted check stays out of sight too.
  const deletedSaved = (id) => {
    if (check.result?.id === id) check.reset();
  };

  return (
    <div className="page max-w-4xl">
      <h1 className="page-title">Claim check</h1>
      <p className="page-subtitle">
        Check an article&apos;s factual claims against Wikipedia. Each claim gets its own
        verdict with the evidence behind it. This is a second signal, separate from the
        writing-style models, and there is no overall verdict for the article.
      </p>

      <div className="card">
        <ClaimCheckUnavailable status={claimCheck} className="mb-4" />
        <textarea
          className="field h-64 w-full p-4"
          placeholder="Paste a news article here..."
          aria-label="Article"
          value={text}
          onChange={(e) => setText(e.target.value)}
        />
        <ClaimServicesNote status={claimCheck} className="mt-3" />
        <button
          className="btn-primary mt-4 w-full"
          onClick={runCheck}
          disabled={check.loading || unavailable}
        >
          {check.loading ? "Checking…" : "Check claims"}
        </button>
        {check.error && <p className="notice mt-4 whitespace-pre-line">{check.error}</p>}
      </div>

      {check.loading && (
        <div className="card mt-6">
          <ClaimCheckProgress elapsed={check.elapsed} />
        </div>
      )}

      {check.result && (
        <section
          ref={resultRef}
          tabIndex={-1}
          className="card mt-6 focus:outline-none"
          aria-label="Claim check result"
        >
          <ClaimCheckResult result={check.result} text={checkedText} />
        </section>
      )}

      <SavedClaimChecks latestId={check.result?.id} onOpen={openSaved} onDeleted={deletedSaved} />
    </div>
  );
}

export default Claims;
