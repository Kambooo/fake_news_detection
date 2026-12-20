import { useState } from "react";
import { Link } from "react-router-dom";

import API from "../api";
import BothSignals from "../components/BothSignals";
import {
  ClaimCheckProgress,
  ClaimCheckResult,
  ClaimCheckUnavailable,
  ClaimServicesNote,
} from "../components/ClaimCheck";
import Explanation from "../components/Explanation";
import ModelSelect from "../components/ModelSelect";
import ProbabilityTrack from "../components/ProbabilityTrack";
import TextProfileNotice from "../components/TextProfileNotice";
import Verdict from "../components/Verdict";
import { apiErrorMessage, formatMs, formatProbability, MODEL_LABELS, STYLE_SCORE_LABEL } from "../format";
import { useClaimCheck } from "../useClaimCheck";
import { useModelStatus } from "../useModelStatus";

function Home() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [analyzed, setAnalyzed] = useState("");
  const [loading, setLoading] = useState(false);
  const [model, setModel] = useState("logistic");
  const [error, setError] = useState("");
  const { claimCheck } = useModelStatus();
  const claims = useClaimCheck();

  const analyzeNews = async () => {
    if (!text.trim()) return;

    setLoading(true);
    setError("");

    try {
      const response = await API.post("/predict", { text, model });
      setResult(response.data);
      setAnalyzed(text);
      claims.reset();
    } catch (err) {
      console.error(err);
      setResult(null);
      claims.reset();
      setError(apiErrorMessage(err, "Prediction failed. Is the backend running?"));
    } finally {
      setLoading(false);
    }
  };

  const unavailable = claimCheck?.available === false;

  return (
    <div className="page max-w-4xl">
      <h1 className="page-title">Analyze an article</h1>
      <p className="page-subtitle">
        Paste a news article and pick a model. The result is a statistical
        estimate based on writing patterns, not a fact-check. After the result,
        you can also check the article&apos;s factual claims against Wikipedia.
      </p>

      <div className="card">
        <ModelSelect
          id="predict-model"
          value={model}
          onChange={setModel}
          className="mb-4 block text-sm muted"
        />

        <textarea
          className="field h-64 w-full p-4"
          placeholder="Paste a news article here..."
          value={text}
          onChange={(e) => setText(e.target.value)}
        />

        <button onClick={analyzeNews} disabled={loading} className="btn-primary mt-4 w-full">
          {loading ? "Analyzing…" : "Analyze article"}
        </button>

        {error && <p className="notice mt-4 whitespace-pre-line">{error}</p>}
      </div>

      {result && (
        <section className="card mt-6" aria-labelledby="style-title">
          <h2 id="style-title" className="text-xl font-bold">Writing style</h2>
          <div className="mt-4 flex flex-wrap items-center justify-between gap-4">
            <div>
              <p className="text-sm muted">
                {MODEL_LABELS[result.model] ?? result.model} says
              </p>
              <div className="mt-2">
                <Verdict value={result.prediction} size="lg" />
              </div>
            </div>
            <div className="text-right">
              <p className="text-sm muted">{STYLE_SCORE_LABEL}</p>
              <p className="text-3xl font-semibold tabular-nums">
                {formatProbability(result.fake_probability)}
              </p>
            </div>
          </div>

          <ProbabilityTrack value={result.fake_probability} className="mt-4 h-5 w-full" />

          <TextProfileNotice profile={result.text_profile} className="mt-4" />

          <p className="mt-3 text-sm muted">
            {STYLE_SCORE_LABEL} is how strongly the wording resembles the articles from unreliable
            sites in the training data; above 50% (the line) the model says FAKE. The labels come
            from the publishing site, so it is not the chance that the claims are false.
            {" "}A false claim written like a news agency report is still judged REAL:{" "}
            <a href="#claims-title" className="text-accent hover:underline">check the claims</a> for
            the facts.
          </p>

          <p className="mt-3 text-xs muted">
            Saved to <Link to="/history" className="text-accent hover:underline">history</Link> ·
            processed in {formatMs(result.processing_ms)} ·{" "}
            <Link to="/compare" className="text-accent hover:underline">compare all models</Link>
          </p>

          <Explanation explanation={result.explanation} model={result.model} />
        </section>
      )}

      {result && (
        <section className="card mt-6" aria-labelledby="claims-title">
          <h2 id="claims-title" className="text-xl font-bold">Claim check</h2>
          <p className="mt-1 text-sm muted">
            A second, separate signal: are the article&apos;s factual claims supported or
            contradicted by Wikipedia? It never changes the writing-style verdict above.
          </p>

          <ClaimCheckUnavailable status={claimCheck} className="mt-4" />

          <div className="mt-4 flex flex-wrap items-center gap-4">
            <button
              className="btn-secondary"
              onClick={() => claims.run(analyzed.trim())}
              disabled={claims.loading || unavailable}
            >
              {claims.loading ? "Checking…" : claims.result ? "Check claims again" : "Check claims"}
            </button>
            <ClaimServicesNote status={claimCheck} className="min-w-0 flex-1" />
          </div>

          {claims.loading && <ClaimCheckProgress elapsed={claims.elapsed} className="mt-4" />}
          {claims.error && <p className="notice mt-4 whitespace-pre-line">{claims.error}</p>}
          {claims.result && (
            <div className="mt-6 space-y-6">
              <BothSignals prediction={result.prediction} summary={claims.result.summary} />
              <ClaimCheckResult result={claims.result} />
            </div>
          )}
        </section>
      )}
    </div>
  );
}

export default Home;
