import { useState } from "react";
import { Link } from "react-router-dom";

import API from "../api";
import ProbabilityTrack from "../components/ProbabilityTrack";
import { Skeleton } from "../components/Skeleton";
import TextProfileNotice from "../components/TextProfileNotice";
import Verdict from "../components/Verdict";
import { apiErrorMessage, formatMs, formatProbability, MODEL_LABELS, STYLE_SCORE_LABEL } from "../format";

const AGREEMENT_TEXT = {
  unanimous: (r) => `All ${r.results.length} models agree: ${r.consensus}`,
  majority: (r) =>
    `Models disagree – majority says ${r.consensus} (${Math.max(r.fake_votes, r.real_votes)} of ${r.results.length})`,
  split: () => "Models are split evenly – no consensus",
};

const AGREEMENT_STYLE = {
  unanimous: "bg-green-50 border-green-300 text-green-800 dark:bg-green-950/40 dark:border-green-800 dark:text-green-200",
  majority: "bg-amber-50 border-amber-300 text-amber-800 dark:bg-amber-950/40 dark:border-amber-800 dark:text-amber-200",
  split: "bg-red-50 border-red-300 text-red-800 dark:bg-red-950/40 dark:border-red-800 dark:text-red-200",
};

function Compare() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const runComparison = async () => {
    if (!text.trim()) return;

    setLoading(true);
    setError("");

    try {
      const response = await API.post("/compare", { text });
      setResult(response.data);
    } catch (err) {
      console.error(err);
      setResult(null);
      setError(apiErrorMessage(err, "Comparison failed. Is the backend running?"));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page">
      <h1 className="page-title">Compare models</h1>
      <p className="page-subtitle">
        Run every model on the same article and see where they agree. Each model&apos;s
        result is saved to history, marked as a comparison.
      </p>

      <div className="card">
        <textarea
          className="field h-48 w-full p-4"
          placeholder="Paste a news article here..."
          aria-label="Article text"
          value={text}
          onChange={(e) => setText(e.target.value)}
        />

        <button onClick={runComparison} disabled={loading} className="btn-primary mt-4 w-full">
          {loading ? "Comparing..." : "Compare All Models"}
        </button>

        {error && <p className="notice mt-4 whitespace-pre-line">{error}</p>}
      </div>

      {loading && !result && (
        <div className="card mt-6 space-y-4" role="status" aria-label="Loading">
          {Array.from({ length: 4 }, (_, i) => (
            <Skeleton key={i} className="h-8 w-full" />
          ))}
        </div>
      )}

      {result && (
        <div className={`transition-opacity ${loading ? "opacity-60" : ""}`}>
          <div className={`mt-6 rounded-xl border p-4 text-lg font-semibold ${AGREEMENT_STYLE[result.agreement]}`}>
            {AGREEMENT_TEXT[result.agreement](result)}
            <span className="mt-1 block text-sm font-normal">
              Average {STYLE_SCORE_LABEL} across models: {formatProbability(result.mean_fake_probability)}
            </span>
          </div>

          <TextProfileNotice profile={result.text_profile} className="mt-4" />

          {/* Below lg (phones, tablets) the decorative track and the time column are hidden, so
              the score fits next to the verdict without scrolling sideways. */}
          <div className="card mt-6 overflow-x-auto p-0">
            <table className="w-full text-sm">
              <thead className="table-head">
                <tr>
                  <th className="p-3">Model</th>
                  <th className="p-3">Prediction</th>
                  <th className="p-3">
                    {STYLE_SCORE_LABEL}{" "}
                    <span className="hidden font-normal lg:inline">(line = 50% threshold)</span>
                  </th>
                  <th className="hidden p-3 text-right lg:table-cell">Processing time</th>
                </tr>
              </thead>
              <tbody>
                {result.results.map((r) => (
                  <tr key={r.model} className="border-t border-line">
                    <td className="p-3 font-semibold lg:whitespace-nowrap">{MODEL_LABELS[r.model] ?? r.model}</td>
                    <td className="p-3">
                      <Verdict value={r.prediction} />
                    </td>
                    <td className="p-3">
                      <div className="flex items-center gap-3">
                        <ProbabilityTrack value={r.fake_probability} className="hidden h-5 min-w-40 lg:block" />
                        <span className="w-14 text-right tabular-nums muted">
                          {formatProbability(r.fake_probability)}
                        </span>
                      </div>
                    </td>
                    <td className="hidden p-3 text-right tabular-nums muted lg:table-cell">
                      {formatMs(r.processing_ms)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <p className="mt-3 text-sm muted">
            {STYLE_SCORE_LABEL} is each model&apos;s probability of FAKE: how strongly the wording
            resembles the articles from unreliable sites in the training data, whose labels come
            from the publishing site. Above 50% the model says FAKE. It is not the chance that the
            claims are false, and a model far from the line can still be wrong.
          </p>

          {result.unavailable_models.length > 0 && (
            <p className="mt-4 text-sm muted">
              Not loaded: {result.unavailable_models.map((m) => MODEL_LABELS[m] ?? m).join(", ")}
            </p>
          )}

          <details className="card mt-6">
            <summary className="cursor-pointer font-semibold">Why can models disagree?</summary>
            <div className="mt-3 space-y-2 text-sm leading-relaxed">
              <p>
                The four TF-IDF models see the same word features, but they combine them
                differently. Logistic Regression and the linear SVM add up a weight per word; the
                SVM is trained to maximise the margin between the classes rather than the
                likelihood. Naive Bayes also adds up per-word weights, but assumes words are
                independent of each other. The Random Forest votes over 300 decision trees, each
                built from word thresholds, so it can react to combinations of words the linear
                models cannot.
              </p>
              <p>
                The BiLSTM and DistilBERT do not use these word features. They read the words in
                order: the BiLSTM the first 300 words, without punctuation, with word vectors it
                learned from the training articles alone; DistilBERT the first 256 tokens (word
                pieces), with punctuation, starting from a model pretrained on general English.
                Both ignore capital letters, and neither sees the rest of a long article.
              </p>
              <p>
                Articles near the 50% line, or unlike the training data (other topics, years or
                outlets), are where these differences show up. Agreement does not prove an
                article is true or false: every model learned from the same datasets and can
                share the same blind spots. See{" "}
                <Link to="/explainability" className="text-accent hover:underline">
                  Explainability
                </Link>{" "}
                for the words behind each model&apos;s verdict.
              </p>
            </div>
          </details>
        </div>
      )}
    </div>
  );
}

export default Compare;
