import { useEffect, useState } from "react";

import API from "../api";
import Explanation from "../components/Explanation";
import HighlightedText from "../components/HighlightedText";
import ModelSelect from "../components/ModelSelect";
import { SkeletonCard } from "../components/Skeleton";
import TermList from "../components/TermList";
import TextProfileNotice from "../components/TextProfileNotice";
import Verdict from "../components/Verdict";
import {
  apiErrorMessage,
  formatMs,
  formatProbability,
  MODEL_LABELS,
  NEURAL_MODELS,
  STYLE_SCORE_LABEL,
} from "../format";

const TOP_TERMS = 15;

const METHOD_TEXT = {
  logistic:
    "Logistic Regression learns one weight per term. Positive weights raise the probability of FAKE, negative ones the probability of REAL.",
  svm:
    "The linear SVM also learns one weight per term (averaged over its 5 calibration models). Its weights are tuned to separate the classes by the widest margin.",
  naive_bayes:
    "For Naive Bayes the weight of a term is the difference between how strongly it is associated with FAKE and with REAL articles in training (log weights, averaged over 5 calibration models).",
  random_forest:
    "The Random Forest has no per-term direction. Importance measures how much a term helped the 300 trees split the training articles, towards either label.",
};

function ArticleExplainer() {
  const [text, setText] = useState("");
  const [model, setModel] = useState("logistic");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const explain = async () => {
    if (!text.trim()) return;
    setLoading(true);
    setError("");
    try {
      const response = await API.post("/explain", { text, model, top_n: 10 });
      setResult({ ...response.data, text });
    } catch (err) {
      setResult(null);
      setError(apiErrorMessage(err, "Could not explain the article. Is the backend running?"));
    } finally {
      setLoading(false);
    }
  };

  return (
    <section className="card">
      <h2 className="text-xl font-semibold">Explain an article</h2>
      <p className="mb-4 text-sm muted">
        See which words drove one model&apos;s verdict. Explanations are not saved to history.
      </p>

      <ModelSelect id="explain-model" value={model} onChange={setModel} />
      <textarea
        className="field mt-4 h-48 w-full p-4"
        placeholder="Paste a news article here..."
        aria-label="Article text"
        value={text}
        onChange={(e) => setText(e.target.value)}
      />
      <button className="btn-primary mt-4 w-full" onClick={explain} disabled={loading}>
        {loading ? "Explaining…" : "Explain"}
      </button>
      {error && <p className="notice mt-4 whitespace-pre-line">{error}</p>}

      {result && (
        <div className={`mt-6 transition-opacity ${loading ? "opacity-60" : ""}`}>
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
            <span className="text-sm muted">{MODEL_LABELS[result.model] ?? result.model} says</span>
            <Verdict value={result.prediction} size="lg" />
            <span className="text-sm">
              {STYLE_SCORE_LABEL}{" "}
              <strong className="tabular-nums">{formatProbability(result.fake_probability)}</strong>
            </span>
            <span className="text-sm muted">{formatMs(result.processing_ms)}</span>
          </div>

          <TextProfileNotice profile={result.text_profile} className="mt-4" />

          <Explanation
            explanation={result.explanation}
            model={result.model}
            title="Words behind this verdict"
          />

          {result.explanation?.terms.length > 0 && (
            <div className="mt-6">
              <h3 className="mb-1 font-semibold">In the article</h3>
              <p className="mb-2 text-xs muted">
                {result.explanation.directional ? (
                  <>
                    <span className="rounded bg-fake/25 px-1 text-ink underline decoration-fake decoration-2">
                      solid underline
                    </span>{" "}
                    = towards FAKE,{" "}
                    <span className="rounded bg-real/20 px-1 text-ink underline decoration-real decoration-dotted decoration-2">
                      dotted underline
                    </span>{" "}
                    = towards REAL. Stopwords were removed before classification, so they are never marked.
                  </>
                ) : (
                  "Highlighted words are among the most influential terms (no direction)."
                )}
              </p>
              <HighlightedText
                text={result.text}
                terms={result.explanation.terms}
                directional={result.explanation.directional}
              />
            </div>
          )}
        </div>
      )}
    </section>
  );
}

function GlobalFeatures() {
  const [model, setModel] = useState("logistic");
  const [response, setResponse] = useState(null); // { model, data } | { model, error }

  useEffect(() => {
    API.get(`/models/${model}/features`, { params: { top_n: TOP_TERMS } })
      .then((r) => setResponse({ model, data: r.data }))
      .catch((err) =>
        setResponse({ model, error: apiErrorMessage(err, "Could not load the model's terms.") }),
      );
  }, [model]);

  const current = response?.model === model ? response : null;
  const data = current?.data;

  return (
    <section className="card">
      <h2 className="text-xl font-semibold">What each model learned overall</h2>
      <p className="mb-4 text-sm muted">
        The {TOP_TERMS} terms each model weights most heavily, for any article. Weights are on
        different scales for different models, so compare the order of terms, not the numbers.
      </p>

      <ModelSelect id="global-model" value={model} onChange={setModel} exclude={NEURAL_MODELS} />
      <p className="mt-2 text-xs muted">
        The BiLSTM and DistilBERT have no fixed weight per word (a word&apos;s effect depends on its
        context), so they are explained per article only.
      </p>
      <p className="mt-3 text-sm">{METHOD_TEXT[model]}</p>

      {current?.error ? (
        <p className="notice mt-4">{current.error}</p>
      ) : !data ? (
        <SkeletonCard className="mt-4 border-0 p-0 shadow-none" lines={8} />
      ) : data.directional ? (
        <div className="mt-6 grid gap-6 md:grid-cols-2">
          <TermList title="Strongest FAKE signals" terms={data.fake_terms} barClass="bg-fake" showValues />
          <TermList title="Strongest REAL signals" terms={data.real_terms} barClass="bg-real" showValues />
        </div>
      ) : (
        <div className="mt-6 max-w-xl">
          <TermList title="Most important terms" terms={data.terms} barClass="bg-ink-2" showValues digits={4} />
        </div>
      )}
    </section>
  );
}

function Explainability() {
  return (
    <div className="page">
      <h1 className="page-title">Explainability</h1>
      <p className="page-subtitle">
        How the models reach their verdicts: the words that push one article towards FAKE or
        REAL, and the words each model relies on in general.
      </p>

      <p className="notice mb-6">
        These are statistical patterns learned from the training datasets (mostly US political
        news from the mid-2010s). A highlighted word does not show that an article is false or true: it
        only shows what the model associates with each label. This is not a fact check.
      </p>

      <div className="space-y-6">
        <ArticleExplainer />
        <GlobalFeatures />
      </div>
    </div>
  );
}

export default Explainability;
