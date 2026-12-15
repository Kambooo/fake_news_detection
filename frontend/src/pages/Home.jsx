import { useState } from "react";
import { Link } from "react-router-dom";

import API from "../api";
import Explanation from "../components/Explanation";
import ModelSelect from "../components/ModelSelect";
import Verdict from "../components/Verdict";
import { apiErrorMessage, formatMs, formatProbability, MODEL_LABELS } from "../format";

function Home() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [model, setModel] = useState("logistic");
  const [error, setError] = useState("");

  const analyzeNews = async () => {
    if (!text.trim()) return;

    setLoading(true);
    setError("");

    try {
      const response = await API.post("/predict", { text, model });
      setResult(response.data);
    } catch (err) {
      console.error(err);
      setResult(null);
      setError(apiErrorMessage(err, "Prediction failed. Is the backend running?"));
    } finally {
      setLoading(false);
    }
  };

  const isFake = result?.prediction === "FAKE";

  return (
    <div className="page max-w-4xl">
      <h1 className="page-title">Analyze an article</h1>
      <p className="page-subtitle">
        Paste a news article and pick a model. The result is a statistical
        estimate based on writing patterns, not a fact-check.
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
        <div className="card mt-6">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div>
              <p className="text-sm muted">
                {MODEL_LABELS[result.model] ?? result.model} says
              </p>
              <div className="mt-2">
                <Verdict value={result.prediction} size="lg" />
              </div>
            </div>
            <div className="text-right">
              <p className="text-sm muted">Confidence</p>
              <p className="text-3xl font-semibold tabular-nums">
                {formatProbability(result.confidence)}
              </p>
            </div>
          </div>

          <div className="mt-4 h-3 w-full rounded-full bg-surface-2">
            <div
              className={`h-3 rounded-full ${isFake ? "bg-fake" : "bg-real"}`}
              style={{ width: `${result.confidence * 100}%` }}
            />
          </div>

          <p className="mt-3 text-sm muted">
            Confidence is how strongly the wording resembles {isFake ? "FAKE" : "REAL"}{" "}
            articles in the training data, whose labels come from the publishing site. It is
            not the chance that the claims are {isFake ? "false" : "true"}.
          </p>

          <p className="mt-3 text-xs muted">
            Saved to <Link to="/history" className="text-accent hover:underline">history</Link> ·
            processed in {formatMs(result.processing_ms)} ·{" "}
            <Link to="/compare" className="text-accent hover:underline">compare all models</Link>
          </p>

          <Explanation explanation={result.explanation} />
        </div>
      )}
    </div>
  );
}

export default Home;
