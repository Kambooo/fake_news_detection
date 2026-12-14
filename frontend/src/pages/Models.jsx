import { useEffect, useState } from "react";
import API from "../api";
import { apiErrorMessage, formatMetric, MODEL_LABELS } from "../format";

function ConfusionMatrix({ matrix }) {
  // rows = true [REAL, FAKE], columns = predicted [REAL, FAKE]
  const [[tn, fp], [fn, tp]] = matrix;
  const cell = (value, correct, label) => (
    <div
      className={`p-3 rounded text-center ${correct ? "bg-green-100 text-green-900" : "bg-red-100 text-red-900"}`}
      title={label}
    >
      <div className="text-xl font-bold">{value.toLocaleString()}</div>
      <div className="text-xs">{label}</div>
    </div>
  );

  return (
    <div className="grid grid-cols-[auto_1fr_1fr] gap-2 items-center text-sm">
      <div />
      <div className="text-center text-gray-500">Pred. REAL</div>
      <div className="text-center text-gray-500">Pred. FAKE</div>

      <div className="text-gray-500 pr-2">True REAL</div>
      {cell(tn, true, "true negative")}
      {cell(fp, false, "false positive")}

      <div className="text-gray-500 pr-2">True FAKE</div>
      {cell(fn, false, "false negative")}
      {cell(tp, true, "true positive")}
    </div>
  );
}

function Models() {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    API.get("/models")
      .then((response) => setData(response.data))
      .catch((err) => {
        console.error(err);
        setError(apiErrorMessage(err, "Could not load model metrics. Is the backend running?"));
      });
  }, []);

  if (error) {
    return <div className="p-8 text-red-700">{error}</div>;
  }

  if (!data) {
    return <div className="p-8">Loading...</div>;
  }

  const trained = data.models.filter((m) => m.metrics);
  const dataset = data.dataset;
  const best = trained.length
    ? trained.reduce((a, b) => (b.metrics.f1 > a.metrics.f1 ? b : a)).key
    : null;

  return (
    <div className="p-8 max-w-7xl mx-auto">
      <h1 className="text-4xl font-bold mb-2">Model Evaluation</h1>

      {!data.metrics_available ? (
        <p className="text-gray-700 bg-amber-50 border border-amber-200 rounded-lg p-4">
          No evaluation results found. Train the models with{" "}
          <code>python -m train.train_all</code> to generate{" "}
          <code>ml_models/metrics.json</code>.
        </p>
      ) : (
        <>
          <p className="text-gray-600 mb-8">
            Measured on a held-out test set of{" "}
            {trained[0]?.metrics.test_size.toLocaleString()} articles (
            {dataset.test_size * 100}% stratified split, seed{" "}
            {dataset.random_state}). FAKE is the positive class for
            precision, recall and F1.
          </p>

          <div className="bg-white rounded-xl shadow overflow-x-auto mb-8">
            <table className="w-full">
              <thead className="bg-slate-800 text-white">
                <tr>
                  <th className="p-4 text-left">Model</th>
                  <th className="p-4">Accuracy</th>
                  <th className="p-4">Precision</th>
                  <th className="p-4">Recall</th>
                  <th className="p-4">F1 Score</th>
                  <th className="p-4">ROC-AUC</th>
                  <th className="p-4">Training time</th>
                  <th className="p-4" title="Average over the whole test set, predicted in one batch">Inference / article</th>
                  <th className="p-4">Status</th>
                </tr>
              </thead>
              <tbody>
                {data.models.map(({ key, loaded, load_error, metrics }) => (
                  <tr key={key} className="border-b hover:bg-slate-50">
                    <td className="p-4 font-semibold">
                      {metrics?.display_name ?? MODEL_LABELS[key] ?? key}
                      {key === best && (
                        <span className="ml-2 text-xs bg-blue-100 text-blue-800 px-2 py-0.5 rounded">
                          best F1
                        </span>
                      )}
                    </td>
                    {metrics ? (
                      <>
                        <td className="p-4 text-center">{formatMetric(metrics.accuracy)}</td>
                        <td className="p-4 text-center">{formatMetric(metrics.precision)}</td>
                        <td className="p-4 text-center">{formatMetric(metrics.recall)}</td>
                        <td className="p-4 text-center">{formatMetric(metrics.f1)}</td>
                        <td className="p-4 text-center">{metrics.roc_auc.toFixed(4)}</td>
                        <td className="p-4 text-center">{metrics.training_seconds.toFixed(1)} s</td>
                        <td className="p-4 text-center">
                          {metrics.inference_ms_per_article.toFixed(3)} ms
                        </td>
                      </>
                    ) : (
                      <td colSpan={7} className="p-4 text-center text-gray-500">
                        No evaluation results for this model
                      </td>
                    )}
                    <td className="p-4 text-center">
                      {loaded ? (
                        <span className="text-green-700">loaded</span>
                      ) : (
                        <span className="text-red-700" title={load_error ?? ""}>
                          not loaded
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <h2 className="text-2xl font-bold mb-4">Confusion matrices</h2>
          <div className="grid md:grid-cols-3 gap-6 mb-8">
            {trained.map(({ key, metrics }) => (
              <div key={key} className="bg-white rounded-xl shadow p-6">
                <h3 className="font-semibold mb-4">{metrics.display_name}</h3>
                <ConfusionMatrix matrix={metrics.confusion_matrix} />
                <p className="text-xs text-gray-500 mt-3">
                  Trained {new Date(metrics.trained_at).toLocaleString()} ·
                  scikit-learn {metrics.sklearn_version}
                </p>
              </div>
            ))}
          </div>

          <h2 className="text-2xl font-bold mb-4">Dataset</h2>
          <div className="bg-white rounded-xl shadow p-6 grid sm:grid-cols-2 md:grid-cols-4 gap-4">
            {[
              ["Raw articles", dataset.raw_articles],
              ["Empty after cleaning", dataset.empty_dropped],
              ["Duplicates removed", dataset.duplicates_dropped],
              ["Conflicting labels removed", dataset.conflicting_dropped],
              ["Unique articles", dataset.unique_articles],
              ["Fake", dataset.fake_articles],
              ["Real", dataset.real_articles],
              ["Train / test", trained[0] ? `${trained[0].metrics.train_size.toLocaleString()} / ${trained[0].metrics.test_size.toLocaleString()}` : "–"],
            ].map(([label, value]) => (
              <div key={label}>
                <div className="text-sm text-gray-500">{label}</div>
                <div className="text-xl font-semibold">
                  {typeof value === "number" ? value.toLocaleString() : value}
                </div>
              </div>
            ))}
          </div>
          <p className="text-xs text-gray-500 mt-3">
            The leading “CITY (Reuters) –” tag is removed from every article
            before training, so models cannot classify by source tag.
          </p>
        </>
      )}
    </div>
  );
}

export default Models;
