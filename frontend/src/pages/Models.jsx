import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import API from "../api";
import CrossDataset from "../components/CrossDataset";
import ScoreDotPlot from "../components/ScoreDotPlot";
import Significance from "../components/Significance";
import { SkeletonCard } from "../components/Skeleton";
import TruthEval from "../components/TruthEval";
import { apiErrorMessage, formatMetric, formatSeconds, MODEL_LABELS, NEURAL_MODELS } from "../format";

const TEST_SET_LABELS = { isot: "ISOT", external: "external" };

/** 95% confidence interval under a score in the summary table. */
function IntervalNote({ interval }) {
  if (!interval) return null;
  return (
    // relative: keeps the absolutely positioned sr-only text inside the table's
    // scroll container (otherwise it widens the page on phones)
    <div className="relative whitespace-nowrap text-xs muted">
      <span className="sr-only">95% confidence interval </span>
      {(interval.low * 100).toFixed(1)}–{(interval.high * 100).toFixed(1)}
    </div>
  );
}

function ConfusionMatrix({ matrix }) {
  // rows = true [REAL, FAKE], columns = predicted [REAL, FAKE]
  const [[tn, fp], [fn, tp]] = matrix;
  const cell = (value, correct, label) => (
    <div
      className={`p-3 rounded text-center ${correct ? "bg-green-100 text-green-900 dark:bg-green-950/50 dark:text-green-200" : "bg-red-100 text-red-900 dark:bg-red-950/50 dark:text-red-200"}`}
      title={label}
    >
      <div className="text-xl font-bold">{value.toLocaleString()}</div>
      <div className="text-xs">{label}</div>
    </div>
  );

  return (
    <div className="grid grid-cols-[auto_1fr_1fr] gap-2 items-center text-sm">
      <div />
      <div className="text-center muted">Pred. REAL</div>
      <div className="text-center muted">Pred. FAKE</div>

      <div className="pr-2 muted">True REAL</div>
      {cell(tn, true, "true negative")}
      {cell(fp, false, "false positive")}

      <div className="pr-2 muted">True FAKE</div>
      {cell(fn, false, "false negative")}
      {cell(tp, true, "true positive")}
    </div>
  );
}

/** Times start at zero, so bars are honest here (unlike the zoomed score plots). */
function SpeedBars({ title, rows, format }) {
  const max = Math.max(...rows.map((r) => r.value ?? 0));
  return (
    <figure>
      <figcaption className="mb-2 flex items-baseline justify-between">
        <span className="font-semibold">{title}</span>
        <span className="text-xs muted">lower is faster</span>
      </figcaption>
      <ul className="space-y-1.5">
        {rows.map((row) => (
          <li key={row.key} className="grid grid-cols-[minmax(0,9rem)_1fr_5rem] items-center gap-3 text-sm">
            <span className="truncate muted" title={row.label}>
              {row.label}
            </span>
            <span className="h-3 rounded-r bg-surface-2">
              <span
                className="block h-3 rounded-r bg-accent"
                style={{ width: `${max ? ((row.value ?? 0) / max) * 100 : 0}%` }}
              />
            </span>
            <span className="text-right tabular-nums">{row.value == null ? "–" : format(row.value)}</span>
          </li>
        ))}
      </ul>
    </figure>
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
    return (
      <div className="page">
        <h1 className="page-title">Model performance</h1>
        <p className="notice">{error}</p>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="page">
        <h1 className="page-title">Model performance</h1>
        <SkeletonCard lines={6} className="mt-6" />
      </div>
    );
  }

  const trained = data.models.filter((m) => m.metrics);
  const dataset = data.dataset;
  const sample = trained[0]?.metrics;
  const testSets = Object.entries(sample?.by_test_set ?? {});
  const intervals = data.significance?.intervals ?? {};
  // pickInterval(intervals of one model) -> { low, high } from significance.json
  const rowsFor = (pick, pickInterval) =>
    trained.map(({ key, metrics }) => {
      const interval = pickInterval?.(intervals[key]);
      return {
        key,
        label: metrics.display_name ?? MODEL_LABELS[key] ?? key,
        value: pick(metrics),
        low: interval?.low,
        high: interval?.high,
      };
    });
  const labels = Object.fromEntries(
    data.models.map(({ key, metrics }) => [key, metrics?.display_name ?? MODEL_LABELS[key] ?? key]),
  );
  const percent = (v) => formatMetric(v, 1);
  const gpuModels = trained.filter((m) => m.metrics.device && m.metrics.device !== "CPU");
  const best = trained.length
    ? trained.reduce((a, b) => (b.metrics.f1 > a.metrics.f1 ? b : a)).key
    : null;

  return (
    <div className="page">
      <h1 className="page-title">Model performance</h1>

      {!data.metrics_available ? (
        <p className="notice">
          No evaluation results found. Train the models with{" "}
          <code>python -m train.train_all</code> to generate{" "}
          <code>ml_models/metrics.json</code>.
        </p>
      ) : (
        <>
          <p className="page-subtitle">
            Trained on {sample?.training_data.join(" + ")}. Measured on{" "}
            {sample?.test_size.toLocaleString()} held-out test articles
            {testSets.length > 1 &&
              ` (${testSets.map(([name, t]) => `${t.size.toLocaleString()} ${TEST_SET_LABELS[name]}`).join(" + ")})`}
            , a {dataset.test_size * 100}% stratified split of each dataset (seed{" "}
            {dataset.random_state}). FAKE is the positive class for precision,
            recall and F1.
            {data.significance &&
              " The small ranges under accuracy and F1 are 95% confidence intervals."}
          </p>

          <div className="card mb-8 overflow-x-auto p-0">
            <table className="w-full text-sm">
              <thead className="table-head">
                <tr>
                  <th className="px-2.5 py-3 text-left">Model</th>
                  <th className="px-2.5 py-3">Accuracy</th>
                  <th className="px-2.5 py-3">Precision</th>
                  <th className="px-2.5 py-3">Recall</th>
                  <th className="px-2.5 py-3">F1 Score</th>
                  {testSets.length > 1 &&
                    testSets.map(([name]) => (
                      <th key={name} className="px-2.5 py-3">F1 {TEST_SET_LABELS[name]}</th>
                    ))}
                  <th className="px-2.5 py-3">ROC-AUC</th>
                  <th className="px-2.5 py-3" title="Mean squared error of the FAKE probability; lower means better-calibrated confidence">Brier score</th>
                  <th className="px-2.5 py-3">Training time</th>
                  <th className="px-2.5 py-3" title="Average over the whole test set, predicted in one batch">Inference / article</th>
                  <th className="px-2.5 py-3">Status</th>
                </tr>
              </thead>
              <tbody>
                {data.models.map(({ key, loaded, load_error, metrics }) => (
                  <tr key={key} className="border-t border-line hover:bg-surface-2">
                    <td className="px-2.5 py-3 font-semibold">
                      {metrics?.display_name ?? MODEL_LABELS[key] ?? key}
                      {key === best && (
                        <span className="ml-2 whitespace-nowrap rounded bg-accent/15 px-2 py-0.5 text-xs text-accent">
                          best F1
                        </span>
                      )}
                    </td>
                    {metrics ? (
                      <>
                        <td className="px-2.5 py-3 text-center">
                          {formatMetric(metrics.accuracy)}
                          <IntervalNote interval={intervals[key]?.combined?.accuracy} />
                        </td>
                        <td className="px-2.5 py-3 text-center">{formatMetric(metrics.precision)}</td>
                        <td className="px-2.5 py-3 text-center">{formatMetric(metrics.recall)}</td>
                        <td className="px-2.5 py-3 text-center">
                          {formatMetric(metrics.f1)}
                          <IntervalNote interval={intervals[key]?.combined?.f1} />
                        </td>
                        {testSets.length > 1 &&
                          testSets.map(([name]) => (
                            <td key={name} className="px-2.5 py-3 text-center muted">
                              {formatMetric(metrics.by_test_set?.[name]?.f1)}
                            </td>
                          ))}
                        <td className="px-2.5 py-3 text-center">{metrics.roc_auc.toFixed(4)}</td>
                        <td className="px-2.5 py-3 text-center">{metrics.brier?.toFixed(4) ?? "–"}</td>
                        <td className="whitespace-nowrap px-2.5 py-3 text-center">{formatSeconds(metrics.training_seconds)}</td>
                        <td className="whitespace-nowrap px-2.5 py-3 text-center">
                          {metrics.inference_ms_per_article.toFixed(3)} ms
                        </td>
                      </>
                    ) : (
                      <td colSpan={8 + (testSets.length > 1 ? testSets.length : 0)} className="px-2.5 py-3 text-center muted">
                        No evaluation results for this model
                      </td>
                    )}
                    <td className="px-2.5 py-3 text-center">
                      {loaded ? (
                        <span className="text-green-700 dark:text-green-400">loaded</span>
                      ) : (
                        <span className="text-red-700 dark:text-red-400" title={load_error ?? ""}>
                          {NEURAL_MODELS.includes(key) ? "not installed" : "not loaded"}
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <h2 className="mb-1 text-2xl font-bold">Comparison</h2>
          <p className="mb-4 text-sm muted">
            Same test articles for every model. The score axes are zoomed in to the range shown
            under each plot, so small gaps look wider than they would on a 0–100% scale.
            {data.significance &&
              " On the accuracy and F1 plots, the lines through the dots are 95% confidence intervals; most are narrower than the dots (the table above lists them)."}
          </p>
          <div className="mb-8 grid gap-6 md:grid-cols-2">
            <div className="card space-y-6">
              <ScoreDotPlot
                title="Accuracy"
                rows={rowsFor((m) => m.accuracy, (i) => i?.combined?.accuracy)}
                format={percent}
              />
              <ScoreDotPlot
                title="F1 score (FAKE)"
                rows={rowsFor((m) => m.f1, (i) => i?.combined?.f1)}
                format={percent}
              />
            </div>
            <div className="card space-y-6">
              <ScoreDotPlot
                title="ROC-AUC"
                rows={rowsFor((m) => m.roc_auc)}
                format={(v) => v.toFixed(3)}
              />
              <ScoreDotPlot
                title="Brier score (calibration)"
                rows={rowsFor((m) => m.brier)}
                format={(v) => v.toFixed(3)}
                lowerIsBetter
                domain={[0, Math.ceil((Math.max(...trained.map((m) => m.metrics.brier ?? 0)) + 0.005) * 20) / 20]}
              />
            </div>
            {testSets.length > 1 &&
              testSets.map(([name]) => (
                <div key={name} className="card">
                  <ScoreDotPlot
                    title={`F1 on the ${TEST_SET_LABELS[name]} test split`}
                    rows={rowsFor((m) => m.by_test_set?.[name]?.f1, (i) => i?.[name]?.f1)}
                    format={percent}
                  />
                </div>
              ))}
            <div className="card space-y-6">
              <SpeedBars
                title="Training time"
                rows={rowsFor((m) => m.training_seconds)}
                format={formatSeconds}
              />
              <SpeedBars
                title="Inference per article (batch)"
                rows={rowsFor((m) => m.inference_ms_per_article)}
                format={(v) => `${v.toFixed(3)} ms`}
              />
              {gpuModels.length > 0 && (
                <p className="text-xs muted">
                  {gpuModels.map((m) => m.metrics.display_name).join(", ")}: trained and timed on a
                  GPU ({gpuModels[0].metrics.device}); the TF-IDF models on the CPU. Times are not
                  directly comparable.
                </p>
              )}
            </div>
          </div>

          <h2 className="mb-4 text-2xl font-bold">How certain are these numbers?</h2>
          <div className="mb-8">
            <Significance data={data.significance} labels={labels} />
          </div>

          <h2 className="text-2xl font-bold mb-4">Confusion matrices</h2>
          <div className="grid gap-6 mb-8 md:grid-cols-2 xl:grid-cols-3">
            {trained.map(({ key, metrics }) => (
              <div key={key} className="card">
                <h3 className="font-semibold mb-4">{metrics.display_name}</h3>
                <ConfusionMatrix matrix={metrics.confusion_matrix} />
                <p className="mt-3 text-xs muted">
                  Trained {new Date(metrics.trained_at).toLocaleString()} ·{" "}
                  {metrics.sklearn_version
                    ? `scikit-learn ${metrics.sklearn_version}`
                    : `${key === "distilbert" ? "fine-tuned" : "trained"} on ${metrics.device}`}
                </p>
              </div>
            ))}
          </div>

          <h2 className="text-2xl font-bold mb-4">Generalisation to other sources</h2>
          <div className="mb-8">
            <CrossDataset
              data={data.cross_dataset}
              servedSetup={sample?.training_data.length > 1 ? "B" : "A"}
            />
          </div>

          <h2 className="text-2xl font-bold mb-4">Statements rated by fact-checkers</h2>
          <div className="mb-8">
            <TruthEval data={data.truth_eval} labels={labels} />
          </div>

          <h2 className="text-2xl font-bold mb-4">Datasets</h2>
          <div className="grid gap-6 md:grid-cols-2">
            {[
              ["ISOT (Fake.csv + True.csv)", dataset.isot],
              ["External: WELFake articles not in ISOT", dataset.external],
            ]
              .filter(([, stats]) => stats)
              .map(([title, stats]) => (
                <div key={title} className="card">
                  <h3 className="mb-4 font-semibold">{title}</h3>
                  <dl className="grid grid-cols-2 gap-4">
                    {[
                      ["Raw articles", stats.raw_articles],
                      ["Empty after cleaning", stats.empty_dropped ?? stats.raw_articles - stats.after_empty_removed],
                      ["Overlap with ISOT removed", stats.isot_overlap_removed],
                      ["Duplicates removed", stats.duplicates_dropped],
                      ["Unique articles", stats.unique_articles],
                      ["Fake / real", `${stats.fake_articles.toLocaleString()} / ${stats.real_articles.toLocaleString()}`],
                    ]
                      .filter(([, value]) => value !== undefined)
                      .map(([label, value]) => (
                        <div key={label}>
                          <dt className="text-sm muted">{label}</dt>
                          <dd className="text-xl font-semibold">
                            {typeof value === "number" ? value.toLocaleString() : value}
                          </dd>
                        </div>
                      ))}
                  </dl>
                </div>
              ))}
          </div>
          <p className="mt-3 text-xs muted">
            Datelines and source boilerplate (image credits, share buttons,
            “Via:” attributions, tweet embeds, author footers, outlet names such
            as “Reuters”) are removed before training, so models cannot classify
            by publisher formatting. See{" "}
            <Link to="/about" className="text-accent hover:underline">
              About &amp; methodology
            </Link>
            .
          </p>
        </>
      )}
    </div>
  );
}

export default Models;
