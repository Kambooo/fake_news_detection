import { useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { ChartCard } from "./charts";
import { useAxisProps } from "./chartUtils";
import { formatMetric } from "../format";
import { useChartTokens } from "../theme/ThemeContext";

const TEST_SETS = [
  ["combined", "Both test splits"],
  ["isot", "ISOT"],
  ["external", "External (WELFake)"],
];

const percent0 = (v) => `${Math.round(v * 100)}%`;

function formatP(p) {
  if (p < 0.0001) return "< 0.0001";
  if (p >= 0.9995) return "1";
  return p < 0.01 ? p.toFixed(4) : p.toFixed(3);
}

/** Accuracy difference in percentage points, with an explicit sign. */
function formatPoints(value) {
  const rounded = Math.abs(value * 100).toFixed(2);
  if (Number(rounded) === 0) return "0.00";
  return `${value > 0 ? "+" : "−"}${rounded}`;
}

/** McNemar row with the more accurate model first (difference >= 0). */
function orient(test) {
  const d = test.accuracy_difference;
  return test.b_only_correct > test.a_only_correct
    ? {
        ...test,
        first: test.b,
        second: test.a,
        firstOnly: test.b_only_correct,
        secondOnly: test.a_only_correct,
        difference: { estimate: -d.estimate, low: -d.high, high: -d.low },
      }
    : {
        ...test,
        first: test.a,
        second: test.b,
        firstOnly: test.a_only_correct,
        secondOnly: test.b_only_correct,
        difference: d,
      };
}

function ReliabilityTooltip({ active, payload }) {
  const tokens = useChartTokens();
  if (!active || !payload?.length) return null;
  const bin = payload[0].payload;
  return (
    <div
      className="rounded-lg border border-line px-3 py-2 text-sm shadow-lg"
      style={{ background: tokens.surface, color: tokens.ink }}
    >
      <p className="mb-1 font-semibold">
        P(FAKE) {percent0(bin.low)}–{percent0(bin.high)}
      </p>
      <p>
        <span className="font-medium tabular-nums">{formatMetric(bin.observed, 1)}</span>{" "}
        <span className="text-ink-2">actually FAKE</span>
      </p>
      <p>
        <span className="font-medium tabular-nums">{formatMetric(bin.predicted, 1)}</span>{" "}
        <span className="text-ink-2">mean predicted</span>
      </p>
      <p>
        <span className="font-medium tabular-nums">{bin.articles.toLocaleString()}</span>{" "}
        <span className="text-ink-2">articles</span>
      </p>
    </div>
  );
}

/**
 * Dot whose area grows with the number of articles in its bin, so the noisy
 * bins with few articles (the middle ones for confident models) look light.
 * Recharts clones it with its own props (cx, cy, payload, fill, stroke, ...),
 * so the colours come in under names Recharts does not set.
 */
function SizedDot({ cx, cy, payload, maxArticles, markerColor, ringColor }) {
  if (cx == null || cy == null) return null;
  const r = 2.5 + 4.5 * Math.sqrt(payload.articles / maxArticles);
  return <circle cx={cx} cy={cy} r={r} fill={markerColor} stroke={ringColor} strokeWidth={2} />;
}

/** One model's reliability diagram: dots on the dashed diagonal are perfectly calibrated. */
function ReliabilityChart({ label, calibration }) {
  const { tokens, axis, grid } = useAxisProps();
  const data = calibration.reliability
    .filter((bin) => bin.articles > 0)
    .map((bin) => ({
      low: bin.low,
      high: bin.high,
      articles: bin.articles,
      predicted: bin.mean_predicted,
      observed: bin.observed_fake,
    }));
  const maxArticles = Math.max(...data.map((bin) => bin.articles));

  return (
    <figure>
      <figcaption className="mb-1 flex items-baseline justify-between gap-2 text-sm">
        <span className="truncate font-semibold" title={label}>
          {label}
        </span>
        <span className="whitespace-nowrap tabular-nums muted">ECE {calibration.ece.toFixed(3)}</span>
      </figcaption>
      <ResponsiveContainer width="100%" height={190}>
        <LineChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
          <CartesianGrid {...grid} vertical />
          <XAxis
            {...axis}
            type="number"
            dataKey="predicted"
            domain={[0, 1]}
            ticks={[0, 0.5, 1]}
            tickFormatter={percent0}
          />
          <YAxis {...axis} type="number" domain={[0, 1]} ticks={[0, 0.5, 1]} tickFormatter={percent0} />
          <ReferenceLine
            segment={[
              { x: 0, y: 0 },
              { x: 1, y: 1 },
            ]}
            stroke={tokens.ink2}
            strokeWidth={1.5}
            strokeDasharray="6 4"
          />
          <Tooltip content={<ReliabilityTooltip />} cursor={{ stroke: tokens.axis }} />
          <Line
            dataKey="observed"
            name="Actually FAKE"
            stroke={tokens.accent}
            strokeWidth={2}
            dot={<SizedDot maxArticles={maxArticles} markerColor={tokens.accent} ringColor={tokens.surface} />}
            activeDot={{ r: 6, fill: tokens.accent, stroke: tokens.surface, strokeWidth: 2 }}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </figure>
  );
}

/**
 * Bootstrap/McNemar/calibration results from ml_models/significance.json
 * (python -m train.significance), for one test set at a time.
 */
function Significance({ data, labels }) {
  const [testSet, setTestSet] = useState("combined");

  if (!data) {
    return (
      <p className="notice">
        No significance results yet. Run <code>python -m train.significance</code> in{" "}
        <code>backend/</code>.
      </p>
    );
  }

  const label = (key) => labels[key] ?? key;
  const models = data.models;
  const tests = data.mcnemar.filter((t) => t.test_set === testSet).map(orient);
  const stats = data.test_sets[testSet];
  const confident = data.settings.calibration.confident_threshold;
  const changes = models
    .map((key) => data.subsets[key]?.[testSet])
    .filter((s) => s?.without_either?.accuracy != null)
    .map((s) => s.without_either.accuracy - s.all.accuracy);
  const removed = stats.articles - stats.kept.without_either;

  const reliabilityTable = {
    columns: [
      { key: "model", label: "Model" },
      { key: "bin", label: "P(FAKE) bin" },
      { key: "articles", label: "Articles", numeric: true, format: (v) => v.toLocaleString() },
      { key: "predicted", label: "Mean predicted", numeric: true, format: (v) => formatMetric(v, 1) },
      { key: "observed", label: "Actually FAKE", numeric: true, format: (v) => formatMetric(v, 1) },
    ],
    rows: models.flatMap((key) =>
      data.calibration[key][testSet].reliability
        .filter((bin) => bin.articles > 0)
        .map((bin) => ({
          model: label(key),
          bin: `${percent0(bin.low)}–${percent0(bin.high)}`,
          articles: bin.articles,
          predicted: bin.mean_predicted,
          observed: bin.observed_fake,
        })),
    ),
  };

  return (
    <div className="space-y-6">
      <p>
        A test set is one sample of articles, and another sample would give slightly different
        scores. The lines on the accuracy and F1 plots above are 95% bootstrap confidence
        intervals ({data.settings.bootstrap.resamples.toLocaleString()} resamples of the test
        articles). McNemar's test below asks whether two models differ by more than chance on
        the same articles; its p-values are Holm-corrected for all{" "}
        {data.settings.mcnemar.tests} comparisons.
      </p>

      <div
        role="group"
        aria-label="Test set"
        className="inline-flex flex-wrap gap-1 rounded-lg border border-line bg-surface p-1"
      >
        {TEST_SETS.map(([key, name]) => (
          <button
            key={key}
            type="button"
            onClick={() => setTestSet(key)}
            aria-pressed={testSet === key}
            className={`rounded-md px-3 py-1.5 text-sm font-medium transition ${
              testSet === key ? "bg-accent-fill text-white" : "text-ink hover:bg-surface-2"
            }`}
          >
            {name}
          </button>
        ))}
      </div>

      <section className="card overflow-x-auto p-0">
        <h3 className="px-4 pt-4 text-lg font-semibold">Is one model really better?</h3>
        <p className="px-4 pb-3 text-sm muted">
          McNemar's exact test on the {stats.articles.toLocaleString()} test articles: of the
          articles only one of the two models gets right, how many each one gets. The
          difference column is the accuracy gap with its 95% bootstrap interval.
        </p>
        <table className="w-full text-sm">
          <thead className="table-head">
            <tr>
              <th className="p-3 text-left">More accurate</th>
              <th className="p-3 text-left">Compared with</th>
              <th className="p-3 text-right">Only first right</th>
              <th className="p-3 text-right">Only second right</th>
              <th className="p-3 text-right">Accuracy difference (points)</th>
              <th className="p-3 text-right">p (Holm)</th>
              <th className="p-3 text-left">Result</th>
            </tr>
          </thead>
          <tbody>
            {tests.map((t) => (
              <tr key={`${t.a}-${t.b}`} className="border-t border-line">
                <td className="p-3 font-semibold">{label(t.first)}</td>
                <td className="p-3">{label(t.second)}</td>
                <td className="p-3 text-right tabular-nums">{t.firstOnly.toLocaleString()}</td>
                <td className="p-3 text-right tabular-nums">{t.secondOnly.toLocaleString()}</td>
                <td className="whitespace-nowrap p-3 text-right tabular-nums">
                  {formatPoints(t.difference.estimate)}{" "}
                  <span className="muted">
                    ({formatPoints(t.difference.low)} to {formatPoints(t.difference.high)})
                  </span>
                </td>
                <td className="p-3 text-right tabular-nums">{formatP(t.p_holm)}</td>
                <td className={`p-3 ${t.significant ? "font-medium" : "muted"}`}>
                  {t.significant ? "Significant" : "Not significant"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <ChartCard
        level={3}
        title="Are the probabilities calibrated?"
        subtitle="Each dot is a bin of articles with similar predicted P(FAKE) (x), placed at the share of them that is FAKE (y); larger dots hold more articles, and small ones are noisy. On the dashed diagonal, a predicted 80% means 80% are FAKE. ECE: expected calibration error, the average gap weighted by bin size (0 = perfect)."
        table={reliabilityTable}
      >
        <div className="grid gap-x-6 gap-y-4 sm:grid-cols-2 lg:grid-cols-3">
          {models.map((key) => (
            <ReliabilityChart key={key} label={label(key)} calibration={data.calibration[key][testSet]} />
          ))}
        </div>
      </ChartCard>

      <section className="card overflow-x-auto p-0">
        <h3 className="px-4 pt-4 text-lg font-semibold">Confident mistakes</h3>
        <p className="px-4 pb-3 text-sm muted">
          Errors made with a confidence of {confident * 100}% or more. A high confidence is not
          a guarantee: these articles are misclassified anyway.
        </p>
        <table className="w-full text-sm">
          <thead className="table-head">
            <tr>
              <th className="p-3 text-left">Model</th>
              <th className="p-3 text-right">Errors</th>
              <th className="p-3 text-right">At ≥ {confident * 100}% confidence</th>
              <th className="p-3 text-right">Share of errors</th>
              <th className="p-3 text-right">Accuracy when ≥ {confident * 100}% confident</th>
              <th className="p-3 text-right">ECE</th>
            </tr>
          </thead>
          <tbody>
            {models.map((key) => {
              const c = data.calibration[key][testSet];
              return (
                <tr key={key} className="border-t border-line">
                  <td className="p-3 font-semibold">{label(key)}</td>
                  <td className="p-3 text-right tabular-nums">{c.errors.toLocaleString()}</td>
                  <td className="p-3 text-right tabular-nums">{c.confident_errors.toLocaleString()}</td>
                  <td className="p-3 text-right tabular-nums">{formatMetric(c.share_of_errors, 0)}</td>
                  <td className="p-3 text-right tabular-nums">
                    {formatMetric(c.accuracy_when_confident, 1)}{" "}
                    <span className="muted">
                      of {c.confident_predictions.toLocaleString()}
                    </span>
                  </td>
                  <td className="p-3 text-right tabular-nums">{c.ece.toFixed(3)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>

      {changes.length > 0 && (
        <p className="text-sm muted">
          {removed.toLocaleString()} of the {stats.articles.toLocaleString()} test articles have a
          near-duplicate (TF-IDF cosine ≥ 0.9) or the same title among the training articles.
          Without them, accuracy changes by {formatPoints(Math.min(...changes))} to{" "}
          {formatPoints(Math.max(...changes))} points.
        </p>
      )}
    </div>
  );
}

export default Significance;
