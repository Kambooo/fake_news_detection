import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import API from "../api";
import { ChartCard, ChartTooltip, StatTile } from "../components/charts";
import DateModelFilters from "../components/DateModelFilters";
import { useAxisProps, verdictBars, verdictSeries } from "../components/chartUtils";
import ScoreDotPlot from "../components/ScoreDotPlot";
import { SkeletonCard, SkeletonTiles } from "../components/Skeleton";
import Verdict from "../components/Verdict";
import { isoDaysAgo, rangeParams } from "../dateRange";
import {
  apiErrorMessage,
  byModelOrder,
  formatMetric,
  formatProbability,
  MODEL_LABELS,
  STYLE_SCORE_LABEL,
  styleProbability,
} from "../format";
import { useToast } from "../toast/ToastContext";

/** Two-part share as one 100% bar: clearer than a pie for FAKE vs REAL. */
function ShareBar({ fake, real }) {
  const total = fake + real;
  const fakePct = total ? (fake / total) * 100 : 0;
  const realPct = total ? 100 - fakePct : 0;

  return (
    <div>
      <div className="flex h-6 w-full gap-0.5 overflow-hidden rounded-md bg-surface-2">
        {realPct > 0 && <div className="h-full bg-real" style={{ width: `${realPct}%` }} />}
        {fakePct > 0 && <div className="h-full bg-fake" style={{ width: `${fakePct}%` }} />}
      </div>
      <div className="mt-3 flex justify-between text-sm">
        <span className="flex items-center gap-2">
          <span className="h-3 w-3 rounded-sm bg-real" aria-hidden="true" />
          REAL <strong className="tabular-nums">{real.toLocaleString()}</strong>
          <span className="muted">({realPct.toFixed(1)}%)</span>
        </span>
        <span className="flex items-center gap-2">
          <span className="h-3 w-3 rounded-sm bg-fake" aria-hidden="true" />
          FAKE <strong className="tabular-nums">{fake.toLocaleString()}</strong>
          <span className="muted">({fakePct.toFixed(1)}%)</span>
        </span>
      </div>
    </div>
  );
}

// Saved-prediction figures follow the date and model filters; /models holds the
// test-set evaluation, which does not depend on them.
function load(params) {
  return Promise.all([
    API.get("/analytics", { params }),
    API.get("/history", { params: { ...params, page_size: 5 } }),
    API.get("/models"),
  ]).then(([analytics, history, models]) => ({
    summary: analytics.data.summary,
    recent: history.data.items,
    perModel: analytics.data.per_model
      .map((m) => ({ ...m, label: MODEL_LABELS[m.model] ?? m.model ?? "unknown" }))
      .sort(byModelOrder()),
    models: models.data.models,
    updatedAt: new Date(),
  }));
}

function Dashboard() {
  const toast = useToast();
  const { axis, grid, cursor, tokens } = useAxisProps();
  const [preset, setPreset] = useState("all");
  const [customStart, setCustomStart] = useState(isoDaysAgo(29));
  const [customEnd, setCustomEnd] = useState(isoDaysAgo(0));
  const [model, setModel] = useState("");
  const [response, setResponse] = useState(null); // { key, data } | { key, error }
  const [refreshing, setRefreshing] = useState(false);

  const params = useMemo(() => {
    const p = rangeParams(preset, customStart, customEnd);
    if (model) p.model = model;
    return p;
  }, [preset, customStart, customEnd, model]);
  const key = JSON.stringify(params);

  // The filters a refresh started under may have changed by the time it returns.
  const currentKey = useRef(key);
  useEffect(() => {
    currentKey.current = key;
  }, [key]);

  useEffect(() => {
    let active = true;
    load(params)
      .then((data) => active && setResponse({ key, data }))
      .catch((err) => {
        if (active) {
          setResponse({ key, error: apiErrorMessage(err, "Could not load the dashboard. Is the backend running?") });
        }
      });
    return () => {
      active = false;
    };
  }, [key, params]);

  const refresh = () => {
    setRefreshing(true);
    load(params)
      .then((data) => {
        if (currentKey.current === key) setResponse({ key, data });
      })
      .catch((err) => toast.error(apiErrorMessage(err, "Could not refresh the dashboard.")))
      .finally(() => setRefreshing(false));
  };

  const loading = !response || response.key !== key;
  const data = response?.data;
  const error = response?.key === key ? response.error : "";
  const filtered = Object.keys(params).length > 0;

  const header = (
    <div className="mb-8 flex flex-wrap items-start justify-between gap-4">
      <div>
        <h1 className="page-title">Dashboard</h1>
        <p className="muted">
          Overview of saved predictions; dates are in UTC.{" "}
          <Link to="/analytics" className="text-accent underline-offset-2 hover:underline">
            Daily charts and the source filter are in Analytics →
          </Link>
        </p>
      </div>
      <div className="flex items-center gap-3">
        {data && (
          <span className="text-xs muted">Updated {data.updatedAt.toLocaleTimeString()}</span>
        )}
        <button className="btn-secondary" onClick={refresh} disabled={refreshing || loading}>
          {refreshing ? "Refreshing…" : "Refresh"}
        </button>
      </div>
    </div>
  );

  const filters = (
    <DateModelFilters
      preset={preset}
      onPresetChange={setPreset}
      customStart={customStart}
      customEnd={customEnd}
      onCustomStartChange={setCustomStart}
      onCustomEndChange={setCustomEnd}
      model={model}
      onModelChange={setModel}
      loading={loading && Boolean(data)}
    />
  );

  if (error) {
    return (
      <div className="page">
        {header}
        {filters}
        <p className="notice whitespace-pre-line">{error}</p>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="page">
        {header}
        {filters}
        <SkeletonTiles count={5} />
        <div className="mt-6 grid gap-6 lg:grid-cols-2">
          <SkeletonCard />
          <SkeletonCard />
        </div>
      </div>
    );
  }

  const { summary, recent, perModel, models } = data;
  const loadedCount = models.filter((m) => m.loaded).length;
  const trained = models.filter((m) => m.metrics);
  const scoreRows = (metric) =>
    trained.map((m) => ({
      key: m.key,
      label: MODEL_LABELS[m.key] ?? m.key,
      value: m.metrics[metric],
    }));
  const empty = summary.total === 0;
  const emptyText = filtered ? "No predictions match these filters." : "No predictions yet.";

  return (
    <div className="page">
      {header}
      {filters}

      <div className={`transition-opacity ${loading ? "opacity-60" : ""}`}>
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <StatTile
            label="Total predictions"
            value={summary.total.toLocaleString()}
            note={`${summary.predict_count.toLocaleString()} single, ${summary.compare_count.toLocaleString()} from comparisons`}
          />
          <StatTile label="Labelled FAKE" value={summary.fake.toLocaleString()} />
          <StatTile label="Labelled REAL" value={summary.real.toLocaleString()} />
          <StatTile
            label="Average confidence in the verdict"
            value={formatProbability(summary.avg_confidence)}
          />
          <StatTile
            label="Models available"
            value={`${loadedCount} / ${models.length}`}
            note={loadedCount < models.length ? "Some models failed to load" : "All models loaded"}
          />
        </div>

        <div className="mt-6 grid gap-6 lg:grid-cols-2">
          <section className="card">
            <h2 className="mb-4 text-lg font-semibold">FAKE vs REAL</h2>
            {empty && filtered ? (
              <p className="muted">{emptyText}</p>
            ) : empty ? (
              <p className="muted">
                No predictions yet.{" "}
                <Link to="/" className="text-accent hover:underline">
                  Analyze an article
                </Link>{" "}
                to get started.
              </p>
            ) : (
              <ShareBar fake={summary.fake} real={summary.real} />
            )}
          </section>

          <section className="card">
            <div className="mb-4 flex items-baseline justify-between gap-2">
              <h2 className="text-lg font-semibold">Model performance</h2>
              <Link to="/models" className="text-sm text-accent hover:underline">
                All metrics →
              </Link>
            </div>
            <p className="-mt-2 mb-4 text-xs muted">Test-set results; the filters above do not apply.</p>
            {trained.length === 0 ? (
              <p className="muted">No evaluation results. Train the models first.</p>
            ) : (
              <ScoreDotPlot title="F1 score on the test set" rows={scoreRows("f1")} format={(v) => formatMetric(v, 1)} />
            )}
          </section>
        </div>

        <div className="mt-6">
          <ChartCard
            title="Model usage"
            subtitle="Saved predictions per model, by verdict"
            legend={verdictSeries(tokens)}
            empty={perModel.length === 0 && emptyText}
            table={{
              columns: [
                { key: "label", label: "Model" },
                { key: "real", label: "REAL", numeric: true },
                { key: "fake", label: "FAKE", numeric: true },
                { key: "total", label: "Total", numeric: true },
              ],
              rows: perModel,
            }}
          >
            <ResponsiveContainer width="100%" height={Math.max(160, perModel.length * 56 + 40)}>
              <BarChart data={perModel} layout="vertical" margin={{ top: 0, right: 16, left: 8, bottom: 0 }}>
                <CartesianGrid {...grid} vertical horizontal={false} />
                <XAxis type="number" allowDecimals={false} {...axis} />
                <YAxis type="category" dataKey="label" width={170} {...axis} axisLine={false} />
                <Tooltip cursor={cursor} content={<ChartTooltip />} />
                {verdictBars(tokens, "horizontal")}
              </BarChart>
            </ResponsiveContainer>
          </ChartCard>
        </div>

        <section className="card mt-6">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="text-lg font-semibold">Recent predictions</h2>
            <Link to="/history" className="text-sm text-accent hover:underline">
              View all →
            </Link>
          </div>
          {recent.length > 0 && (
            <p className="-mt-2 mb-1 text-xs muted">The number is the {STYLE_SCORE_LABEL}.</p>
          )}
          {recent.length === 0 ? (
            <p className="muted">{filtered ? "No predictions match these filters." : "Nothing here yet."}</p>
          ) : (
            <ul className="divide-y divide-line">
              {recent.map((item) => (
                <li key={item.id} className="flex items-center gap-4 py-3">
                  <Verdict value={item.prediction} />
                  <p className="min-w-0 flex-1 truncate" title={item.preview}>
                    {item.preview}
                  </p>
                  <span className="hidden text-sm muted sm:inline">
                    {MODEL_LABELS[item.model] ?? item.model}
                  </span>
                  <span className="text-sm tabular-nums muted" title={STYLE_SCORE_LABEL}>
                    <span className="sr-only">{STYLE_SCORE_LABEL} </span>
                    {formatProbability(styleProbability(item))}
                  </span>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
}

export default Dashboard;
