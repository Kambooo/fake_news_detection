import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import API from "../api";
import { ChartCard, ChartTooltip, StatTile } from "../components/charts";
import { useAxisProps, verdictBars, verdictSeries } from "../components/chartUtils";
import ScoreDotPlot from "../components/ScoreDotPlot";
import { SkeletonCard, SkeletonTiles } from "../components/Skeleton";
import Verdict from "../components/Verdict";
import {
  apiErrorMessage,
  byModelOrder,
  formatMetric,
  formatProbability,
  MODEL_LABELS,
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

function load() {
  return Promise.all([
    API.get("/stats"),
    API.get("/history", { params: { page_size: 5 } }),
    API.get("/analytics"),
    API.get("/models"),
  ]).then(([stats, history, analytics, models]) => ({
    stats: stats.data,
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
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const [refreshing, setRefreshing] = useState(false);

  useEffect(() => {
    load()
      .then(setData)
      .catch((err) => setError(apiErrorMessage(err, "Could not load the dashboard. Is the backend running?")));
  }, []);

  const refresh = () => {
    setRefreshing(true);
    load()
      .then((fresh) => {
        setData(fresh);
        setError("");
      })
      .catch((err) => toast.error(apiErrorMessage(err, "Could not refresh the dashboard.")))
      .finally(() => setRefreshing(false));
  };

  const header = (
    <div className="mb-8 flex flex-wrap items-start justify-between gap-4">
      <div>
        <h1 className="page-title">Dashboard</h1>
        <p className="muted">
          Overview of every saved prediction.{" "}
          <Link to="/analytics" className="text-accent underline-offset-2 hover:underline">
            Filter by date, model and source in Analytics →
          </Link>
        </p>
      </div>
      <div className="flex items-center gap-3">
        {data && (
          <span className="text-xs muted">Updated {data.updatedAt.toLocaleTimeString()}</span>
        )}
        <button className="btn-secondary" onClick={refresh} disabled={refreshing}>
          {refreshing ? "Refreshing…" : "Refresh"}
        </button>
      </div>
    </div>
  );

  if (error && !data) {
    return (
      <div className="page">
        {header}
        <p className="notice whitespace-pre-line">{error}</p>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="page">
        {header}
        <SkeletonTiles count={5} />
        <div className="mt-6 grid gap-6 lg:grid-cols-2">
          <SkeletonCard />
          <SkeletonCard />
        </div>
      </div>
    );
  }

  const { stats, recent, perModel, models } = data;
  const loadedCount = models.filter((m) => m.loaded).length;
  const trained = models.filter((m) => m.metrics);
  const scoreRows = (metric) =>
    trained.map((m) => ({
      key: m.key,
      label: MODEL_LABELS[m.key] ?? m.key,
      value: m.metrics[metric],
    }));
  const empty = stats.total_predictions === 0;

  return (
    <div className="page">
      {header}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-5">
        <StatTile
          label="Total predictions"
          value={stats.total_predictions.toLocaleString()}
          note={`${stats.predict_count.toLocaleString()} single, ${stats.compare_count.toLocaleString()} from comparisons`}
        />
        <StatTile label="Labelled FAKE" value={stats.fake_count.toLocaleString()} />
        <StatTile label="Labelled REAL" value={stats.real_count.toLocaleString()} />
        <StatTile
          label="Average confidence"
          value={empty ? "–" : `${stats.avg_confidence.toFixed(1)}%`}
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
          {empty ? (
            <p className="muted">
              No predictions yet.{" "}
              <Link to="/" className="text-accent hover:underline">
                Analyze an article
              </Link>{" "}
              to get started.
            </p>
          ) : (
            <ShareBar fake={stats.fake_count} real={stats.real_count} />
          )}
        </section>

        <section className="card">
          <div className="mb-4 flex items-baseline justify-between gap-2">
            <h2 className="text-lg font-semibold">Model performance</h2>
            <Link to="/models" className="text-sm text-accent hover:underline">
              All metrics →
            </Link>
          </div>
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
          empty={perModel.length === 0 && "No predictions yet."}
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
        {recent.length === 0 ? (
          <p className="muted">Nothing here yet.</p>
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
                <span className="text-sm tabular-nums muted">{formatProbability(item.confidence)}</span>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}

export default Dashboard;
