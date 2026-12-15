import { useEffect, useMemo, useState } from "react";
import {
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import API from "../api";
import { ChartCard, ChartTooltip, StatTile } from "../components/charts";
import { SkeletonCard, SkeletonTiles } from "../components/Skeleton";
import { useAxisProps, verdictBars, verdictSeries } from "../components/chartUtils";
import { apiErrorMessage, byModelOrder, formatProbability, MODEL_LABELS } from "../format";

const PRESETS = [
  { id: "7d", label: "Last 7 days", days: 7 },
  { id: "30d", label: "Last 30 days", days: 30 },
  { id: "90d", label: "Last 90 days", days: 90 },
  { id: "all", label: "All time", days: null },
  { id: "custom", label: "Custom", days: null },
];

// Dates are UTC, matching how the backend stores created_at.
function isoDaysAgo(days) {
  const d = new Date();
  d.setUTCDate(d.getUTCDate() - days);
  return d.toISOString().slice(0, 10);
}

function formatDay(iso) {
  return new Date(`${iso}T00:00:00Z`).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    timeZone: "UTC",
  });
}

function Analytics() {
  const [preset, setPreset] = useState("30d");
  const [customStart, setCustomStart] = useState(isoDaysAgo(29));
  const [customEnd, setCustomEnd] = useState(isoDaysAgo(0));
  const [model, setModel] = useState("");
  const [source, setSource] = useState("");
  const [response, setResponse] = useState(null); // { key, data } | { key, error }

  const { axis, grid, cursor, tokens } = useAxisProps();

  const params = useMemo(() => {
    const p = {};
    const chosen = PRESETS.find((x) => x.id === preset);
    if (chosen.days) {
      p.start = isoDaysAgo(chosen.days - 1);
      p.end = isoDaysAgo(0);
    } else if (preset === "custom") {
      if (customStart) p.start = customStart;
      if (customEnd) p.end = customEnd;
    }
    if (model) p.model = model;
    if (source) p.source = source;
    return p;
  }, [preset, customStart, customEnd, model, source]);

  const key = JSON.stringify(params);

  useEffect(() => {
    API.get("/analytics", { params })
      .then((r) => setResponse({ key, data: r.data }))
      .catch((error) => {
        console.error(error);
        setResponse({
          key,
          error: apiErrorMessage(error, "Could not load analytics. Is the backend running?"),
        });
      });
  }, [key, params]);

  const loading = !response || response.key !== key;
  const data = response?.data;

  const series = verdictSeries(tokens);
  const countColumns = [
    { key: "real", label: "REAL", numeric: true },
    { key: "fake", label: "FAKE", numeric: true },
  ];

  // Same model order as everywhere else in the app, not alphabetical.
  const perModel = (data?.per_model ?? [])
    .map((m) => ({ ...m, label: MODEL_LABELS[m.model] ?? m.model ?? "unknown" }))
    .sort(byModelOrder());

  return (
    <div className="page">
      <h1 className="page-title">Analytics</h1>
      <p className="page-subtitle">
        Saved predictions from the Analyze and Compare pages. A comparison
        saves one prediction per model; use the Source filter to separate them.
        Dates are in UTC.
      </p>

      {/* Filters: one row above the charts */}
      <div className="mb-6 flex flex-wrap items-end gap-3">
        <div className="flex flex-wrap gap-1 rounded-lg border border-line bg-surface p-1">
          {PRESETS.map((p) => (
            <button
              key={p.id}
              onClick={() => setPreset(p.id)}
              aria-pressed={preset === p.id}
              className={`rounded-md px-3 py-1.5 text-sm font-medium transition ${
                preset === p.id ? "bg-accent text-white" : "text-ink hover:bg-surface-2"
              }`}
            >
              {p.label}
            </button>
          ))}
        </div>

        {preset === "custom" && (
          <div className="flex items-end gap-2">
            <label className="text-sm muted">
              From
              <input
                type="date"
                className="field mt-1 block"
                value={customStart}
                max={customEnd || undefined}
                onChange={(e) => setCustomStart(e.target.value)}
              />
            </label>
            <label className="text-sm muted">
              To
              <input
                type="date"
                className="field mt-1 block"
                value={customEnd}
                min={customStart || undefined}
                onChange={(e) => setCustomEnd(e.target.value)}
              />
            </label>
          </div>
        )}

        <label className="text-sm muted">
          Model
          <select
            className="field mt-1 block"
            value={model}
            onChange={(e) => setModel(e.target.value)}
          >
            <option value="">All models</option>
            {Object.entries(MODEL_LABELS).map(([value, label]) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
        </label>

        <label className="text-sm muted">
          Source
          <select
            className="field mt-1 block"
            value={source}
            onChange={(e) => setSource(e.target.value)}
          >
            <option value="">All</option>
            <option value="predict">Single predictions</option>
            <option value="compare">Comparisons</option>
          </select>
        </label>

        {loading && <span className="pb-2 text-sm muted">Loading…</span>}
      </div>

      {response?.error && response.key === key ? (
        <p className="notice whitespace-pre-line">{response.error}</p>
      ) : !data ? (
        <div className="space-y-6">
          <SkeletonTiles />
          <SkeletonCard lines={8} />
        </div>
      ) : (
        <div className={`space-y-6 transition-opacity ${loading ? "opacity-60" : ""}`}>
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <StatTile label="Predictions" value={data.summary.total.toLocaleString()} />
            <StatTile
              label="Labelled FAKE"
              value={data.summary.fake.toLocaleString()}
              note={data.summary.total ? `${(data.summary.fake_share * 100).toFixed(1)}% of predictions` : null}
            />
            <StatTile
              label="Labelled REAL"
              value={data.summary.real.toLocaleString()}
              note={data.summary.total ? `${((1 - data.summary.fake_share) * 100).toFixed(1)}% of predictions` : null}
            />
            <StatTile
              label="Average confidence"
              value={data.summary.avg_confidence == null ? "–" : formatProbability(data.summary.avg_confidence)}
            />
          </div>

          <ChartCard
            title="Predictions per day"
            subtitle="Stacked by the model's verdict"
            legend={series}
            empty={data.summary.total === 0 && "No predictions in this period."}
            table={{
              columns: [
                { key: "date", label: "Date (UTC)", format: formatDay },
                ...countColumns,
              ],
              rows: data.daily,
            }}
          >
            <ResponsiveContainer width="100%" height={300}>
              <BarChart data={data.daily} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                <CartesianGrid {...grid} />
                <XAxis dataKey="date" tickFormatter={formatDay} minTickGap={24} {...axis} />
                <YAxis allowDecimals={false} {...axis} axisLine={false} />
                <Tooltip
                  cursor={cursor}
                  content={<ChartTooltip labelFormat={formatDay} />}
                />
                {verdictBars(tokens, "vertical")}
              </BarChart>
            </ResponsiveContainer>
          </ChartCard>

          <div className="grid gap-6 lg:grid-cols-2">
            <ChartCard
              title="Predictions by model"
              subtitle="How often each model was used, by verdict"
              legend={series}
              empty={perModel.length === 0 && "No predictions in this period."}
              table={{
                columns: [
                  { key: "label", label: "Model" },
                  ...countColumns,
                  { key: "fake_share", label: "FAKE share", numeric: true, format: (v) => `${(v * 100).toFixed(1)}%` },
                  { key: "avg_confidence", label: "Avg confidence", numeric: true, format: (v) => (v == null ? "–" : formatProbability(v)) },
                ],
                rows: perModel,
              }}
            >
              <ResponsiveContainer width="100%" height={Math.max(160, perModel.length * 56 + 40)}>
                <BarChart
                  data={perModel}
                  layout="vertical"
                  margin={{ top: 0, right: 16, left: 8, bottom: 0 }}
                >
                  <CartesianGrid {...grid} vertical horizontal={false} />
                  <XAxis type="number" allowDecimals={false} {...axis} />
                  <YAxis type="category" dataKey="label" width={150} {...axis} axisLine={false} />
                  <Tooltip cursor={cursor} content={<ChartTooltip />} />
                  {verdictBars(tokens, "horizontal")}
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>

            <ChartCard
              title="Confidence distribution"
              subtitle="How sure the model was about its verdict"
              legend={series}
              empty={data.summary.total === 0 && "No predictions in this period."}
              table={{
                columns: [{ key: "band", label: "Confidence" }, ...countColumns],
                rows: data.confidence_bands,
              }}
            >
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={data.confidence_bands} margin={{ top: 8, right: 8, left: -16, bottom: 0 }}>
                  <CartesianGrid {...grid} />
                  <XAxis dataKey="band" {...axis} />
                  <YAxis allowDecimals={false} {...axis} axisLine={false} />
                  <Tooltip cursor={cursor} content={<ChartTooltip />} />
                  {verdictBars(tokens, "vertical")}
                </BarChart>
              </ResponsiveContainer>
            </ChartCard>
          </div>
        </div>
      )}
    </div>
  );
}

export default Analytics;
