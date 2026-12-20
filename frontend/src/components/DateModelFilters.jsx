import { MODEL_LABELS } from "../format";
import { PRESETS } from "../dateRange";

/**
 * One row of filters above the charts: a date-range preset (with From/To
 * fields for "Custom") and a model select. Extra filters go in `children`.
 */
export default function DateModelFilters({
  preset,
  onPresetChange,
  customStart,
  customEnd,
  onCustomStartChange,
  onCustomEndChange,
  model,
  onModelChange,
  loading = false,
  children,
}) {
  return (
    <div className="mb-6 flex flex-wrap items-end gap-3">
      <div
        role="group"
        aria-label="Date range"
        className="flex flex-wrap gap-1 rounded-lg border border-line bg-surface p-1"
      >
        {PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            onClick={() => onPresetChange(p.id)}
            aria-pressed={preset === p.id}
            className={`rounded-md px-3 py-1.5 text-sm font-medium transition ${
              preset === p.id ? "bg-accent-fill text-white" : "text-ink hover:bg-surface-2"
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
              onChange={(e) => onCustomStartChange(e.target.value)}
            />
          </label>
          <label className="text-sm muted">
            To
            <input
              type="date"
              className="field mt-1 block"
              value={customEnd}
              min={customStart || undefined}
              onChange={(e) => onCustomEndChange(e.target.value)}
            />
          </label>
        </div>
      )}

      <label className="text-sm muted">
        Model
        <select className="field mt-1 block" value={model} onChange={(e) => onModelChange(e.target.value)}>
          <option value="">All models</option>
          {Object.entries(MODEL_LABELS).map(([value, label]) => (
            <option key={value} value={value}>
              {label}
            </option>
          ))}
        </select>
      </label>

      {children}

      {loading && <span className="pb-2 text-sm muted">Loading…</span>}
    </div>
  );
}
