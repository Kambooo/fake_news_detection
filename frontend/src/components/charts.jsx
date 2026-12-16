import { useState } from "react";
import { useChartTokens } from "../theme/ThemeContext";

/**
 * Card wrapping one chart: title, legend (>= 2 series), and a table view so
 * no value is only reachable by hovering. `table` = { columns, rows }.
 * `level` is the title's heading level (3 inside a section with its own h2).
 */
export function ChartCard({ title, subtitle, legend, table, children, empty, level = 2 }) {
  const [showTable, setShowTable] = useState(false);
  const Heading = `h${level}`;

  return (
    <section className="card">
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <Heading className="text-lg font-semibold">{title}</Heading>
          {subtitle && <p className="text-sm muted">{subtitle}</p>}
        </div>
        <div className="flex items-center gap-4">
          {legend && legend.length > 1 && <Legend items={legend} />}
          {table && !empty && (
            <button
              className="btn-secondary"
              onClick={() => setShowTable((v) => !v)}
              aria-pressed={showTable}
            >
              {showTable ? "Show chart" : "Show table"}
            </button>
          )}
        </div>
      </div>

      {empty ? (
        <p className="py-12 text-center muted">{empty}</p>
      ) : showTable ? (
        <DataTable {...table} />
      ) : (
        children
      )}
    </section>
  );
}

export function Legend({ items }) {
  return (
    <ul className="flex flex-wrap gap-4 text-sm text-ink-2">
      {items.map((item) => (
        <li key={item.label} className="flex items-center gap-2">
          <span
            className="inline-block h-3 w-3 rounded-sm"
            style={{ background: item.color }}
            aria-hidden="true"
          />
          {item.label}
        </li>
      ))}
    </ul>
  );
}

export function DataTable({ columns, rows }) {
  return (
    <div className="max-h-80 overflow-auto rounded-lg border border-line">
      <table className="w-full text-sm tabular-nums">
        <thead className="table-head sticky top-0">
          <tr>
            {columns.map((c) => (
              <th key={c.key} className={`p-2 ${c.numeric ? "text-right" : ""}`}>
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i} className="border-t border-line">
              {columns.map((c) => (
                <td key={c.key} className={`p-2 ${c.numeric ? "text-right" : ""}`}>
                  {c.format ? c.format(row[c.key], row) : row[c.key]}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Recharts tooltip in theme colours. `format(value, name)` formats each row. */
export function ChartTooltip({ active, payload, label, labelFormat, format }) {
  const tokens = useChartTokens();
  if (!active || !payload?.length) return null;

  return (
    <div
      className="rounded-lg border border-line px-3 py-2 text-sm shadow-lg"
      style={{ background: tokens.surface, color: tokens.ink }}
    >
      <p className="mb-1 font-semibold">{labelFormat ? labelFormat(label) : label}</p>
      {[...payload].reverse().map((p) => (
        <p key={p.dataKey} className="flex items-center gap-2">
          <span
            className="inline-block h-2.5 w-2.5 rounded-sm"
            style={{ background: p.color ?? p.fill }}
          />
          <span className="text-ink-2">{p.name}</span>
          <span className="ml-auto pl-4 font-medium tabular-nums">
            {format ? format(p.value, p.name) : p.value}
          </span>
        </p>
      ))}
    </div>
  );
}

/** Label + big value + optional note. */
export function StatTile({ label, value, note }) {
  return (
    <div className="card">
      <p className="text-sm muted">{label}</p>
      <p className="mt-1 text-3xl font-semibold">{value}</p>
      {note && <p className="mt-1 text-sm muted">{note}</p>}
    </div>
  );
}
