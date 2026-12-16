/**
 * Dot plot for scores of a few models on one metric. Dots (not bars) because
 * the axis does not start at zero: model scores sit close together, and a
 * truncated bar would exaggerate the differences. The axis range is printed.
 *
 * rows: [{ key, label, value, low?, high? }], higher = better unless
 * lowerIsBetter. A row with low and high gets a line behind its dot for that
 * interval (intervalLabel names it, e.g. a 95% confidence interval).
 */
export default function ScoreDotPlot({
  title,
  rows,
  format,
  lowerIsBetter = false,
  domain,
  intervalLabel = "95% confidence interval",
}) {
  const values = rows.map((r) => r.value).filter((v) => v != null);
  if (values.length === 0) return null;

  const extent = rows.flatMap((r) => [r.value, r.low, r.high]).filter((v) => v != null);
  const [min, max] = domain ?? niceDomain(extent);
  const position = (v) => ((Math.min(max, Math.max(min, v)) - min) / (max - min)) * 100;
  const best = lowerIsBetter ? Math.min(...values) : Math.max(...values);
  const hasInterval = (row) => row.value != null && row.low != null && row.high != null;

  return (
    <figure>
      <figcaption className="mb-2 flex items-baseline justify-between gap-2">
        <span className="font-semibold">{title}</span>
        <span className="text-xs muted">{lowerIsBetter ? "lower is better" : "higher is better"}</span>
      </figcaption>
      <ul className="space-y-2">
        {rows.map((row) => (
          <li key={row.key} className="grid grid-cols-[minmax(0,6.5rem)_1fr_4rem] sm:grid-cols-[minmax(0,9rem)_1fr_4.5rem] items-center gap-3 text-sm">
            <span className="truncate muted" title={row.label}>
              {row.label}
            </span>
            <span
              className="relative h-5"
              title={hasInterval(row) ? `${intervalLabel}: ${format(row.low)} to ${format(row.high)}` : undefined}
            >
              <span className="absolute inset-x-0 top-1/2 h-px bg-line" aria-hidden="true" />
              {hasInterval(row) && (
                <>
                  <span
                    className="absolute top-1/2 h-0.5 -translate-y-1/2 rounded-full bg-ink-2"
                    style={{
                      left: `${position(row.low)}%`,
                      width: `${position(row.high) - position(row.low)}%`,
                    }}
                    aria-hidden="true"
                    data-testid="interval"
                  />
                  <span className="sr-only">
                    {intervalLabel}: {format(row.low)} to {format(row.high)}
                  </span>
                </>
              )}
              {row.value != null && (
                <span
                  className={`absolute top-1/2 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-surface ${
                    row.value === best ? "bg-accent" : "bg-ink-2"
                  }`}
                  style={{ left: `${position(row.value)}%` }}
                  aria-hidden="true"
                />
              )}
            </span>
            <span className={`text-right tabular-nums ${row.value === best ? "font-semibold" : ""}`}>
              {row.value == null ? "–" : format(row.value)}
            </span>
          </li>
        ))}
      </ul>
      <div className="mt-1 grid grid-cols-[minmax(0,6.5rem)_1fr_4rem] sm:grid-cols-[minmax(0,9rem)_1fr_4.5rem] gap-3 text-xs muted">
        <span />
        <span className="flex justify-between gap-1">
          <span>{format(min)}</span>
          <span>{format(max)}</span>
        </span>
        <span />
      </div>
    </figure>
  );
}

/** Round the range outwards to the nearest 5 points, clamped to [0, 1]. */
function niceDomain(values) {
  const lo = Math.max(0, Math.floor((Math.min(...values) - 0.01) * 20) / 20);
  const hi = Math.min(1, Math.ceil((Math.max(...values) + 0.01) * 20) / 20);
  return lo === hi ? [Math.max(0, lo - 0.05), Math.min(1, hi + 0.05)] : [lo, hi];
}
