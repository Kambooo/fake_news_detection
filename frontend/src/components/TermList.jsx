/** Terms with bars proportional to |weight| (bars start at zero). */
export default function TermList({ title, terms, barClass, showValues = false, digits = 3 }) {
  if (terms.length === 0) return null;

  const max = Math.max(...terms.map((t) => Math.abs(t.weight)));

  return (
    <div>
      <h4 className="mb-2 font-semibold">{title}</h4>
      <ul className="space-y-1">
        {terms.map((t) => (
          <li key={t.term} className="flex items-center gap-2 text-sm">
            <span className="w-36 truncate" title={t.term}>
              {t.term}
            </span>
            <div className="h-3 flex-1 rounded bg-surface-2">
              <div
                className={`h-3 rounded-r ${barClass}`}
                style={{ width: `${(Math.abs(t.weight) / max) * 100}%` }}
              />
            </div>
            {showValues && (
              <span className="w-16 text-right text-xs tabular-nums muted">
                {Math.abs(t.weight).toFixed(digits)}
              </span>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}
