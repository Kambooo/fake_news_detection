/**
 * P(unreliable-source style), i.e. P(FAKE), on a 0-100% track with the 50%
 * decision threshold marked. Decorative: show the number next to it.
 */
function ProbabilityTrack({ value, className = "h-5 min-w-40" }) {
  return (
    <div className={`relative ${className}`} aria-hidden="true">
      <div className="absolute inset-x-0 top-1/2 h-2 -translate-y-1/2 rounded-full bg-gradient-to-r from-real/40 to-fake/40" />
      <div className="absolute inset-y-0 left-1/2 w-px bg-ink-2" />
      <div
        className="absolute top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full bg-ink ring-2 ring-surface"
        style={{ left: `${value * 100}%` }}
      />
    </div>
  );
}

export default ProbabilityTrack;
