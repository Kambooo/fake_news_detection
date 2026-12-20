import { readBothSignals } from "../signals";

/** The style verdict and the claim check read together, in words; no combined score. */
function BothSignals({ prediction, summary, className = "" }) {
  const { tone, title, text } = readBothSignals(prediction, summary);

  return (
    <section
      className={`${tone === "caution" ? "notice" : "rounded-xl border border-line p-4"} ${className}`}
      aria-label="Reading both signals"
    >
      <h3 className="text-sm font-semibold uppercase tracking-wide muted">Reading both signals</h3>
      <p className="mt-1 font-semibold">{title}</p>
      <p className="mt-1 text-sm">{text}</p>
    </section>
  );
}

export default BothSignals;
