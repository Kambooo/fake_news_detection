import { CLAIM_VERDICTS } from "../claims";

// Icon + text label, never colour alone; the text stays in ink. Hues are the
// claim tokens in index.css (not REAL blue / FAKE orange, not red/green).
const STYLES = {
  SUPPORTED: { badge: "bg-claim-supported/15", icon: "text-claim-supported", path: "M5 12.5l4.5 4.5L19 7" },
  CONTRADICTED: { badge: "bg-claim-contradicted/15", icon: "text-claim-contradicted", path: "M6 6l12 12M18 6L6 18" },
  NOT_ENOUGH_EVIDENCE: {
    badge: "bg-claim-neutral/15",
    icon: "text-claim-neutral",
    path: "M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3M12 17h.01",
  },
};

/** SUPPORTED / CONTRADICTED / NOT_ENOUGH_EVIDENCE badge of a checked claim. */
function ClaimVerdict({ verdict }) {
  const style = STYLES[verdict] ?? STYLES.NOT_ENOUGH_EVIDENCE;
  return (
    <span
      className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-2.5 py-0.5 text-sm font-semibold ${style.badge}`}
    >
      <svg
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="3"
        strokeLinecap="round"
        strokeLinejoin="round"
        className={`h-4 w-4 ${style.icon}`}
        aria-hidden="true"
      >
        <path d={style.path} />
      </svg>
      {CLAIM_VERDICTS[verdict] ?? verdict}
    </span>
  );
}

export default ClaimVerdict;
