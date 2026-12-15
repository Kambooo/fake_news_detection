// Date-range presets shared by the Dashboard and Analytics filters.
// Dates are UTC "YYYY-MM-DD", matching how the backend stores created_at.

export const PRESETS = [
  { id: "7d", label: "Last 7 days", days: 7 },
  { id: "30d", label: "Last 30 days", days: 30 },
  { id: "90d", label: "Last 90 days", days: 90 },
  { id: "all", label: "All time", days: null },
  { id: "custom", label: "Custom", days: null },
];

export function isoDaysAgo(days) {
  const d = new Date();
  d.setUTCDate(d.getUTCDate() - days);
  return d.toISOString().slice(0, 10);
}

/** The `start`/`end` query parameters for a preset (both inclusive). */
export function rangeParams(preset, customStart, customEnd) {
  const chosen = PRESETS.find((p) => p.id === preset);
  if (chosen?.days) return { start: isoDaysAgo(chosen.days - 1), end: isoDaysAgo(0) };
  if (preset === "custom") {
    const p = {};
    if (customStart) p.start = customStart;
    if (customEnd) p.end = customEnd;
    return p;
  }
  return {};
}
