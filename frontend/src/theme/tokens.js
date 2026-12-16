// Hex values for places that cannot use CSS variables (Recharts SVG props).
// Keep in sync with the :root / .dark variables in src/index.css.
export const CHART_TOKENS = {
  light: {
    surface: "#ffffff",
    ink: "#191919",
    ink2: "#666666",
    grid: "#e7e7e7",
    axis: "#c2c2c2",
    real: "#257de0",
    fake: "#f47230",
    accent: "#2370cd",
    claimSupported: "#00b894",
    claimContradicted: "#6a4ce2",
    claimNeutral: "#666666",
  },
  dark: {
    surface: "#191919",
    ink: "#efefef",
    ink2: "#9c9c9c",
    grid: "#303030",
    axis: "#474747",
    real: "#338ced",
    fake: "#e76624",
    accent: "#338ced",
    claimSupported: "#00a888",
    claimContradicted: "#9887ef",
    claimNeutral: "#9c9c9c",
  },
};
