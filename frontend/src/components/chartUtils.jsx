import { Bar } from "recharts";

import { useChartTokens } from "../theme/ThemeContext";

/**
 * Bar shape with a 4px rounded data-end and a square base. For stacked bars,
 * pass isTop(payload) so only the topmost non-zero segment is rounded.
 * Horizontal bars round the right end.
 */
export function roundedBar({ isTop = () => true, layout = "vertical", radius = 4 } = {}) {
  function RoundedBar({ x, y, width, height, fill, stroke, strokeWidth, payload }) {
    if (!width || !height || width <= 0 || height <= 0) return null;
    const r = isTop(payload) ? Math.min(radius, width / 2, height / 2) : 0;

    const d =
      layout === "horizontal"
        ? `M${x},${y} H${x + width - r} Q${x + width},${y} ${x + width},${y + r}
           V${y + height - r} Q${x + width},${y + height} ${x + width - r},${y + height}
           H${x} Z`
        : `M${x},${y + height} V${y + r} Q${x},${y} ${x + r},${y}
           H${x + width - r} Q${x + width},${y} ${x + width},${y + r}
           V${y + height} Z`;

    return <path d={d} fill={fill} stroke={stroke} strokeWidth={strokeWidth} />;
  }
  return RoundedBar;
}

/** Shared axis/grid props so every chart looks the same. */
export function useAxisProps() {
  const tokens = useChartTokens();
  return {
    tokens,
    axis: {
      stroke: tokens.axis,
      tick: { fill: tokens.ink2, fontSize: 12 },
      tickLine: false,
    },
    grid: { stroke: tokens.grid, strokeDasharray: "", vertical: false },
    cursor: { fill: tokens.grid, opacity: 0.5 },
  };
}

const realOnTop = (p) => !p.fake; // REAL segment is the top only when FAKE is 0

/** The REAL and FAKE series, in stacking order, with their theme colours. */
export function verdictSeries(tokens) {
  return [
    { key: "real", label: "REAL", color: tokens.real },
    { key: "fake", label: "FAKE", color: tokens.fake },
  ];
}

/**
 * REAL + FAKE stacked <Bar>s with a 2px surface gap and a rounded end only on
 * the outer segment. Call inside a Recharts <BarChart>: {verdictBars(tokens, layout)}.
 */
export function verdictBars(tokens, layout = "vertical") {
  return verdictSeries(tokens).map((s) => (
    <Bar
      key={s.key}
      dataKey={s.key}
      name={s.label}
      stackId="verdict"
      fill={s.color}
      stroke={tokens.surface}
      strokeWidth={2}
      maxBarSize={24}
      isAnimationActive={false}
      shape={roundedBar({ layout, isTop: s.key === "fake" ? () => true : realOnTop })}
    />
  ));
}
