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
