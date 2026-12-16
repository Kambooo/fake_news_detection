import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import ScoreDotPlot from "./ScoreDotPlot";

const rows = [
  { key: "a", label: "Model A", value: 0.91 },
  { key: "b", label: "Model B", value: 0.86 },
];
const pct = (v) => `${(v * 100).toFixed(1)}%`;

describe("ScoreDotPlot", () => {
  it("highlights the best value and prints the zoomed axis range", () => {
    render(<ScoreDotPlot title="F1" rows={rows} format={pct} />);
    expect(screen.getByText("91.0%")).toHaveClass("font-semibold");
    expect(screen.getByText("86.0%")).not.toHaveClass("font-semibold");
    // range rounded outwards to 5 points
    expect(screen.getByText("85.0%")).toBeInTheDocument();
    expect(screen.getByText("95.0%")).toBeInTheDocument();
    expect(screen.getByText("higher is better")).toBeInTheDocument();
  });

  it("treats the lowest value as best when lower is better", () => {
    render(<ScoreDotPlot title="Brier" rows={rows} format={pct} lowerIsBetter domain={[0, 1]} />);
    expect(screen.getByText("86.0%")).toHaveClass("font-semibold");
    expect(screen.getByText("lower is better")).toBeInTheDocument();
  });

  it("draws interval lines and names them for screen readers", () => {
    const withInterval = [{ ...rows[0], low: 0.9, high: 0.97 }, rows[1]];
    render(<ScoreDotPlot title="Accuracy" rows={withInterval} format={pct} />);
    expect(screen.getAllByTestId("interval")).toHaveLength(1);
    expect(screen.getByText("95% confidence interval: 90.0% to 97.0%")).toBeInTheDocument();
    // the axis range includes the interval, not only the dots
    expect(screen.getByText("100.0%")).toBeInTheDocument();
  });

  it("renders nothing without values", () => {
    const { container } = render(
      <ScoreDotPlot title="F1" rows={[{ key: "a", label: "A", value: null }]} format={pct} />,
    );
    expect(container).toBeEmptyDOMElement();
  });
});
