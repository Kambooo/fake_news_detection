import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { ChartCard } from "./charts";

const table = {
  columns: [
    { key: "date", label: "Date" },
    { key: "fake", label: "FAKE", numeric: true },
  ],
  rows: [{ date: "2026-12-01", fake: 3 }],
};
const legend = [
  { label: "REAL", color: "#257de0" },
  { label: "FAKE", color: "#f47230" },
];

describe("ChartCard", () => {
  it("switches between chart and table view", async () => {
    render(
      <ChartCard title="Per day" legend={legend} table={table}>
        <div>chart body</div>
      </ChartCard>,
    );
    expect(screen.getByText("chart body")).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Show table" }));
    expect(screen.queryByText("chart body")).not.toBeInTheDocument();
    expect(screen.getByRole("cell", { name: "2026-12-01" })).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: "Show chart" }));
    expect(screen.getByText("chart body")).toBeInTheDocument();
  });

  it("shows a legend for two or more series", () => {
    render(<ChartCard title="t" legend={legend} table={table}><div /></ChartCard>);
    expect(screen.getAllByText(/REAL|FAKE/).length).toBeGreaterThanOrEqual(2);
  });

  it("shows the empty message instead of the chart", () => {
    render(
      <ChartCard title="t" table={table} empty="No predictions in this period.">
        <div>chart body</div>
      </ChartCard>,
    );
    expect(screen.getByText("No predictions in this period.")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Show table" })).not.toBeInTheDocument();
  });
});
