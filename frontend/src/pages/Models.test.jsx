import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import API from "../api";
import { MODELS } from "../test/fixtures";
import { renderWithProviders } from "../test/render";
import Models from "./Models";

vi.mock("../api", () => ({ default: { get: vi.fn() } }));

const sectionOf = (heading) => screen.getByRole("heading", { name: heading }).closest("section");

describe("Models page", () => {
  beforeEach(() => {
    vi.mocked(API.get).mockReset().mockResolvedValue({ data: MODELS });
  });

  it("shows confidence intervals in the summary table and the dot plots", async () => {
    renderWithProviders(<Models />);
    await screen.findByRole("heading", { level: 1, name: "Model performance" });

    const summary = screen.getAllByRole("table")[0];
    const row = within(summary).getByRole("row", { name: /^Logistic Regression/ });
    expect(within(row).getByText("88.0–95.5")).toBeInTheDocument(); // accuracy
    expect(within(row).getByText("87.0–94.5")).toBeInTheDocument(); // F1
    // accuracy, F1 and two per-split F1 plots, one line per model each
    expect(screen.getAllByTestId("interval")).toHaveLength(8);
  });

  it("puts the more accurate model first in the McNemar table", async () => {
    renderWithProviders(<Models />);
    await screen.findByRole("heading", { name: "Is one model really better?" });

    const [, row] = within(sectionOf("Is one model really better?")).getAllByRole("row");
    const cells = within(row).getAllByRole("cell").map((cell) => cell.textContent);
    expect(cells).toEqual([
      "Linear SVM (calibrated)",
      "Logistic Regression",
      "6",
      "2",
      "+2.00 (−0.50 to +4.50)",
      "0.578",
      "Not significant",
    ]);
  });

  it("switches every statistic to the chosen test split", async () => {
    renderWithProviders(<Models />);
    await screen.findByRole("heading", { name: "Is one model really better?" });

    await userEvent.click(screen.getByRole("button", { name: "External (WELFake)" }));

    expect(screen.getByRole("button", { name: "External (WELFake)" })).toHaveAttribute("aria-pressed", "true");
    const mcnemar = sectionOf("Is one model really better?");
    expect(within(mcnemar).getByText("80 test articles", { exact: false })).toBeInTheDocument();
    expect(within(mcnemar).getByText("0.047")).toBeInTheDocument();
    expect(within(mcnemar).getByText("Significant")).toBeInTheDocument();
    expect(screen.getByText(/2 of the 80 test articles have a near-duplicate/)).toBeInTheDocument();
  });

  it("shows calibration as charts with a table view and the confident mistakes", async () => {
    renderWithProviders(<Models />);
    await screen.findByRole("heading", { name: "Are the probabilities calibrated?" });

    const calibration = sectionOf("Are the probabilities calibrated?");
    expect(within(calibration).getByText("ECE 0.064")).toBeInTheDocument();
    await userEvent.click(within(calibration).getByRole("button", { name: "Show table" }));
    expect(within(calibration).getByRole("columnheader", { name: "Actually FAKE" })).toBeInTheDocument();
    // header + 9 non-empty bins per model
    expect(within(calibration).getAllByRole("row")).toHaveLength(1 + 2 * 9);

    const mistakes = sectionOf("Confident mistakes");
    const svm = within(mistakes).getByRole("row", { name: /^Linear SVM/ });
    expect(within(svm).getAllByRole("cell").map((cell) => cell.textContent)).toEqual([
      "Linear SVM (calibrated)",
      "12",
      "6",
      "50%",
      "96.5% of 170",
      "0.018",
    ]);
  });

  it("explains how to create the statistics when they are missing", async () => {
    vi.mocked(API.get).mockResolvedValue({ data: { ...MODELS, significance: null } });
    renderWithProviders(<Models />);

    expect(await screen.findByText(/No significance results yet/)).toBeInTheDocument();
    expect(screen.queryAllByTestId("interval")).toHaveLength(0);
    expect(screen.queryByText(/95% confidence intervals/)).not.toBeInTheDocument();
  });
});
