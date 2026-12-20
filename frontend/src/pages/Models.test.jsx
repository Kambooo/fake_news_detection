import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import API from "../api";
import { MODELS, TRUTH_EVAL } from "../test/fixtures";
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

  it("marks a missing neural model as not installed and keeps the canonical model order", async () => {
    const setupA = (f1) => ({
      A: { train_size: 100, training_seconds: 1, test: { isot: { f1 }, external: { f1: f1 - 0.2 } } },
    });
    vi.mocked(API.get).mockResolvedValue({
      data: {
        ...MODELS,
        cross_dataset: {
          setups: { A: "Train on ISOT" },
          test_sets: { isot: { size: 10 }, external: { size: 10 } },
          split: { random_state: 42 },
          external_dataset: {
            name: "WELFake",
            license: "CC BY 4.0",
            source: "https://doi.org/10.5281/zenodo.4561253",
            unique_articles: 5,
            isot_overlap_removed: 1,
          },
          // written in the order the training scripts ran, not the canonical one
          models: {
            logistic: { display_name: "Logistic Regression", setups: setupA(0.99) },
            distilbert: { display_name: "DistilBERT", setups: setupA(0.98) },
            bilstm: { display_name: "BiLSTM", setups: setupA(0.97) },
          },
        },
        models: [
          ...MODELS.models,
          { key: "bilstm", loaded: false, load_error: "PyTorch is not installed", metrics: null },
        ],
      },
    });
    renderWithProviders(<Models />);
    const heading = await screen.findByRole("heading", { name: "Generalisation to other sources" });

    const summary = screen.getAllByRole("table")[0];
    const row = within(summary).getByRole("row", { name: /^BiLSTM/ });
    expect(within(row).getByText("not installed")).toHaveAttribute("title", "PyTorch is not installed");

    const [, ...rows] = within(heading.nextElementSibling).getAllByRole("row");
    expect(rows.map((r) => within(r).getAllByRole("cell")[0].textContent)).toEqual([
      "Logistic Regression",
      "BiLSTM",
      "DistilBERT",
    ]);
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

  it("shows the LIAR results against answering FAKE every time", async () => {
    vi.mocked(API.get).mockResolvedValue({ data: { ...MODELS, truth_eval: TRUTH_EVAL } });
    renderWithProviders(<Models />);
    const heading = await screen.findByRole("heading", { name: "Statements rated by fact-checkers" });
    const section = heading.nextElementSibling;

    expect(section).toHaveTextContent("Answering FAKE every time is right 55.5% of the time");
    expect(section).toHaveTextContent("the 95% accuracy interval of 1 of 2 models lies above that");
    expect(section).toHaveTextContent("ROC-AUC interval of 1 of 2 models lies above 0.5");
    expect(within(section).getByText("Always FAKE")).toBeInTheDocument();
    expect(within(section).getByText("Chance")).toBeInTheDocument();

    const [, ...rows] = within(section).getAllByRole("row");
    expect(rows.map((r) => within(r).getAllByRole("cell").map((c) => c.textContent))).toEqual([
      ["Logistic Regression", "80.0%", "81.0%", "82.0%", "83.0%", "84.0%", "85.0%"],
      ["Linear SVM (calibrated)", "70.0%", "71.0%", "72.0%", "73.0%", "74.0%", "75.0%"],
    ]);
    expect(section).toHaveTextContent("Statements found in the training data were removed (2)");
  });

  it("explains how to create the LIAR results when they are missing", async () => {
    renderWithProviders(<Models />);
    expect(await screen.findByText(/No results on fact-checked statements yet/)).toBeInTheDocument();
  });

  it("explains how to create the statistics when they are missing", async () => {
    vi.mocked(API.get).mockResolvedValue({ data: { ...MODELS, significance: null } });
    renderWithProviders(<Models />);

    expect(await screen.findByText(/No significance results yet/)).toBeInTheDocument();
    expect(screen.queryAllByTestId("interval")).toHaveLength(0);
    expect(screen.queryByText(/95% confidence intervals/)).not.toBeInTheDocument();
  });
});
