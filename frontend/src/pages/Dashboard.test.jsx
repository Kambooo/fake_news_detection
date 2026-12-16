import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import API from "../api";
import { ANALYTICS, fakeGet, historyPage } from "../test/fixtures";
import { renderWithProviders } from "../test/render";
import Dashboard from "./Dashboard";

vi.mock("../api", () => ({ default: { get: vi.fn() } }));

const tile = (label) => screen.getByText(label).parentElement;

describe("Dashboard", () => {
  beforeEach(() => {
    vi.mocked(API.get).mockReset().mockImplementation(fakeGet);
  });

  it("shows real statistics from the API", async () => {
    renderWithProviders(<Dashboard />);

    expect(await screen.findByText("Total predictions")).toBeInTheDocument();
    expect(tile("Total predictions")).toHaveTextContent("3");
    expect(tile("Total predictions")).toHaveTextContent("2 single, 1 from comparisons");
    expect(tile("Models available")).toHaveTextContent("2 / 2");
    expect(tile("Average confidence in the verdict")).toHaveTextContent("80.5%");
    // recent list: P(unreliable-source style) follows from the verdict (REAL at 90% -> 10%)
    expect(screen.getByText("Article number 1 about the budget").closest("li")).toHaveTextContent("10.0%");
    // model performance dot plot: best F1 is highlighted
    expect(screen.getByText("93.0%")).toHaveClass("font-semibold");
  });

  it("applies the date and model filters to the saved-prediction figures", async () => {
    renderWithProviders(<Dashboard />);
    await screen.findByText("Total predictions");
    // default: all time, all models
    expect(API.get).toHaveBeenCalledWith("/analytics", { params: {} });
    expect(API.get).toHaveBeenCalledWith("/history", { params: { page_size: 5 } });

    await userEvent.click(screen.getByRole("button", { name: "Last 7 days" }));
    await userEvent.selectOptions(screen.getByLabelText("Model"), "svm");

    await waitFor(() =>
      expect(API.get).toHaveBeenCalledWith("/analytics", {
        params: { start: expect.any(String), end: expect.any(String), model: "svm" },
      }),
    );
    const [, { params }] = vi.mocked(API.get).mock.calls.findLast(([url]) => url === "/history");
    expect(params).toMatchObject({ model: "svm", page_size: 5 });
    // 7 days inclusive: start is 6 days before end
    expect((Date.parse(params.end) - Date.parse(params.start)) / 86_400_000).toBe(6);
  });

  it("says when nothing matches the filters", async () => {
    const none = { ...ANALYTICS, per_model: [], summary: { ...ANALYTICS.summary, total: 0, fake: 0, real: 0, avg_confidence: null, predict_count: 0, compare_count: 0 } };
    vi.mocked(API.get).mockImplementation((url, config) => {
      if (config?.params?.model) {
        if (url === "/analytics") return Promise.resolve({ data: none });
        if (url === "/history") return Promise.resolve({ data: historyPage([]) });
      }
      return fakeGet(url);
    });
    renderWithProviders(<Dashboard />);
    await screen.findByText("Total predictions");

    await userEvent.selectOptions(screen.getByLabelText("Model"), "naive_bayes");

    expect((await screen.findAllByText("No predictions match these filters.")).length).toBeGreaterThan(0);
    expect(tile("Average confidence in the verdict")).toHaveTextContent("–");
  });

  it("refreshes on demand", async () => {
    renderWithProviders(<Dashboard />);
    await screen.findByText("Total predictions");
    const calls = vi.mocked(API.get).mock.calls.length;

    await userEvent.click(screen.getByRole("button", { name: "Refresh" }));
    await waitFor(() => expect(vi.mocked(API.get).mock.calls.length).toBe(calls * 2));
  });

  it("shows an error when the backend is down", async () => {
    vi.mocked(API.get).mockImplementation(() => Promise.reject(new Error("Network Error")));
    renderWithProviders(<Dashboard />);
    expect(await screen.findByText(/could not load the dashboard/i)).toBeInTheDocument();
  });
});
