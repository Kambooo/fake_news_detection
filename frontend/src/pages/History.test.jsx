import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import API from "../api";
import { historyItem, historyPage } from "../test/fixtures";
import { renderWithProviders } from "../test/render";
import History from "./History";

vi.mock("../api", () => ({ default: { get: vi.fn(), delete: vi.fn() } }));

const lastParams = () => vi.mocked(API.get).mock.calls.at(-1)[1].params;

function serve(page = historyPage([historyItem(1), historyItem(2, { prediction: "FAKE", source: "compare" })])) {
  vi.mocked(API.get).mockImplementation((url) =>
    url === "/history"
      ? Promise.resolve({ data: page })
      : Promise.resolve({ data: { ...historyItem(1), article: "The full text of article one." } }),
  );
}

describe("History page", () => {
  beforeEach(() => {
    vi.mocked(API.get).mockReset();
    vi.mocked(API.delete).mockReset();
  });

  it("loads the first page, newest first", async () => {
    serve();
    renderWithProviders(<History />);

    expect(await screen.findByText("Article number 1 about the budget")).toBeInTheDocument();
    expect(lastParams()).toEqual({ page: 1, page_size: 20, sort: "newest" });
    expect(within(screen.getByRole("table")).getByText("Comparison")).toBeInTheDocument();
    expect(screen.getByText("Showing 1–2 of 2")).toBeInTheDocument();
    // rows keep the verdict's confidence (0.9); the table shows P(FAKE) under its own name
    expect(screen.getByRole("columnheader", { name: "P(unreliable-source style)" })).toBeInTheDocument();
    const [, real, fake] = screen.getAllByRole("row");
    expect(real).toHaveTextContent("10.0%");
    expect(fake).toHaveTextContent("90.0%");
  });

  it("sends filters, sort and debounced search to the API", async () => {
    serve();
    renderWithProviders(<History />);
    await screen.findByText("Article number 1 about the budget");

    await userEvent.selectOptions(screen.getByLabelText("Verdict"), "FAKE");
    await userEvent.selectOptions(screen.getByLabelText("Model"), "svm");
    await userEvent.selectOptions(screen.getByLabelText("Source"), "compare");
    await userEvent.selectOptions(screen.getByLabelText("Sort"), "oldest");
    await userEvent.type(screen.getByLabelText("Search article text"), "budget");

    await waitFor(() =>
      expect(lastParams()).toEqual({
        page: 1, page_size: 20, sort: "oldest", q: "budget",
        prediction: "FAKE", model: "svm", source: "compare",
      }),
    );
  });

  it("pages through results", async () => {
    serve(historyPage([historyItem(1)], { total: 45 }));
    renderWithProviders(<History />);

    expect(await screen.findByText("Page 1 of 3")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Previous" })).toBeDisabled();
    await userEvent.click(screen.getByRole("button", { name: "Next" }));
    await waitFor(() => expect(lastParams().page).toBe(2));
  });

  it("shows the full article in a dialog", async () => {
    serve();
    renderWithProviders(<History />);
    await userEvent.click(await screen.findByRole("button", { name: "View prediction 1" }));

    const dialog = await screen.findByRole("dialog", { name: "Prediction details" });
    expect(await within(dialog).findByText("The full text of article one.")).toBeInTheDocument();
    expect(API.get).toHaveBeenCalledWith("/history/1");
  });

  it("deletes one prediction after confirmation", async () => {
    serve();
    vi.mocked(API.delete).mockResolvedValue({});
    renderWithProviders(<History />);
    await userEvent.click(await screen.findByRole("button", { name: "Delete prediction 1" }));

    const dialog = screen.getByRole("dialog", { name: "Delete this prediction?" });
    expect(within(dialog).getByRole("button", { name: "Cancel" })).toHaveFocus();
    const loads = vi.mocked(API.get).mock.calls.length;
    await userEvent.click(within(dialog).getByRole("button", { name: "Delete" }));

    expect(API.delete).toHaveBeenCalledWith("/history/1");
    expect(await screen.findByText("Prediction deleted.")).toBeInTheDocument();
    await waitFor(() => expect(vi.mocked(API.get).mock.calls.length).toBeGreaterThan(loads));
  });

  it("does nothing when clearing is cancelled", async () => {
    serve();
    renderWithProviders(<History />);
    await userEvent.click(await screen.findByRole("button", { name: "Clear history" }));
    expect(screen.getByRole("dialog", { name: "Clear all history?" })).toBeInTheDocument();

    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    expect(API.delete).not.toHaveBeenCalled();
  });

  it("reports a failed delete", async () => {
    serve();
    vi.mocked(API.delete).mockImplementation(() => Promise.reject(new Error("Network Error")));
    renderWithProviders(<History />);
    await userEvent.click(await screen.findByRole("button", { name: "Clear history" }));
    await userEvent.click(screen.getByRole("button", { name: "Delete all" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Could not delete.");
  });

  it("distinguishes no data from no matches", async () => {
    serve(historyPage([]));
    renderWithProviders(<History />);
    expect(await screen.findByText(/no predictions yet/i)).toBeInTheDocument();

    await userEvent.selectOptions(screen.getByLabelText("Verdict"), "FAKE");
    expect(await screen.findByText("No predictions match these filters.")).toBeInTheDocument();
  });

  it("shows an error when the history cannot be loaded", async () => {
    vi.mocked(API.get).mockImplementation(() => Promise.reject(new Error("Network Error")));
    renderWithProviders(<History />);
    expect(await screen.findByText(/could not load history/i)).toBeInTheDocument();
  });
});
