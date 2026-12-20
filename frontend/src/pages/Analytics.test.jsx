import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import API from "../api";
import { fakeGet } from "../test/fixtures";
import { renderWithProviders } from "../test/render";
import Analytics from "./Analytics";

vi.mock("../api", () => ({ default: { get: vi.fn() } }));

const lastParams = () => vi.mocked(API.get).mock.calls.at(-1)[1].params;

describe("Analytics page", () => {
  beforeEach(() => {
    vi.mocked(API.get).mockReset().mockImplementation(fakeGet);
  });

  it("defaults to the last 30 days", async () => {
    renderWithProviders(<Analytics />);
    expect(await screen.findByText("Predictions per day")).toBeInTheDocument();
    const { start, end } = lastParams();
    expect((new Date(end) - new Date(start)) / 86_400_000).toBe(29);
  });

  it("filters by model and source", async () => {
    renderWithProviders(<Analytics />);
    await screen.findByText("Predictions per day");
    await userEvent.click(screen.getByRole("button", { name: "All time" }));
    await userEvent.selectOptions(screen.getByLabelText("Model"), "svm");
    await userEvent.selectOptions(screen.getByLabelText("Source"), "compare");
    await waitFor(() => expect(lastParams()).toEqual({ model: "svm", source: "compare" }));
  });

  it("offers a table view of each chart", async () => {
    renderWithProviders(<Analytics />);
    await screen.findByText("Predictions per day");
    await userEvent.click(screen.getAllByRole("button", { name: "Show table" })[0]);
    expect(screen.getByRole("columnheader", { name: "Date (UTC)" })).toBeInTheDocument();
    // English month names whatever the browser's language
    expect(screen.getByRole("cell", { name: "15 Dec" })).toBeInTheDocument();
  });
});
