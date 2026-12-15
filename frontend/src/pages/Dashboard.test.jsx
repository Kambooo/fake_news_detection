import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import API from "../api";
import { fakeGet } from "../test/fixtures";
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
    expect(tile("Average confidence")).toHaveTextContent("80.5%");
    expect(screen.getByText("Article number 1 about the budget")).toBeInTheDocument();
    // model performance dot plot: best F1 is highlighted
    expect(screen.getByText("93.0%")).toHaveClass("font-semibold");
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
