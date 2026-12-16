import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest";

import API from "./api";
import App from "./App";
import { fakeGet } from "./test/fixtures";
import { renderWithProviders } from "./test/render";

vi.mock("./api", () => ({ default: { get: vi.fn(), post: vi.fn(), delete: vi.fn() } }));

describe("Navigation", () => {
  // Every page but Analyze is lazy-loaded. Import them up front, so a slow
  // first compile (Recharts) does not use up findByRole's one-second wait.
  beforeAll(async () => {
    const pages = import.meta.glob(["./pages/*.jsx", "!./pages/*.test.jsx"]);
    await Promise.all(Object.values(pages).map((load) => load()));
  });

  beforeEach(() => {
    window.history.pushState({}, "", "/");
    vi.mocked(API.get).mockReset().mockImplementation(fakeGet);
  });

  it("starts on the analyze page", () => {
    renderWithProviders(<App />, { router: false });
    expect(screen.getByRole("heading", { level: 1, name: "Analyze an article" })).toBeInTheDocument();
  });

  it.each([
    ["Compare models", "Compare models"],
    ["Explainability", "Explainability"],
    ["Claim check", "Claim check"],
    ["Dashboard", "Dashboard"],
    ["Analytics", "Analytics"],
    ["History", "Prediction history"],
    ["Model performance", "Model performance"],
    ["About & methodology", "About & methodology"],
  ])("the %s link opens its page", async (link, heading) => {
    renderWithProviders(<App />, { router: false });
    const nav = screen.getByRole("navigation");

    await userEvent.click(within(nav).getByRole("link", { name: link }));

    expect(await screen.findByRole("heading", { level: 1, name: heading })).toBeInTheDocument();
    expect(within(nav).getByRole("link", { name: link })).toHaveAttribute("aria-current", "page");
  });
});
