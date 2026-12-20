import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { lazy } from "react";
import { Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

import { renderWithProviders } from "../test/render";
import Layout from "./Layout";

function BrokenPage() {
  throw new Error("broken page");
}

function renderPages(pages) {
  return renderWithProviders(
    <Routes>
      <Route element={<Layout />}>
        {Object.entries(pages).map(([path, element]) => (
          <Route key={path} path={path} element={element} />
        ))}
      </Route>
    </Routes>,
  );
}

describe("Layout", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("shows a placeholder while a page's code downloads", () => {
    const PendingPage = lazy(() => new Promise(() => {}));
    renderPages({ "/": <PendingPage /> });

    expect(screen.getByRole("status", { name: "Loading" })).toBeInTheDocument();
    expect(screen.getByRole("navigation")).toBeInTheDocument();
  });

  it("a failed page does not stay failed after navigating to another page", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {}); // React reports the caught error
    renderPages({ "/": <BrokenPage />, "/compare": <h1>Compare models</h1> });
    expect(screen.getByRole("alert")).toHaveTextContent("This page could not be shown.");

    await userEvent.click(within(screen.getByRole("navigation")).getByRole("link", { name: "Compare models" }));

    expect(screen.getByRole("heading", { level: 1, name: "Compare models" })).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("closes the mobile menu with Escape", async () => {
    renderPages({ "/": <h1>Analyze an article</h1> });

    await userEvent.click(screen.getByRole("button", { name: "Open menu" }));
    expect(screen.getByRole("button", { name: "Close menu" })).toBeInTheDocument();

    await userEvent.keyboard("{Escape}");
    expect(screen.queryByRole("button", { name: "Close menu" })).not.toBeInTheDocument();
  });
});
