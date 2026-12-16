import { render, screen } from "@testing-library/react";
import { lazy, Suspense } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";

import PageErrorBoundary from "./PageErrorBoundary";

describe("PageErrorBoundary", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("shows the page when nothing fails", () => {
    render(
      <PageErrorBoundary>
        <h1>Model performance</h1>
      </PageErrorBoundary>,
    );

    expect(screen.getByRole("heading", { name: "Model performance" })).toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });

  it("shows a notice with a reload button when a page's code cannot be downloaded", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {}); // React reports the caught error
    const Page = lazy(() => Promise.reject(new TypeError("Failed to fetch dynamically imported module")));

    render(
      <PageErrorBoundary>
        <Suspense fallback={<p>Loading</p>}>
          <Page />
        </Suspense>
      </PageErrorBoundary>,
    );

    expect(await screen.findByRole("alert")).toHaveTextContent("This page could not be shown.");
    expect(screen.getByRole("button", { name: "Reload page" })).toBeInTheDocument();
  });
});
