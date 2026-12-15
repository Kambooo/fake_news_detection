import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { useToast } from "./ToastContext";
import { ToastProvider } from "./ToastProvider";

function Buttons() {
  const toast = useToast();
  return (
    <>
      <button onClick={() => toast.success("Saved.")}>ok</button>
      <button onClick={() => toast.error("Failed.")}>fail</button>
    </>
  );
}

describe("Toasts", () => {
  afterEach(() => vi.useRealTimers());

  it("announces success as status and errors as alert", async () => {
    render(<ToastProvider><Buttons /></ToastProvider>);
    await userEvent.click(screen.getByRole("button", { name: "ok" }));
    await userEvent.click(screen.getByRole("button", { name: "fail" }));
    expect(screen.getByRole("status")).toHaveTextContent("Saved.");
    expect(screen.getByRole("alert")).toHaveTextContent("Failed.");
  });

  it("can be dismissed", async () => {
    render(<ToastProvider><Buttons /></ToastProvider>);
    await userEvent.click(screen.getByRole("button", { name: "ok" }));
    await userEvent.click(screen.getByRole("button", { name: "Dismiss notification" }));
    expect(screen.queryByText("Saved.")).not.toBeInTheDocument();
  });

  it("disappears by itself after a few seconds", () => {
    vi.useFakeTimers();
    render(<ToastProvider><Buttons /></ToastProvider>);
    act(() => screen.getByRole("button", { name: "ok" }).click());
    expect(screen.getByText("Saved.")).toBeInTheDocument();
    act(() => vi.advanceTimersByTime(4000));
    expect(screen.queryByText("Saved.")).not.toBeInTheDocument();
  });

  it("requires the provider", () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    expect(() => render(<Buttons />)).toThrow(/ToastProvider/);
    vi.mocked(console.error).mockRestore();
  });
});
