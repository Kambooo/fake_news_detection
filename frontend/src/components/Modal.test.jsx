import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";

import { ConfirmDialog } from "./Modal";

function renderDialog(props = {}) {
  const handlers = { onConfirm: vi.fn(), onCancel: vi.fn() };
  render(
    <>
      <button>Opener</button>
      <ConfirmDialog title="Delete it?" message="This cannot be undone." {...handlers} {...props} />
    </>,
  );
  return handlers;
}

describe("ConfirmDialog", () => {
  it("is a labelled modal dialog with focus on Cancel", () => {
    renderDialog();
    const dialog = screen.getByRole("dialog", { name: "Delete it?" });
    expect(dialog).toHaveAttribute("aria-modal", "true");
    expect(screen.getByRole("button", { name: "Cancel" })).toHaveFocus();
  });

  it("confirms and cancels", async () => {
    const { onConfirm, onCancel } = renderDialog();
    await userEvent.click(screen.getByRole("button", { name: "Delete" }));
    expect(onConfirm).toHaveBeenCalledOnce();
    await userEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(onCancel).toHaveBeenCalledOnce();
  });

  it("closes on Escape", async () => {
    const { onCancel } = renderDialog();
    await userEvent.keyboard("{Escape}");
    expect(onCancel).toHaveBeenCalledOnce();
  });

  it("keeps Tab focus inside the dialog", async () => {
    renderDialog();
    await userEvent.tab(); // Cancel -> Delete
    expect(screen.getByRole("button", { name: "Delete" })).toHaveFocus();
    await userEvent.tab(); // wraps to the first control (the close button)
    expect(screen.getByRole("button", { name: "Close" })).toHaveFocus();
    await userEvent.tab({ shift: true }); // and back to the last
    expect(screen.getByRole("button", { name: "Delete" })).toHaveFocus();
  });

  it("disables the confirm button while busy", () => {
    renderDialog({ busy: true });
    expect(screen.getByRole("button", { name: "Working…" })).toBeDisabled();
  });
});
