import { useEffect, useId, useRef } from "react";

const FOCUSABLE =
  'button:not([disabled]), [href], input, select, textarea, [tabindex]:not([tabindex="-1"])';

/**
 * Accessible modal: closes on Escape or backdrop click, keeps Tab focus
 * inside, and returns focus to the element that opened it.
 */
export function Modal({ title, onClose, children, footer, size = "max-w-lg" }) {
  const titleId = useId();
  const panel = useRef(null);
  // Read onClose through a ref so a new function on every parent render
  // does not re-run the effect (which would move focus).
  const close = useRef(onClose);
  useEffect(() => {
    close.current = onClose;
  });

  useEffect(() => {
    const opener = document.activeElement;
    const first = panel.current?.querySelector("[data-autofocus]") ??
      panel.current?.querySelector(FOCUSABLE);
    first?.focus();

    const onKey = (event) => {
      if (event.key === "Escape") {
        close.current();
      } else if (event.key === "Tab" && panel.current) {
        const items = [...panel.current.querySelectorAll(FOCUSABLE)];
        if (items.length === 0) return;
        const [head, tail] = [items[0], items[items.length - 1]];
        if (event.shiftKey && document.activeElement === head) {
          event.preventDefault();
          tail.focus();
        } else if (!event.shiftKey && document.activeElement === tail) {
          event.preventDefault();
          head.focus();
        }
      }
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      opener?.focus?.();
    };
  }, []);

  return (
    <div className="fixed inset-0 z-40 flex items-center justify-center p-4">
      <div className="fade-in absolute inset-0 bg-black/50" onClick={onClose} aria-hidden="true" />
      <div
        ref={panel}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className={`modal-enter relative flex max-h-[90vh] w-full ${size} flex-col rounded-xl border border-line bg-surface shadow-xl`}
      >
        <div className="flex items-start justify-between gap-4 border-b border-line px-6 py-4">
          <h2 id={titleId} className="text-lg font-semibold">
            {title}
          </h2>
          <button onClick={onClose} className="text-2xl leading-none text-ink-2 hover:text-ink" aria-label="Close">
            ×
          </button>
        </div>
        <div className="overflow-y-auto px-6 py-4">{children}</div>
        {footer && (
          <div className="flex justify-end gap-3 border-t border-line px-6 py-4">{footer}</div>
        )}
      </div>
    </div>
  );
}

/** Yes/no confirmation. Focus starts on Cancel so Enter never deletes by accident. */
export function ConfirmDialog({ title, message, confirmLabel = "Delete", busy, onConfirm, onCancel }) {
  return (
    <Modal
      title={title}
      onClose={onCancel}
      size="max-w-md"
      footer={
        <>
          <button className="btn-secondary" onClick={onCancel} data-autofocus>
            Cancel
          </button>
          <button className="btn-danger" onClick={onConfirm} disabled={busy}>
            {busy ? "Working…" : confirmLabel}
          </button>
        </>
      }
    >
      <p>{message}</p>
    </Modal>
  );
}
