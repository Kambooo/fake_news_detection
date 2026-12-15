import { useCallback, useMemo, useRef, useState } from "react";

import { ToastContext } from "./ToastContext";

const DURATION_MS = 4000;

const STYLE = {
  success: { bar: "bg-real", label: "Done" },
  error: { bar: "bg-red-600", label: "Error" },
};

/** Small, auto-dismissing notifications, announced to screen readers. */
export function ToastProvider({ children }) {
  const [toasts, setToasts] = useState([]);
  const nextId = useRef(1);

  const dismiss = useCallback((id) => {
    setToasts((current) => current.filter((t) => t.id !== id));
  }, []);

  const show = useCallback(
    (kind, message) => {
      const id = nextId.current++;
      setToasts((current) => [...current, { id, kind, message }]);
      setTimeout(() => dismiss(id), DURATION_MS);
    },
    [dismiss],
  );

  const api = useMemo(
    () => ({
      success: (message) => show("success", message),
      error: (message) => show("error", message),
    }),
    [show],
  );

  return (
    <ToastContext.Provider value={api}>
      {children}
      <div
        aria-live="polite"
        className="pointer-events-none fixed bottom-4 right-4 z-50 flex w-80 max-w-[calc(100vw-2rem)] flex-col gap-2"
      >
        {toasts.map((t) => (
          <div
            key={t.id}
            role={t.kind === "error" ? "alert" : "status"}
            className="toast-enter pointer-events-auto flex overflow-hidden rounded-lg border border-line bg-surface shadow-lg"
          >
            <span className={`w-1 shrink-0 ${STYLE[t.kind].bar}`} aria-hidden="true" />
            <p className="flex-1 px-3 py-2.5 text-sm">
              <span className="sr-only">{STYLE[t.kind].label}: </span>
              {t.message}
            </p>
            <button
              onClick={() => dismiss(t.id)}
              className="px-3 text-ink-2 hover:text-ink"
              aria-label="Dismiss notification"
            >
              ×
            </button>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
}
