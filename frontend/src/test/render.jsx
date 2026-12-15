import { render } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";

import ThemeProvider from "../theme/ThemeProvider";
import { ToastProvider } from "../toast/ToastProvider";

/** Render inside the app's providers (theme, notifications, router). */
export function renderWithProviders(ui, { route = "/", router = true } = {}) {
  function Providers({ children }) {
    const content = router ? <MemoryRouter initialEntries={[route]}>{children}</MemoryRouter> : children;
    return (
      <ThemeProvider>
        <ToastProvider>{content}</ToastProvider>
      </ThemeProvider>
    );
  }
  return render(ui, { wrapper: Providers });
}
