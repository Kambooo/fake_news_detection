import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { useTheme } from "./ThemeContext";
import ThemeProvider from "./ThemeProvider";

function Toggle() {
  const { theme, toggleTheme } = useTheme();
  return <button onClick={toggleTheme}>{theme}</button>;
}

describe("ThemeProvider", () => {
  it("starts from the class set by index.html", () => {
    document.documentElement.classList.add("dark");
    render(<ThemeProvider><Toggle /></ThemeProvider>);
    expect(screen.getByRole("button")).toHaveTextContent("dark");
  });

  it("toggles the html class and remembers the choice", async () => {
    render(<ThemeProvider><Toggle /></ThemeProvider>);
    await userEvent.click(screen.getByRole("button", { name: "light" }));

    expect(document.documentElement).toHaveClass("dark");
    expect(localStorage.getItem("theme")).toBe("dark");
  });
});
