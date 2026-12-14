import { useEffect, useState } from "react";
import { ThemeContext } from "./ThemeContext";

function initialTheme() {
  // index.html already applied the class before first paint.
  return document.documentElement.classList.contains("dark") ? "dark" : "light";
}

function ThemeProvider({ children }) {
  const [theme, setTheme] = useState(initialTheme);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);

  const toggleTheme = () => {
    setTheme((current) => {
      const next = current === "dark" ? "light" : "dark";
      try {
        localStorage.setItem("theme", next);
      } catch {
        // storage unavailable (private mode): theme still applies for this visit
      }
      return next;
    });
  };

  return (
    <ThemeContext.Provider value={{ theme, toggleTheme }}>
      {children}
    </ThemeContext.Provider>
  );
}

export default ThemeProvider;
