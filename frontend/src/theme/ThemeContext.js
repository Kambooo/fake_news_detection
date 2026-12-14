import { createContext, useContext } from "react";
import { CHART_TOKENS } from "./tokens";

export const ThemeContext = createContext({
  theme: "light",
  toggleTheme: () => {},
});

export function useTheme() {
  return useContext(ThemeContext);
}

export function useChartTokens() {
  return CHART_TOKENS[useTheme().theme];
}
