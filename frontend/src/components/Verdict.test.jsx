import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import Verdict from "./Verdict";

describe("Verdict", () => {
  it("always shows the label as text, not only as colour", () => {
    render(<Verdict value="FAKE" />);
    expect(screen.getByText("FAKE")).toBeInTheDocument();
  });

  it("uses the REAL colour token for REAL", () => {
    render(<Verdict value="REAL" />);
    expect(screen.getByText("REAL")).toHaveClass("bg-real/15");
  });
});
