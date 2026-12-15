import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import HighlightedText from "./HighlightedText";

const marks = () => [...document.querySelectorAll("mark")].map((m) => [m.textContent, m.title]);

describe("HighlightedText", () => {
  it("marks every occurrence of the terms' words, case-insensitively", () => {
    render(
      <HighlightedText
        text="Watch the White House. Officials said the house was empty."
        terms={[
          { term: "watch", weight: 0.3, direction: "FAKE" },
          { term: "white house", weight: -0.5, direction: "REAL" },
        ]}
        directional
      />,
    );
    expect(marks()).toEqual([
      ["Watch", "Pushed towards FAKE"],
      ["White", "Pushed towards REAL"],
      ["House", "Pushed towards REAL"],
      ["house", "Pushed towards REAL"],
    ]);
    // unmarked text is kept as is
    expect(screen.getByText(/Officials said the/)).toBeInTheDocument();
  });

  it("gives a word in several terms the direction of the strongest one", () => {
    render(
      <HighlightedText
        text="president said"
        terms={[
          { term: "president", weight: 0.1, direction: "FAKE" },
          { term: "president said", weight: -0.9, direction: "REAL" },
        ]}
        directional
      />,
    );
    expect(marks()[0]).toEqual(["president", "Pushed towards REAL"]);
  });

  it("marks undirected terms for the Random Forest", () => {
    render(
      <HighlightedText text="budget vote" terms={[{ term: "budget", weight: 0.01, direction: null }]} directional={false} />,
    );
    expect(marks()).toEqual([["budget", "Influential term"]]);
  });
});
