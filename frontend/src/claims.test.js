import { describe, expect, it } from "vitest";

import { claimSegments, describeNumberCheck, describeSkipped, formatDuration, safeUrl } from "./claims";

const claim = (start, end, index = 0) => ({ index, start, end, verdict: "SUPPORTED" });

describe("claimSegments", () => {
  it("splits the text into plain parts and claims", () => {
    const text = "Intro. Paris is in France. Outro.";
    const segments = claimSegments(text, [claim(7, 26)]);
    expect(segments.map((s) => [s.text, Boolean(s.claim)])).toEqual([
      ["Intro. ", false],
      ["Paris is in France.", true],
      [" Outro.", false],
    ]);
  });

  it("counts offsets in code points, as the API does, not UTF-16 units", () => {
    // the emoji is one code point (Python) but two UTF-16 units (JavaScript)
    const text = "🙂 Paris is in France.";
    const [, marked] = claimSegments(text, [claim(2, 21)]);
    expect(marked.text).toBe("Paris is in France.");
  });

  it("sorts claims and skips overlapping or out-of-range ones", () => {
    const text = "One two three four five.";
    const segments = claimSegments(text, [claim(8, 13, 1), claim(0, 7, 0), claim(4, 10, 2), claim(20, 99, 3)]);
    expect(segments.filter((s) => s.claim).map((s) => [s.claim.index, s.text])).toEqual([
      [0, "One two"],
      [1, "three"],
    ]);
    expect(segments.map((s) => s.text).join("")).toBe(text);
  });

  it("returns the whole text when there are no claims", () => {
    expect(claimSegments("Nothing to check here.", [])).toEqual([{ text: "Nothing to check here." }]);
  });
});

describe("helpers", () => {
  it("describes skipped sentences", () => {
    expect(describeSkipped({ opinion: 2, no_signal: 1, new_reason: 1 })).toBe(
      "2 opinion, 1 no name, number or date, 1 new reason",
    );
    expect(describeSkipped({})).toBe("");
  });

  it("puts a number check into words", () => {
    expect(describeNumberCheck({ kind: "temperature", property: "boiling point", claim: "50 °C", passage: ["100 °C", "212 °F"] })).toBe(
      "Number check (boiling point): the claim says 50 °C; this passage says 100 °C, 212 °F.",
    );
    expect(describeNumberCheck({ kind: "year", property: "fell", claim: "1975", passage: ["1989"] })).toBe(
      "Date check (\u201cfell\u201d): the claim says 1975; this passage says 1989.",
    );
  });

  it("links only to http(s) addresses", () => {
    expect(safeUrl("https://en.wikipedia.org/wiki/Berlin")).toBe("https://en.wikipedia.org/wiki/Berlin");
    expect(safeUrl("javascript:alert(1)")).toBeNull();
    expect(safeUrl(null)).toBeNull();
  });

  it("formats the waiting time", () => {
    expect(formatDuration(0)).toBe("0 s");
    expect(formatDuration(59.6)).toBe("1 min 0 s");
    expect(formatDuration(97)).toBe("1 min 37 s");
  });
});
