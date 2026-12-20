import { describe, expect, it } from "vitest";

import { readBothSignals } from "./signals";

const summary = (supported, contradicted, checked = supported + contradicted) => ({
  supported,
  contradicted,
  claims_checked: checked,
});

describe("readBothSignals", () => {
  it("warns when a REAL style verdict meets a contradicted claim", () => {
    const reading = readBothSignals("REAL", summary(2, 1));
    expect(reading.tone).toBe("caution");
    expect(reading.title).toBe("Written like a reliable source, but Wikipedia contradicts 1 claim");
    expect(reading.text).toMatch(/a false claim in a news agency's style still looks REAL/);
  });

  it("says when a FAKE style verdict meets supported claims and no contradiction", () => {
    const reading = readBothSignals("FAKE", summary(2, 0));
    expect(reading.tone).toBe("neutral");
    expect(reading.title).toBe("Written like an unreliable source, but Wikipedia supports 2 claims");
  });

  it("hedges a contradiction under a FAKE verdict", () => {
    const reading = readBothSignals("FAKE", summary(1, 1));
    expect(reading.tone).toBe("caution");
    expect(reading.text).toMatch(/not proof that it is false/);
  });

  it("limits agreement to the supported claims", () => {
    expect(readBothSignals("REAL", summary(3, 0)).text).toMatch(/evidence for those claims only/);
  });

  it("falls back to the style verdict when nothing was decided or checked", () => {
    expect(readBothSignals("REAL", summary(0, 0, 4)).title).toMatch(/found no evidence either way/);
    expect(readBothSignals("FAKE", summary(0, 0, 0)).title).toMatch(/No claims could be checked/);
    expect(readBothSignals("REAL", undefined).text).toMatch(/is judged REAL, and a true one told casually FAKE/);
  });
});
