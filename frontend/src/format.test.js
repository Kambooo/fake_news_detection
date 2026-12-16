import { describe, expect, it } from "vitest";
import { apiErrorMessage, formatMetric, formatProbability, formatSeconds, styleProbability } from "./format";

describe("formatProbability", () => {
  it("never shows a rounded 100% or 0%", () => {
    expect(formatProbability(0.99996)).toBe(">99.9%");
    expect(formatProbability(0.00001)).toBe("<0.1%");
  });

  it("formats ordinary values with one decimal", () => {
    expect(formatProbability(0.7457)).toBe("74.6%");
  });

  it("shows a dash for missing values", () => {
    expect(formatProbability(null)).toBe("–");
    expect(formatProbability(Number.NaN)).toBe("–");
  });
});

describe("formatSeconds", () => {
  it("uses seconds below two minutes and minutes above", () => {
    expect(formatSeconds(48.5)).toBe("48.5 s");
    expect(formatSeconds(109.8)).toBe("109.8 s");
    expect(formatSeconds(2478.2)).toBe("41.3 min");
    expect(formatSeconds(null)).toBe("–");
  });
});

describe("formatMetric", () => {
  it("uses two decimals by default", () => {
    expect(formatMetric(0.98279)).toBe("98.28%");
    expect(formatMetric(undefined)).toBe("–");
  });
});

describe("apiErrorMessage", () => {
  it("joins FastAPI validation errors without the pydantic prefix", () => {
    const error = {
      response: {
        data: {
          detail: [
            { msg: "Value error, Text must be at least 20 characters." },
            { msg: "Input should be 'logistic', 'svm' or 'random_forest'" },
          ],
        },
      },
    };
    expect(apiErrorMessage(error, "fallback")).toBe(
      "Text must be at least 20 characters.\nInput should be 'logistic', 'svm' or 'random_forest'",
    );
  });

  it("uses a string detail, or the fallback when there is none", () => {
    expect(apiErrorMessage({ response: { data: { detail: "Database unavailable." } } }, "x")).toBe(
      "Database unavailable.",
    );
    expect(apiErrorMessage(new Error("Network Error"), "Is the backend running?")).toBe(
      "Is the backend running?",
    );
  });
});

describe("styleProbability", () => {
  it("uses P(FAKE) when the API sends it", () => {
    expect(styleProbability({ prediction: "REAL", confidence: 0.8, fake_probability: 0.2 })).toBe(0.2);
  });

  it("derives P(FAKE) from the verdict for saved predictions", () => {
    expect(styleProbability({ prediction: "FAKE", confidence: 0.9 })).toBe(0.9);
    expect(styleProbability({ prediction: "REAL", confidence: 0.75 })).toBe(0.25);
    expect(styleProbability({ prediction: "REAL", confidence: null })).toBeNull();
  });
});
