import { screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import API from "../api";
import { apiError, HEALTH } from "../test/fixtures";
import { renderWithProviders } from "../test/render";
import Home from "./Home";

vi.mock("../api", () => ({ default: { post: vi.fn(), get: vi.fn() } }));

const ARTICLE = "The Senate voted on Tuesday to approve the spending bill.";

async function analyze(model) {
  await userEvent.type(screen.getByPlaceholderText(/paste a news article/i), ARTICLE);
  if (model) await userEvent.selectOptions(screen.getByLabelText("Model"), model);
  await userEvent.click(screen.getByRole("button", { name: /analyze article/i }));
}

describe("Prediction workflow", () => {
  beforeEach(() => {
    vi.mocked(API.post).mockReset();
    vi.mocked(API.get).mockReset().mockResolvedValue({ data: HEALTH });
  });

  it("offers only the models the API has loaded", async () => {
    renderWithProviders(<Home />);
    const option = await screen.findByRole("option", { name: "DistilBERT (not available)" });
    expect(option).toBeDisabled();
    expect(screen.getByRole("option", { name: "Logistic Regression" })).toBeEnabled();
  });

  it("sends the article and chosen model, then shows the result", async () => {
    vi.mocked(API.post).mockResolvedValue({
      data: {
        prediction: "FAKE",
        confidence: 0.87,
        fake_probability: 0.87,
        model: "svm",
        processing_ms: 6.1,
        explanation: {
          method: "linear_contribution",
          directional: true,
          terms: [{ term: "shocking", weight: 0.4, direction: "FAKE" }],
        },
      },
    });
    renderWithProviders(<Home />);
    await analyze("svm");

    expect(API.post).toHaveBeenCalledWith("/predict", { text: ARTICLE, model: "svm" });
    expect(await screen.findByText("87.0%")).toBeInTheDocument();
    expect(screen.getByText("Linear SVM (calibrated) says")).toBeInTheDocument();
    expect(screen.getByText(/processed in 6\.1 ms/)).toBeInTheDocument();
    expect(screen.getByText("shocking")).toBeInTheDocument();
    expect(screen.getByText(/statistical signals the model learned/i)).toBeInTheDocument();
    expect(
      screen.getByText(/resembles FAKE articles in the training data.*not the chance that the claims are false/),
    ).toBeInTheDocument();
  });

  it("defaults to Logistic Regression", async () => {
    vi.mocked(API.post).mockReturnValue(new Promise(() => {}));
    renderWithProviders(<Home />);
    await analyze();
    expect(API.post).toHaveBeenCalledWith("/predict", { text: ARTICLE, model: "logistic" });
    expect(screen.getByRole("button", { name: /analyzing/i })).toBeDisabled();
  });

  it("shows the backend's error message", async () => {
    vi.mocked(API.post).mockImplementation(() =>
      Promise.reject(apiError("Model 'svm' is unavailable (not loaded).", 503)),
    );
    renderWithProviders(<Home />);
    await analyze("svm");
    expect(await screen.findByText("Model 'svm' is unavailable (not loaded).")).toBeInTheDocument();
  });

  it("shows a fallback message when the backend is unreachable", async () => {
    vi.mocked(API.post).mockImplementation(() => Promise.reject(new Error("Network Error")));
    renderWithProviders(<Home />);
    await analyze();
    expect(await screen.findByText(/is the backend running/i)).toBeInTheDocument();
  });
});
