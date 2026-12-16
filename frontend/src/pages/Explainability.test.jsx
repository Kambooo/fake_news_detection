import { screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import API from "../api";
import { fakeGet } from "../test/fixtures";
import { renderWithProviders } from "../test/render";
import Explainability from "./Explainability";

vi.mock("../api", () => ({ default: { get: vi.fn(), post: vi.fn() } }));

const ARTICLE = "You must WATCH this video before it is deleted.";

describe("Explainability page", () => {
  beforeEach(() => {
    vi.mocked(API.get).mockReset().mockImplementation(fakeGet);
    vi.mocked(API.post).mockReset();
  });

  it("shows the not-a-fact-check notice", () => {
    renderWithProviders(<Explainability />);
    expect(screen.getAllByText(/not a fact check/i).length).toBeGreaterThan(0);
  });

  it("loads each model's overall terms", async () => {
    renderWithProviders(<Explainability />);
    expect(await screen.findByText("Strongest FAKE signals")).toBeInTheDocument();
    expect(API.get).toHaveBeenCalledWith("/models/logistic/features", { params: { top_n: 15 } });

    await userEvent.selectOptions(screen.getAllByLabelText("Model")[1], "svm");
    await waitFor(() =>
      expect(API.get).toHaveBeenCalledWith("/models/svm/features", { params: { top_n: 15 } }),
    );
  });

  it("explains an article and highlights its words", async () => {
    vi.mocked(API.post).mockResolvedValue({
      data: {
        prediction: "FAKE",
        confidence: 0.9,
        fake_probability: 0.9,
        model: "logistic",
        processing_ms: 3,
        explanation: {
          method: "linear_contribution",
          directional: true,
          terms: [
            { term: "watch", weight: 0.5, direction: "FAKE" },
            { term: "video", weight: 0.2, direction: "FAKE" },
          ],
        },
      },
    });
    renderWithProviders(<Explainability />);
    await userEvent.type(screen.getByLabelText("Article text"), ARTICLE);
    await userEvent.click(screen.getByRole("button", { name: "Explain" }));

    expect(API.post).toHaveBeenCalledWith("/explain", { text: ARTICLE, model: "logistic", top_n: 10 });
    expect(await screen.findByText("P(unreliable-source style)", { exact: false })).toHaveTextContent("90.0%");
    const marked = await screen.findAllByTitle("Pushed towards FAKE");
    expect(marked.map((m) => m.textContent)).toEqual(["WATCH", "video"]);
  });
});
