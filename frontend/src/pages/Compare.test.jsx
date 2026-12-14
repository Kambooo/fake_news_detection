import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import API from "../api";
import Compare from "./Compare";

vi.mock("../api", () => ({ default: { post: vi.fn() } }));

const ARTICLE = "The Senate voted on Tuesday to approve the spending bill.";

function result(model, prediction, fakeProbability) {
  return {
    model,
    prediction,
    fake_probability: fakeProbability,
    confidence: prediction === "FAKE" ? fakeProbability : 1 - fakeProbability,
  };
}

async function submit() {
  await userEvent.type(screen.getByPlaceholderText(/paste a news article/i), ARTICLE);
  await userEvent.click(screen.getByRole("button", { name: /compare all models/i }));
}

describe("Compare page", () => {
  beforeEach(() => {
    vi.mocked(API.post).mockReset();
  });

  it("shows each model's verdict and the majority", async () => {
    vi.mocked(API.post).mockResolvedValue({
      data: {
        results: [
          result("logistic", "FAKE", 0.8),
          result("svm", "FAKE", 0.7),
          result("random_forest", "REAL", 0.3),
        ],
        agreement: "majority",
        consensus: "FAKE",
        fake_votes: 2,
        real_votes: 1,
        mean_fake_probability: 0.6,
        unavailable_models: [],
      },
    });
    render(<Compare />);
    await submit();

    expect(API.post).toHaveBeenCalledWith("/compare", { text: ARTICLE });
    expect(await screen.findByText(/majority says FAKE \(2 of 3\)/)).toBeInTheDocument();
    expect(screen.getByText("Logistic Regression")).toBeInTheDocument();
    expect(screen.getByText("Random Forest")).toBeInTheDocument();
    // two FAKE verdict badges (the scale under each card also says "FAKE")
    const badges = screen.getAllByText("FAKE").filter((el) => el.className.includes("rounded-full"));
    expect(badges).toHaveLength(2);
  });

  it("shows the backend's validation message", async () => {
    // axios rejects with an Error carrying the HTTP response
    const error = Object.assign(new Error("Request failed with status code 422"), {
      response: { data: { detail: [{ msg: "Value error, Text must be at least 20 characters." }] } },
    });
    vi.mocked(API.post).mockImplementation(() => Promise.reject(error));
    render(<Compare />);
    await submit();

    expect(await screen.findByText("Text must be at least 20 characters.")).toBeInTheDocument();
  });
});
