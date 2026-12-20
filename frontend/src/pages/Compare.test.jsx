import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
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
    processing_ms: 4.25,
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
        text_profile: { kind: "news", signals: [] },
      },
    });
    render(<Compare />, { wrapper: MemoryRouter });
    await submit();

    expect(API.post).toHaveBeenCalledWith("/compare", { text: ARTICLE });
    expect(screen.queryByRole("note", { name: "Not a news article" })).not.toBeInTheDocument();
    expect(await screen.findByText(/majority says FAKE \(2 of 3\)/)).toBeInTheDocument();
    expect(screen.getByText("Logistic Regression")).toBeInTheDocument();
    expect(screen.getByText("Random Forest")).toBeInTheDocument();
    const rows = screen.getAllByRole("row").slice(1); // skip the header
    expect(rows).toHaveLength(3);
    expect(rows.map((row) => row.textContent.includes("FAKE"))).toEqual([true, true, false]);
    expect(screen.getAllByText("4.3 ms")).toHaveLength(3);
    // one score per model, P(FAKE) under its own name: 30% for the REAL verdict, not its 70% confidence
    expect(screen.getByRole("columnheader", { name: /P\(unreliable-source style\)/ })).toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: "Confidence" })).not.toBeInTheDocument();
    expect(rows[2]).toHaveTextContent("30.0%");
    expect(rows[2]).not.toHaveTextContent("70.0%");
    // what the score means, and that DistilBERT does not use the TF-IDF features
    expect(screen.getByText(/It is not the chance that the claims are false/)).toBeInTheDocument();
    expect(screen.getByText(/BiLSTM and DistilBERT do not use these word features/)).toBeInTheDocument();
  });

  it("warns that the models judge a personal message by its informal style", async () => {
    vi.mocked(API.post).mockResolvedValue({
      data: {
        results: [result("logistic", "FAKE", 0.9), result("svm", "FAKE", 0.95)],
        agreement: "unanimous",
        consensus: "FAKE",
        fake_votes: 2,
        real_votes: 0,
        mean_fake_probability: 0.93,
        unavailable_models: [],
        text_profile: { kind: "conversational", signals: ["personal_relations", "lowercase_starts"] },
      },
    });
    render(<Compare />, { wrapper: MemoryRouter });
    await submit();

    const note = await screen.findByRole("note", { name: "Not a news article" });
    expect(note).toHaveTextContent("about friends or family; sentences starting in lower case");
  });

  it("shows the backend's validation message", async () => {
    // axios rejects with an Error carrying the HTTP response
    const error = Object.assign(new Error("Request failed with status code 422"), {
      response: { data: { detail: [{ msg: "Value error, Text must be at least 20 characters." }] } },
    });
    vi.mocked(API.post).mockImplementation(() => Promise.reject(error));
    render(<Compare />, { wrapper: MemoryRouter });
    await submit();

    expect(await screen.findByText("Text must be at least 20 characters.")).toBeInTheDocument();
  });
});
