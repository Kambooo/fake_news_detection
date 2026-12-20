import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import API from "../api";
import { apiError, CLAIM_CHECK, HEALTH } from "../test/fixtures";
import { renderWithProviders } from "../test/render";
import Home from "./Home";

vi.mock("../api", () => ({ default: { post: vi.fn(), get: vi.fn() } }));

const ARTICLE = "The Senate voted on Tuesday to approve the spending bill.";

const PREDICTION = {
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
  text_profile: { kind: "news", signals: [] },
};

async function analyze(model, text = ARTICLE) {
  await userEvent.type(screen.getByPlaceholderText(/paste a news article/i), text);
  if (model) await userEvent.selectOptions(screen.getByLabelText("Model"), model);
  await userEvent.click(screen.getByRole("button", { name: /analyze article/i }));
}

/** /predict answers with PREDICTION; /verify-claims with `claims` (a value or a function). */
function answer(claims) {
  vi.mocked(API.post).mockImplementation((url) =>
    url === "/predict" ? Promise.resolve({ data: PREDICTION }) : typeof claims === "function" ? claims() : claims,
  );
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
    vi.mocked(API.post).mockResolvedValue({ data: PREDICTION });
    renderWithProviders(<Home />);
    await analyze("svm");

    expect(API.post).toHaveBeenCalledWith("/predict", { text: ARTICLE, model: "svm" });
    const style = await screen.findByRole("region", { name: "Writing style" });
    expect(within(style).getByText("P(unreliable-source style)").nextElementSibling).toHaveTextContent("87.0%");
    expect(screen.getByText("Linear SVM (calibrated) says")).toBeInTheDocument();
    expect(screen.getByText(/processed in 6\.1 ms/)).toBeInTheDocument();
    expect(screen.getByText("shocking")).toBeInTheDocument();
    expect(screen.getByText(/statistical signals the model learned/i)).toBeInTheDocument();
    expect(
      screen.getByText(/resembles the articles from unreliable sites in the training data.*not the chance that the claims are false/),
    ).toBeInTheDocument();
  });

  it("shows P(FAKE), not the verdict's confidence, for a REAL verdict", async () => {
    vi.mocked(API.post).mockResolvedValue({
      data: { ...PREDICTION, prediction: "REAL", confidence: 0.8, fake_probability: 0.2 },
    });
    renderWithProviders(<Home />);
    await analyze();

    const style = await screen.findByRole("region", { name: "Writing style" });
    expect(within(style).getByText("P(unreliable-source style)").nextElementSibling).toHaveTextContent("20.0%");
  });

  it("says when the text reads like a personal message, not news", async () => {
    vi.mocked(API.post).mockResolvedValue({
      data: { ...PREDICTION, text_profile: { kind: "conversational", signals: ["first_person", "chat_words"] } },
    });
    renderWithProviders(<Home />);
    await analyze();

    const note = await screen.findByRole("note", { name: "Not a news article" });
    expect(note).toHaveTextContent(/informal wording pushes them towards FAKE whether the text is true or not/);
    expect(note).toHaveTextContent("Found: written in the first person; chat words");
  });

  it("shows no such note for a news article", async () => {
    vi.mocked(API.post).mockResolvedValue({ data: PREDICTION });
    renderWithProviders(<Home />);
    await analyze();

    await screen.findByRole("region", { name: "Writing style" });
    expect(screen.queryByRole("note", { name: "Not a news article" })).not.toBeInTheDocument();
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

describe("Claim check after a prediction", () => {
  beforeEach(() => {
    vi.mocked(API.post).mockReset();
    vi.mocked(API.get).mockReset().mockResolvedValue({ data: HEALTH });
  });

  it("runs only when asked, on the analysed text, and shows a verdict per claim", async () => {
    answer(Promise.resolve({ data: CLAIM_CHECK }));
    renderWithProviders(<Home />);
    await analyze(undefined, `  ${ARTICLE}  `);

    const panel = await screen.findByRole("region", { name: "Claim check" });
    expect(API.post).toHaveBeenCalledTimes(1); // nothing is sent to Wikipedia on its own
    expect(within(panel).getByText(/search terms taken from the article's claims to Wikipedia;/)).toBeInTheDocument();

    await userEvent.click(within(panel).getByRole("button", { name: "Check claims" }));

    expect(API.post).toHaveBeenLastCalledWith("/verify-claims", { text: ARTICLE });
    const claims = await within(panel).findByRole("list", { name: "Checked claims" });
    expect(within(claims).getAllByText(/^Claim \d$/)).toHaveLength(3);
    const everest = within(claims).getByText("Mount Everest is the highest mountain in Africa.").closest("li");
    expect(within(everest).getByText("Contradicted")).toBeInTheDocument();
    expect(within(everest).getByText("Decided the verdict")).toBeInTheDocument();
    expect(within(panel).getByText("No passage was close enough to the claim to decide.")).toBeInTheDocument();
    expect(within(panel).getByText(/does not mean the claim is false/)).toBeInTheDocument();
    expect(within(panel).getByRole("button", { name: "Check claims again" })).toBeEnabled();
    // the writing-style verdict is unchanged
    expect(screen.getByText("Linear SVM (calibrated) says")).toBeInTheDocument();
    // FAKE style and a contradicted claim, read together
    const both = within(panel).getByRole("region", { name: "Reading both signals" });
    expect(both).toHaveTextContent("Both signals raise doubts: unreliable-source style, and 1 claim contradicted");
  });

  it("points out a contradicted claim under a REAL style verdict", async () => {
    vi.mocked(API.post).mockImplementation((url) =>
      Promise.resolve({ data: url === "/predict" ? { ...PREDICTION, prediction: "REAL", fake_probability: 0.1 } : CLAIM_CHECK }),
    );
    renderWithProviders(<Home />);
    await analyze();
    const panel = await screen.findByRole("region", { name: "Claim check" });
    expect(screen.getByRole("link", { name: "check the claims" })).toHaveAttribute("href", "#claims-title");
    await userEvent.click(within(panel).getByRole("button", { name: "Check claims" }));

    const both = await within(panel).findByRole("region", { name: "Reading both signals" });
    expect(both).toHaveTextContent("Written like a reliable source, but Wikipedia contradicts 1 claim");
  });

  it("shows progress while the check runs", async () => {
    answer(new Promise(() => {}));
    renderWithProviders(<Home />);
    await analyze();
    await userEvent.click(await screen.findByRole("button", { name: "Check claims" }));

    expect(screen.getByRole("button", { name: "Checking…" })).toBeDisabled();
    expect(screen.getByText("Checking claims…")).toBeInTheDocument();
    expect(screen.getByText(/can take over a minute/)).toBeInTheDocument();
  });

  it("says why the claim check is not available and disables it", async () => {
    vi.mocked(API.get).mockResolvedValue({
      data: {
        ...HEALTH,
        claim_check: { available: false, reason: "switched off (CLAIM_CHECK_ENABLED=0)", nli_model: null, embedder: null, sources: null },
      },
    });
    answer(Promise.resolve({ data: CLAIM_CHECK }));
    renderWithProviders(<Home />);
    await analyze();

    expect(
      await screen.findByText("The claim check is not available on this server: switched off (CLAIM_CHECK_ENABLED=0)."),
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Check claims" })).toBeDisabled();
  });

  it("shows the backend's message when no evidence could be retrieved", async () => {
    answer(() =>
      Promise.reject(apiError("Wikipedia could not be reached. No evidence could be retrieved; try again later.", 504)),
    );
    renderWithProviders(<Home />);
    await analyze();
    await userEvent.click(await screen.findByRole("button", { name: "Check claims" }));

    expect(await screen.findByText(/Wikipedia could not be reached\. No evidence could be retrieved/)).toBeInTheDocument();
  });

  it("clears the claim check when the next article is analysed", async () => {
    answer(Promise.resolve({ data: CLAIM_CHECK }));
    renderWithProviders(<Home />);
    await analyze();
    await userEvent.click(await screen.findByRole("button", { name: "Check claims" }));
    expect(await screen.findByRole("list", { name: "Checked claims" })).toBeInTheDocument();

    await userEvent.click(screen.getByRole("button", { name: /analyze article/i }));

    expect(await screen.findByRole("button", { name: "Check claims" })).toBeEnabled();
    expect(screen.queryByRole("list", { name: "Checked claims" })).not.toBeInTheDocument();
  });
});
