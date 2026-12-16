import { screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import API from "../api";
import { CLAIM_ARTICLE, CLAIM_CHECK, fakeGet, HEALTH } from "../test/fixtures";
import { renderWithProviders } from "../test/render";
import Claims from "./Claims";

vi.mock("../api", () => ({ default: { get: vi.fn(), post: vi.fn(), delete: vi.fn() } }));

async function check(text) {
  await userEvent.click(screen.getByLabelText("Article"));
  await userEvent.paste(text);
  await userEvent.click(screen.getByRole("button", { name: "Check claims" }));
}

describe("Claim check page", () => {
  beforeEach(() => {
    vi.mocked(API.get).mockReset().mockImplementation(fakeGet);
    vi.mocked(API.post).mockReset();
    vi.mocked(API.delete).mockReset();
  });

  it("checks the trimmed article and marks each claim in it", async () => {
    vi.mocked(API.post).mockResolvedValue({ data: CLAIM_CHECK });
    renderWithProviders(<Claims />);
    await check(`  ${CLAIM_ARTICLE}\n`);

    // the offsets index into the text the API received, so the page sends it trimmed
    expect(API.post).toHaveBeenCalledWith("/verify-claims", { text: CLAIM_ARTICLE });
    const marks = await screen.findAllByTitle(/^Claim \d: /);
    expect(marks.map((m) => [m.textContent, m.title])).toEqual([
      ["Berlin is the capital of Germany, officials said on Monday.", "Claim 1: Supported"],
      ["Mount Everest is the highest mountain in Africa.", "Claim 2: Contradicted"],
      ["The council approved 60 million euros on Tuesday.", "Claim 3: Not enough evidence"],
    ]);

    const result = screen.getByRole("region", { name: "Claim check result" });
    // reported speech: only what was said is checked
    expect(within(result).getByText("Checked: “Berlin is the capital of Germany”")).toBeInTheDocument();
    // the deciding passage is shown with its source; the other one waits behind "All evidence"
    expect(within(result).getByText("Berlin is the capital and largest city of Germany.")).toBeVisible();
    expect(within(result).getByText("Berlin is a global city of culture, politics, media and science.")).not.toBeVisible();
    expect(within(result).getAllByRole("link", { name: "Berlin" })[0]).toHaveAttribute(
      "href",
      "https://en.wikipedia.org/wiki/Berlin",
    );
    expect(within(result).getByText(/4 sentences, 3 check-worthy; skipped: 1 opinion/)).toBeInTheDocument();
    // the saved list is reloaded so the new check appears in it
    expect(API.get).toHaveBeenCalledTimes(3);
  });

  it("opens and deletes saved checks", async () => {
    vi.mocked(API.delete).mockResolvedValue({ status: 204 });
    renderWithProviders(<Claims />);
    const saved = await screen.findByRole("region", { name: "Saved claim checks" });
    expect(await within(saved).findByText(/1 supported · 1 contradicted · 1 not enough evidence/)).toBeInTheDocument();

    await userEvent.click(within(saved).getByRole("button", { name: "Open claim check 7" }));
    expect(API.get).toHaveBeenCalledWith("/claim-checks/7");
    expect(await screen.findByTitle("Claim 2: Contradicted")).toHaveTextContent(
      "Mount Everest is the highest mountain in Africa.",
    );
    // the list is below the result, so focus (and the view) moves to it
    expect(screen.getByRole("region", { name: "Claim check result" })).toHaveFocus();

    await userEvent.click(within(saved).getByRole("button", { name: "Delete claim check 7" }));
    const dialog = screen.getByRole("dialog", { name: "Delete this claim check?" });
    await userEvent.click(within(dialog).getByRole("button", { name: "Delete" }));
    expect(API.delete).toHaveBeenCalledWith("/claim-checks/7");
    expect(await screen.findByText("Claim check deleted.")).toBeInTheDocument();
    // the deleted check was the one shown, so it is no longer shown
    expect(screen.queryByRole("region", { name: "Claim check result" })).not.toBeInTheDocument();
  });

  it("is disabled, with the reason, when the server has no claim check", async () => {
    const off = {
      ...HEALTH,
      claim_check: {
        available: false,
        reason: "PyTorch and transformers are not installed (pip install -r requirements-dl.txt)",
        nli_model: null,
        embedder: null,
        sources: null,
      },
    };
    vi.mocked(API.get).mockImplementation((url) => (url === "/health" ? Promise.resolve({ data: off }) : fakeGet(url)));
    renderWithProviders(<Claims />);

    expect(await screen.findByText(/not available on this server: PyTorch and transformers/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Check claims" })).toBeDisabled();
  });

  it("says which services receive the text", async () => {
    const withKey = { ...HEALTH, claim_check: { ...HEALTH.claim_check, sources: { wikipedia: true, factcheck: true } } };
    vi.mocked(API.get).mockImplementation((url) => (url === "/health" ? Promise.resolve({ data: withKey }) : fakeGet(url)));
    renderWithProviders(<Claims />);

    expect(
      await screen.findByText(/to Wikipedia and the claims themselves to Google Fact Check Tools/),
    ).toBeInTheDocument();
  });
});
