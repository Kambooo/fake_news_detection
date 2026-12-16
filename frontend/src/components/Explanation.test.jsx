import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import Explanation from "./Explanation";

const linear = {
  method: "linear_contribution",
  directional: true,
  terms: [
    { term: "watch", weight: 0.4, direction: "FAKE" },
    { term: "said", weight: -0.6, direction: "REAL" },
  ],
};

describe("Explanation", () => {
  it("renders nothing without an explanation", () => {
    const { container } = render(<Explanation explanation={null} />);
    expect(container).toBeEmptyDOMElement();
  });

  it("groups linear-model terms by direction", () => {
    render(<Explanation explanation={linear} />);
    expect(screen.getByText("Towards FAKE")).toBeInTheDocument();
    expect(screen.getByText("Towards REAL")).toBeInTheDocument();
    expect(screen.getByText("watch")).toBeInTheDocument();
    expect(screen.getByText("said")).toBeInTheDocument();
  });

  it("labels Random Forest terms as undirected", () => {
    render(
      <Explanation
        explanation={{
          method: "importance_weighted",
          directional: false,
          terms: [{ term: "video", weight: 0.01, direction: null }],
        }}
      />,
    );
    expect(screen.getByText("Most influential terms")).toBeInTheDocument();
    expect(screen.queryByText("Towards FAKE")).not.toBeInTheDocument();
  });

  it("names the neural model whose gradients it shows", () => {
    const gradient = { ...linear, method: "gradient_x_input" };
    const { rerender } = render(<Explanation explanation={gradient} model="bilstm" />);
    expect(screen.getByText(/pushed the BiLSTM towards each label/)).toBeInTheDocument();
    rerender(<Explanation explanation={gradient} model="distilbert" />);
    expect(screen.getByText(/pushed DistilBERT towards each label/)).toBeInTheDocument();
  });

  it("always shows the not-a-fact-check disclaimer", () => {
    render(<Explanation explanation={{ ...linear, terms: [] }} />);
    expect(screen.getByText(/not a fact-check/i)).toBeInTheDocument();
  });
});
