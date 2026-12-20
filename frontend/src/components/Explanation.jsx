import TermList from "./TermList";

const METHOD_NOTE = {
  linear_contribution:
    "Terms in this article that pushed the model towards each label (TF-IDF weight × the model's weight for the term).",
  importance_weighted:
    "Terms in this article the Random Forest relied on most (TF-IDF weight × feature importance). This model does not say which label a term points to.",
  gradient_x_input:
    "Words that pushed the model towards each label (gradient × input, summed per word; an approximation).",
};

const GRADIENT_NOTE = {
  bilstm:
    "Words that pushed the BiLSTM towards each label (gradient × input, summed per word; an approximation). The BiLSTM reads only about the first 300 words of an article.",
  distilbert:
    "Words that pushed DistilBERT towards each label (gradient × input, summed per word; an approximation). DistilBERT reads only about the first 200 words of an article.",
};

function Explanation({ explanation, model, title = "Why this result?" }) {
  if (!explanation) return null;

  const { directional, terms, method } = explanation;
  const note =
    (method === "gradient_x_input" && GRADIENT_NOTE[model]) ||
    (METHOD_NOTE[method] ?? METHOD_NOTE[directional ? "linear_contribution" : "importance_weighted"]);

  return (
    <div className="mt-6 border-t border-line pt-6">
      <h3 className="text-xl font-bold mb-1">{title}</h3>
      <p className="mb-4 text-sm muted">{note}</p>

      {terms.length === 0 ? (
        <p className="text-sm muted">
          {method === "gradient_x_input"
            ? "No content words stood out for this article."
            : "None of the article's words are in the model's vocabulary."}
        </p>
      ) : directional ? (
        <div className="grid md:grid-cols-2 gap-6">
          <TermList
            title="Towards FAKE"
            terms={terms.filter((t) => t.direction === "FAKE")}
            barClass="bg-fake"
          />
          <TermList
            title="Towards REAL"
            terms={terms.filter((t) => t.direction === "REAL")}
            barClass="bg-real"
          />
        </div>
      ) : (
        <TermList
          title="Most influential terms"
          terms={terms}
          barClass="bg-ink-2"
        />
      )}

      <p className="notice mt-4 text-xs">
        These terms are statistical signals the model learned from its
        training dataset, not evidence about whether the article is true.
        The result is not a fact-check: verify claims with reliable sources.
      </p>
    </div>
  );
}

export default Explanation;
