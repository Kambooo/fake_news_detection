function TermList({ title, terms, colorClass }) {
  if (terms.length === 0) return null;

  const max = Math.max(...terms.map((t) => Math.abs(t.weight)));

  return (
    <div>
      <h4 className={`font-semibold mb-2 ${colorClass.text}`}>{title}</h4>
      <ul className="space-y-1">
        {terms.map((t) => (
          <li key={t.term} className="flex items-center gap-2 text-sm">
            <span className="w-36 truncate" title={t.term}>
              {t.term}
            </span>
            <div className="flex-1 bg-gray-100 rounded h-3">
              <div
                className={`h-3 rounded ${colorClass.bar}`}
                style={{ width: `${(Math.abs(t.weight) / max) * 100}%` }}
              />
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Explanation({ explanation }) {
  if (!explanation) return null;

  const { directional, terms } = explanation;

  return (
    <div className="mt-6 border-t pt-6">
      <h3 className="text-xl font-bold mb-1">Why this result?</h3>
      <p className="text-sm text-gray-600 mb-4">
        {directional
          ? "Terms in this article that pushed the model towards each label (TF-IDF weight × model coefficient)."
          : "Terms in this article the Random Forest relied on most (TF-IDF weight × feature importance). This model does not say which label a term points to."}
      </p>

      {terms.length === 0 ? (
        <p className="text-sm text-gray-500">
          None of the article's words are in the model's vocabulary.
        </p>
      ) : directional ? (
        <div className="grid md:grid-cols-2 gap-6">
          <TermList
            title="Towards FAKE"
            terms={terms.filter((t) => t.direction === "FAKE")}
            colorClass={{ text: "text-red-600", bar: "bg-red-400" }}
          />
          <TermList
            title="Towards REAL"
            terms={terms.filter((t) => t.direction === "REAL")}
            colorClass={{ text: "text-green-600", bar: "bg-green-400" }}
          />
        </div>
      ) : (
        <TermList
          title="Most influential terms"
          terms={terms}
          colorClass={{ text: "text-slate-700", bar: "bg-slate-400" }}
        />
      )}

      <p className="mt-4 text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-3">
        These terms are statistical signals the model learned from its
        training dataset, not evidence about whether the article is true.
        The result is not a fact-check: verify claims with reliable sources.
      </p>
    </div>
  );
}

export default Explanation;
