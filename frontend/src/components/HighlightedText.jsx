/**
 * The article with the words of the explanation's terms highlighted.
 * Terms are lower-cased words or two-word phrases from the cleaned text, so
 * each word of a term is marked wherever it occurs. A word in several terms
 * takes the direction of the strongest one.
 */
export default function HighlightedText({ text, terms, directional }) {
  const marks = new Map();
  for (const t of [...terms].sort((a, b) => Math.abs(a.weight) - Math.abs(b.weight))) {
    for (const word of t.term.split(" ")) marks.set(word, t.direction);
  }

  const style = (direction) =>
    !directional
      ? "bg-ink-2/20"
      : direction === "FAKE"
        ? "bg-fake/25 underline decoration-fake decoration-2"
        : "bg-real/20 underline decoration-real decoration-2 decoration-dotted";

  return (
    <p className="whitespace-pre-wrap rounded-lg bg-surface-2 p-4 text-sm leading-relaxed">
      {text.split(/([A-Za-z]+)/).map((part, i) => {
        const direction = marks.get(part.toLowerCase());
        if (direction === undefined) return part;
        return (
          <mark
            key={i}
            className={`rounded px-0.5 text-ink ${style(direction)}`}
            title={directional ? `Pushed towards ${direction}` : "Influential term"}
          >
            {part}
          </mark>
        );
      })}
    </p>
  );
}
