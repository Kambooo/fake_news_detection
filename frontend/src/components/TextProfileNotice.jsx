const SIGNAL_TEXT = {
  first_person: "written in the first person",
  personal_relations: "about friends or family",
  chat_words: "chat words such as “lol” or “tbh”",
  lowercase_starts: "sentences starting in lower case",
};

/**
 * Shown when the API's text_profile says the text reads like a chat message
 * or a personal post rather than a news article. The style models were
 * trained on news from reliable and unreliable sites only, so on such a text
 * their verdict reflects the informal wording, not whether it is true.
 */
function TextProfileNotice({ profile, className = "" }) {
  if (profile?.kind !== "conversational") return null;
  const signals = profile.signals.map((s) => SIGNAL_TEXT[s] ?? s);

  return (
    <div className={`notice ${className}`} role="note" aria-label="Not a news article">
      <p className="font-semibold">This reads like a personal message, not a news article</p>
      <p className="mt-1 text-sm">
        The style models learned the writing of news sites only, so informal wording
        pushes them towards FAKE whether the text is true or not. Read the style verdict
        as “not written like a reliable news site” and use the claim check for the facts.
      </p>
      {signals.length > 0 && (
        <p className="mt-1 text-xs muted">Found: {signals.join("; ")}.</p>
      )}
    </div>
  );
}

export default TextProfileNotice;
