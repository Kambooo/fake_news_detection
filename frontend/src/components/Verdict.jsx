/** FAKE / REAL badge: coloured dot carries identity, text stays in ink. */
function Verdict({ value, size = "sm" }) {
  const isFake = value === "FAKE";
  const sizes = {
    sm: "px-2.5 py-0.5 text-sm",
    lg: "px-4 py-1.5 text-2xl",
  };

  return (
    <span
      className={`inline-flex items-center gap-2 rounded-full font-bold ${sizes[size]} ${
        isFake ? "bg-fake/15" : "bg-real/15"
      }`}
    >
      <span
        className={`inline-block rounded-full ${size === "lg" ? "h-3 w-3" : "h-2 w-2"} ${
          isFake ? "bg-fake" : "bg-real"
        }`}
        aria-hidden="true"
      />
      {value}
    </span>
  );
}

export default Verdict;
