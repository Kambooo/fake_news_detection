import { MODEL_LABELS } from "../format";
import { useModelStatus } from "../useModelStatus";

/** Model picker; models the API has not loaded are shown but disabled. */
function ModelSelect({ value, onChange, id, exclude = [], className = "text-sm muted" }) {
  const { loaded } = useModelStatus();

  return (
    <label className={className} htmlFor={id}>
      Model
      <select id={id} className="field mt-1 block" value={value} onChange={(e) => onChange(e.target.value)}>
        {Object.entries(MODEL_LABELS)
          .filter(([key]) => !exclude.includes(key))
          .map(([key, label]) => {
            const unavailable = loaded !== null && !loaded.has(key);
            return (
              <option key={key} value={key} disabled={unavailable}>
                {unavailable ? `${label} (not available)` : label}
              </option>
            );
          })}
      </select>
    </label>
  );
}

export default ModelSelect;
