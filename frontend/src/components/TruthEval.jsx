import { byModelOrder } from "../format";
import ScoreDotPlot from "./ScoreDotPlot";

const RATINGS = ["true", "mostly-true", "half-true", "barely-true", "false", "pants-fire"];

const percent = (v) => `${(v * 100).toFixed(1)}%`;

/**
 * The served style models on LIAR's PolitiFact-rated statements
 * (ml_models/truth_eval.json, served by /models as truth_eval). Only the
 * main mapping is plotted: half-true is left out there.
 */
function TruthEval({ data, labels }) {
  if (!data) {
    return (
      <p className="notice">
        No results on fact-checked statements yet. Run{" "}
        <code>python -m data.download_liar</code> and <code>python -m train.truth_eval</code> in{" "}
        <code>backend/</code>.
      </p>
    );
  }

  const mapping = data.mappings.five_labels;
  const baseline = mapping.baseline;
  const models = Object.entries(data.models).sort(byModelOrder(([key]) => key));
  const label = (key, result) => labels[key] ?? result.display_name ?? key;
  const rows = (metric) =>
    models.map(([key, result]) => {
      const scores = result.five_labels;
      return {
        key,
        label: label(key, result),
        value: scores[metric],
        low: scores.intervals?.[metric]?.low,
        high: scores.intervals?.[metric]?.high,
      };
    });
  const accuracyRows = rows("accuracy");
  const aucRows = rows("roc_auc");
  const beaten = accuracyRows.filter((r) => r.low > baseline.majority_accuracy).length;
  const aboveChance = aucRows.filter((r) => r.low > 0.5).length;

  return (
    <div className="space-y-4">
      <p>
        The test articles above are labelled by their publisher. Here the same models score{" "}
        <strong>{mapping.statements.toLocaleString()}</strong> one-sentence statements from{" "}
        <a href={data.dataset.source} className="text-accent hover:underline" target="_blank" rel="noreferrer">
          LIAR
        </a>
        , each rated by PolitiFact: {mapping.FAKE.join(", ")} count as FAKE, {mapping.REAL.join(" and ")}{" "}
        as REAL{mapping.left_out.length > 0 && `, ${mapping.left_out.join(", ")} is left out`}. Nothing
        was trained on them. Answering {baseline.majority_class} every time is right{" "}
        {percent(baseline.majority_accuracy)} of the time, and the 95% accuracy interval of{" "}
        {beaten === 0 ? "no model" : `${beaten} of ${models.length} models`} lies above that. The
        ROC-AUC interval of{" "}
        {aboveChance === models.length ? "every model" : `${aboveChance} of ${models.length} models`} lies
        above 0.5: a weak signal. A writing style says little about whether a single claim is true.
      </p>

      <div className="grid gap-6 md:grid-cols-2">
        <div className="card">
          <ScoreDotPlot
            title="Accuracy on LIAR"
            rows={[
              ...accuracyRows,
              {
                key: "baseline",
                label: `Always ${baseline.majority_class}`,
                value: baseline.majority_accuracy,
              },
            ]}
            format={percent}
          />
        </div>
        <div className="card">
          <ScoreDotPlot
            title="ROC-AUC on LIAR"
            rows={[...aucRows, { key: "chance", label: "Chance", value: 0.5 }]}
            format={(v) => v.toFixed(3)}
          />
        </div>
      </div>

      <div className="card overflow-x-auto p-0">
        <table className="w-full text-sm">
          <caption className="p-3 text-left text-sm muted">
            Mean P(unreliable-source style) by PolitiFact rating, all{" "}
            {data.dataset.statements.toLocaleString()} statements. Rising from left to right would mean
            the style follows the rating.
          </caption>
          <thead className="table-head">
            <tr>
              <th className="p-3 text-left">Model</th>
              {RATINGS.map((rating) => (
                <th key={rating} className="p-3 text-right">
                  {rating}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {models.map(([key, result]) => (
              <tr key={key} className="border-t border-line">
                <td className="p-3 font-semibold">{label(key, result)}</td>
                {RATINGS.map((rating) => (
                  <td key={rating} className="p-3 text-right tabular-nums">
                    {result.by_rating?.[rating] ? percent(result.by_rating[rating].mean_p_fake) : "–"}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-xs muted">
        {data.note} Statements found in the training data were removed (
        {data.dataset.in_training_data.inside_an_article + data.dataset.in_training_data.same_text}).
        LIAR is for research use only, so the app stores the scores, not the statements.
      </p>
    </div>
  );
}

export default TruthEval;
