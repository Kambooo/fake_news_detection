import { byModelOrder, formatMetric } from "../format";

/** A score with a thin data bar underneath (0.5–1.0 range, where the differences are). */
function ScoreCell({ value, highlight }) {
  const pct = Math.max(0, Math.min(1, (value - 0.5) / 0.5)) * 100;
  return (
    <td className="p-3 text-right tabular-nums">
      <span className={highlight ? "font-semibold" : ""}>{formatMetric(value)}</span>
      <div className="ml-auto mt-1 h-1.5 w-24 rounded-full bg-surface-2">
        <div className="h-1.5 rounded-full bg-accent" style={{ width: `${pct}%` }} />
      </div>
    </td>
  );
}

function CrossDataset({ data, servedSetup = "A" }) {
  if (!data) {
    return (
      <p className="notice">
        No cross-dataset results yet. Run <code>python -m data.download_welfake</code>{" "}
        and <code>python -m train.cross_dataset</code> in <code>backend/</code>.
      </p>
    );
  }

  const ext = data.external_dataset;
  const models = Object.entries(data.models).sort(byModelOrder(([key]) => key));

  // Headline: ISOT-only training (A) on its own test set vs. unseen sources.
  const gaps = models
    .filter(([, m]) => m.setups.A)
    .map(([, m]) => m.setups.A.test.isot.f1 - m.setups.A.test.external.f1);
  const avgGap = gaps.reduce((s, g) => s + g, 0) / gaps.length;

  return (
    <div className="space-y-4">
      <p>
        The models above were tested on articles from the same sources they were
        trained on. To measure how well they generalise, every model is also
        tested on <strong>{ext.unique_articles.toLocaleString()}</strong> articles from{" "}
        <a href={ext.source} className="text-accent hover:underline" target="_blank" rel="noreferrer">
          WELFake
        </a>{" "}
        that do not appear in ISOT (other fake and real news sources; {ext.isot_overlap_removed.toLocaleString()}{" "}
        overlapping articles removed). Trained on ISOT only, F1 drops by{" "}
        <strong>{(avgGap * 100).toFixed(1)} points</strong> on average on these unseen sources
        {servedSetup === "B"
          ? ", which is why the app's models are trained on ISOT + external data."
          : "."}
      </p>

      <div className="card overflow-x-auto p-0">
        <table className="w-full text-sm">
          <thead className="table-head">
            <tr>
              <th className="p-3">Model</th>
              <th className="p-3">Training data</th>
              <th className="p-3 text-right">Train size</th>
              <th className="p-3 text-right">
                F1 on ISOT test
                <div className="font-normal">{data.test_sets.isot.size.toLocaleString()} articles</div>
              </th>
              <th className="p-3 text-right">
                F1 on external test
                <div className="font-normal">{data.test_sets.external.size.toLocaleString()} articles</div>
              </th>
            </tr>
          </thead>
          <tbody>
            {models.map(([key, model]) =>
              Object.entries(model.setups).map(([setup, r], i) => (
                <tr
                  key={`${key}-${setup}`}
                  className={i === 0 ? "border-t-2 border-line" : "border-t border-line"}
                >
                  <td className="p-3 font-semibold">{i === 0 ? model.display_name : ""}</td>
                  <td className="p-3">
                    {data.setups[setup]}
                    {setup === servedSetup && <span className="ml-2 text-xs muted">(used by the app)</span>}
                  </td>
                  <td className="p-3 text-right tabular-nums muted">{r.train_size.toLocaleString()}</td>
                  <ScoreCell value={r.test.isot.f1} highlight={setup === servedSetup} />
                  <ScoreCell value={r.test.external.f1} highlight={setup === servedSetup} />
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      <p className="text-xs muted">
        Both test sets are held-out 20% stratified splits (seed {data.split.random_state}); no
        test article is used for training in any setup. External data: {ext.name}, {ext.license}.
        Bars span F1 0.5–1.0.
      </p>
    </div>
  );
}

export default CrossDataset;
