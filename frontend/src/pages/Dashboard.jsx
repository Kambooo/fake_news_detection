import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import API from "../api";
import { StatTile } from "../components/charts";
import Verdict from "../components/Verdict";
import { apiErrorMessage, formatProbability, MODEL_LABELS } from "../format";

/** Two-part share as one 100% bar: clearer than a pie for FAKE vs REAL. */
function ShareBar({ fake, real }) {
  const total = fake + real;
  const fakePct = total ? (fake / total) * 100 : 0;
  const realPct = total ? 100 - fakePct : 0;

  return (
    <div>
      <div className="flex h-6 w-full gap-0.5 overflow-hidden rounded-md bg-surface-2">
        {realPct > 0 && (
          <div className="h-full bg-real" style={{ width: `${realPct}%` }} />
        )}
        {fakePct > 0 && (
          <div className="h-full bg-fake" style={{ width: `${fakePct}%` }} />
        )}
      </div>
      <div className="mt-3 flex justify-between text-sm">
        <span className="flex items-center gap-2">
          <span className="h-3 w-3 rounded-sm bg-real" aria-hidden="true" />
          REAL <strong className="tabular-nums">{real.toLocaleString()}</strong>
          <span className="muted">({realPct.toFixed(1)}%)</span>
        </span>
        <span className="flex items-center gap-2">
          <span className="h-3 w-3 rounded-sm bg-fake" aria-hidden="true" />
          FAKE <strong className="tabular-nums">{fake.toLocaleString()}</strong>
          <span className="muted">({fakePct.toFixed(1)}%)</span>
        </span>
      </div>
    </div>
  );
}

function Dashboard() {
  const [stats, setStats] = useState(null);
  const [recent, setRecent] = useState([]);
  const [error, setError] = useState("");

  useEffect(() => {
    Promise.all([API.get("/stats"), API.get("/history", { params: { page_size: 5 } })])
      .then(([statsResponse, historyResponse]) => {
        setStats(statsResponse.data);
        setRecent(historyResponse.data.items);
      })
      .catch((err) => {
        console.error(err);
        setError(apiErrorMessage(err, "Could not load the dashboard. Is the backend running?"));
      });
  }, []);

  if (error) {
    return (
      <div className="page">
        <p className="notice whitespace-pre-line">{error}</p>
      </div>
    );
  }

  if (!stats) {
    return <div className="page muted">Loading…</div>;
  }

  return (
    <div className="page">
      <h1 className="page-title">Dashboard</h1>
      <p className="page-subtitle">
        Overview of every saved prediction.{" "}
        <Link to="/analytics" className="text-accent underline-offset-2 hover:underline">
          Filter by date and model in Analytics →
        </Link>
      </p>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatTile label="Total predictions" value={stats.total_predictions.toLocaleString()} />
        <StatTile label="Labelled FAKE" value={stats.fake_count.toLocaleString()} />
        <StatTile label="Labelled REAL" value={stats.real_count.toLocaleString()} />
        <StatTile
          label="Average confidence"
          value={stats.total_predictions ? `${stats.avg_confidence.toFixed(1)}%` : "–"}
        />
      </div>

      <section className="card mt-6">
        <h2 className="mb-4 text-lg font-semibold">FAKE vs REAL</h2>
        {stats.total_predictions ? (
          <ShareBar fake={stats.fake_count} real={stats.real_count} />
        ) : (
          <p className="muted">
            No predictions yet. <Link to="/" className="text-accent hover:underline">Analyze an article</Link> to get started.
          </p>
        )}
      </section>

      <section className="card mt-6">
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-lg font-semibold">Recent predictions</h2>
          <Link to="/history" className="text-sm text-accent hover:underline">
            View all →
          </Link>
        </div>
        {recent.length === 0 ? (
          <p className="muted">Nothing here yet.</p>
        ) : (
          <ul className="divide-y divide-line">
            {recent.map((item) => (
              <li key={item.id} className="flex items-center gap-4 py-3">
                <Verdict value={item.prediction} />
                <p className="min-w-0 flex-1 truncate" title={item.preview}>
                  {item.preview}
                </p>
                <span className="hidden text-sm muted sm:inline">
                  {MODEL_LABELS[item.model] ?? item.model}
                </span>
                <span className="text-sm tabular-nums muted">
                  {formatProbability(item.confidence)}
                </span>
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}

export default Dashboard;
