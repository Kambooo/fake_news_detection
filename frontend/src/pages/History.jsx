import { useEffect, useState } from "react";

import API from "../api";
import Verdict from "../components/Verdict";
import { apiErrorMessage, formatProbability, MODEL_LABELS } from "../format";

function History() {
  const [history, setHistory] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    API.get("/history", { params: { page_size: 100 } })
      .then((response) => setHistory(response.data.items))
      .catch((err) => {
        console.error(err);
        setError(apiErrorMessage(err, "Could not load history. Is the backend running?"));
      });
  }, []);

  const clearHistory = async () => {
    if (!window.confirm("Are you sure you want to delete all history?")) return;

    try {
      await API.delete("/history");
      setHistory([]);
    } catch (err) {
      console.error(err);
      alert(apiErrorMessage(err, "Could not clear history."));
    }
  };

  return (
    <div className="page">
      <div className="mb-8 flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="page-title">Prediction History</h1>
          <p className="muted">The 100 most recent saved predictions.</p>
        </div>
        {history?.length > 0 && (
          <button onClick={clearHistory} className="btn-danger">
            Clear history
          </button>
        )}
      </div>

      {error ? (
        <p className="notice whitespace-pre-line">{error}</p>
      ) : !history ? (
        <p className="muted">Loading…</p>
      ) : history.length === 0 ? (
        <div className="card muted">No predictions yet.</div>
      ) : (
        <div className="card overflow-x-auto p-0">
          <table className="w-full text-sm">
            <thead className="table-head">
              <tr>
                <th className="p-3">Article</th>
                <th className="p-3">Verdict</th>
                <th className="p-3">Model</th>
                <th className="p-3 text-right">Confidence</th>
                <th className="p-3">Date</th>
              </tr>
            </thead>
            <tbody>
              {history.map((item) => (
                <tr key={item.id} className="border-t border-line">
                  <td className="max-w-md p-3">
                    <div className="truncate" title={item.preview}>
                      {item.preview}
                    </div>
                  </td>
                  <td className="p-3">
                    <Verdict value={item.prediction} />
                  </td>
                  <td className="whitespace-nowrap p-3 muted">
                    {MODEL_LABELS[item.model] ?? item.model ?? "–"}
                  </td>
                  <td className="p-3 text-right tabular-nums">
                    {formatProbability(item.confidence)}
                  </td>
                  <td className="whitespace-nowrap p-3 muted">
                    {new Date(`${item.created_at}Z`).toLocaleString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export default History;
