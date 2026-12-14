import { useEffect, useState } from "react";
import API from "../api";

function History() {
  const [history, setHistory] = useState([]);

  useEffect(() => {
    loadHistory();
  }, []);

  const loadHistory = async () => {
    try {
      const response = await API.get("/history");
      setHistory(response.data);
    } catch (error) {
      console.error(error);
    }
  };

  const clearHistory = async () => {
    const confirmed = window.confirm(
      "Are you sure you want to delete all history?"
    );

    if (!confirmed) return;

    try {
      await API.delete("/history");
      setHistory([]);
    } catch (error) {
      console.error(error);
    }
  };

  if (history.length === 0) {
    return (
      <div className="min-h-screen bg-slate-100 p-8">
        <div className="max-w-6xl mx-auto bg-white rounded-xl shadow-lg p-6">
          <h1 className="text-4xl font-bold mb-6">
            Prediction History
          </h1>

          <button
            onClick={clearHistory}
            className="mb-6 bg-red-600 text-white px-4 py-2 rounded-lg"
          >
            Clear History
          </button>

          <p className="text-gray-500">
            No predictions yet.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-slate-100 p-8">
      <div className="max-w-6xl mx-auto bg-white rounded-xl shadow-lg p-6">

        <div className="flex justify-between items-center mb-6">
          <h1 className="text-4xl font-bold">
            Prediction History
          </h1>

          <button
            onClick={clearHistory}
            className="bg-red-600 hover:bg-red-700 text-white px-4 py-2 rounded-lg"
          >
            Clear History
          </button>
        </div>

        <table className="w-full overflow-hidden rounded-xl">

          <thead>
            <tr className="bg-slate-800 text-white">
              <th className="border p-3">Article</th>
              <th className="border p-3">Prediction</th>
              <th className="border p-3">Confidence</th>
              <th className="border p-3">Date</th>
            </tr>
          </thead>

          <tbody>
            {history.map((item) => (
              <tr key={item.id}>

                <td className="border p-3 max-w-xs">
                  <div className="truncate">
                    {item.article}
                  </div>
                </td>

                <td className="border p-3">
                  <span
                    className={`px-3 py-1 rounded-full font-bold ${
                      item.prediction === "FAKE"
                        ? "bg-red-100 text-red-700"
                        : "bg-green-100 text-green-700"
                    }`}
                  >
                    {item.prediction}
                  </span>
                </td>

                <td className="border p-3">
                  <span className="bg-blue-100 text-blue-700 px-3 py-1 rounded-full">
                    {(item.confidence * 100).toFixed(2)}%
                  </span>
                </td>

                <td className="border p-3">
                  {new Date(item.created_at).toLocaleString()}
                </td>

              </tr>
            ))}
          </tbody>

        </table>

      </div>
    </div>
  );
}

export default History;