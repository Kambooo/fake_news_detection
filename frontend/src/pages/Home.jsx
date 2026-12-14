import { useState } from "react";
import API from "../api";
import Explanation from "../components/Explanation";
import { apiErrorMessage, formatProbability, MODEL_LABELS } from "../format";

function Home() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [model, setModel] = useState("logistic");

  const analyzeNews = async () => {
    if (!text.trim()) return;

    setLoading(true);

    try {
      const response = await API.post("/predict", {
        text,
        model
      });

      setResult(response.data);
    } catch (error) {
      console.error(error);
      alert(apiErrorMessage(error, "Prediction failed. Is the backend running?"));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-100 flex justify-center items-center p-6">
      <div className="bg-white rounded-2xl shadow-xl p-8 w-full max-w-4xl">

        <h1 className="text-4xl font-bold text-center mb-6">
          Fake News Detector
        </h1>

        <select
            value={model}
            onChange={(e) =>
                setModel(e.target.value)
            }
            className="border rounded-lg p-2"
        >

            <option value="logistic">
                Logistic Regression
            </option>

            <option value="svm">
                SVM
            </option>

            <option value="random_forest">
                Random Forest
            </option>

        </select>

        <textarea
          className="w-full h-64 border border-gray-300 rounded-xl p-4 focus:outline-none focus:ring-2 focus:ring-blue-500"
          placeholder="Paste a news article here..."
          value={text}
          onChange={(e) => setText(e.target.value)}
        />

        <button
          onClick={analyzeNews}
          className="w-full mt-4 bg-blue-600 hover:bg-blue-700 text-white font-semibold py-3 rounded-xl transition"
        >
          Analyze Article
        </button>

        {loading && (
          <div className="text-center mt-6">
            <p className="text-lg">Analyzing...</p>
          </div>
        )}

        {result && (
          <div className="mt-8 border rounded-xl p-6">

            <h2 className="text-2xl font-bold mb-4">
              Result
            </h2>

            <p className="mb-4 text-gray-600">
                Model Used:
                <strong> {MODEL_LABELS[result.model] ?? result.model}</strong>
            </p>

            <p
              className={`text-3xl font-bold ${
                result.prediction === "FAKE"
                  ? "text-red-600"
                  : "text-green-600"
              }`}
            >
              {result.prediction}
            </p>

            <p className="mt-3 text-lg">
              Confidence: {formatProbability(result.confidence)}
            </p>

            <div className="mt-4 w-full bg-gray-200 rounded-full h-4">
              <div
                className={`h-4 rounded-full ${
                  result.prediction === "FAKE"
                    ? "bg-red-500"
                    : "bg-green-500"
                }`}
                style={{
                  width: `${result.confidence * 100}%`,
                }}
              />
            </div>

            <Explanation explanation={result.explanation} />

          </div>
        )}

      </div>
    </div>
  );
}

export default Home;