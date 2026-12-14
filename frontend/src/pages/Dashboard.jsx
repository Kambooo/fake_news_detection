import { useEffect, useState } from "react";
import API from "../api";

import {
  PieChart,
  Pie,
  Cell,
  Tooltip,
  ResponsiveContainer
} from "recharts";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis
} from "recharts";

function Dashboard() {

  const [stats, setStats] = useState(null);

  const chartData = stats
  ? [
      {
        name: "Fake",
        value: stats.fake_count
      },
      {
        name: "Real",
        value: stats.real_count
      }
    ]
  : [];

  useEffect(() => {
    fetchStats();
  }, []);

  const fetchStats = async () => {
    try {
      const response = await API.get("/stats");
      setStats(response.data);
    } catch (error) {
      console.error(error);
    }
  };

  if (!stats) {
    return (
      <div className="p-8">
        Loading...
      </div>
    );
  }

return (
  <div className="p-8">

    <h1 className="text-4xl font-bold mb-8">
      Dashboard
    </h1>

    {!stats ? (

      <p>Loading...</p>

    ) : (

      <>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">

          <div className="bg-white shadow rounded-xl p-6">

            <h2 className="text-lg text-gray-500">
              Total Predictions
            </h2>

            <p className="text-4xl font-bold mt-2">
              {stats.total_predictions}
            </p>

          </div>

          <div className="bg-white shadow rounded-xl p-6">

            <h2 className="text-lg text-gray-500">
              Fake News
            </h2>

            <p className="text-4xl font-bold text-red-600 mt-2">
              {stats.fake_count}
            </p>

          </div>

          <div className="bg-white shadow rounded-xl p-6">

            <h2 className="text-lg text-gray-500">
              Real News
            </h2>

            <p className="text-4xl font-bold text-green-600 mt-2">
              {stats.real_count}
            </p>

          </div>

          <div className="bg-white shadow rounded-xl p-6">

            <h2 className="text-lg text-gray-500">
                Avg Confidence
            </h2>

            <p className="text-4xl font-bold text-blue-600 mt-2">
                {stats.avg_confidence}%
            </p>

          </div>

        </div>

        <div className="mt-10 bg-white p-6 rounded-xl shadow">

          <h2 className="text-2xl font-bold mb-6">
            Fake vs Real Distribution
          </h2>

          <ResponsiveContainer
            width="100%"
            height={400}
          >
            <PieChart>

              <Pie
                data={chartData}
                dataKey="value"
                nameKey="name"
                outerRadius={130}
                label
              >

                <Cell fill="#ef4444" />

                <Cell fill="#22c55e" />

              </Pie>

              <Tooltip />

            </PieChart>

            <div className="mt-10 bg-white p-6 rounded-xl shadow">

                <h2 className="text-2xl font-bold mb-6">
                    Prediction Counts
                </h2>

                 <ResponsiveContainer
                    width="100%"
                    height={300}
                 >

                    <BarChart
                      data={[
                        {
                          name: "Fake",
                          count: stats.fake_count
                        },
                        {
                          name: "Real",
                          count: stats.real_count
                        }
                      ]}
                    >

                      <XAxis dataKey="name" />

                      <YAxis />

                      <Tooltip />

                      <Bar
                        dataKey="count"
                      />

                    </BarChart>

                  </ResponsiveContainer>

                </div>

          </ResponsiveContainer>

        </div>

      </>
    )}

  </div>
);
}

export default Dashboard;