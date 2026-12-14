import { useEffect, useState } from "react";
import API from "../api";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer
} from "recharts";

function Analytics() {

  const [data, setData] = useState([]);

  useEffect(() => {
    API.get("/model-stats")
      .then((response) => setData(response.data))
      .catch((error) => console.error(error));
  }, []);

  return (
    <div className="p-8">

      <h1 className="text-4xl font-bold mb-8">
        Analytics
      </h1>

      <div className="bg-white rounded-xl shadow p-6">

        <ResponsiveContainer
          width="100%"
          height={400}
        >

          <BarChart data={data}>

            <XAxis dataKey="model" />

            <YAxis />

            <Tooltip />

            <Bar dataKey="count" />

          </BarChart>

        </ResponsiveContainer>

      </div>

    </div>
  );
}

export default Analytics;