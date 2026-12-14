function Models() {

  const models = [
    {
      name: "Logistic Regression",
      accuracy: "98.56%",
      precision: "98.40%",
      recall: "98.70%",
      f1: "98.55%"
    },
    {
      name: "SVM",
      accuracy: "99.10%",
      precision: "99.00%",
      recall: "99.20%",
      f1: "99.10%"
    },
    {
      name: "Random Forest",
      accuracy: "98.20%",
      precision: "98.10%",
      recall: "98.30%",
      f1: "98.20%"
    }
  ];

  return (
    <div className="p-8">

      <h1 className="text-4xl font-bold mb-8">
        Model Comparison
      </h1>

      <div className="bg-white rounded-xl shadow overflow-hidden">

        <table className="w-full">

          <thead className="bg-slate-800 text-white">

            <tr>
              <th className="p-4 text-left">
                Model
              </th>

              <th className="p-4">
                Accuracy
              </th>

              <th className="p-4">
                Precision
              </th>

              <th className="p-4">
                Recall
              </th>

              <th className="p-4">
                F1 Score
              </th>
            </tr>

          </thead>

          <tbody>

            {models.map((model) => (

              <tr
                key={model.name}
                className="border-b hover:bg-slate-50"
              >
                <td className="p-4 font-semibold">
                  {model.name}
                </td>

                <td className="p-4 text-center">
                  {model.accuracy}
                </td>

                <td className="p-4 text-center">
                  {model.precision}
                </td>

                <td className="p-4 text-center">
                  {model.recall}
                </td>

                <td className="p-4 text-center">
                  {model.f1}
                </td>
              </tr>

            ))}

          </tbody>

        </table>

      </div>

    </div>
  );
}

export default Models;