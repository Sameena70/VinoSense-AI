import { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, type OverviewResponse } from '../services/api';

export function OverviewPage() {
  const [data, setData] = useState<OverviewResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.getOverview().then(setData).catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="p-6 bg-red-50 border border-red-200 rounded-xl text-red-700">Error: {error}</div>;
  if (!data) return <div className="p-8 text-slate-500">Loading project overview...</div>;

  const kpis = [
    { label: 'Original UCI Records', value: data.dataset.raw_combined.toLocaleString(), sub: `${data.dataset.raw_red.toLocaleString()} Red · ${data.dataset.raw_white.toLocaleString()} White` },
    { label: 'Cleaned Dataset', value: data.dataset.cleaned_combined.toLocaleString(), sub: `${data.dataset.cleaned_red.toLocaleString()} Red · ${data.dataset.cleaned_white.toLocaleString()} White` },
    { label: 'Best Regression (Test R²)', value: data.best_regression.test_r2.toFixed(4), sub: `Tuned RF · RMSE ${data.best_regression.test_rmse.toFixed(4)}` },
    { label: 'Best Classification (Macro F1)', value: data.best_classification.test_macro_f1.toFixed(4), sub: `Tuned RF · Acc ${(data.best_classification.test_accuracy * 100).toFixed(2)}%` },
  ];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">VinoSense AI Overview</h1>
        <p className="text-sm text-slate-600 mt-1">Intelligent Wine Quality Prediction System — UCI Wine Quality Dataset (11 Physicochemical Features + Wine Type)</p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {kpis.map((k) => (
          <div key={k.label} className="bg-white rounded-xl border border-slate-200 p-5 shadow-sm">
            <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">{k.label}</p>
            <p className="text-2xl font-bold text-[#6B1D2F] mt-2">{k.value}</p>
            <p className="text-xs text-slate-500 mt-1">{k.sub}</p>
          </div>
        ))}
      </div>

      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm">
        <h2 className="text-lg font-semibold text-slate-900 mb-4">Quality Score Distribution by Wine Type (Cleaned Dataset)</h2>
        <div className="h-80">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data.quality_distribution}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis dataKey="quality" />
              <YAxis />
              <Tooltip />
              <Legend />
              <Bar dataKey="red" name="Red Wine" fill="#6B1D2F" radius={[4, 4, 0, 0]} />
              <Bar dataKey="white" name="White Wine" fill="#D4A373" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
