import { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../services/api';

export function ModelPerformancePage() {
  const [metrics, setMetrics] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.getModelMetrics().then(setMetrics).catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="p-6 bg-red-50 border border-red-200 rounded-xl text-red-700">Error: {error}</div>;
  if (!metrics) return <div className="p-8 text-slate-500">Loading model metrics...</div>;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Model Performance & Selection</h1>
        <p className="text-sm text-slate-600 mt-1">5-Fold Cross-Validation (4,256 train) and Untouched Test Set (1,064 test) Results</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm">
          <h2 className="text-lg font-semibold text-slate-900 mb-4">Regression: CV RMSE vs. Test RMSE</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={metrics.regression}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="model" tick={{ fontSize: 10 }} interval={0} angle={-15} textAnchor="end" height={60} />
                <YAxis />
                <Tooltip />
                <Legend />
                <Bar dataKey="cv_rmse_mean" name="CV RMSE" fill="#94A3B8" />
                <Bar dataKey="test_rmse" name="Test RMSE" fill="#6B1D2F" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm">
          <h2 className="text-lg font-semibold text-slate-900 mb-4">Classification: CV Macro F1 vs. Test Macro F1</h2>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={metrics.classification}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="model" tick={{ fontSize: 10 }} interval={0} angle={-15} textAnchor="end" height={60} />
                <YAxis domain={[0, 0.8]} />
                <Tooltip />
                <Legend />
                <Bar dataKey="cv_macro_f1_mean" name="CV Macro F1" fill="#94A3B8" />
                <Bar dataKey="test_macro_f1" name="Test Macro F1" fill="#2A9D8F" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm">
        <h2 className="text-lg font-semibold text-slate-900 mb-2">Why Tuned Random Forests Were Selected</h2>
        <p className="text-sm text-slate-600">
          Unconstrained Decision Trees memorized the training set (Test R² -0.1423, Test Macro F1 0.5028). Tuning depth and leaf constraints improved Decision Trees, while
          <strong> TunedRandomForestRegressor</strong> achieved the lowest CV RMSE (0.6893) and highest Test R² (0.4200), and
          <strong> TunedRandomForestClassifier</strong> achieved the highest CV Macro F1 (0.5857) and Test Accuracy (64.29%).
        </p>
      </div>
    </div>
  );
}
