import { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../services/api';

export function FeatureInsightsPage() {
  const [data, setData] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.getFeatureImportance().then(setData).catch((e) => setError(e.message));
  }, []);

  if (error) return <div className="p-6 bg-red-50 border border-red-200 rounded-xl text-red-700">Error: {error}</div>;
  if (!data) return <div className="p-8 text-slate-500">Loading feature insights...</div>;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Feature Insights</h1>
        <p className="text-sm text-slate-600 mt-1">Native impurity-based and test-set permutation importance (Phase 11)</p>
      </div>

      <div className="p-4 bg-amber-50 border border-amber-200 rounded-xl text-xs text-amber-900">
        <strong>Interpretation Note:</strong> Feature importance measures how much the model relies on each feature for predictions. It does <strong>not</strong> prove that a feature causes wine quality to change.
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm">
          <h2 className="text-lg font-semibold text-slate-900 mb-4">Regression: Permutation Importance</h2>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.regression_permutation} layout="vertical" margin={{ left: 110 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" />
                <YAxis type="category" dataKey="feature" width={120} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="importance_mean" name="Mean RMSE Increase" fill="#6B1D2F" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm">
          <h2 className="text-lg font-semibold text-slate-900 mb-4">Classification: Permutation Importance</h2>
          <div className="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.classification_permutation} layout="vertical" margin={{ left: 110 }}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis type="number" />
                <YAxis type="category" dataKey="feature" width={120} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="importance_mean" name="Mean Macro F1 Decrease" fill="#2A9D8F" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
