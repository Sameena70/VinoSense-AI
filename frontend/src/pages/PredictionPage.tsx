import { useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api, type ClassificationPrediction, type RegressionPrediction, type WinePredictionInput } from '../services/api';

const DEFAULT_INPUT: WinePredictionInput = {
  fixed_acidity: 7.4,
  volatile_acidity: 0.7,
  citric_acid: 0.0,
  residual_sugar: 1.9,
  chlorides: 0.076,
  free_sulfur_dioxide: 11.0,
  total_sulfur_dioxide: 34.0,
  density: 0.9978,
  pH: 3.51,
  sulphates: 0.56,
  alcohol: 9.4,
  wine_type: 'red',
};

const FIELD_META: Array<{ key: keyof Omit<WinePredictionInput, 'wine_type'>; label: string; min: number; max: number; step: number }> = [
  { key: 'fixed_acidity', label: 'Fixed Acidity (g/dm³)', min: 3.0, max: 17.0, step: 0.1 },
  { key: 'volatile_acidity', label: 'Volatile Acidity (g/dm³)', min: 0.05, max: 2.0, step: 0.01 },
  { key: 'citric_acid', label: 'Citric Acid (g/dm³)', min: 0.0, max: 2.0, step: 0.01 },
  { key: 'residual_sugar', label: 'Residual Sugar (g/dm³)', min: 0.5, max: 70.0, step: 0.1 },
  { key: 'chlorides', label: 'Chlorides (g/dm³)', min: 0.005, max: 0.7, step: 0.001 },
  { key: 'free_sulfur_dioxide', label: 'Free SO₂ (mg/dm³)', min: 1.0, max: 300.0, step: 1.0 },
  { key: 'total_sulfur_dioxide', label: 'Total SO₂ (mg/dm³)', min: 5.0, max: 450.0, step: 1.0 },
  { key: 'density', label: 'Density (g/cm³)', min: 0.98, max: 1.05, step: 0.0001 },
  { key: 'pH', label: 'pH', min: 2.5, max: 4.2, step: 0.01 },
  { key: 'sulphates', label: 'Sulphates (g/dm³)', min: 0.2, max: 2.5, step: 0.01 },
  { key: 'alcohol', label: 'Alcohol (% vol)', min: 7.5, max: 15.5, step: 0.1 },
];

export function PredictionPage() {
  const [form, setForm] = useState<WinePredictionInput>(DEFAULT_INPUT);
  const [regRes, setRegRes] = useState<RegressionPrediction | null>(null);
  const [clsRes, setClsRes] = useState<ClassificationPrediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const [r, c] = await Promise.all([api.predictRegression(form), api.predictClassification(form)]);
      setRegRes(r);
      setClsRes(c);
    } catch (err: any) {
      setError(err.message || 'Prediction failed');
    } finally {
      setLoading(false);
    }
  };

  const probData = clsRes
    ? ['Low', 'Medium', 'High'].map((k) => ({
        category: k,
        probability: Number(((clsRes.probabilities[k] ?? 0) * 100).toFixed(2)),
      }))
    : [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Wine Quality Prediction</h1>
        <p className="text-sm text-slate-600 mt-1">Real-time inference using the tuned Random Forest Regressor and Classifier</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <form onSubmit={handleSubmit} className="lg:col-span-2 bg-white rounded-xl border border-slate-200 p-6 shadow-sm space-y-4">
          <div className="flex items-center gap-4">
            <label className="text-sm font-semibold text-slate-700">Wine Type:</label>
            {(['red', 'white'] as const).map((t) => (
              <button
                type="button"
                key={t}
                onClick={() => setForm({ ...form, wine_type: t })}
                className={`px-4 py-1.5 rounded-lg text-sm font-medium capitalize ${
                  form.wine_type === t ? 'bg-[#6B1D2F] text-white' : 'bg-slate-100 text-slate-700'
                }`}
              >
                {t}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-4">
            {FIELD_META.map((f) => (
              <div key={f.key}>
                <label htmlFor={f.key} className="block text-xs font-medium text-slate-600 mb-1">
                  {f.label}
                </label>
                <input
                  id={f.key}
                  type="number"
                  min={f.min}
                  max={f.max}
                  step={f.step}
                  required
                  value={form[f.key]}
                  onChange={(e) => setForm({ ...form, [f.key]: parseFloat(e.target.value) })}
                  className="w-full rounded-lg border border-slate-300 px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-[#6B1D2F]"
                />
              </div>
            ))}
          </div>

          {error && <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-xs text-red-700">{error}</div>}

          <button
            type="submit"
            disabled={loading}
            className="px-6 py-2.5 bg-[#6B1D2F] text-white rounded-lg text-sm font-semibold hover:bg-[#541624] disabled:opacity-50"
          >
            {loading ? 'Predicting...' : 'Predict Wine Quality'}
          </button>
        </form>

        <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm space-y-5">
          <h2 className="text-lg font-semibold text-slate-900">Prediction Results</h2>
          {!regRes || !clsRes ? (
            <p className="text-sm text-slate-500">Adjust physicochemical inputs and click Predict Wine Quality.</p>
          ) : (
            <div className="space-y-5">
              <div className="p-4 rounded-lg bg-[#FAF7F2] border border-slate-200">
                <p className="text-xs uppercase font-semibold text-slate-500">Estimated Quality Score</p>
                <p className="text-3xl font-bold text-[#6B1D2F] mt-1">{regRes.predicted_quality.toFixed(2)} / 10</p>
                <p className="text-xs text-slate-500 mt-1">{regRes.model}</p>
              </div>

              <div className="p-4 rounded-lg bg-[#FAF7F2] border border-slate-200">
                <p className="text-xs uppercase font-semibold text-slate-500">Predicted Quality Category</p>
                <p className="text-2xl font-bold text-slate-900 mt-1">{clsRes.predicted_class}</p>
                <p className="text-xs text-slate-500 mt-1">Low (≤5) · Medium (6) · High (≥7)</p>
              </div>

              <div className="h-44">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={probData}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="category" />
                    <YAxis domain={[0, 100]} />
                    <Tooltip />
                    <Bar dataKey="probability" name="Probability (%)" fill="#6B1D2F" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>

              <p className="text-xs text-slate-500 italic">{clsRes.note}</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
