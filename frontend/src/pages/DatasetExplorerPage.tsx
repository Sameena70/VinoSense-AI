import { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { api } from '../services/api';

export function DatasetExplorerPage() {
  const [wineType, setWineType] = useState<'all' | 'red' | 'white'>('all');
  const [summary, setSummary] = useState<any>(null);
  const [records, setRecords] = useState<any>(null);
  const [page, setPage] = useState(1);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setError(null);
    Promise.all([api.getDatasetSummary(wineType), api.getDatasetRecords(wineType, page, 10)])
      .then(([s, r]) => {
        setSummary(s);
        setRecords(r);
      })
      .catch((e) => setError(e.message));
  }, [wineType, page]);

  if (error) return <div className="p-6 bg-red-50 border border-red-200 rounded-xl text-red-700">Error: {error}</div>;
  if (!summary || !records) return <div className="p-8 text-slate-500">Loading dataset explorer...</div>;

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">Dataset Explorer</h1>
          <p className="text-sm text-slate-600">{summary.rows.toLocaleString()} cleaned records</p>
        </div>
        <div className="flex gap-2">
          {(['all', 'red', 'white'] as const).map((t) => (
            <button
              key={t}
              onClick={() => { setWineType(t); setPage(1); }}
              className={`px-4 py-2 rounded-lg text-sm font-medium capitalize transition ${
                wineType === t ? 'bg-[#6B1D2F] text-white' : 'bg-white border border-slate-200 text-slate-700 hover:bg-slate-50'
              }`}
            >
              {t === 'all' ? 'All Wines' : `${t} Wine`}
            </button>
          ))}
        </div>
      </div>

      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm">
        <h2 className="text-lg font-semibold text-slate-900 mb-4">Feature Correlation with Quality</h2>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={summary.quality_correlations} layout="vertical" margin={{ left: 110 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis type="number" domain={[-0.6, 0.6]} />
              <YAxis type="category" dataKey="feature" width={120} tick={{ fontSize: 12 }} />
              <Tooltip />
              <Bar dataKey="correlation_with_quality" name="Correlation" fill="#6B1D2F" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm overflow-x-auto">
        <h2 className="text-lg font-semibold text-slate-900 mb-4">Dataset Records (Page {page})</h2>
        <table className="w-full text-left text-xs border-collapse">
          <thead>
            <tr className="border-b border-slate-200 text-slate-500">
              <th className="py-2 pr-3">Type</th>
              <th className="py-2 pr-3">Alcohol</th>
              <th className="py-2 pr-3">Volatile Acidity</th>
              <th className="py-2 pr-3">Density</th>
              <th className="py-2 pr-3">pH</th>
              <th className="py-2 pr-3">Sulphates</th>
              <th className="py-2 pr-3">Quality</th>
            </tr>
          </thead>
          <tbody>
            {records.records.map((r: any, i: number) => (
              <tr key={i} className="border-b border-slate-100">
                <td className="py-2 pr-3 capitalize font-medium">{r.wine_type}</td>
                <td className="py-2 pr-3">{r.alcohol}</td>
                <td className="py-2 pr-3">{r['volatile acidity']}</td>
                <td className="py-2 pr-3">{r.density}</td>
                <td className="py-2 pr-3">{r.pH}</td>
                <td className="py-2 pr-3">{r.sulphates}</td>
                <td className="py-2 pr-3 font-semibold text-[#6B1D2F]">{r.quality}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="flex items-center justify-between mt-4">
          <button disabled={page <= 1} onClick={() => setPage((p) => p - 1)} className="px-3 py-1.5 rounded border border-slate-200 text-sm disabled:opacity-40">Previous</button>
          <span className="text-xs text-slate-500">Page {page} of {Math.ceil(records.total / 10)}</span>
          <button disabled={page * 10 >= records.total} onClick={() => setPage((p) => p + 1)} className="px-3 py-1.5 rounded border border-slate-200 text-sm disabled:opacity-40">Next</button>
        </div>
      </div>
    </div>
  );
}
