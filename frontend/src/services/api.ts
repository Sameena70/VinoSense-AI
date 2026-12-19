const API_BASE = 'http://127.0.0.1:8000/api';

export interface OverviewResponse {
  dataset: {
    raw_red: number;
    raw_white: number;
    raw_combined: number;
    cleaned_combined: number;
    cleaned_red: number;
    cleaned_white: number;
    input_features: number;
  };
  quality_distribution: Array<{ quality: number; red: number; white: number }>;
  best_regression: {
    model: string;
    cv_rmse_mean: number;
    cv_rmse_std: number;
    test_rmse: number;
    test_mae: number;
    test_r2: number;
  };
  best_classification: {
    model: string;
    cv_macro_f1_mean: number;
    cv_macro_f1_std: number;
    test_macro_f1: number;
    test_accuracy: number;
    test_balanced_accuracy: number;
  };
}

export interface WinePredictionInput {
  fixed_acidity: number;
  volatile_acidity: number;
  citric_acid: number;
  residual_sugar: number;
  chlorides: number;
  free_sulfur_dioxide: number;
  total_sulfur_dioxide: number;
  density: number;
  pH: number;
  sulphates: number;
  alcohol: number;
  wine_type: 'red' | 'white';
}

export interface RegressionPrediction {
  predicted_quality: number;
  model: string;
  note: string;
}

export interface ClassificationPrediction {
  predicted_class: 'Low' | 'Medium' | 'High';
  probabilities: Record<string, number>;
  model: string;
  note: string;
}

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, options);
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Request failed' }));
    throw new Error(typeof err.detail === 'string' ? err.detail : 'API request error');
  }
  return res.json() as Promise<T>;
}

export const api = {
  getOverview: () => fetchJson<OverviewResponse>(`${API_BASE}/overview`),
  getDatasetSummary: (wineType: 'all' | 'red' | 'white') =>
    fetchJson<any>(`${API_BASE}/datasets/summary?wine_type=${wineType}`),
  getDatasetRecords: (wineType: 'all' | 'red' | 'white', page: number, pageSize = 10) =>
    fetchJson<any>(`${API_BASE}/datasets/records?wine_type=${wineType}&page=${page}&page_size=${pageSize}`),
  getModelMetrics: () => fetchJson<any>(`${API_BASE}/models/metrics`),
  getFeatureImportance: () => fetchJson<any>(`${API_BASE}/models/feature-importance`),
  predictRegression: (payload: WinePredictionInput) =>
    fetchJson<RegressionPrediction>(`${API_BASE}/predict/regression`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  predictClassification: (payload: WinePredictionInput) =>
    fetchJson<ClassificationPrediction>(`${API_BASE}/predict/classification`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
};
