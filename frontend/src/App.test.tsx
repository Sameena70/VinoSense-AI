import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import '@testing-library/jest-dom/vitest';
import App from './App';

describe('VinoSense AI Dashboard', () => {
  beforeEach(() => {
    vi.stubGlobal('fetch', vi.fn((url: string) => {
      if (url.includes('/overview')) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({
            dataset: { raw_red: 1599, raw_white: 4898, raw_combined: 6497, cleaned_combined: 5320, cleaned_red: 1359, cleaned_white: 3961, input_features: 11 },
            quality_distribution: [{ quality: 5, red: 500, white: 1000 }],
            best_regression: { model: 'TunedRandomForestRegressor', cv_rmse_mean: 0.6893, cv_rmse_std: 0.0248, test_rmse: 0.6765, test_mae: 0.5201, test_r2: 0.42 },
            best_classification: { model: 'TunedRandomForestClassifier', cv_macro_f1_mean: 0.5857, cv_macro_f1_std: 0.014, test_macro_f1: 0.6216, test_accuracy: 0.6429, test_balanced_accuracy: 0.6086 },
          }),
        });
      }
      if (url.includes('/datasets/summary')) {
        const rows = url.includes('wine_type=red') ? 1359 : url.includes('wine_type=white') ? 3961 : 5320;
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ wine_type: 'all', rows, summary_stats: [], quality_correlations: [{ feature: 'alcohol', correlation_with_quality: 0.44 }], quality_counts: [] }),
        });
      }
      if (url.includes('/datasets/records')) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ total: 5320, page: 1, page_size: 10, records: [{ wine_type: 'red', alcohol: 9.4, 'volatile acidity': 0.7, density: 0.9978, pH: 3.51, sulphates: 0.56, quality: 5 }] }),
        });
      }
      if (url.includes('/models/metrics')) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({
            regression: [{ model: 'TunedRandomForestRegressor', cv_rmse_mean: 0.6893, test_rmse: 0.6765 }],
            classification: [{ model: 'TunedRandomForestClassifier', cv_macro_f1_mean: 0.5857, test_macro_f1: 0.6216 }],
          }),
        });
      }
      if (url.includes('/models/feature-importance')) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({
            regression_permutation: [{ feature: 'alcohol', importance_mean: 0.1104 }],
            classification_permutation: [{ feature: 'alcohol', importance_mean: 0.1588 }],
          }),
        });
      }
      if (url.includes('/predict/regression')) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ predicted_quality: 5.42, model: 'TunedRandomForestRegressor', note: 'Model estimate' }),
        });
      }
      if (url.includes('/predict/classification')) {
        return Promise.resolve({
          ok: true,
          json: () => Promise.resolve({ predicted_class: 'Low', probabilities: { Low: 0.72, Medium: 0.23, High: 0.05 }, model: 'TunedRandomForestClassifier', note: 'Model estimate' }),
        });
      }
      return Promise.resolve({ ok: false, json: () => Promise.resolve({ detail: 'Not found' }) });
    }));
  });

  it('renders overview KPIs from API', async () => {
    render(<App />);
    expect(await screen.findByText('5,320')).toBeInTheDocument();
    expect(screen.getByText('0.4200')).toBeInTheDocument();
    expect(screen.getByText('0.6216')).toBeInTheDocument();
  });

  it('switches between Red and White wine in Dataset Explorer', async () => {
    render(<App />);
    fireEvent.click(screen.getByText('Dataset Explorer'));
    expect(await screen.findByText(/5,320 cleaned records/)).toBeInTheDocument();

    fireEvent.click(screen.getByText(/red wine/i));
    expect(await screen.findByText(/1,359 cleaned records/)).toBeInTheDocument();

    fireEvent.click(screen.getByText(/white wine/i));
    expect(await screen.findByText(/3,961 cleaned records/)).toBeInTheDocument();
  });

  it('renders Model Performance, Feature Insights, and About Project', async () => {
    render(<App />);
    fireEvent.click(screen.getByText('Model Performance'));
    expect(await screen.findByText('Why Tuned Random Forests Were Selected')).toBeInTheDocument();

    fireEvent.click(screen.getByText('Feature Insights'));
    expect(await screen.findByText(/Interpretation Note:/)).toBeInTheDocument();

    fireEvent.click(screen.getByText('About Project'));
    expect(screen.getByText('About VinoSense AI')).toBeInTheDocument();
    expect(screen.getByText(/minority class/i)).toBeInTheDocument();
  });

  it('submits prediction form and displays regression and classification results', async () => {
    render(<App />);
    fireEvent.click(screen.getByText('Quality Prediction'));
    fireEvent.click(screen.getByText('Predict Wine Quality'));

    await waitFor(() => {
      expect(screen.getByText(/5\.42 \/ 10/)).toBeInTheDocument();
      expect(screen.getByText('Low')).toBeInTheDocument();
    });
  });

  it('displays error state when API fails', async () => {
    vi.stubGlobal('fetch', vi.fn(() => Promise.resolve({ ok: false, json: () => Promise.resolve({ detail: 'Backend unavailable' }) })));
    render(<App />);
    expect(await screen.findByText(/Error: Backend unavailable/)).toBeInTheDocument();
  });
});
