import { useState } from 'react';
import { BarChart3, Database, FlaskConical, Info, LayoutDashboard, Menu, Sparkles, X } from 'lucide-react';
import { OverviewPage } from './pages/OverviewPage';
import { DatasetExplorerPage } from './pages/DatasetExplorerPage';
import { ModelPerformancePage } from './pages/ModelPerformancePage';
import { PredictionPage } from './pages/PredictionPage';
import { FeatureInsightsPage } from './pages/FeatureInsightsPage';
import { AboutPage } from './pages/AboutPage';

type PageKey = 'overview' | 'dataset' | 'models' | 'predict' | 'insights' | 'about';

const NAV_ITEMS: Array<{ key: PageKey; label: string; icon: any }> = [
  { key: 'overview', label: 'Overview', icon: LayoutDashboard },
  { key: 'dataset', label: 'Dataset Explorer', icon: Database },
  { key: 'models', label: 'Model Performance', icon: BarChart3 },
  { key: 'predict', label: 'Quality Prediction', icon: FlaskConical },
  { key: 'insights', label: 'Feature Insights', icon: Sparkles },
  { key: 'about', label: 'About Project', icon: Info },
];

export function App() {
  const [page, setPage] = useState<PageKey>('overview');
  const [mobileOpen, setMobileOpen] = useState(false);

  const renderPage = () => {
    switch (page) {
      case 'overview': return <OverviewPage />;
      case 'dataset': return <DatasetExplorerPage />;
      case 'models': return <ModelPerformancePage />;
      case 'predict': return <PredictionPage />;
      case 'insights': return <FeatureInsightsPage />;
      case 'about': return <AboutPage />;
    }
  };

  return (
    <div className="min-h-screen flex bg-[#FAF7F2] text-slate-900">
      <aside className={`fixed inset-y-0 left-0 z-30 w-64 bg-[#6B1D2F] text-white transform transition-transform lg:static lg:translate-x-0 ${mobileOpen ? 'translate-x-0' : '-translate-x-full'}`}>
        <div className="flex items-center justify-between px-6 py-5 border-b border-white/10">
          <span className="text-lg font-bold tracking-tight">VinoSense AI</span>
          <button className="lg:hidden" onClick={() => setMobileOpen(false)} aria-label="Close menu"><X size={20} /></button>
        </div>
        <nav className="p-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = page === item.key;
            return (
              <button
                key={item.key}
                onClick={() => { setPage(item.key); setMobileOpen(false); }}
                className={`w-full flex items-center gap-3 px-4 py-2.5 rounded-lg text-sm font-medium transition ${
                  active ? 'bg-white text-[#6B1D2F]' : 'text-white/85 hover:bg-white/10'
                }`}
              >
                <Icon size={18} />
                {item.label}
              </button>
            );
          })}
        </nav>
      </aside>

      <div className="flex-1 flex flex-col min-w-0">
        <header className="lg:hidden flex items-center justify-between bg-white border-b border-slate-200 px-4 py-3">
          <span className="font-bold text-[#6B1D2F]">VinoSense AI</span>
          <button onClick={() => setMobileOpen(true)} aria-label="Open menu"><Menu size={22} /></button>
        </header>
        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-7xl w-full mx-auto">
          {renderPage()}
        </main>
      </div>
    </div>
  );
}

export default App;
