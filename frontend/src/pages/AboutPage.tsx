export function AboutPage() {
  return (
    <div className="space-y-6 max-w-4xl">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">About VinoSense AI</h1>
        <p className="text-sm text-slate-600 mt-1">Intelligent Wine Quality Prediction System</p>
      </div>

      <div className="bg-white rounded-xl border border-slate-200 p-6 shadow-sm space-y-4 text-sm text-slate-700">
        <section>
          <h2 className="text-base font-semibold text-slate-900">Project Objectives & Dataset</h2>
          <p className="mt-1">
            Built on the official <strong>UCI Wine Quality Dataset</strong> (CC BY 4.0; 1,599 red + 4,898 white = 6,497 raw records; 5,320 deduplicated records), VinoSense AI predicts both numerical quality scores (regression) and 3-class quality categories (Low, Medium, High).
          </p>
        </section>

        <section>
          <h2 className="text-base font-semibold text-slate-900">Technology Stack</h2>
          <p className="mt-1">
            <strong>ML & Backend:</strong> Python 3.13, scikit-learn, pandas, numpy, joblib, FastAPI.<br />
            <strong>Frontend:</strong> React, TypeScript, Vite, Tailwind CSS, Recharts.
          </p>
        </section>

        <section>
          <h2 className="text-base font-semibold text-slate-900">Limitations</h2>
          <p className="mt-1">
            Physicochemical measurements alone explain up to R² = 0.4200 of sensory wine quality variance. The High quality class (18.97%) is a minority class, and model predictions are statistical estimates rather than professional sensory evaluations.
          </p>
        </section>
      </div>
    </div>
  );
}
