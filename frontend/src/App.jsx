import React, { useEffect, useState } from "react";
import {
  Activity,
  Award,
  BarChart3,
  CheckCircle2,
  Cpu,
  FlaskConical,
  Layers,
  ShieldCheck,
  Sparkles,
  AlertTriangle,
  Wifi,
  WifiOff,
  Loader2,
  Menu,
  X,
  ChevronRight,
  ArrowUpRight,
  SlidersHorizontal,
  Stethoscope,
  Info,
} from "lucide-react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  LineChart,
  Line,
  Cell,
} from "recharts";
import dashboardData from "./data/dashboard_data.json";

const API_BASE = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");

const MODEL_COLORS = {
  rf: "#0284c7",       // Ocean Sky
  xgb: "#6366f1",      // Royal Indigo
  svm: "#d97706",      // Warm Amber
  stacking: "#0d9488", // Clinical Teal
};

const NAV_ITEMS = [
  {
    id: "overview",
    label: "Executive Overview",
    sub: "Dataset & Leakage-Safe Pipeline",
    icon: Layers,
  },
  {
    id: "models",
    label: "Model Benchmarks",
    sub: "Comparison, ROC & Verdict",
    icon: BarChart3,
  },
  {
    id: "explainability",
    label: "SHAP Explainability",
    sub: "Feature Funnel & Biomarkers",
    icon: Sparkles,
  },
  {
    id: "simulator",
    label: "Live Risk Simulator",
    sub: "Interactive Patient Inference",
    icon: FlaskConical,
  },
];

const KEY_NUM_FIELDS = [
  { key: "sc", label: "Serum Creatinine", unit: "mg/dL", step: "0.1", range: "Normal: 0.6–1.2" },
  { key: "hemo", label: "Hemoglobin", unit: "g/dL", step: "0.1", range: "Normal: 12.0–17.5" },
  { key: "sg", label: "Specific Gravity", unit: "SG", step: "0.005", range: "Normal: 1.015–1.025" },
  { key: "al", label: "Albumin", unit: "0–5", step: "1", range: "Normal: 0" },
  { key: "pcv", label: "Packed Cell Volume", unit: "%", step: "1", range: "Normal: 38–50" },
  { key: "bgr", label: "Blood Glucose Random", unit: "mg/dL", step: "1", range: "Normal: 70–140" },
  { key: "bu", label: "Blood Urea", unit: "mg/dL", step: "1", range: "Normal: 15–40" },
  { key: "rc", label: "Red Blood Cell Count", unit: "M/cmm", step: "0.1", range: "Normal: 4.5–5.9" },
  { key: "age", label: "Patient Age", unit: "yrs", step: "1", range: "Adult cohort" },
  { key: "bp", label: "Blood Pressure", unit: "mm/Hg", step: "1", range: "Normal: 70–80" },
  { key: "sod", label: "Sodium", unit: "mEq/L", step: "1", range: "Normal: 135–145" },
  { key: "pot", label: "Potassium", unit: "mEq/L", step: "0.1", range: "Normal: 3.5–5.0" },
  { key: "su", label: "Urine Sugar", unit: "0–5", step: "1", range: "Normal: 0" },
  { key: "wc", label: "White Blood Cells", unit: "/cumm", step: "100", range: "Normal: 4500–11000" },
];

const CAT_FIELDS = [
  { key: "htn", label: "Hypertension", options: ["yes", "no"] },
  { key: "dm", label: "Diabetes Mellitus", options: ["yes", "no"] },
  { key: "rbc", label: "Red Blood Cells (Urine)", options: ["normal", "abnormal"] },
  { key: "pc", label: "Pus Cell", options: ["normal", "abnormal"] },
  { key: "appet", label: "Appetite", options: ["good", "poor"] },
  { key: "pe", label: "Pedal Edema", options: ["yes", "no"] },
  { key: "ane", label: "Anemia", options: ["yes", "no"] },
  { key: "cad", label: "Coronary Artery Disease", options: ["yes", "no"] },
  { key: "pcc", label: "Pus Cell Clumps", options: ["present", "notpresent"] },
  { key: "ba", label: "Bacteria", options: ["present", "notpresent"] },
];

function CustomChartTooltip({ active, payload, label, suffix = "" }) {
  if (!active || !payload || !payload.length) return null;
  return (
    <div className="rounded-xl border border-slate-700/80 bg-slate-900/95 px-3.5 py-2.5 text-xs text-slate-100 shadow-xl backdrop-blur-md">
      <div className="mb-1.5 font-semibold text-slate-300">{label}</div>
      <div className="space-y-1">
        {payload.map((entry) => (
          <div key={entry.name} className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-1.5 text-slate-300">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: entry.color || entry.fill }}
              />
              {entry.name}
            </span>
            <span className="font-mono-num font-bold text-white">
              {entry.value}
              {suffix}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

function RiskGauge({ probability, isPositive }) {
  const pct = Math.max(0, Math.min(100, probability * 100));
  const radius = 74;
  const circumference = Math.PI * radius; // Semi-circle arc
  const dashOffset = circumference - (pct / 100) * circumference;

  const strokeColor =
    pct >= 70 ? "#e11d48" : pct >= 35 ? "#d97706" : "#0d9488";

  return (
    <div className="relative flex flex-col items-center justify-center pt-2">
      <svg viewBox="0 0 180 105" className="w-56 overflow-visible">
        <path
          d="M 16 92 A 74 74 0 0 1 164 92"
          fill="none"
          stroke="#e2e8f0"
          strokeWidth="14"
          strokeLinecap="round"
        />
        <path
          d="M 16 92 A 74 74 0 0 1 164 92"
          fill="none"
          stroke={strokeColor}
          strokeWidth="14"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
          style={{ transition: "stroke-dashoffset 700ms cubic-bezier(0.22, 1, 0.36, 1)" }}
        />
      </svg>
      <div className="-mt-11 text-center">
        <div className="font-mono-num text-3xl font-extrabold tracking-tight text-slate-900">
          {pct.toFixed(1)}%
        </div>
        <div
          className={`mt-0.5 text-[11px] font-bold uppercase tracking-wider ${
            isPositive ? "text-rose-600" : "text-teal-700"
          }`}
        >
          CKD Risk Probability
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [metricView, setMetricView] = useState("holdout");
  const [selectedCmModel, setSelectedCmModel] = useState(dashboardData.best_model_id);
  const [apiStatus, setApiStatus] = useState("waking");

  // Simulator state
  const [formValues, setFormValues] = useState(dashboardData.presets.high_risk.values);
  const [activePreset, setActivePreset] = useState("high_risk");
  const [showAllFields, setShowAllFields] = useState(false);
  const [predicting, setPredicting] = useState(false);
  const [predictionResult, setPredictionResult] = useState(null);
  const [predictionError, setPredictionError] = useState("");

  useEffect(() => {
    let active = true;
    const wakeApi = async () => {
      try {
        const res = await fetch(`${API_BASE}/api/health`);
        if (active) setApiStatus(res.ok ? "online" : "offline");
      } catch {
        if (active) setApiStatus("offline");
      }
    };
    wakeApi();
    return () => {
      active = false;
    };
  }, []);

  const { dataset, feature_selection, best_model_verdict, models, roc_curves, shap, presets } = dashboardData;
  const winnerObj = models.find((m) => m.id === best_model_verdict.id) || models[0];
  const activeCmModelObj = models.find((m) => m.id === selectedCmModel) || models[0];

  const cmTotal =
    activeCmModelObj.confusion_matrix.tn +
    activeCmModelObj.confusion_matrix.fp +
    activeCmModelObj.confusion_matrix.fn +
    activeCmModelObj.confusion_matrix.tp;

  const comparisonBarData = models.map((m) => {
    const src = metricView === "holdout" ? m.holdout : m.cv_10fold;
    const val = (k) => Number(((metricView === "holdout" ? src[k] : src[k].mean) * 100).toFixed(2));
    return {
      name: m.name,
      Accuracy: val("accuracy"),
      "CKD Sensitivity": val("sensitivity_ckd"),
      "Minority Recall": val("minority_recall_notckd"),
      "F1-Score": val("f1"),
      "ROC-AUC": val("roc_auc"),
    };
  });

  const handleNavClick = (tabId) => {
    setActiveTab(tabId);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const handleInputChange = (key, val) => {
    setActivePreset("custom");
    setFormValues((prev) => ({ ...prev, [key]: val }));
  };

  const applyPreset = (presetKey) => {
    setActivePreset(presetKey);
    setFormValues({ ...presets[presetKey].values });
    setPredictionResult(null);
    setPredictionError("");
  };

  const handlePredict = async (e) => {
    e.preventDefault();
    setPredicting(true);
    setPredictionError("");
    try {
      const payload = {};
      KEY_NUM_FIELDS.forEach(({ key }) => {
        const raw = formValues[key];
        payload[key] = raw === "" || raw === null || raw === undefined ? null : Number(raw);
      });
      CAT_FIELDS.forEach(({ key }) => {
        payload[key] = formValues[key] || null;
      });

      const res = await fetch(`${API_BASE}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      setPredictionResult(data);
      setApiStatus("online");
    } catch (err) {
      setPredictionError(
        `Inference API is waking up or unreachable (${err.message}). On Render's free tier, wait ~25 seconds and click Run Prediction again.`
      );
    } finally {
      setPredicting(false);
    }
  };

  const currentNav = NAV_ITEMS.find((n) => n.id === activeTab);

  return (
    <div className="min-h-screen bg-[#F6F8FB] text-slate-900 lg:flex">
      {/* ================= DESKTOP & MOBILE SIDEBAR ================= */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-40 bg-slate-950/60 backdrop-blur-xs lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-72 flex-col bg-[#0B1120] text-slate-200 shadow-2xl transition-transform duration-300 lg:translate-x-0 ${
          mobileMenuOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        {/* Brand Block */}
        <div className="flex items-center justify-between border-b border-slate-800/80 px-6 py-5">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-teal-400 to-emerald-600 text-slate-950 shadow-lg shadow-teal-500/20">
              <Stethoscope className="h-5 w-5 stroke-[2.4]" />
            </div>
            <div>
              <div className="text-base font-extrabold tracking-tight text-white">NephroIQ</div>
              <div className="text-[11px] font-medium text-teal-400">CKD Clinical AI Suite</div>
            </div>
          </div>
          <button
            onClick={() => setMobileMenuOpen(false)}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white lg:hidden"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Navigation Links */}
        <div className="flex-1 space-y-1.5 overflow-y-auto px-3.5 py-6">
          <div className="px-3 pb-2 text-[10px] font-bold uppercase tracking-widest text-slate-500">
            Clinical Modules
          </div>
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => handleNavClick(item.id)}
                className={`group flex w-full items-center gap-3.5 rounded-xl px-3.5 py-3 text-left transition-all ${
                  active
                    ? "bg-gradient-to-r from-teal-500/20 to-emerald-500/5 text-white ring-1 ring-teal-500/40"
                    : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-100"
                }`}
              >
                <div
                  className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg transition ${
                    active
                      ? "bg-teal-500 text-slate-950 shadow-md shadow-teal-500/25"
                      : "bg-slate-800/80 text-slate-400 group-hover:text-teal-300"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                </div>
                <div className="min-w-0 flex-1">
                  <div className="truncate text-sm font-semibold">{item.label}</div>
                  <div className="truncate text-[11px] text-slate-400">{item.sub}</div>
                </div>
                {active && <ChevronRight className="h-4 w-4 text-teal-400" />}
              </button>
            );
          })}
        </div>

        {/* Sidebar Footer: Dataset & API Telemetry */}
        <div className="space-y-3 border-t border-slate-800/80 p-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="font-semibold text-slate-400">FastAPI Inference Engine</span>
              <span
                className={`flex items-center gap-1 font-semibold ${
                  apiStatus === "online"
                    ? "text-emerald-400"
                    : apiStatus === "waking"
                    ? "text-amber-400"
                    : "text-slate-400"
                }`}
              >
                {apiStatus === "online" && <Wifi className="h-3 w-3" />}
                {apiStatus === "waking" && <Loader2 className="h-3 w-3 animate-spin" />}
                {apiStatus === "offline" && <WifiOff className="h-3 w-3" />}
                {apiStatus === "online" ? "Live" : apiStatus === "waking" ? "Waking" : "Standby"}
              </span>
            </div>
            <div className="mt-2.5 flex items-center justify-between border-t border-slate-800 pt-2.5 text-[11px] text-slate-400">
              <span>Benchmark Cohort</span>
              <span className="font-mono-num font-semibold text-slate-200">
                N = {dataset.total_instances} (UCI)
              </span>
            </div>
            <div className="mt-1 flex items-center justify-between text-[11px] text-slate-400">
              <span>Validation Protocol</span>
              <span className="font-mono-num font-semibold text-teal-400">
                {dataset.cv_folds}-Fold CV + 25% Test
              </span>
            </div>
          </div>
        </div>
      </aside>

      {/* ================= MAIN WORKSPACE ================= */}
      <div className="flex min-h-screen flex-1 flex-col lg:pl-72">
        {/* Sticky Top Context Header */}
        <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/85 backdrop-blur-md">
          <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-4 sm:px-8">
            <div className="flex items-center gap-3">
              <button
                onClick={() => setMobileMenuOpen(true)}
                className="rounded-lg border border-slate-200 bg-white p-2 text-slate-600 shadow-xs hover:bg-slate-50 lg:hidden"
              >
                <Menu className="h-5 w-5" />
              </button>
              <div>
                <h1 className="text-lg font-extrabold tracking-tight text-slate-900 sm:text-xl">
                  {currentNav?.label}
                </h1>
                <p className="text-xs text-slate-500">{currentNav?.sub}</p>
              </div>
            </div>

            <button
              onClick={() => handleNavClick("simulator")}
              className="hidden items-center gap-2 rounded-xl bg-slate-900 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-teal-700 sm:inline-flex"
            >
              <FlaskConical className="h-3.5 w-3.5 text-teal-300" />
              Launch Live Demo
              <ArrowUpRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-7 sm:px-8">
          {/* ================= TAB 1: EXECUTIVE OVERVIEW ================= */}
          {activeTab === "overview" && (
            <div className="space-y-7">
              {/* Hero Clinical Executive Banner */}
              <section className="relative overflow-hidden rounded-3xl bg-gradient-to-br from-[#0B1120] via-[#0F1E36] to-[#0D3B3E] p-7 text-white shadow-xl sm:p-9">
                <div className="pointer-events-none absolute -right-20 -top-20 h-72 w-72 rounded-full bg-teal-400/15 blur-3xl" />
                <div className="pointer-events-none absolute -bottom-24 left-1/3 h-64 w-64 rounded-full bg-indigo-500/15 blur-3xl" />

                <div className="relative grid grid-cols-1 gap-8 lg:grid-cols-12 lg:items-center">
                  <div className="space-y-4 lg:col-span-8">
                    <div className="inline-flex items-center gap-2 rounded-full border border-teal-400/30 bg-teal-400/10 px-3.5 py-1 text-xs font-semibold text-teal-300">
                      <Award className="h-3.5 w-3.5" />
                      Top-Performing Clinical Architecture: {best_model_verdict.name}
                    </div>
                    <h2 className="text-2xl font-extrabold leading-tight tracking-tight sm:text-3xl">
                      Leakage-Safe Chronic Kidney Disease Screening Pipeline
                    </h2>
                    <p className="max-w-2xl text-sm leading-relaxed text-slate-300">
                      {best_model_verdict.rationale}
                    </p>
                    <div className="flex flex-wrap gap-3 pt-2">
                      <button
                        onClick={() => handleNavClick("models")}
                        className="inline-flex items-center gap-2 rounded-xl bg-teal-400 px-5 py-2.5 text-sm font-bold text-slate-950 shadow-lg shadow-teal-500/20 transition hover:bg-teal-300"
                      >
                        Compare All 4 Models
                        <ArrowUpRight className="h-4 w-4" />
                      </button>
                      <button
                        onClick={() => handleNavClick("simulator")}
                        className="inline-flex items-center gap-2 rounded-xl border border-white/20 bg-white/5 px-5 py-2.5 text-sm font-semibold text-white backdrop-blur transition hover:bg-white/15"
                      >
                        <FlaskConical className="h-4 w-4 text-teal-300" />
                        Test Live Patient Case
                      </button>
                    </div>
                  </div>

                  {/* Hero Highlight Stat Panel */}
                  <div className="grid grid-cols-2 gap-3 lg:col-span-4">
                    <HeroStat
                      label="Holdout Accuracy"
                      value={`${(winnerObj.holdout.accuracy * 100).toFixed(1)}%`}
                      accent="text-white"
                    />
                    <HeroStat
                      label="CKD Sensitivity"
                      value={`${(winnerObj.holdout.sensitivity_ckd * 100).toFixed(1)}%`}
                      accent="text-teal-300"
                    />
                    <HeroStat
                      label="Minority Recall"
                      value={`${(winnerObj.holdout.minority_recall_notckd * 100).toFixed(1)}%`}
                      accent="text-sky-300"
                    />
                    <HeroStat
                      label="ROC-AUC Score"
                      value={winnerObj.holdout.roc_auc.toFixed(4)}
                      accent="text-amber-300"
                    />
                  </div>
                </div>
              </section>

              {/* Dataset Telemetry Strip */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <MetricCard
                  label="UCI Patient Cohort"
                  value={`${dataset.total_instances}`}
                  detail={`${dataset.ckd_count} CKD Positive • ${dataset.notckd_count} Not-CKD`}
                  badge="Stratified 75/25"
                />
                <MetricCard
                  label="Clinical Attributes"
                  value={`${dataset.total_attributes}`}
                  detail={`${dataset.numerical_count} Numerical • ${dataset.categorical_count} Categorical`}
                  badge="24 Raw Inputs"
                />
                <MetricCard
                  label="Missing Cells Imputed"
                  value={`${dataset.missing_cells_imputed}`}
                  detail="KNN (k=5) + Mode nested in CV"
                  badge="Zero Leakage"
                />
                <MetricCard
                  label="Optimal Biomarkers"
                  value={`${feature_selection.selected_features.length}`}
                  detail="Survived Pearson → Boruta → RFECV"
                  badge="Minimal Subset"
                />
              </div>

              {/* Connected 4-Stage Pipeline Stepper */}
              <section className="rounded-3xl border border-slate-200/90 bg-white p-6 shadow-xs sm:p-7">
                <div className="mb-6 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-teal-700">
                      <ShieldCheck className="h-4 w-4" />
                      Methodological Integrity
                    </div>
                    <h3 className="mt-1 text-lg font-extrabold text-slate-900">
                      End-to-End Leakage-Safe ML Architecture
                    </h3>
                  </div>
                  <span className="rounded-full bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-600">
                    Nested inside imblearn.pipeline.Pipeline
                  </span>
                </div>

                <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
                  {[
                    {
                      num: "01",
                      title: "Nested Preprocessing",
                      tag: "KNN (k=5) + Z-Score",
                      desc: "Imputes 1,012 missing cells using KNNImputer for continuous labs and Mode for categoricals strictly inside each training fold.",
                    },
                    {
                      num: "02",
                      title: "Class Rebalancing",
                      tag: "KMeansSMOTE",
                      desc: "Corrects the 250 vs. 150 class skew on training folds only—guaranteeing validation folds reflect real-world distribution.",
                    },
                    {
                      num: "03",
                      title: "Multi-Criteria Pruning",
                      tag: "Pearson → Boruta → RFECV",
                      desc: "Eliminates collinearity (|r|>0.85), filters noise via Random Forest shadow features, and selects the minimal clinical subset.",
                    },
                    {
                      num: "04",
                      title: "Stacking Ensemble",
                      tag: "RF + XGB + SVM → LR",
                      desc: "Aggregates bagging, boosting, and kernel margin learners through a calibrated Logistic Regression meta-classifier.",
                    },
                  ].map((stage) => (
                    <div
                      key={stage.num}
                      className="group relative flex flex-col rounded-2xl border border-slate-200/80 bg-slate-50/60 p-5 transition hover:border-teal-300 hover:bg-white hover:shadow-md"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-mono-num text-xl font-extrabold text-teal-600">
                          {stage.num}
                        </span>
                        <span className="rounded-md bg-white px-2 py-0.5 text-[10px] font-bold text-slate-600 ring-1 ring-slate-200">
                          {stage.tag}
                        </span>
                      </div>
                      <h4 className="mt-3 text-sm font-bold text-slate-900">{stage.title}</h4>
                      <p className="mt-2 text-xs leading-relaxed text-slate-600">{stage.desc}</p>
                    </div>
                  ))}
                </div>
              </section>
            </div>
          )}

          {/* ================= TAB 2: MODEL BENCHMARKS & VERDICT ================= */}
          {activeTab === "models" && (
            <div className="space-y-7">
              {/* Verdict Header + Evaluation Split Toggle */}
              <div className="flex flex-col justify-between gap-4 rounded-2xl border border-teal-200/80 bg-gradient-to-r from-teal-50/90 via-white to-emerald-50/50 p-5 shadow-xs sm:flex-row sm:items-center">
                <div className="flex items-start gap-3.5">
                  <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-teal-600 text-white shadow-sm">
                    <Award className="h-5 w-5" />
                  </div>
                  <div>
                    <div className="text-xs font-bold uppercase tracking-wider text-teal-700">
                      Recommended Winning Model
                    </div>
                    <h2 className="text-base font-extrabold text-slate-900">
                      {best_model_verdict.headline}
                    </h2>
                  </div>
                </div>

                <div className="inline-flex shrink-0 self-start rounded-xl border border-slate-200 bg-slate-100 p-1 text-xs font-bold sm:self-center">
                  <button
                    onClick={() => setMetricView("holdout")}
                    className={`rounded-lg px-3.5 py-2 transition ${
                      metricView === "holdout"
                        ? "bg-white text-slate-900 shadow-xs"
                        : "text-slate-500 hover:text-slate-800"
                    }`}
                  >
                    25% Holdout Test
                  </button>
                  <button
                    onClick={() => setMetricView("cv")}
                    className={`rounded-lg px-3.5 py-2 transition ${
                      metricView === "cv"
                        ? "bg-white text-slate-900 shadow-xs"
                        : "text-slate-500 hover:text-slate-800"
                    }`}
                  >
                    10-Fold CV Mean
                  </button>
                </div>
              </div>

              {/* Side-by-Side Comparison Chart */}
              <section className="rounded-3xl border border-slate-200/90 bg-white p-6 shadow-xs">
                <div className="mb-5 flex flex-wrap items-end justify-between gap-2">
                  <div>
                    <h3 className="text-base font-extrabold text-slate-900">
                      Head-to-Head Model Performance (
                      {metricView === "holdout" ? "Holdout Test Set" : "10-Fold Stratified CV"})
                    </h3>
                    <p className="text-xs text-slate-500">
                      Evaluated on identical folds and selected features. Higher Sensitivity minimizes missed CKD diagnoses.
                    </p>
                  </div>
                </div>
                <div className="h-80 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={comparisonBarData} margin={{ top: 10, right: 16, left: -10, bottom: 5 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                      <XAxis dataKey="name" tick={{ fontSize: 12, fontWeight: 600, fill: "#334155" }} axisLine={false} tickLine={false} />
                      <YAxis domain={[80, 100]} unit="%" tick={{ fontSize: 11, fill: "#64748b" }} axisLine={false} tickLine={false} />
                      <Tooltip content={<CustomChartTooltip suffix="%" />} cursor={{ fill: "#f1f5f9" }} />
                      <Legend wrapperStyle={{ fontSize: "12px", paddingTop: "10px" }} />
                      <Bar dataKey="Accuracy" fill="#0f172a" radius={[6, 6, 0, 0]} maxBarSize={24} />
                      <Bar dataKey="CKD Sensitivity" fill="#0d9488" radius={[6, 6, 0, 0]} maxBarSize={24} />
                      <Bar dataKey="Minority Recall" fill="#0284c7" radius={[6, 6, 0, 0]} maxBarSize={24} />
                      <Bar dataKey="F1-Score" fill="#6366f1" radius={[6, 6, 0, 0]} maxBarSize={24} />
                      <Bar dataKey="ROC-AUC" fill="#d97706" radius={[6, 6, 0, 0]} maxBarSize={24} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>

              {/* Precision Benchmark Table */}
              <section className="overflow-hidden rounded-3xl border border-slate-200/90 bg-white shadow-xs">
                <div className="flex items-center justify-between border-b border-slate-100 px-6 py-4">
                  <h3 className="text-base font-extrabold text-slate-900">Quantitative Evaluation Matrix</h3>
                  <span className="text-xs font-medium text-slate-500">
                    {metricView === "holdout" ? "Stratified 100-patient test split" : "Mean ± Std across 10 folds"}
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <thead className="bg-slate-50/80 text-[11px] font-bold uppercase tracking-wider text-slate-500">
                      <tr>
                        <th className="px-6 py-3.5">Classifier</th>
                        <th className="px-4 py-3.5">Accuracy</th>
                        <th className="px-4 py-3.5">Precision</th>
                        <th className="px-4 py-3.5">CKD Sensitivity</th>
                        <th className="px-4 py-3.5">Minority Recall</th>
                        <th className="px-4 py-3.5">F1-Score</th>
                        <th className="px-4 py-3.5">ROC-AUC</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {models.map((m) => {
                        const isWinner = m.id === best_model_verdict.id;
                        const fmt = (k) =>
                          metricView === "holdout"
                            ? `${(m.holdout[k] * 100).toFixed(2)}%`
                            : `${(m.cv_10fold[k].mean * 100).toFixed(1)}% ± ${(m.cv_10fold[k].std * 100).toFixed(1)}%`;
                        return (
                          <tr
                            key={m.id}
                            className={`transition hover:bg-slate-50/90 ${
                              isWinner ? "bg-teal-50/40" : ""
                            }`}
                          >
                            <td className="px-6 py-4">
                              <div className="flex items-center gap-2.5">
                                <span
                                  className="h-3 w-3 rounded-full shadow-xs"
                                  style={{ backgroundColor: MODEL_COLORS[m.id] }}
                                />
                                <span className="font-bold text-slate-900">{m.name}</span>
                                {isWinner && (
                                  <span className="rounded-full bg-teal-600 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wide text-white">
                                    Best
                                  </span>
                                )}
                              </div>
                            </td>
                            <td className="font-mono-num px-4 py-4 font-semibold text-slate-800">{fmt("accuracy")}</td>
                            <td className="font-mono-num px-4 py-4 text-slate-700">{fmt("precision")}</td>
                            <td className="font-mono-num px-4 py-4 font-bold text-teal-700">{fmt("sensitivity_ckd")}</td>
                            <td className="font-mono-num px-4 py-4 text-slate-700">{fmt("minority_recall_notckd")}</td>
                            <td className="font-mono-num px-4 py-4 text-slate-700">{fmt("f1")}</td>
                            <td className="font-mono-num px-4 py-4 font-bold text-slate-900">{fmt("roc_auc")}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </section>

              {/* ROC Curve + Interactive Confusion Matrix Heatmap */}
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <section className="rounded-3xl border border-slate-200/90 bg-white p-6 shadow-xs">
                  <h3 className="text-base font-extrabold text-slate-900">Overlaid AUC-ROC Curves</h3>
                  <p className="mb-4 text-xs text-slate-500">
                    Measures sensitivity vs. false-positive trade-off across all probability thresholds.
                  </p>
                  <div className="h-72 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={roc_curves} margin={{ top: 8, right: 16, left: -12, bottom: 8 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                        <XAxis
                          dataKey="fpr"
                          type="number"
                          domain={[0, 1]}
                          tick={{ fontSize: 11, fill: "#64748b" }}
                          label={{ value: "False Positive Rate", position: "insideBottom", offset: -4, fontSize: 11, fill: "#475569" }}
                        />
                        <YAxis
                          domain={[0, 1]}
                          tick={{ fontSize: 11, fill: "#64748b" }}
                          label={{ value: "True Positive Rate", angle: -90, position: "insideLeft", offset: 18, fontSize: 11, fill: "#475569" }}
                        />
                        <Tooltip content={<CustomChartTooltip />} />
                        <Legend wrapperStyle={{ fontSize: "11px", paddingTop: "8px" }} />
                        <Line type="monotone" dataKey="stacking" name="Stacking Ensemble" stroke={MODEL_COLORS.stacking} strokeWidth={3} dot={false} />
                        <Line type="monotone" dataKey="xgb" name="XGBoost" stroke={MODEL_COLORS.xgb} strokeWidth={2} dot={false} />
                        <Line type="monotone" dataKey="rf" name="Random Forest" stroke={MODEL_COLORS.rf} strokeWidth={2} dot={false} />
                        <Line type="monotone" dataKey="svm" name="RBF-SVM" stroke={MODEL_COLORS.svm} strokeWidth={2} dot={false} />
                        <Line type="monotone" dataKey="baseline" name="Random Chance" stroke="#94a3b8" strokeDasharray="5 5" dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </section>

                <section className="rounded-3xl border border-slate-200/90 bg-white p-6 shadow-xs">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-base font-extrabold text-slate-900">Confusion Matrix Inspector</h3>
                      <p className="text-xs text-slate-500">Switch models to inspect clinical error breakdown</p>
                    </div>
                    <div className="flex flex-wrap gap-1 rounded-xl bg-slate-100 p-1">
                      {models.map((m) => (
                        <button
                          key={m.id}
                          onClick={() => setSelectedCmModel(m.id)}
                          className={`rounded-lg px-2.5 py-1 text-[11px] font-bold transition ${
                            selectedCmModel === m.id
                              ? "bg-slate-900 text-white shadow-xs"
                              : "text-slate-600 hover:text-slate-900"
                          }`}
                        >
                          {m.name}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="mt-5 grid grid-cols-2 gap-3.5">
                    <CmCell
                      title="True Negative (TN)"
                      count={activeCmModelObj.confusion_matrix.tn}
                      pct={(activeCmModelObj.confusion_matrix.tn / cmTotal) * 100}
                      sub="Healthy patients correctly cleared"
                      tone="teal"
                    />
                    <CmCell
                      title="False Positive (FP)"
                      count={activeCmModelObj.confusion_matrix.fp}
                      pct={(activeCmModelObj.confusion_matrix.fp / cmTotal) * 100}
                      sub="Healthy flagged for secondary lab"
                      tone="amber"
                    />
                    <CmCell
                      title="False Negative (FN)"
                      count={activeCmModelObj.confusion_matrix.fn}
                      pct={(activeCmModelObj.confusion_matrix.fn / cmTotal) * 100}
                      sub="Missed CKD cases (clinical priority)"
                      tone="rose"
                    />
                    <CmCell
                      title="True Positive (TP)"
                      count={activeCmModelObj.confusion_matrix.tp}
                      pct={(activeCmModelObj.confusion_matrix.tp / cmTotal) * 100}
                      sub="CKD cases accurately detected"
                      tone="sky"
                    />
                  </div>
                </section>
              </div>

              {/* Plain-English Architecture Guide Cards */}
              <section>
                <div className="mb-4">
                  <h3 className="text-base font-extrabold text-slate-900">
                    Plain-English Model Guide (For Stakeholder Walkthrough)
                  </h3>
                  <p className="text-xs text-slate-500">
                    Clear explanations of how each model works and why the Stacking Ensemble unifies them.
                  </p>
                </div>
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  {models.map((m) => {
                    const isWinner = m.id === best_model_verdict.id;
                    return (
                      <div
                        key={m.id}
                        className={`relative overflow-hidden rounded-2xl border bg-white p-5 shadow-xs transition hover:shadow-md ${
                          isWinner ? "border-teal-300 ring-1 ring-teal-200" : "border-slate-200/90"
                        }`}
                      >
                        <div
                          className="absolute inset-x-0 top-0 h-1"
                          style={{ backgroundColor: MODEL_COLORS[m.id] }}
                        />
                        <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                          <h4 className="text-sm font-extrabold text-slate-900">{m.name}</h4>
                          <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-semibold text-slate-600">
                            {m.role}
                          </span>
                        </div>
                        <div className="mt-3.5 space-y-2.5 text-xs leading-relaxed text-slate-600">
                          <p>
                            <span className="font-bold text-slate-900">What it is: </span>
                            {m.what_it_is}
                          </p>
                          <p>
                            <span className="font-bold text-slate-900">How it works: </span>
                            {m.what_it_does}
                          </p>
                          <p className="rounded-lg bg-slate-50 p-2.5 text-slate-700">
                            <span className="font-bold text-teal-800">Why it matters: </span>
                            {m.strength}
                          </p>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>
            </div>
          )}

          {/* ================= TAB 3: FEATURES & SHAP EXPLAINABILITY ================= */}
          {activeTab === "explainability" && (
            <div className="space-y-7">
              {/* Visual Reduction Funnel */}
              <section className="rounded-3xl border border-slate-200/90 bg-white p-6 shadow-xs">
                <h3 className="text-base font-extrabold text-slate-900">
                  3-Stage Feature Reduction Funnel
                </h3>
                <p className="mb-6 text-xs text-slate-500">
                  Progressive elimination of redundant, collinear, and statistically non-significant variables.
                </p>
                <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-5">
                  {feature_selection.funnel.map((stage, i) => {
                    const maxCount = Math.max(...feature_selection.funnel.map((s) => s.count));
                    const barPct = Math.max(18, Math.round((stage.count / maxCount) * 100));
                    const isFinal = i === feature_selection.funnel.length - 1;
                    return (
                      <div
                        key={stage.stage}
                        className={`flex flex-col justify-between rounded-2xl border p-4 ${
                          isFinal
                            ? "border-teal-300 bg-teal-50/70 shadow-xs"
                            : "border-slate-200/80 bg-slate-50/60"
                        }`}
                      >
                        <div>
                          <div className="flex items-center justify-between text-[11px] font-bold text-slate-400">
                            <span>STAGE 0{i + 1}</span>
                            {isFinal && (
                              <span className="rounded bg-teal-600 px-1.5 py-0.5 text-[9px] text-white">
                                FINAL
                              </span>
                            )}
                          </div>
                          <div className="font-mono-num mt-2 text-3xl font-extrabold text-slate-900">
                            {stage.count}
                          </div>
                          <div className="mt-1 text-xs font-bold text-slate-800">{stage.stage}</div>
                          <p className="mt-1.5 text-[11px] leading-snug text-slate-600">{stage.detail}</p>
                        </div>
                        <div className="mt-4 h-1.5 w-full overflow-hidden rounded-full bg-slate-200">
                          <div
                            className={`h-full rounded-full ${isFinal ? "bg-teal-600" : "bg-slate-700"}`}
                            style={{ width: `${barPct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>

              {/* SHAP Chart + Clinical Biomarker Glossary */}
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
                <section className="rounded-3xl border border-slate-200/90 bg-white p-6 shadow-xs lg:col-span-7">
                  <div className="mb-4">
                    <h3 className="text-base font-extrabold text-slate-900">
                      Global SHAP Feature Impact
                    </h3>
                    <p className="text-xs text-slate-500">
                      Computed via {shap.explainer_source}. Shows which biomarkers drive CKD diagnoses most strongly.
                    </p>
                  </div>
                  <div className="h-[420px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={shap.features}
                        layout="vertical"
                        margin={{ top: 5, right: 24, left: 10, bottom: 5 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                        <XAxis type="number" tick={{ fontSize: 11, fill: "#64748b" }} />
                        <YAxis
                          dataKey="label"
                          type="category"
                          width={165}
                          tick={{ fontSize: 11, fontWeight: 600, fill: "#1e293b" }}
                        />
                        <Tooltip content={<CustomChartTooltip />} cursor={{ fill: "#f8fafc" }} />
                        <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" radius={[0, 8, 8, 0]} maxBarSize={22}>
                          {shap.features.map((entry) => (
                            <Cell
                              key={entry.feature}
                              fill={entry.direction_sign === "positive" ? "#e11d48" : "#0284c7"}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="mt-4 flex flex-wrap gap-5 border-t border-slate-100 pt-4 text-xs font-medium text-slate-600">
                    <span className="flex items-center gap-2">
                      <span className="h-2.5 w-2.5 rounded-full bg-rose-600" />
                      Elevated value pushes toward CKD
                    </span>
                    <span className="flex items-center gap-2">
                      <span className="h-2.5 w-2.5 rounded-full bg-sky-600" />
                      Lower value pushes toward CKD
                    </span>
                  </div>
                </section>

                <section className="rounded-3xl border border-slate-200/90 bg-white p-6 shadow-xs lg:col-span-5">
                  <div className="mb-4 flex items-center justify-between">
                    <h3 className="text-base font-extrabold text-slate-900">Clinical Interpretation</h3>
                    <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-bold text-slate-600">
                      Ranked Top {shap.features.length}
                    </span>
                  </div>
                  <div className="max-h-[450px] space-y-3 overflow-y-auto pr-1">
                    {shap.features.map((f, idx) => (
                      <div
                        key={f.feature}
                        className="rounded-2xl border border-slate-100 bg-slate-50/80 p-3.5 transition hover:border-slate-200 hover:bg-white"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="font-mono-num flex h-5 w-5 items-center justify-center rounded-md bg-slate-900 text-[10px] font-bold text-white">
                              {idx + 1}
                            </span>
                            <span className="text-xs font-bold text-slate-900">{f.label}</span>
                          </div>
                          <span className="font-mono-num text-[11px] font-bold text-slate-500">
                            {f.mean_abs_shap.toFixed(3)}
                          </span>
                        </div>
                        <p className="mt-2 text-[11px] leading-relaxed text-slate-600">
                          {f.description}
                        </p>
                        <div className="mt-2">
                          <span
                            className={`inline-flex rounded-full px-2 py-0.5 text-[10px] font-bold ${
                              f.direction_sign === "positive"
                                ? "bg-rose-100 text-rose-700"
                                : "bg-sky-100 text-sky-700"
                            }`}
                          >
                            {f.direction}
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </section>
              </div>
            </div>
          )}

          {/* ================= TAB 4: LIVE PATIENT RISK SIMULATOR ================= */}
          {activeTab === "simulator" && (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              {/* Left: Clinical Input Panel */}
              <form
                onSubmit={handlePredict}
                className="rounded-3xl border border-slate-200/90 bg-white p-6 shadow-xs lg:col-span-7"
              >
                <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-5">
                  <div>
                    <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-teal-700">
                      <SlidersHorizontal className="h-3.5 w-3.5" />
                      Interactive Patient Input
                    </div>
                    <h3 className="mt-1 text-base font-extrabold text-slate-900">
                      Run Live Stacking Ensemble Screening
                    </h3>
                  </div>
                </div>

                {/* Preset Scenario Cards */}
                <div className="mt-5">
                  <div className="mb-2 text-[11px] font-bold uppercase tracking-wider text-slate-400">
                    One-Click Demo Presets
                  </div>
                  <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
                    {Object.entries(presets).map(([key, preset]) => {
                      const selected = activePreset === key;
                      return (
                        <button
                          type="button"
                          key={key}
                          onClick={() => applyPreset(key)}
                          className={`rounded-xl border p-3 text-left transition ${
                            selected
                              ? "border-teal-500 bg-teal-50/70 ring-1 ring-teal-500/30"
                              : "border-slate-200 bg-slate-50/50 hover:border-slate-300 hover:bg-white"
                          }`}
                        >
                          <div className="text-xs font-bold text-slate-900">{preset.label}</div>
                          <div className="mt-1 line-clamp-2 text-[10px] leading-snug text-slate-500">
                            {preset.summary}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Numerical Lab Biomarkers */}
                <div className="mt-6">
                  <div className="mb-3 text-[11px] font-bold uppercase tracking-wider text-slate-400">
                    Laboratory Biomarkers
                  </div>
                  <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
                    {(showAllFields ? KEY_NUM_FIELDS : KEY_NUM_FIELDS.slice(0, 8)).map((field) => (
                      <div key={field.key} className="rounded-xl border border-slate-200/80 bg-slate-50/50 p-3 focus-within:border-teal-500 focus-within:bg-white focus-within:ring-2 focus-within:ring-teal-500/15">
                        <div className="flex items-center justify-between">
                          <label className="text-xs font-bold text-slate-800">{field.label}</label>
                          <span className="font-mono-num text-[10px] font-semibold text-slate-400">
                            {field.unit}
                          </span>
                        </div>
                        <input
                          type="number"
                          step={field.step}
                          value={formValues[field.key] ?? ""}
                          onChange={(e) => handleInputChange(field.key, e.target.value)}
                          className="font-mono-num mt-1.5 w-full bg-transparent text-sm font-bold text-slate-900 focus:outline-none"
                        />
                        <div className="mt-0.5 text-[10px] text-slate-400">{field.range}</div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Categorical Indicators */}
                <div className="mt-6">
                  <div className="mb-3 text-[11px] font-bold uppercase tracking-wider text-slate-400">
                    Clinical History & Urinalysis
                  </div>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                    {(showAllFields ? CAT_FIELDS : CAT_FIELDS.slice(0, 6)).map((field) => (
                      <div key={field.key}>
                        <label className="block text-[11px] font-bold text-slate-700">
                          {field.label}
                        </label>
                        <select
                          value={formValues[field.key] ?? field.options[0]}
                          onChange={(e) => handleInputChange(field.key, e.target.value)}
                          className="mt-1 w-full rounded-xl border border-slate-200 bg-slate-50/70 px-3 py-2 text-xs font-semibold capitalize text-slate-800 focus:border-teal-500 focus:bg-white focus:outline-none"
                        >
                          {field.options.map((opt) => (
                            <option key={opt} value={opt}>
                              {opt}
                            </option>
                          ))}
                        </select>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-5">
                  <button
                    type="button"
                    onClick={() => setShowAllFields((s) => !s)}
                    className="text-xs font-bold text-slate-600 underline decoration-slate-300 underline-offset-4 hover:text-slate-900"
                  >
                    {showAllFields ? "Collapse to top 14 clinical fields" : "Expand all 24 UCI attributes"}
                  </button>
                  <button
                    type="submit"
                    disabled={predicting}
                    className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-teal-600 to-emerald-600 px-6 py-3 text-sm font-bold text-white shadow-md shadow-teal-600/20 transition hover:from-teal-700 hover:to-emerald-700 disabled:opacity-60"
                  >
                    {predicting ? (
                      <>
                        <Loader2 className="h-4 w-4 animate-spin" />
                        Evaluating Ensemble...
                      </>
                    ) : (
                      <>
                        <Cpu className="h-4 w-4" />
                        Run Stacking Prediction
                      </>
                    )}
                  </button>
                </div>
              </form>

              {/* Right: Live Diagnostic Output Panel */}
              <div className="space-y-4 lg:col-span-5">
                <div className="rounded-3xl border border-slate-200/90 bg-white p-6 shadow-xs">
                  <div className="flex items-center justify-between border-b border-slate-100 pb-4">
                    <div>
                      <h3 className="text-base font-extrabold text-slate-900">
                        Diagnostic Risk Readout
                      </h3>
                      <p className="text-xs text-slate-500">Live FastAPI StackingClassifier output</p>
                    </div>
                    <Activity className="h-5 w-5 text-teal-600" />
                  </div>

                  {predictionError && (
                    <div className="mt-5 flex items-start gap-2.5 rounded-2xl border border-amber-200 bg-amber-50 p-4 text-xs leading-relaxed text-amber-900">
                      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                      <p>{predictionError}</p>
                    </div>
                  )}

                  {!predictionResult && !predictionError && (
                    <div className="mt-6 rounded-2xl border border-dashed border-slate-300 bg-slate-50/70 px-6 py-12 text-center">
                      <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-2xl bg-white text-teal-600 shadow-xs ring-1 ring-slate-200">
                        <FlaskConical className="h-6 w-6" />
                      </div>
                      <h4 className="mt-4 text-sm font-bold text-slate-800">Ready for Live Inference</h4>
                      <p className="mt-1.5 text-xs leading-relaxed text-slate-500">
                        Pick a clinical scenario on the left and click{" "}
                        <strong className="text-slate-700">Run Stacking Prediction</strong> to see all three base models vote in real time.
                      </p>
                    </div>
                  )}

                  {predictionResult && (
                    <div className="mt-5 space-y-6">
                      {/* Animated SVG Risk Gauge */}
                      <div className="rounded-2xl border border-slate-100 bg-slate-50/80 p-5">
                        <RiskGauge
                          probability={predictionResult.ckd_probability}
                          isPositive={predictionResult.prediction === 1}
                        />
                        <div className="mt-4 flex flex-col items-center gap-1.5 text-center">
                          <span
                            className={`rounded-full px-3 py-1 text-xs font-extrabold uppercase tracking-wide ${
                              predictionResult.prediction === 1
                                ? "bg-rose-100 text-rose-700"
                                : "bg-teal-100 text-teal-800"
                            }`}
                          >
                            {predictionResult.risk_tier}
                          </span>
                          <div className="text-sm font-extrabold text-slate-900">
                            {predictionResult.label}
                          </div>
                        </div>
                      </div>

                      {/* Level-0 Base Classifier Votes */}
                      <div>
                        <div className="mb-2.5 text-[11px] font-bold uppercase tracking-wider text-slate-400">
                          Level-0 Base Model Consensus
                        </div>
                        <div className="space-y-2.5">
                          {predictionResult.base_model_votes.map((vote) => (
                            <div
                              key={vote.id}
                              className="rounded-xl border border-slate-200/80 bg-white p-3"
                            >
                              <div className="flex items-center justify-between text-xs">
                                <span className="font-bold text-slate-800">{vote.name}</span>
                                <span
                                  className={`rounded-md px-2 py-0.5 text-[10px] font-bold ${
                                    vote.vote === "CKD Positive"
                                      ? "bg-rose-50 text-rose-700 ring-1 ring-rose-200"
                                      : "bg-teal-50 text-teal-700 ring-1 ring-teal-200"
                                  }`}
                                >
                                  {vote.vote}
                                </span>
                              </div>
                              <div className="mt-2 flex items-center gap-3">
                                <div className="h-2 flex-1 overflow-hidden rounded-full bg-slate-100">
                                  <div
                                    className="h-full rounded-full transition-all duration-500"
                                    style={{
                                      width: `${Math.max(3, vote.ckd_probability * 100)}%`,
                                      backgroundColor: MODEL_COLORS[vote.id] || "#0d9488",
                                    }}
                                  />
                                </div>
                                <span className="font-mono-num w-12 text-right text-xs font-bold text-slate-700">
                                  {(vote.ckd_probability * 100).toFixed(1)}%
                                </span>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>

                      {/* Triggered Clinical Thresholds */}
                      <div>
                        <div className="mb-2 text-[11px] font-bold uppercase tracking-wider text-slate-400">
                          Key Biomarker Flags
                        </div>
                        <ul className="space-y-2">
                          {predictionResult.clinical_flags.map((flag, idx) => (
                            <li
                              key={idx}
                              className="flex items-start gap-2 rounded-xl bg-slate-50 px-3 py-2 text-xs text-slate-700"
                            >
                              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-teal-600" />
                              <span>{flag}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    </div>
                  )}
                </div>

                <div className="flex items-start gap-2 rounded-2xl border border-slate-200/70 bg-white/70 p-3.5 text-[11px] leading-relaxed text-slate-500">
                  <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-400" />
                  <span>
                    Clinical decision-support prototype trained on the UCI CKD dataset for demonstration and research validation. Not intended as a standalone medical diagnosis.
                  </span>
                </div>
              </div>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}

function HeroStat({ label, value, accent }) {
  return (
    <div className="rounded-2xl border border-white/10 bg-white/5 p-4 backdrop-blur-xs">
      <div className="text-[11px] font-medium text-slate-300">{label}</div>
      <div className={`font-mono-num mt-1 text-2xl font-extrabold ${accent}`}>{value}</div>
    </div>
  );
}

function MetricCard({ label, value, detail, badge }) {
  return (
    <div className="rounded-2xl border border-slate-200/90 bg-white p-5 shadow-xs transition hover:shadow-md">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-bold text-slate-500">{label}</span>
        <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-bold text-slate-600">
          {badge}
        </span>
      </div>
      <div className="font-mono-num mt-2 text-3xl font-extrabold tracking-tight text-slate-900">
        {value}
      </div>
      <div className="mt-1 text-xs text-slate-500">{detail}</div>
    </div>
  );
}

function CmCell({ title, count, pct, sub, tone }) {
  const styles = {
    teal: "border-teal-200 bg-teal-50/70 text-teal-950",
    amber: "border-amber-200 bg-amber-50/70 text-amber-950",
    rose: "border-rose-200 bg-rose-50/70 text-rose-950",
    sky: "border-sky-200 bg-sky-50/70 text-sky-950",
  };
  const pill = {
    teal: "bg-teal-600/15 text-teal-800",
    amber: "bg-amber-600/15 text-amber-800",
    rose: "bg-rose-600/15 text-rose-800",
    sky: "bg-sky-600/15 text-sky-800",
  };
  return (
    <div className={`rounded-2xl border p-4 ${styles[tone]}`}>
      <div className="flex items-center justify-between gap-1">
        <span className="text-[11px] font-bold uppercase tracking-wide opacity-80">{title}</span>
        <span className={`font-mono-num rounded-md px-1.5 py-0.5 text-[10px] font-bold ${pill[tone]}`}>
          {pct.toFixed(1)}%
        </span>
      </div>
      <div className="font-mono-num mt-2 text-3xl font-extrabold">{count}</div>
      <div className="mt-1 text-[11px] opacity-75">{sub}</div>
    </div>
  );
}