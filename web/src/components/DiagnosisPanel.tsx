import {
  AlertTriangle,
  CheckCircle2,
  Download,
  Microscope,
  ShieldAlert,
  Stethoscope,
} from "lucide-react";
import type { PredictionResponse } from "../types";

interface DiagnosisPanelProps {
  result: PredictionResponse;
}

const SEVERITY_BADGE: Record<string, string> = {
  None: "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
  Moderate: "border-amber-500/30 bg-amber-500/10 text-amber-300",
  High: "border-orange-500/30 bg-orange-500/10 text-orange-300",
  Critical: "border-rose-500/35 bg-rose-500/15 text-rose-300",
};

export function DiagnosisPanel({ result }: DiagnosisPanelProps) {
  const { pathology } = result;
  const healthy = result.is_healthy;
  const uncalibrated = !result.is_calibrated && !result.is_demo;

  const exportJson = () => {
    const blob = new Blob([JSON.stringify(result, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${result.filename.replace(/\.[^.]+$/, "")}-diagnosis.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const cardSurface = uncalibrated
    ? "border-amber-500/35 bg-gradient-to-br from-amber-950/20 to-[#101714]"
    : healthy
      ? "border-emerald-500/30 bg-gradient-to-br from-emerald-950/50 to-[#101714]"
      : "border-rose-500/30 bg-gradient-to-br from-rose-950/35 to-[#101714]";

  return (
    <div className="space-y-4">
      {uncalibrated && (
        <div className="flex items-start gap-3 rounded-2xl border-2 border-amber-500/55 bg-amber-500/15 p-4 text-xs text-amber-100 shadow-lg">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
          <div>
            <div className="text-sm font-bold tracking-tight text-amber-300">
              Uncalibrated Model: Scores Are Not Reliable Confidence Signals
            </div>
            <p className="mt-1 leading-relaxed text-amber-100/90">
              The shipped PlantVillage weights were trained on uniform lab-background leaves without
              temperature scaling and can output 96-100% raw softmax scores even on blurry noise or
              off-domain photos. Treat the class below as an unverified candidate match. Inspect the
              Grad-CAM overlay or calibrate/retrain with{" "}
              <code className="rounded bg-black/35 px-1.5 py-0.5 font-mono text-amber-200">
                plant-classifier train
              </code>
              .
            </p>
          </div>
        </div>
      )}

      <div className={`rounded-2xl border p-5 shadow-lg ${cardSurface}`}>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              {uncalibrated ? (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-500/40 bg-amber-500/15 px-2.5 py-0.5 text-xs font-medium text-amber-300">
                  <AlertTriangle className="h-3.5 w-3.5" />
                  {healthy ? "Unverified Candidate (Healthy Class)" : "Unverified Candidate Match"}
                </span>
              ) : healthy ? (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/15 px-2.5 py-0.5 text-xs font-medium text-emerald-300">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  Healthy Foliage
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-rose-500/30 bg-rose-500/15 px-2.5 py-0.5 text-xs font-medium text-rose-300">
                  <ShieldAlert className="h-3.5 w-3.5" />
                  Pathology Detected
                </span>
              )}
              <span className="rounded-full border border-zinc-700 bg-zinc-900/80 px-2.5 py-0.5 text-xs text-zinc-300">
                {pathology.pathogen_type}
              </span>
              <span
                className={`rounded-full border px-2.5 py-0.5 text-xs font-medium ${
                  uncalibrated
                    ? "border-zinc-700 bg-zinc-900/80 text-zinc-400"
                    : SEVERITY_BADGE[pathology.severity] ?? SEVERITY_BADGE.Moderate
                }`}
              >
                {uncalibrated ? `Class Severity: ${pathology.severity} (ref)` : `Severity: ${pathology.severity}`}
              </span>
            </div>

            <h2 className="mt-3 text-2xl font-bold tracking-tight text-zinc-50">
              {result.display_name}
            </h2>
            <p className="mt-1 font-mono text-xs text-zinc-400">
              Pathogen: <span className="text-zinc-200">{pathology.pathogen}</span>
            </p>
          </div>

          <button
            type="button"
            onClick={exportJson}
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900/90 px-3 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-emerald-500/40 hover:text-emerald-300"
          >
            <Download className="h-3.5 w-3.5" />
            JSON
          </button>
        </div>

        <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-4">
          <MetricTile
            label={result.is_calibrated ? "Confidence" : "Raw Softmax (Uncal.)"}
            value={`${result.confidence_pct.toFixed(1)}%`}
            muted={uncalibrated}
          />
          <MetricTile
            label={result.is_calibrated ? "Top-2 Margin" : "Raw Margin"}
            value={`${(result.margin * 100).toFixed(1)}%`}
            muted={uncalibrated}
          />
          <MetricTile
            label={result.is_calibrated ? "Norm. Entropy" : "Raw Entropy"}
            value={result.normalized_entropy.toFixed(2)}
            muted={uncalibrated}
          />
          <MetricTile label="Latency" value={`${result.latency_ms.toFixed(0)} ms`} />
        </div>

        {result.is_uncertain &&
          result.uncertainty_reason &&
          (!uncalibrated || result.uncertainty_reason.includes("Additionally,")) && (
            <div className="mt-4 flex items-start gap-2.5 rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-200">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
              <div>
                <div className="font-semibold text-amber-300">Uncertainty Flag Triggered</div>
                <p className="mt-0.5 leading-relaxed text-amber-200/90">
                  {result.uncertainty_reason}
                </p>
              </div>
            </div>
          )}
      </div>

      <div className="rounded-2xl border border-zinc-800/90 bg-[#101714] p-4 shadow-lg">
        <div className="mb-3 flex items-center gap-2">
          <Microscope className="h-4 w-4 text-emerald-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
            Differential Probability Distribution (Top {result.top_predictions.length})
          </h3>
        </div>
        <div className="space-y-2.5">
          {result.top_predictions.map((cand, index) => (
            <div key={cand.raw_class} className="space-y-1">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-zinc-200">
                  <span className="mr-2 font-mono text-zinc-500">#{index + 1}</span>
                  {cand.display_name}
                </span>
                <span className="font-mono tabular-nums text-zinc-300">
                  {cand.confidence_pct.toFixed(2)}%
                </span>
              </div>
              <div className="h-2 overflow-hidden rounded-full bg-zinc-900">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    index === 0
                      ? uncalibrated
                        ? "bg-amber-500"
                        : cand.is_healthy
                          ? "bg-emerald-500"
                          : "bg-rose-500"
                      : "bg-zinc-600"
                  }`}
                  style={{ width: `${Math.max(2, cand.confidence_pct)}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="rounded-2xl border border-zinc-800/90 bg-[#101714] p-4 shadow-lg">
        <div className="mb-2 flex items-center gap-2">
          <Stethoscope className="h-4 w-4 text-emerald-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
            {uncalibrated
              ? "Reference Notes for Predicted Class (Verify Symptoms Visually)"
              : "Agronomic Field Guide"}
          </h3>
        </div>
        <p className="text-xs leading-relaxed text-zinc-300">
          <span className="font-semibold text-zinc-100">Visual Symptoms: </span>
          {pathology.symptoms}
        </p>
        <div className="mt-3">
          <div className="text-xs font-semibold text-zinc-100">
            {uncalibrated ? "Standard Management (If Confirmed)" : "Recommended Actions"}
          </div>
          <ul className="mt-1.5 space-y-1.5 text-xs text-zinc-300">
            {pathology.management.map((step) => (
              <li key={step} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-emerald-400" />
                <span>{step}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}

function MetricTile({
  label,
  value,
  muted = false,
}: {
  label: string;
  value: string;
  muted?: boolean;
}) {
  return (
    <div className="rounded-xl border border-zinc-800/90 bg-zinc-950/60 px-3 py-2">
      <div className="text-[11px] text-zinc-400">{label}</div>
      <div
        className={`mt-0.5 font-mono text-base font-semibold tabular-nums ${
          muted ? "text-amber-200" : "text-zinc-100"
        }`}
      >
        {value}
      </div>
    </div>
  );
}
