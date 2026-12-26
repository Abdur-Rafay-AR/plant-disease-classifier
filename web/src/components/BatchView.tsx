import { Download, FileSpreadsheet, UploadCloud } from "lucide-react";
import { useRef, useState } from "react";
import { predictBatch } from "../api/client";
import type { BatchResponse } from "../types";

type TriageFilter = "all" | "diseased" | "healthy" | "uncertain" | "error";

export function BatchView() {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [batch, setBatch] = useState<BatchResponse | null>(null);
  const [filter, setFilter] = useState<TriageFilter>("all");

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setLoading(true);
    setError(null);
    try {
      const list = Array.from(files).slice(0, 50);
      const data = await predictBatch(list);
      setBatch(data);
      setFilter("all");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Batch triage failed.");
    } finally {
      setLoading(false);
    }
  };

  const downloadCsv = () => {
    if (!batch) return;
    const headers = [
      "filename",
      "crop",
      "condition",
      "is_healthy",
      "confidence_pct",
      "margin",
      "is_uncertain",
      "latency_ms",
      "error",
    ];
    const rows = batch.items.map((item) =>
      [
        item.filename,
        item.crop ?? "",
        item.condition ?? "",
        item.is_healthy ?? "",
        item.confidence_pct ?? "",
        item.margin ?? "",
        item.is_uncertain ?? "",
        item.latency_ms ?? "",
        item.error ?? "",
      ]
        .map((v) => `"${String(v).replace(/"/g, '""')}"`)
        .join(",")
    );
    const blob = new Blob([[headers.join(","), ...rows].join("\n")], {
      type: "text/csv;charset=utf-8",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `plant-triage-${Date.now()}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const downloadJson = () => {
    if (!batch) return;
    const blob = new Blob([JSON.stringify(batch, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `plant-triage-${Date.now()}.json`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const filteredItems =
    batch?.items.filter((item) => {
      if (filter === "all") return true;
      if (filter === "error") return Boolean(item.error);
      if (item.error) return false;
      if (filter === "healthy") return item.is_healthy;
      if (filter === "diseased") return !item.is_healthy;
      if (filter === "uncertain") return item.is_uncertain;
      return true;
    }) ?? [];

  return (
    <div className="space-y-6">
      <div
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          void handleFiles(e.dataTransfer.files);
        }}
        onClick={() => inputRef.current?.click()}
        className="flex cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed border-emerald-500/35 bg-[#101714] px-6 py-10 text-center transition hover:border-emerald-400/60 hover:bg-emerald-950/15"
      >
        <input
          ref={inputRef}
          type="file"
          multiple
          accept="image/*"
          className="hidden"
          onChange={(e) => void handleFiles(e.target.files)}
        />
        <UploadCloud className="h-9 w-9 text-emerald-400" />
        <h2 className="mt-3 text-sm font-semibold text-zinc-100">
          {loading ? "Processing batch..." : "Drop up to 50 leaf images for batch triage"}
        </h2>
        <p className="mt-1 text-xs text-zinc-400">
          Supports PNG, JPG, JPEG, WebP, BMP, TIFF · Outputs sortable triage table &amp; CSV/JSON
        </p>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {batch && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
            <KpiCard label="Processed" value={String(batch.total_images)} />
            <KpiCard label="Healthy" value={String(batch.healthy_count)} tone="emerald" />
            <KpiCard label="Diseased" value={String(batch.diseased_count)} tone="rose" />
            <KpiCard label="Uncertain" value={String(batch.uncertain_count)} tone="amber" />
            <KpiCard
              label="Avg Confidence"
              value={`${batch.average_confidence_pct.toFixed(1)}%`}
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap gap-1.5">
              {(["all", "diseased", "healthy", "uncertain", "error"] as TriageFilter[]).map(
                (key) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => setFilter(key)}
                    className={`rounded-lg border px-3 py-1 text-xs font-medium capitalize transition ${
                      filter === key
                        ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                        : "border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200"
                    }`}
                  >
                    {key}
                  </button>
                )
              )}
            </div>

            <div className="flex gap-2">
              <button
                type="button"
                onClick={downloadCsv}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-200 hover:border-emerald-500/40"
              >
                <FileSpreadsheet className="h-3.5 w-3.5" />
                Export CSV
              </button>
              <button
                type="button"
                onClick={downloadJson}
                className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-200 hover:border-emerald-500/40"
              >
                <Download className="h-3.5 w-3.5" />
                Export JSON
              </button>
            </div>
          </div>

          <div className="overflow-x-auto rounded-2xl border border-zinc-800 bg-[#101714]">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-zinc-800 text-[11px] uppercase tracking-wider text-zinc-400">
                <tr>
                  <th className="px-4 py-3">File</th>
                  <th className="px-4 py-3">Diagnosis</th>
                  <th className="px-4 py-3">Status</th>
                  <th className="px-4 py-3 text-right">Confidence</th>
                  <th className="px-4 py-3 text-right">Margin</th>
                  <th className="px-4 py-3 text-right">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-800/70">
                {filteredItems.map((item) => (
                  <tr key={item.filename} className="hover:bg-zinc-900/40">
                    <td className="px-4 py-2.5 font-mono text-zinc-200">{item.filename}</td>
                    <td className="px-4 py-2.5 text-zinc-200">
                      {item.error ? (
                        <span className="text-rose-400">{item.error}</span>
                      ) : (
                        item.display_name
                      )}
                    </td>
                    <td className="px-4 py-2.5">
                      {item.error ? (
                        <span className="rounded bg-rose-500/15 px-2 py-0.5 text-rose-300">
                          Error
                        </span>
                      ) : item.is_uncertain ? (
                        <span className="rounded bg-amber-500/15 px-2 py-0.5 text-amber-300">
                          {item.is_calibrated || item.is_demo ? "Uncertain" : "Uncalibrated"}
                        </span>
                      ) : item.is_healthy ? (
                        <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-emerald-300">
                          Healthy
                        </span>
                      ) : (
                        <span className="rounded bg-rose-500/15 px-2 py-0.5 text-rose-300">
                          Diseased
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-zinc-200">
                      {item.error ? "-" : `${item.confidence_pct.toFixed(1)}%`}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-zinc-400">
                      {item.error ? "-" : `${(item.margin * 100).toFixed(1)}%`}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono tabular-nums text-zinc-400">
                      {item.error ? "-" : `${item.latency_ms.toFixed(0)} ms`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

function KpiCard({
  label,
  value,
  tone = "neutral",
}: {
  label: string;
  value: string;
  tone?: "neutral" | "emerald" | "rose" | "amber";
}) {
  const toneClasses = {
    neutral: "text-zinc-100",
    emerald: "text-emerald-400",
    rose: "text-rose-400",
    amber: "text-amber-400",
  }[tone];
  return (
    <div className="rounded-xl border border-zinc-800 bg-[#101714] px-4 py-3">
      <div className="text-[11px] text-zinc-400">{label}</div>
      <div className={`mt-1 font-mono text-xl font-bold tabular-nums ${toneClasses}`}>
        {value}
      </div>
    </div>
  );
}
