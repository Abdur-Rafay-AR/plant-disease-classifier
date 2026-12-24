import { Columns2, Eye, Layers, Sparkles } from "lucide-react";
import { useState } from "react";
import type { PredictionResponse } from "../types";

type ViewMode = "split" | "overlay" | "side";

interface SpecimenViewerProps {
  previewUrl: string;
  result: PredictionResponse | null;
  loading: boolean;
}

export function SpecimenViewer({ previewUrl, result, loading }: SpecimenViewerProps) {
  const [mode, setMode] = useState<ViewMode>("split");
  const [splitPct, setSplitPct] = useState(50);
  const [overlayAlpha, setOverlayAlpha] = useState(85);

  const overlayUrl = result?.explainability.overlay_data_url ?? null;
  const explainMethod = result?.explainability.method ?? null;

  return (
    <div className="rounded-2xl border border-zinc-800/90 bg-[#101714] p-4 shadow-lg">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Sparkles className="h-4 w-4 text-emerald-400" />
          <span className="text-xs font-semibold uppercase tracking-wider text-zinc-300">
            Specimen &amp; Explainability
          </span>
          {explainMethod && (
            <span className="rounded-md border border-emerald-500/25 bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
              {explainMethod}
            </span>
          )}
        </div>

        {overlayUrl && (
          <div className="flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-900/90 p-0.5">
            {(
              [
                { id: "split", label: "Split", icon: Columns2 },
                { id: "overlay", label: "Overlay", icon: Layers },
                { id: "side", label: "Side-by-side", icon: Eye },
              ] as const
            ).map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => setMode(id)}
                className={`flex items-center gap-1.5 rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                  mode === id
                    ? "bg-emerald-500/20 text-emerald-300"
                    : "text-zinc-400 hover:text-zinc-200"
                }`}
              >
                <Icon className="h-3 w-3" />
                {label}
              </button>
            ))}
          </div>
        )}
      </div>

      <div className="relative overflow-hidden rounded-xl border border-zinc-800 bg-zinc-950/70">
        {loading && (
          <div className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-2 bg-zinc-950/75 backdrop-blur-xs">
            <div className="h-7 w-7 animate-spin rounded-full border-2 border-emerald-500 border-t-transparent" />
            <span className="font-mono text-xs text-emerald-300">
              Running inference &amp; attribution map...
            </span>
          </div>
        )}

        {!overlayUrl || mode === "overlay" ? (
          <div className="relative flex aspect-square max-h-[420px] w-full items-center justify-center">
            <img
              src={previewUrl}
              alt="Uploaded leaf specimen"
              className="h-full w-full object-contain"
            />
            {overlayUrl && (
              <img
                src={overlayUrl}
                alt="Activation heatmap overlay"
                style={{ opacity: overlayAlpha / 100 }}
                className="pointer-events-none absolute inset-0 h-full w-full object-contain transition-opacity"
              />
            )}
          </div>
        ) : mode === "split" ? (
          <div className="relative aspect-square max-h-[420px] w-full select-none">
            <img
              src={previewUrl}
              alt="Original leaf specimen"
              className="h-full w-full object-contain"
            />
            <div
              className="pointer-events-none absolute inset-0 overflow-hidden"
              style={{ clipPath: `inset(0 0 0 ${splitPct}%)` }}
            >
              <img
                src={overlayUrl}
                alt="Grad-CAM lesion attribution"
                className="h-full w-full object-contain"
              />
            </div>
            <div
              className="pointer-events-none absolute inset-y-0 w-0.5 bg-emerald-400 shadow-[0_0_10px_rgba(52,211,153,0.9)]"
              style={{ left: `${splitPct}%` }}
            />
            <span className="pointer-events-none absolute top-2 left-2 rounded bg-zinc-950/80 px-2 py-0.5 font-mono text-[10px] text-zinc-300">
              Original
            </span>
            <span className="pointer-events-none absolute top-2 right-2 rounded bg-zinc-950/80 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
              Activation Map
            </span>
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-2 p-2">
            <div className="relative aspect-square overflow-hidden rounded-lg bg-zinc-900">
              <img
                src={previewUrl}
                alt="Original leaf"
                className="h-full w-full object-contain"
              />
              <span className="absolute bottom-2 left-2 rounded bg-zinc-950/80 px-2 py-0.5 font-mono text-[10px] text-zinc-300">
                Original
              </span>
            </div>
            <div className="relative aspect-square overflow-hidden rounded-lg bg-zinc-900">
              <img
                src={overlayUrl}
                alt="Heatmap overlay"
                className="h-full w-full object-contain"
              />
              <span className="absolute bottom-2 left-2 rounded bg-zinc-950/80 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
                Attribution
              </span>
            </div>
          </div>
        )}
      </div>

      {overlayUrl && mode !== "side" && (
        <div className="mt-3 flex items-center gap-3 text-xs text-zinc-400">
          <span className="font-mono text-[11px] whitespace-nowrap">
            {mode === "split" ? "Wipe position" : "Overlay opacity"}
          </span>
          <input
            type="range"
            min={0}
            max={100}
            value={mode === "split" ? splitPct : overlayAlpha}
            onChange={(e) =>
              mode === "split"
                ? setSplitPct(Number(e.target.value))
                : setOverlayAlpha(Number(e.target.value))
            }
            className="h-1.5 w-full cursor-pointer accent-emerald-500"
          />
          <span className="w-10 text-right font-mono text-[11px] tabular-nums text-zinc-300">
            {mode === "split" ? splitPct : overlayAlpha}%
          </span>
        </div>
      )}

      {result && (
        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-zinc-800/80 pt-3 text-[11px] text-zinc-400">
          <div className="font-mono">
            {result.image.width}×{result.image.height}px · {result.image.format} ({result.image.mode}
            →RGB)
          </div>
          <div className="flex items-center gap-2">
            <span>Low</span>
            <span
              className="h-2 w-24 rounded-full"
              style={{
                background:
                  "linear-gradient(90deg, #14235f 0%, #1096a5 25%, #73dc5a 50%, #f8c428 75%, #e12d23 100%)",
              }}
            />
            <span>High</span>
          </div>
        </div>
      )}
    </div>
  );
}
