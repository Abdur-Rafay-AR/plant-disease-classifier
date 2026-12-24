import { Camera, Clipboard, History, Trash2, UploadCloud } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { fetchClasses, fetchHealth, predictSingle } from "./api/client";
import { AtlasView } from "./components/AtlasView";
import { BatchView } from "./components/BatchView";
import { CameraModal } from "./components/CameraModal";
import { DiagnosisPanel } from "./components/DiagnosisPanel";
import { Header, type ActiveTab } from "./components/Header";
import { SpecimenViewer } from "./components/SpecimenViewer";
import type { ClassesResponse, HealthStatus, PredictionResponse, ScanRecord } from "./types";

export function App() {
  const [tab, setTab] = useState<ActiveTab>("scan");
  const [darkMode, setDarkMode] = useState(true);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [atlas, setAtlas] = useState<ClassesResponse | null>(null);

  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [cameraOpen, setCameraOpen] = useState(false);
  const [history, setHistory] = useState<ScanRecord[]>([]);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    void fetchHealth().then(setHealth).catch(() => null);
    void fetchClasses().then(setAtlas).catch(() => null);
  }, []);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
    document.documentElement.classList.toggle("light", !darkMode);
  }, [darkMode]);

  const analyzeFile = useCallback(async (file: File) => {
    const objectUrl = URL.createObjectURL(file);
    setPreviewUrl(objectUrl);
    setLoading(true);
    setError(null);
    try {
      const prediction = await predictSingle(file, { explain: true, topK: 5 });
      setResult(prediction);
      setHistory((prev) => [
        {
          id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
          timestamp: new Date().toLocaleTimeString(),
          previewUrl: objectUrl,
          result: prediction,
        },
        ...prev.slice(0, 7),
      ]);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Prediction failed.");
      setResult(null);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      if (tab !== "scan") return;
      const items = event.clipboardData?.items;
      if (!items) return;
      for (const item of items) {
        if (item.type.startsWith("image/")) {
          const pasted = item.getAsFile();
          if (pasted) {
            void analyzeFile(pasted);
            break;
          }
        }
      }
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, [analyzeFile, tab]);

  return (
    <div
      className={`min-h-screen transition-colors ${
        darkMode ? "bg-[#090d0b] text-zinc-100" : "bg-stone-100 text-zinc-900"
      }`}
    >
      <Header
        activeTab={tab}
        onTabChange={setTab}
        health={health}
        darkMode={darkMode}
        onToggleTheme={() => setDarkMode((d) => !d)}
      />

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {health?.is_demo && (
          <div className="mb-5 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
            Running in <span className="font-semibold">Simulated Demo Mode</span> (no TensorFlow
            weights loaded). Outputs reflect color-heuristic previews for UI evaluation; run{" "}
            <code className="rounded bg-black/30 px-1.5 py-0.5 font-mono">
              plant-classifier serve
            </code>{" "}
            with TensorFlow installed to evaluate{" "}
            <code className="rounded bg-black/30 px-1.5 py-0.5 font-mono">
              model/Plant_Disease_Detection.h5
            </code>
            .
          </div>
        )}

        {tab === "scan" && (
          <div className="space-y-6">
            <div className="grid gap-6 lg:grid-cols-12">
              <div className="space-y-4 lg:col-span-5">
                <div
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault();
                    const dropped = e.dataTransfer.files?.[0];
                    if (dropped) void analyzeFile(dropped);
                  }}
                  className="rounded-2xl border border-dashed border-emerald-500/35 bg-[#101714] p-5 text-center transition hover:border-emerald-400/60"
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={(e) => {
                      const picked = e.target.files?.[0];
                      if (picked) void analyzeFile(picked);
                    }}
                  />
                  <UploadCloud className="mx-auto h-8 w-8 text-emerald-400" />
                  <p className="mt-2 text-sm font-semibold text-zinc-100">
                    Drop a leaf image, or choose an input source
                  </p>
                  <p className="mt-1 text-xs text-zinc-400">
                    Supports JPG, PNG (RGBA safe), WebP, BMP, TIFF · EXIF-corrected
                  </p>
                  <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className="rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white transition hover:bg-emerald-500"
                    >
                      Select Image
                    </button>
                    <button
                      type="button"
                      onClick={() => setCameraOpen(true)}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs font-medium text-zinc-200 hover:border-emerald-500/40"
                    >
                      <Camera className="h-3.5 w-3.5" />
                      Camera
                    </button>
                    <span className="inline-flex items-center gap-1 rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1.5 font-mono text-[11px] text-zinc-400">
                      <Clipboard className="h-3 w-3" />
                      Ctrl+V
                    </span>
                  </div>
                </div>

                {error && (
                  <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-3 text-xs text-rose-200">
                    {error}
                  </div>
                )}

                {previewUrl && (
                  <SpecimenViewer previewUrl={previewUrl} result={result} loading={loading} />
                )}
              </div>

              <div className="lg:col-span-7">
                {result ? (
                  <DiagnosisPanel result={result} />
                ) : (
                  <div className="flex h-full min-h-[380px] flex-col items-center justify-center rounded-2xl border border-zinc-800/90 bg-[#101714] p-8 text-center">
                    <div className="rounded-2xl border border-emerald-500/20 bg-emerald-500/10 p-4 text-emerald-400">
                      <UploadCloud className="h-8 w-8" />
                    </div>
                    <h2 className="mt-4 text-base font-semibold text-zinc-100">
                      Ready for Botanical Diagnosis
                    </h2>
                    <p className="mt-1.5 max-w-md text-xs leading-relaxed text-zinc-400">
                      Upload or paste a leaf specimen to inspect top-5 differential probabilities,
                      uncertainty metrics, Grad-CAM lesion attribution, and pathogen management
                      guidance across 38 crop-disease classes.
                    </p>
                  </div>
                )}
              </div>
            </div>

            {history.length > 0 && (
              <div className="rounded-2xl border border-zinc-800/90 bg-[#101714] p-4">
                <div className="mb-3 flex items-center justify-between">
                  <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-zinc-300">
                    <History className="h-4 w-4 text-emerald-400" />
                    Session History ({history.length})
                  </div>
                  <button
                    type="button"
                    onClick={() => setHistory([])}
                    className="inline-flex items-center gap-1 text-xs text-zinc-400 hover:text-rose-300"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                    Clear
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
                  {history.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => {
                        setPreviewUrl(item.previewUrl);
                        setResult(item.result);
                      }}
                      className="group overflow-hidden rounded-xl border border-zinc-800 bg-zinc-950 text-left transition hover:border-emerald-500/50"
                    >
                      <img
                        src={item.previewUrl}
                        alt={item.result.display_name}
                        className="aspect-square w-full object-cover transition group-hover:scale-105"
                      />
                      <div className="p-2">
                        <div className="truncate text-[11px] font-medium text-zinc-200">
                          {item.result.condition}
                        </div>
                        <div className="font-mono text-[10px] text-zinc-400">
                          {item.result.confidence_pct.toFixed(0)}% · {item.timestamp}
                        </div>
                      </div>
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {tab === "batch" && <BatchView />}

        {tab === "atlas" && (
          <AtlasView classes={atlas?.classes ?? []} crops={atlas?.crops ?? []} />
        )}
      </main>

      <CameraModal
        open={cameraOpen}
        onClose={() => setCameraOpen(false)}
        onCapture={(file) => void analyzeFile(file)}
      />
    </div>
  );
}
export default App;
