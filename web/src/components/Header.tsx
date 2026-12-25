import { Activity, BookOpen, Layers, Microscope, Moon, Sun } from "lucide-react";
import type { HealthStatus } from "../types";

export type ActiveTab = "scan" | "batch" | "atlas";

interface HeaderProps {
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
  health: HealthStatus | null;
  darkMode: boolean;
  onToggleTheme: () => void;
}

export function Header({
  activeTab,
  onTabChange,
  health,
  darkMode,
  onToggleTheme,
}: HeaderProps) {
  const navItems: { id: ActiveTab; label: string; icon: typeof Microscope }[] = [
    { id: "scan", label: "Single Scan", icon: Microscope },
    { id: "batch", label: "Batch Triage", icon: Layers },
    { id: "atlas", label: "Disease Atlas", icon: BookOpen },
  ];

  return (
    <header className="sticky top-0 z-30 border-b border-emerald-950/50 bg-[#0b110e]/90 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-emerald-500/30 bg-emerald-950/60 shadow-inner">
            <svg viewBox="0 0 128 128" className="h-7 w-7" fill="none" aria-hidden="true">
              <path
                d="M24 40V26a2 2 0 0 1 2-2h14M104 40V26a2 2 0 0 0-2-2H88M24 88v14a2 2 0 0 0 2 2h14M104 88v14a2 2 0 0 1-2 2H88"
                stroke="#34D399"
                strokeOpacity="0.65"
                strokeWidth="4"
                strokeLinecap="round"
              />
              <path
                d="M92 34C63 34 40 53 38 82c12 10 34 8 46-6 10-12 11-28 8-42Z"
                fill="#10B981"
              />
              <path
                d="M35 93c11-16 25-31 44-44"
                stroke="#ECFDF5"
                strokeWidth="4"
                strokeLinecap="round"
              />
            </svg>
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-semibold tracking-tight text-zinc-100">
                Plant Disease Classifier
              </h1>
              <span className="rounded-md border border-emerald-500/25 bg-emerald-500/10 px-1.5 py-0.5 font-mono text-[11px] text-emerald-300">
                v{health?.version ?? "2.0.0"}
              </span>
            </div>
            <p className="text-xs text-zinc-400">
              Botanical pathology workbench · Grad-CAM explainability · 38 PlantVillage classes
            </p>
          </div>
        </div>

        <nav className="flex items-center gap-1 rounded-xl border border-zinc-800 bg-zinc-900/80 p-1">
          {navItems.map(({ id, label, icon: Icon }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onTabChange(id)}
                className={`flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                  active
                    ? "bg-emerald-500/15 text-emerald-300 shadow-sm ring-1 ring-emerald-500/30"
                    : "text-zinc-400 hover:bg-zinc-800/70 hover:text-zinc-200"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {label}
              </button>
            );
          })}
        </nav>

        <div className="flex items-center gap-2.5">
          {health ? (
            <div className="flex items-center gap-2">
              <div
                className={`flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium ${
                  health.is_demo
                    ? "border-amber-500/30 bg-amber-500/10 text-amber-300"
                    : "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                }`}
                title={`Input ${health.input_size.join("×")} · ${health.num_classes} classes`}
              >
                <Activity className="h-3.5 w-3.5" />
                <span className="font-mono">
                  {health.is_demo ? "DEMO SIMULATOR" : health.backend}
                </span>
              </div>
              {!health.is_demo && (
                <span
                  className={`rounded-full border px-2.5 py-1 font-mono text-[11px] ${
                    health.is_calibrated
                      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                      : "border-amber-500/30 bg-amber-500/10 text-amber-300"
                  }`}
                  title={
                    health.is_calibrated
                      ? `Temperature-scaled (T=${health.temperature.toFixed(2)})`
                      : "Upstream weights are uncalibrated; raw softmax may saturate on wild photos"
                  }
                >
                  {health.is_calibrated ? `T=${health.temperature.toFixed(2)}` : "Uncalibrated"}
                </span>
              )}
            </div>
          ) : (
            <div className="rounded-full border border-zinc-800 bg-zinc-900 px-3 py-1 text-xs text-zinc-400">
              Connecting...
            </div>
          )}

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label="Toggle color theme"
            className="flex h-8 w-8 items-center justify-center rounded-lg border border-zinc-800 bg-zinc-900 text-zinc-400 transition hover:border-zinc-700 hover:text-zinc-100"
          >
            {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
        </div>
      </div>
    </header>
  );
}
