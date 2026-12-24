import { Search } from "lucide-react";
import { useMemo, useState } from "react";
import type { DiseaseKnowledge } from "../types";

interface AtlasViewProps {
  classes: DiseaseKnowledge[];
  crops: string[];
}

export function AtlasView({ classes, crops }: AtlasViewProps) {
  const [query, setQuery] = useState("");
  const [selectedCrop, setSelectedCrop] = useState("All");
  const [selectedType, setSelectedType] = useState("All");

  const pathogenTypes = useMemo(
    () => ["All", ...Array.from(new Set(classes.map((c) => c.pathogen_type)))],
    [classes]
  );

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return classes.filter((item) => {
      if (selectedCrop !== "All" && item.crop !== selectedCrop) return false;
      if (selectedType !== "All" && item.pathogen_type !== selectedType) return false;
      if (!q) return true;
      return (
        item.display_name.toLowerCase().includes(q) ||
        item.pathogen.toLowerCase().includes(q) ||
        item.symptoms.toLowerCase().includes(q)
      );
    });
  }, [classes, query, selectedCrop, selectedType]);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-3 rounded-2xl border border-zinc-800 bg-[#101714] p-4">
        <div className="relative min-w-[220px] flex-1">
          <Search className="pointer-events-none absolute top-2.5 left-3 h-4 w-4 text-zinc-500" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search crop, disease, pathogen, or symptom..."
            className="w-full rounded-xl border border-zinc-800 bg-zinc-950 py-2 pr-3 pl-9 text-xs text-zinc-100 placeholder:text-zinc-500 focus:border-emerald-500/50 focus:outline-none"
          />
        </div>

        <select
          value={selectedCrop}
          onChange={(e) => setSelectedCrop(e.target.value)}
          className="rounded-xl border border-zinc-800 bg-zinc-950 px-3 py-2 text-xs text-zinc-200 focus:border-emerald-500/50 focus:outline-none"
        >
          <option value="All">All crops ({crops.length})</option>
          {crops.map((crop) => (
            <option key={crop} value={crop}>
              {crop}
            </option>
          ))}
        </select>

        <div className="flex flex-wrap gap-1">
          {pathogenTypes.map((type) => (
            <button
              key={type}
              type="button"
              onClick={() => setSelectedType(type)}
              className={`rounded-lg border px-2.5 py-1.5 text-xs transition ${
                selectedType === type
                  ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                  : "border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200"
              }`}
            >
              {type}
            </button>
          ))}
        </div>
      </div>

      <div className="text-xs text-zinc-400">
        Showing <span className="font-mono text-zinc-200">{filtered.length}</span> of{" "}
        <span className="font-mono text-zinc-200">{classes.length}</span> diagnostic classes
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        {filtered.map((item) => (
          <div
            key={item.raw_class}
            className="rounded-2xl border border-zinc-800/90 bg-[#101714] p-4 transition hover:border-emerald-500/30"
          >
            <div className="flex items-start justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-zinc-100">{item.display_name}</h3>
                <p className="mt-0.5 font-mono text-[11px] text-zinc-400">{item.pathogen}</p>
              </div>
              <span
                className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${
                  item.is_healthy
                    ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                    : "border-zinc-700 bg-zinc-900 text-zinc-300"
                }`}
              >
                {item.pathogen_type}
              </span>
            </div>
            <p className="mt-2.5 text-xs leading-relaxed text-zinc-300">{item.symptoms}</p>
            <ul className="mt-3 space-y-1 border-t border-zinc-800/80 pt-2.5 text-[11px] text-zinc-400">
              {item.management.map((tip) => (
                <li key={tip}>• {tip}</li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    </div>
  );
}
