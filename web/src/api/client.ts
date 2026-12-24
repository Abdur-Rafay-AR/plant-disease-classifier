import type { BatchResponse, ClassesResponse, HealthStatus, PredictionResponse } from "../types";

async function parseJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let message = `Request failed (${res.status})`;
    try {
      const data = (await res.json()) as { detail?: string };
      if (data.detail) message = data.detail;
    } catch {
      // ignore non-JSON error bodies
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch("/api/health");
  return parseJson<HealthStatus>(res);
}

export async function fetchClasses(): Promise<ClassesResponse> {
  const res = await fetch("/api/classes");
  return parseJson<ClassesResponse>(res);
}

export async function predictSingle(
  file: File,
  options: { explain?: boolean; topK?: number } = {}
): Promise<PredictionResponse> {
  const form = new FormData();
  form.append("file", file);
  const params = new URLSearchParams({
    explain: String(options.explain ?? true),
    top_k: String(options.topK ?? 5),
  });
  const res = await fetch(`/api/predict?${params.toString()}`, {
    method: "POST",
    body: form,
  });
  return parseJson<PredictionResponse>(res);
}

export async function predictBatch(files: File[]): Promise<BatchResponse> {
  const form = new FormData();
  for (const file of files) {
    form.append("files", file);
  }
  const res = await fetch("/api/predict/batch?explain=false", {
    method: "POST",
    body: form,
  });
  return parseJson<BatchResponse>(res);
}
