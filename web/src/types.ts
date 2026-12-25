export interface HealthStatus {
  status: string;
  version: string;
  backend: string;
  is_demo: boolean;
  is_calibrated: boolean;
  temperature: number;
  num_classes: number;
  input_size: [number, number];
  thresholds: {
    confidence: number;
    margin: number;
    entropy: number;
  };
}

export interface DiseaseKnowledge {
  raw_class: string;
  crop: string;
  condition: string;
  display_name: string;
  is_healthy: boolean;
  pathogen: string;
  pathogen_type: string;
  severity: string;
  symptoms: string;
  management: string[];
}

export interface RankedCandidate {
  raw_class: string;
  crop: string;
  condition: string;
  display_name: string;
  probability: number;
  confidence_pct: number;
  is_healthy: boolean;
}

export interface PredictionResponse {
  filename: string;
  raw_class: string;
  crop: string;
  condition: string;
  display_name: string;
  is_healthy: boolean;
  confidence: number;
  confidence_pct: number;
  margin: number;
  normalized_entropy: number;
  is_uncertain: boolean;
  uncertainty_reason: string | null;
  pathology: DiseaseKnowledge;
  top_predictions: RankedCandidate[];
  latency_ms: number;
  backend: string;
  is_demo: boolean;
  is_calibrated: boolean;
  temperature: number;
  image: {
    width: number;
    height: number;
    format: string;
    mode: string;
  };
  explainability: {
    method: string | null;
    overlay_data_url: string | null;
    heatmap_data_url: string | null;
  };
  error?: string;
}

export interface BatchResponse {
  total_images: number;
  successful: number;
  failed: number;
  healthy_count: number;
  diseased_count: number;
  uncertain_count: number;
  average_confidence_pct: number;
  crop_counts: Record<string, number>;
  condition_counts: Record<string, number>;
  items: PredictionResponse[];
}

export interface ClassesResponse {
  total: number;
  crops: string[];
  classes: DiseaseKnowledge[];
}

export interface ScanRecord {
  id: string;
  timestamp: string;
  previewUrl: string;
  result: PredictionResponse;
}
