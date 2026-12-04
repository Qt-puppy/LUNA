export type DatasetId = "benchmark" | "psr" | "custom";

export interface DatasetSummary {
  id: DatasetId;
  filename: string;
  width: number;
  height: number;
  file_size_bytes: number;
  tile_count: number;
  rows: number;
  cols: number;
}

export interface HealthStatus {
  status: string;
  device: string;
  tile_count: number;
  raw_file_loaded: boolean;
  datasets?: {
    benchmark: DatasetSummary | null;
    psr: DatasetSummary | null;
    custom: DatasetSummary | null;
  };
}

export interface PipelineMetrics {
  psnr: number;
  mse: number;
  crater_count: number;
  latency_ms: number;
}

export interface CraterBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  conf: number;
}

export interface ChunkInfo {
  dataset_id: string;
  filename: string;
  source_width: number;
  source_height: number;
  file_size_bytes: number;
  total_dataset_chunks: number;
  start_tile_index: number;
  mmap_zero_copy: boolean;
  chunks_processed: number;
  grid_rows: number;
  grid_cols: number;
  chunk_size: number;
  output_width: number;
  output_height: number;
}

export interface AnalyzeResponse {
  ground_truth: string;
  noisy_input: string;
  baseline_raw: string;
  baseline_detected: string;
  luna_raw: string;
  luna_detected: string;
  metrics: {
    baseline: PipelineMetrics;
    luna: PipelineMetrics;
  };
  boxes: {
    baseline: CraterBox[];
    luna: CraterBox[];
  };
  chunk_info?: ChunkInfo;
}

export type InputMode = "tile" | "upload";
