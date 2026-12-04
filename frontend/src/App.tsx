import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertCircle,
  Cpu,
  Database,
  Eye,
  EyeOff,
  FolderOpen,
  Grid,
  HardDrive,
  Image as ImageIcon,
  Layers,
  Loader2,
  Play,
  Sliders,
  Upload,
  X,
  ZoomIn,
} from "lucide-react";
import type {
  AnalyzeResponse,
  DatasetId,
  DatasetSummary,
  HealthStatus,
  InputMode,
} from "./types";

const API_BASE =
  import.meta.env.VITE_API_URL ??
  (window.location.hostname === "127.0.0.1"
    ? "http://127.0.0.1:8000"
    : "http://localhost:8000");

const TILE_SIZE = 512;

function toDataUrl(b64: string): string {
  return b64.startsWith("data:") ? b64 : `data:image/png;base64,${b64}`;
}

function formatBytes(bytes: number): string {
  if (bytes >= 1_000_000_000) return `${(bytes / 1_000_000_000).toFixed(2)} GB`;
  if (bytes >= 1_000_000) return `${(bytes / 1_000_000).toFixed(1)} MB`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

function inferRawGeometry(
  fileSizeBytes: number,
  widthInput: string,
  heightInput: string
): { width: number; height: number; rows: number; cols: number; totalChunks: number } | null {
  if (fileSizeBytes < TILE_SIZE * TILE_SIZE * 2 || fileSizeBytes % 2 !== 0) return null;
  const pixels = Math.floor(fileSizeBytes / 2);
  const wParsed = parseInt(widthInput, 10);
  const hParsed = parseInt(heightInput, 10);

  let width = 0;
  let height = 0;

  if (wParsed > 0 && hParsed > 0) {
    if (wParsed * hParsed * 2 > fileSizeBytes) return null;
    width = wParsed;
    height = hParsed;
  } else if (wParsed > 0) {
    width = wParsed;
    height = Math.floor(pixels / width);
  } else if (hParsed > 0) {
    height = hParsed;
    width = Math.floor(pixels / height);
  } else if (fileSizeBytes === 30000 * 25000 * 2) {
    height = 30000;
    width = 25000;
  } else if (fileSizeBytes === 2048 * 2048 * 2) {
    height = 2048;
    width = 2048;
  } else {
    const side = Math.floor(Math.sqrt(pixels));
    if (side * side === pixels && side >= TILE_SIZE) {
      height = side;
      width = side;
    } else {
      let bestScore = -1e9;
      const limit = Math.min(side, Math.floor(pixels / TILE_SIZE));
      for (let d = TILE_SIZE; d <= limit; d++) {
        if (pixels % d !== 0) continue;
        const other = pixels / d;
        if (other / d > 16) continue;
        for (const [ch, cw] of [
          [d, other],
          [other, d],
        ]) {
          let align = 0;
          for (const [div, pts] of [
            [512, 100],
            [128, 40],
            [64, 30],
            [16, 15],
            [8, 5],
            [1000, 50],
            [100, 20],
          ]) {
            if (ch % div === 0 && cw % div === 0) align += pts;
          }
          const score = align - Math.abs(Math.log(cw / ch)) * 30 + (cw >= ch ? 0.5 : 0);
          if (score > bestScore) {
            bestScore = score;
            height = ch;
            width = cw;
          }
        }
      }
    }
  }

  if (width < TILE_SIZE || height < TILE_SIZE) return null;
  const rows = Math.floor(height / TILE_SIZE);
  const cols = Math.floor(width / TILE_SIZE);
  if (rows < 1 || cols < 1) return null;
  return { width, height, rows, cols, totalChunks: rows * cols };
}

interface ZoomTarget {
  title: string;
  subtitle: string;
  src: string;
}

interface UploadGeometry {
  width: number;
  height: number;
  rows: number;
  cols: number;
  totalChunks: number;
}

export default function App() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [mode, setMode] = useState<InputMode>("tile");
  const [datasetId, setDatasetId] = useState<DatasetId>("benchmark");
  const [tileIndex, setTileIndex] = useState<number>(5);
  const [chunkGrid, setChunkGrid] = useState<1 | 2>(1);

  const [customRawPath, setCustomRawPath] = useState<string>("");
  const [customRawWidth, setCustomRawWidth] = useState<string>("");
  const [customRawHeight, setCustomRawHeight] = useState<string>("");
  const [showPathLoader, setShowPathLoader] = useState<boolean>(false);
  const [loadingRawPath, setLoadingRawPath] = useState<boolean>(false);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploadImageDims, setUploadImageDims] = useState<{ width: number; height: number } | null>(null);
  const [uploadRawWidth, setUploadRawWidth] = useState<string>("");
  const [uploadRawHeight, setUploadRawHeight] = useState<string>("");
  const [mountedUploadSig, setMountedUploadSig] = useState<string | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  const [confThreshold, setConfThreshold] = useState<number>(0.25);
  const [darkenFactor, setDarkenFactor] = useState<number>(1.0);
  const [injectNoise, setInjectNoise] = useState<boolean>(true);
  const [showBoxes, setShowBoxes] = useState<boolean>(true);

  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [zoomTarget, setZoomTarget] = useState<ZoomTarget | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const fetchHealth = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/health`);
      if (!res.ok) throw new Error(`Health HTTP ${res.status}`);
      const data: HealthStatus = await res.json();
      setHealth(data);
      setHealthError(null);
      return data;
    } catch {
      setHealth(null);
      setHealthError("Backend offline");
      return null;
    }
  }, []);

  const activeDataset: DatasetSummary | null = useMemo(() => {
    return health?.datasets?.[datasetId] ?? null;
  }, [health, datasetId]);

  const isSelectedFileRaw = useMemo(() => {
    const lower = selectedFile?.name.toLowerCase() ?? "";
    return lower.endsWith(".raw") || lower.endsWith(".img");
  }, [selectedFile]);

  const currentUploadSig = useMemo(() => {
    if (!selectedFile) return null;
    return `${selectedFile.name}:${selectedFile.size}:${selectedFile.lastModified}:${uploadRawWidth}:${uploadRawHeight}`;
  }, [selectedFile, uploadRawWidth, uploadRawHeight]);

  const uploadGeometry: UploadGeometry | null = useMemo(() => {
    if (!selectedFile) return null;
    if (isSelectedFileRaw) {
      if (uploadImageDims) {
        const w = parseInt(uploadRawWidth, 10) || uploadImageDims.width;
        const h = parseInt(uploadRawHeight, 10) || uploadImageDims.height;
        const cols = Math.max(1, Math.ceil(w / TILE_SIZE));
        const rows = Math.max(1, Math.ceil(h / TILE_SIZE));
        return { width: w, height: h, rows, cols, totalChunks: rows * cols };
      }
      return inferRawGeometry(selectedFile.size, uploadRawWidth, uploadRawHeight);
    }
    if (uploadImageDims) {
      const cols = Math.max(1, Math.ceil(uploadImageDims.width / TILE_SIZE));
      const rows = Math.max(1, Math.ceil(uploadImageDims.height / TILE_SIZE));
      return {
        width: uploadImageDims.width,
        height: uploadImageDims.height,
        rows,
        cols,
        totalChunks: rows * cols,
      };
    }
    return null;
  }, [selectedFile, isSelectedFileRaw, uploadRawWidth, uploadRawHeight, uploadImageDims]);

  const activeChunkGridMeta = useMemo(() => {
    if (mode === "tile") {
      const rows = activeDataset?.rows ?? 4;
      const cols = activeDataset?.cols ?? 4;
      const totalChunks = activeDataset?.tile_count ?? 16;
      return { rows, cols, totalChunks };
    }
    if (uploadGeometry) {
      return {
        rows: uploadGeometry.rows,
        cols: uploadGeometry.cols,
        totalChunks: uploadGeometry.totalChunks,
      };
    }
    return { rows: 1, cols: 1, totalChunks: 1 };
  }, [mode, activeDataset, uploadGeometry]);

  const maxTileIndex = Math.max(0, activeChunkGridMeta.totalChunks - 1);

  const activeTileCoords = useMemo(() => {
    const { rows, cols, totalChunks } = activeChunkGridMeta;
    const clamped = Math.min(Math.max(0, tileIndex), Math.max(0, totalChunks - 1));
    return {
      row: Math.floor(clamped / cols),
      col: clamped % cols,
      rows,
      cols,
    };
  }, [activeChunkGridMeta, tileIndex]);

  const handleDatasetSwitch = (nextId: DatasetId) => {
    setDatasetId(nextId);
    setError(null);
    const ds = health?.datasets?.[nextId];
    if (ds) {
      setTileIndex(nextId === "benchmark" ? 5 : Math.floor(ds.tile_count / 2));
    } else {
      setTileIndex(0);
    }
  };

  const handleLoadRawPath = async () => {
    if (!customRawPath.trim()) {
      setError("Enter a local .raw file path to mount via C++ MMap.");
      return;
    }
    setError(null);
    setLoadingRawPath(true);
    try {
      const payload: { filepath: string; width?: number; height?: number } = {
        filepath: customRawPath.trim(),
      };
      if (customRawWidth.trim()) payload.width = parseInt(customRawWidth, 10);
      if (customRawHeight.trim()) payload.height = parseInt(customRawHeight, 10);

      const res = await fetch(`${API_BASE}/api/raw/load`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) {
        let detail = `Failed loading .raw (${res.status})`;
        try {
          const j = await res.json();
          if (j?.detail) detail = String(j.detail);
        } catch {
          // keep fallback
        }
        throw new Error(detail);
      }
      const summary: DatasetSummary = await res.json();
      await fetchHealth();
      setDatasetId("custom");
      setTileIndex(Math.min(0, summary.tile_count - 1));
      setShowPathLoader(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to mount .raw file.");
    } finally {
      setLoadingRawPath(false);
    }
  };

  const runPipeline = useCallback(async () => {
    setError(null);
    if (mode === "upload" && !selectedFile) {
      setError("Select or drop a PNG, JPG, or .raw image before running the pipeline.");
      return;
    }

    setLoading(true);
    try {
      const clampedIdx = Math.min(Math.max(0, tileIndex), maxTileIndex);
      let res: Response | null = null;

      if (mode === "tile") {
        res = await fetch(`${API_BASE}/api/analyze/tile`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            dataset_id: datasetId,
            tile_index: clampedIdx,
            chunk_grid: chunkGrid,
            conf_threshold: confThreshold,
            darken_factor: darkenFactor,
            inject_noise: injectNoise,
          }),
        });
      } else {
        const canReuseMountedCustom =
          mountedUploadSig !== null &&
          mountedUploadSig === currentUploadSig &&
          Boolean(health?.datasets?.custom);

        if (canReuseMountedCustom) {
          const tileRes = await fetch(`${API_BASE}/api/analyze/tile`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              dataset_id: "custom",
              tile_index: clampedIdx,
              chunk_grid: chunkGrid,
              conf_threshold: confThreshold,
              darken_factor: darkenFactor,
              inject_noise: injectNoise,
            }),
          });
          if (tileRes.status !== 503) {
            res = tileRes;
          }
        }

        if (res === null) {
          const form = new FormData();
          form.append("file", selectedFile as File);
          form.append("conf_threshold", String(confThreshold));
          form.append("darken_factor", String(darkenFactor));
          form.append("inject_noise", String(injectNoise));
          form.append("tile_index", String(clampedIdx));
          form.append("chunk_grid", String(chunkGrid));
          if (uploadRawWidth.trim()) form.append("raw_width", uploadRawWidth.trim());
          if (uploadRawHeight.trim()) form.append("raw_height", uploadRawHeight.trim());
          res = await fetch(`${API_BASE}/api/analyze/upload`, {
            method: "POST",
            body: form,
          });
          if (res.ok && currentUploadSig) {
            setMountedUploadSig(currentUploadSig);
            void fetchHealth();
          }
        }
      }

      if (!res.ok) {
        let detail = `Request failed (${res.status})`;
        try {
          const errJson = await res.json();
          if (errJson?.detail) detail = String(errJson.detail);
        } catch {
          // keep generic HTTP status message
        }
        throw new Error(detail);
      }

      const data: AnalyzeResponse = await res.json();
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to run pipeline.");
    } finally {
      setLoading(false);
    }
  }, [
    mode,
    selectedFile,
    datasetId,
    tileIndex,
    maxTileIndex,
    chunkGrid,
    confThreshold,
    darkenFactor,
    injectNoise,
    uploadRawWidth,
    uploadRawHeight,
    mountedUploadSig,
    currentUploadSig,
    health,
    fetchHealth,
  ]);

  useEffect(() => {
    void fetchHealth();
    void runPipeline();
    // Run initial tile analysis once on mount; subsequent runs are user-triggered
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setZoomTarget(null);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const handleFilePick = (file: File | null) => {
    if (!file) return;
    const lower = file.name.toLowerCase();
    const isRaw = lower.endsWith(".raw");
    const isImg = lower.endsWith(".img");
    if (!isRaw && !isImg && !file.type.startsWith("image/")) {
      setError("Unsupported file type. Upload a PNG, JPG, TIFF, .img, or .raw image.");
      return;
    }

    setError(null);
    setSelectedFile(file);
    setMountedUploadSig(null);
    setUploadImageDims(null);
    setTileIndex(0);

    if (isImg) {
      void file
        .slice(0, 65536)
        .text()
        .then((head) => {
          const linesMatch = head.match(/^\s*LINES\s*=\s*(\d+)/m);
          const samplesMatch = head.match(/^\s*LINE_SAMPLES\s*=\s*(\d+)/m);
          if (linesMatch && samplesMatch) {
            const h = parseInt(linesMatch[1], 10);
            const w = parseInt(samplesMatch[1], 10);
            if (h > 0 && w > 0) {
              setUploadImageDims({ width: w, height: h });
            }
          }
        })
        .catch(() => {
          // ignore if unreadable; falls back to inferRawGeometry
        });
    } else if (!isRaw) {
      const objUrl = URL.createObjectURL(file);
      const img = new window.Image();
      img.onload = () => {
        setUploadImageDims({ width: img.naturalWidth, height: img.naturalHeight });
        URL.revokeObjectURL(objUrl);
      };
      img.onerror = () => {
        URL.revokeObjectURL(objUrl);
      };
      img.src = objUrl;
    }
  };

  const gridPanels = useMemo(() => {
    if (!result) return [];
    const baseSrc = toDataUrl(showBoxes ? result.baseline_detected : result.baseline_raw);
    const lunaSrc = toDataUrl(showBoxes ? result.luna_detected : result.luna_raw);
    const info = result.chunk_info;
    const dimLabel = info
      ? `Chunk #${info.start_tile_index} · ${info.output_width}×${info.output_height}`
      : `Chunk #${tileIndex} · 512×512`;

    return [
      {
        id: "ground_truth",
        title: "Ground Truth",
        subtitle: info ? `${info.filename} · ${dimLabel}` : dimLabel,
        src: toDataUrl(result.ground_truth),
        accent: "border-slate-800",
        badge: "REFERENCE",
        badgeStyle: "bg-slate-800 text-slate-300",
      },
      {
        id: "noisy_input",
        title: "Degraded Input",
        subtitle: `${injectNoise ? "Pushbroom + Dark Noise" : "Clean"} · ${Math.round(
          darkenFactor * 100
        )}% Exposure`,
        src: toDataUrl(result.noisy_input),
        accent: "border-slate-800",
        badge: "INPUT",
        badgeStyle: "bg-amber-500/15 text-amber-300 border border-amber-500/30",
      },
      {
        id: "baseline",
        title: "Baseline (Median+CLAHE) + YOLOv8",
        subtitle: `PSNR ${result.metrics.baseline.psnr.toFixed(2)} dB · ${
          result.metrics.baseline.crater_count
        } craters`,
        src: baseSrc,
        accent: "border-slate-800",
        badge: "BASELINE",
        badgeStyle: "bg-slate-800 text-slate-300",
      },
      {
        id: "luna",
        title: "LUNA (Destripe-Net + ZERO-DCE) + YOLOv8",
        subtitle: `PSNR ${result.metrics.luna.psnr.toFixed(2)} dB · ${
          result.metrics.luna.crater_count
        } craters`,
        src: lunaSrc,
        accent: "border-emerald-500/40",
        badge: "LUNA AI",
        badgeStyle: "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30",
      },
    ];
  }, [result, showBoxes, tileIndex, injectNoise, darkenFactor]);

  const baseMetrics = result?.metrics.baseline;
  const lunaMetrics = result?.metrics.luna;

  const psnrImproved =
    baseMetrics && lunaMetrics ? lunaMetrics.psnr > baseMetrics.psnr : false;
  const mseImproved =
    baseMetrics && lunaMetrics ? lunaMetrics.mse < baseMetrics.mse : false;
  const latencyImproved =
    baseMetrics && lunaMetrics ? lunaMetrics.latency_ms < baseMetrics.latency_ms : false;
  const cratersDelta =
    baseMetrics && lunaMetrics ? lunaMetrics.crater_count - baseMetrics.crater_count : 0;

  const psrDataset = health?.datasets?.psr ?? null;
  const customDataset = health?.datasets?.custom ?? null;
  const canUse2x2 = activeChunkGridMeta.rows >= 2 && activeChunkGridMeta.cols >= 2;

  const renderChunkSelector = (centerLabel: string) => (
    <div className="space-y-3">
      {/* Chunk Footprint */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3">
        <span className="text-xs font-medium text-slate-300 flex items-center gap-1.5 mb-2">
          <Grid className="h-3.5 w-3.5 text-emerald-400" />
          Chunking Window
        </span>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            onClick={() => setChunkGrid(1)}
            className={`rounded-md border px-2 py-1.5 text-[11px] font-medium transition cursor-pointer ${
              chunkGrid === 1
                ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                : "border-slate-800 bg-slate-900/80 text-slate-400 hover:text-slate-200"
            }`}
          >
            1×1 Chunk (512px)
          </button>
          <button
            type="button"
            disabled={!canUse2x2}
            onClick={() => setChunkGrid(2)}
            className={`rounded-md border px-2 py-1.5 text-[11px] font-medium transition cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
              chunkGrid === 2 && canUse2x2
                ? "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
                : "border-slate-800 bg-slate-900/80 text-slate-400 hover:text-slate-200"
            }`}
          >
            2×2 Region (4 chunks)
          </button>
        </div>
      </div>

      {/* Interactive Chunk Picker */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3.5">
        <div className="flex items-center justify-between mb-2">
          <span className="text-xs font-medium text-slate-300">
            Select Chunk to View (0–{maxTileIndex})
          </span>
          <span className="font-mono text-xs px-2 py-0.5 rounded bg-slate-800 text-emerald-300">
            #{Math.min(tileIndex, maxTileIndex)}
          </span>
        </div>

        {maxTileIndex === 0 ? (
          <p className="text-[11px] text-slate-400">
            Single 512×512 chunk (#0) fits the entire image.
          </p>
        ) : maxTileIndex <= 15 ? (
          <div className="space-y-2">
            <div className="grid grid-cols-4 gap-1.5">
              {Array.from({ length: maxTileIndex + 1 }, (_, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => setTileIndex(idx)}
                  className={`h-8 rounded-md font-mono text-xs transition border cursor-pointer ${
                    tileIndex === idx
                      ? "bg-emerald-500/25 border-emerald-400 text-emerald-200 font-semibold"
                      : "bg-slate-900/80 border-slate-800 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                  }`}
                >
                  {idx}
                </button>
              ))}
            </div>
            <p className="text-[10px] font-mono text-slate-400">
              Row {activeTileCoords.row}/{activeTileCoords.rows - 1} · Col{" "}
              {activeTileCoords.col}/{activeTileCoords.cols - 1} · Origin (
              {activeTileCoords.col * TILE_SIZE}, {activeTileCoords.row * TILE_SIZE})
            </p>
          </div>
        ) : (
          <div className="space-y-2.5">
            <input
              type="range"
              min={0}
              max={maxTileIndex}
              step={1}
              value={Math.min(tileIndex, maxTileIndex)}
              onChange={(e) => setTileIndex(parseInt(e.target.value, 10))}
              className="w-full cursor-pointer"
            />
            <div className="flex items-center gap-2">
              <input
                type="number"
                min={0}
                max={maxTileIndex}
                value={Math.min(tileIndex, maxTileIndex)}
                onChange={(e) => {
                  const v = parseInt(e.target.value, 10);
                  if (!Number.isNaN(v)) {
                    setTileIndex(Math.min(Math.max(0, v), maxTileIndex));
                  }
                }}
                className="w-24 rounded-md border border-slate-700 bg-slate-950 px-2 py-1 font-mono text-xs text-slate-100 focus:border-emerald-500 focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setTileIndex(Math.floor((maxTileIndex + 1) / 2))}
                className="flex-1 rounded-md border border-slate-700 bg-slate-900 px-2 py-1 text-[11px] text-slate-300 hover:border-slate-600 cursor-pointer"
              >
                {centerLabel}
              </button>
            </div>
            <p className="text-[10px] font-mono text-slate-400">
              Row {activeTileCoords.row}/{activeTileCoords.rows - 1} · Col{" "}
              {activeTileCoords.col}/{activeTileCoords.cols - 1} · Origin (
              {activeTileCoords.col * TILE_SIZE}, {activeTileCoords.row * TILE_SIZE})
            </p>
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div className="min-h-screen lg:h-screen lg:overflow-hidden bg-[#090d14] text-slate-100 flex flex-col">
      {/* Header (locked at top on desktop) */}
      <header className="shrink-0 border-b border-slate-800/90 bg-[#0c111b]/95 backdrop-blur px-6 py-3.5 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="h-9 w-9 rounded-lg bg-emerald-500/15 border border-emerald-500/30 flex items-center justify-center text-emerald-400">
            <Layers className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-lg font-semibold tracking-tight text-white leading-none">
              LUNA
            </h1>
            <p className="text-xs text-slate-400 mt-1">
              Zero-Copy C++ MMap Chunking · Destriping · Crater Detection
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <button
            type="button"
            onClick={() => void fetchHealth()}
            title="Refresh backend status"
            className="flex items-center gap-2 rounded-full border border-slate-800 bg-slate-900/80 px-3 py-1.5 hover:border-slate-700 transition cursor-pointer"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                health?.status === "ok"
                  ? "bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.7)]"
                  : "bg-rose-500"
              }`}
            />
            <span className="font-medium text-slate-200">
              {health?.status === "ok" ? "Backend Connected" : healthError ?? "Connecting..."}
            </span>
          </button>

          {health && (
            <>
              <div className="flex items-center gap-1.5 rounded-full border border-slate-800 bg-slate-900/80 px-3 py-1.5 text-slate-300">
                <Cpu className="h-3.5 w-3.5 text-emerald-400" />
                <span className="uppercase font-mono">{health.device}</span>
              </div>
              <div
                className={`flex items-center gap-1.5 rounded-full border px-3 py-1.5 ${
                  health.raw_file_loaded
                    ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                    : "border-amber-500/30 bg-amber-500/10 text-amber-300"
                }`}
              >
                <Database className="h-3.5 w-3.5" />
                <span>
                  {psrDataset
                    ? `C++ MMap · ${formatBytes(psrDataset.file_size_bytes)} PSR Ready`
                    : health.raw_file_loaded
                      ? `C++ MMap Active (${health.tile_count} chunks)`
                      : "MMap Unavailable"}
                </span>
              </div>
            </>
          )}
        </div>
      </header>

      {/* Main Split Shell (Left panel locked on desktop; right viewport scrolls) */}
      <div className="flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-0">
        {/* Locked Left Control Panel */}
        <aside className="lg:h-full lg:overflow-y-auto border-b lg:border-b-0 lg:border-r border-slate-800/90 bg-[#0b1019] p-5 flex flex-col gap-4">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            <Sliders className="h-3.5 w-3.5 text-emerald-400" />
            <span>Pipeline Controls</span>
          </div>

          {/* Mode Toggle */}
          <div>
            <label className="block text-xs font-medium text-slate-400 mb-2">
              Ingestion Mode
            </label>
            <div className="grid grid-cols-2 gap-1.5 rounded-lg bg-slate-900/90 p-1 border border-slate-800">
              <button
                type="button"
                onClick={() => setMode("tile")}
                className={`rounded-md px-2.5 py-2 text-xs font-medium transition cursor-pointer ${
                  mode === "tile"
                    ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                C++ MMap Stream
              </button>
              <button
                type="button"
                onClick={() => setMode("upload")}
                className={`rounded-md px-2.5 py-2 text-xs font-medium transition cursor-pointer ${
                  mode === "upload"
                    ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/30"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                Upload Image / .raw
              </button>
            </div>
          </div>

          {/* Source Selector */}
          {mode === "tile" ? (
            <div className="space-y-3">
              {/* Dataset Picker */}
              <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-slate-300 flex items-center gap-1.5">
                    <HardDrive className="h-3.5 w-3.5 text-emerald-400" />
                    .RAW Payload Source
                  </span>
                  <button
                    type="button"
                    onClick={() => setShowPathLoader((v) => !v)}
                    className="text-[11px] text-emerald-400 hover:text-emerald-300 flex items-center gap-1 cursor-pointer"
                  >
                    <FolderOpen className="h-3 w-3" />
                    {showPathLoader ? "Hide path" : "Open path"}
                  </button>
                </div>

                <div className="space-y-1.5">
                  <button
                    type="button"
                    onClick={() => handleDatasetSwitch("benchmark")}
                    className={`w-full text-left rounded-lg border px-2.5 py-2 transition cursor-pointer ${
                      datasetId === "benchmark"
                        ? "border-emerald-500/50 bg-emerald-500/10 text-emerald-200"
                        : "border-slate-800 bg-slate-900/70 text-slate-300 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs font-medium">
                      <span>real_benchmark_data.raw</span>
                      <span className="font-mono text-[10px] text-slate-400">8.4 MB</span>
                    </div>
                    <p className="text-[10px] text-slate-400 mt-0.5">
                      2048×2048 · 16 chunks (512×512)
                    </p>
                  </button>

                  <button
                    type="button"
                    disabled={!psrDataset}
                    onClick={() => handleDatasetSwitch("psr")}
                    className={`w-full text-left rounded-lg border px-2.5 py-2 transition cursor-pointer disabled:opacity-40 ${
                      datasetId === "psr"
                        ? "border-emerald-500/50 bg-emerald-500/10 text-emerald-200"
                        : "border-slate-800 bg-slate-900/70 text-slate-300 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs font-medium">
                      <span>lroc_psr_image.raw (PSR)</span>
                      <span className="font-mono text-[10px] text-emerald-400">
                        {psrDataset ? formatBytes(psrDataset.file_size_bytes) : "N/A"}
                      </span>
                    </div>
                    <p className="text-[10px] text-slate-400 mt-0.5">
                      {psrDataset
                        ? `${psrDataset.width}×${psrDataset.height} · ${psrDataset.tile_count} chunks`
                        : "Not found in workspace"}
                    </p>
                  </button>

                  {customDataset && (
                    <button
                      type="button"
                      onClick={() => handleDatasetSwitch("custom")}
                      className={`w-full text-left rounded-lg border px-2.5 py-2 transition cursor-pointer ${
                        datasetId === "custom"
                          ? "border-emerald-500/50 bg-emerald-500/10 text-emerald-200"
                          : "border-slate-800 bg-slate-900/70 text-slate-300 hover:border-slate-700"
                      }`}
                    >
                      <div className="flex items-center justify-between text-xs font-medium">
                        <span className="truncate pr-2">{customDataset.filename}</span>
                        <span className="font-mono text-[10px] text-emerald-400 shrink-0">
                          {formatBytes(customDataset.file_size_bytes)}
                        </span>
                      </div>
                      <p className="text-[10px] text-slate-400 mt-0.5">
                        {customDataset.width}×{customDataset.height} ·{" "}
                        {customDataset.tile_count} chunks
                      </p>
                    </button>
                  )}
                </div>

                {showPathLoader && (
                  <div className="pt-2 border-t border-slate-800/80 space-y-2">
                    <input
                      type="text"
                      value={customRawPath}
                      onChange={(e) => setCustomRawPath(e.target.value)}
                      placeholder="/path/to/psr_region.raw or .img"
                      className="w-full rounded-md border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
                    />
                    <div className="grid grid-cols-2 gap-1.5">
                      <input
                        type="number"
                        value={customRawWidth}
                        onChange={(e) => setCustomRawWidth(e.target.value)}
                        placeholder="Width (auto)"
                        className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
                      />
                      <input
                        type="number"
                        value={customRawHeight}
                        onChange={(e) => setCustomRawHeight(e.target.value)}
                        placeholder="Height (auto)"
                        className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
                      />
                    </div>
                    <button
                      type="button"
                      disabled={loadingRawPath}
                      onClick={handleLoadRawPath}
                      className="w-full rounded-md bg-slate-800 hover:bg-slate-700 text-xs font-medium text-emerald-300 py-1.5 transition cursor-pointer"
                    >
                      {loadingRawPath ? "Mounting MMap..." : "Mount .raw via C++ MMap"}
                    </button>
                  </div>
                )}
              </div>

              {renderChunkSelector("Center PSR")}
            </div>
          ) : (
            <div className="space-y-3">
              <div
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragging(false);
                  handleFilePick(e.dataTransfer.files?.[0] ?? null);
                }}
                onClick={() => fileInputRef.current?.click()}
                className={`cursor-pointer rounded-xl border-2 border-dashed p-5 text-center transition ${
                  isDragging
                    ? "border-emerald-400 bg-emerald-500/10"
                    : "border-slate-700/80 bg-slate-900/40 hover:border-slate-600"
                }`}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/png,image/jpeg,image/jpg,image/tiff,.tif,.tiff,.raw,.img"
                  className="hidden"
                  onChange={(e) => handleFilePick(e.target.files?.[0] ?? null)}
                />
                <Upload className="h-6 w-6 mx-auto text-slate-400 mb-2" />
                {selectedFile ? (
                  <div>
                    <p className="text-xs font-medium text-emerald-300 truncate">
                      {selectedFile.name}
                    </p>
                    <p className="text-[11px] text-slate-500 mt-1">
                      {formatBytes(selectedFile.size)}
                      {uploadGeometry
                        ? ` · ${uploadGeometry.width}×${uploadGeometry.height} (${uploadGeometry.totalChunks} chunks)`
                        : ""}
                    </p>
                  </div>
                ) : (
                  <div>
                    <p className="text-xs font-medium text-slate-300">
                      Drop PNG, JPG, TIFF, .img, or .raw
                    </p>
                    <p className="text-[11px] text-slate-500 mt-1">
                      Auto-chunked into 512×512 tiles via C++ MMap
                    </p>
                  </div>
                )}
              </div>

              {isSelectedFileRaw && (
                <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-3 space-y-2">
                  <p className="text-[11px] font-medium text-emerald-300">
                    .raw / .img Geometry (blank = auto-detect)
                  </p>
                  <div className="grid grid-cols-2 gap-1.5">
                    <input
                      type="number"
                      value={uploadRawWidth}
                      onChange={(e) => setUploadRawWidth(e.target.value)}
                      placeholder="Width (auto)"
                      className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
                    />
                    <input
                      type="number"
                      value={uploadRawHeight}
                      onChange={(e) => setUploadRawHeight(e.target.value)}
                      placeholder="Height (auto)"
                      className="rounded-md border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-slate-200 placeholder:text-slate-500 focus:border-emerald-500 focus:outline-none"
                    />
                  </div>
                  {!uploadGeometry && (
                    <p className="text-[10px] text-amber-300">
                      Enter Width and Height if dimensions cannot be auto-inferred.
                    </p>
                  )}
                </div>
              )}

              {selectedFile && uploadGeometry && renderChunkSelector("Center Chunk")}
            </div>
          )}

          {/* Sliders */}
          <div className="space-y-3.5">
            <div>
              <div className="flex items-center justify-between text-xs mb-1.5">
                <span className="text-slate-300 font-medium">Confidence Threshold</span>
                <span className="font-mono text-emerald-300">
                  {confThreshold.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.7}
                step={0.05}
                value={confThreshold}
                onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
                className="w-full cursor-pointer"
              />
              <div className="flex justify-between text-[10px] text-slate-500 mt-0.5">
                <span>0.10</span>
                <span>0.70</span>
              </div>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs mb-1.5">
                <span className="text-slate-300 font-medium">
                  Low-Light Darkening Factor
                </span>
                <span className="font-mono text-emerald-300">
                  {darkenFactor.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.2}
                max={1.0}
                step={0.05}
                value={darkenFactor}
                onChange={(e) => setDarkenFactor(parseFloat(e.target.value))}
                className="w-full cursor-pointer"
              />
              <div className="flex justify-between text-[10px] text-slate-500 mt-0.5">
                <span>0.20 (Dark)</span>
                <span>1.00 (Nominal)</span>
              </div>
            </div>
          </div>

          {/* Toggles */}
          <div className="space-y-2">
            <label className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/50 px-3 py-2.5 cursor-pointer">
              <span className="text-xs font-medium text-slate-200">
                Inject Pushbroom Noise
              </span>
              <input
                type="checkbox"
                checked={injectNoise}
                onChange={(e) => setInjectNoise(e.target.checked)}
                className="h-4 w-4 accent-emerald-500 rounded cursor-pointer"
              />
            </label>

            <button
              type="button"
              onClick={() => setShowBoxes((prev) => !prev)}
              className="w-full flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/50 px-3 py-2.5 text-left hover:border-slate-700 transition cursor-pointer"
            >
              <span className="flex items-center gap-2 text-xs font-medium text-slate-200">
                {showBoxes ? (
                  <Eye className="h-3.5 w-3.5 text-emerald-400" />
                ) : (
                  <EyeOff className="h-3.5 w-3.5 text-slate-400" />
                )}
                Show Bounding Boxes
              </span>
              <span
                className={`text-[10px] font-mono px-2 py-0.5 rounded ${
                  showBoxes
                    ? "bg-emerald-500/20 text-emerald-300"
                    : "bg-slate-800 text-slate-400"
                }`}
              >
                {showBoxes ? "ON" : "OFF"}
              </span>
            </button>
          </div>

          {/* Error Banner */}
          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2.5 flex items-start gap-2 text-xs text-rose-200">
              <AlertCircle className="h-4 w-4 shrink-0 text-rose-400 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          {/* Sticky Primary Action */}
          <div className="mt-auto sticky bottom-0 bg-[#0b1019]/95 pt-2 pb-1 backdrop-blur">
            <button
              type="button"
              disabled={loading}
              onClick={runPipeline}
              className="w-full flex items-center justify-center gap-2 rounded-xl bg-emerald-500 hover:bg-emerald-400 disabled:opacity-60 disabled:cursor-not-allowed text-slate-950 font-semibold text-sm py-3 transition shadow-lg shadow-emerald-500/15 cursor-pointer"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>Streaming Chunks...</span>
                </>
              ) : (
                <>
                  <Play className="h-4 w-4 fill-current" />
                  <span>Run Pipeline</span>
                </>
              )}
            </button>
          </div>
        </aside>

        {/* Scrollable Right Viewport */}
        <main className="lg:h-full lg:overflow-y-auto p-5 lg:p-6 space-y-5">
          {/* Chunking Telemetry Bar */}
          {result?.chunk_info && (
            <section className="rounded-xl border border-slate-800/90 bg-[#0d131f] px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="flex flex-wrap items-center gap-3 text-slate-300">
                <span className="inline-flex items-center gap-1.5 font-medium text-emerald-300">
                  <Database className="h-3.5 w-3.5" />
                  C++ Zero-Copy MMap Chunking
                </span>
                <span className="text-slate-600">|</span>
                <span className="font-mono text-slate-300">
                  {result.chunk_info.filename} ({formatBytes(result.chunk_info.file_size_bytes)})
                </span>
                <span className="text-slate-600">|</span>
                <span className="font-mono text-slate-400">
                  Source {result.chunk_info.source_width}×{result.chunk_info.source_height}
                </span>
              </div>
              <div className="font-mono text-[11px] text-slate-400">
                Processed {result.chunk_info.chunks_processed} chunk
                {result.chunk_info.chunks_processed > 1 ? "s" : ""} (
                {result.chunk_info.grid_rows}×{result.chunk_info.grid_cols} ×{" "}
                {result.chunk_info.chunk_size}px) · Index #
                {result.chunk_info.start_tile_index}/
                {Math.max(0, result.chunk_info.total_dataset_chunks - 1)}
              </div>
            </section>
          )}

          {/* KPI Comparison Bar */}
          <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3.5">
            {/* PSNR */}
            <div className="rounded-xl border border-slate-800 bg-[#0d131f] p-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span className="font-medium">PSNR (dB)</span>
                <Activity className="h-3.5 w-3.5 text-slate-500" />
              </div>
              <div className="mt-2.5 flex items-baseline justify-between gap-2">
                <div>
                  <span className="text-[10px] uppercase tracking-wide text-slate-500 block">
                    Baseline
                  </span>
                  <span className="font-mono text-lg font-semibold text-slate-300">
                    {baseMetrics ? baseMetrics.psnr.toFixed(2) : "—"}
                  </span>
                </div>
                <div className="text-right">
                  <span className="text-[10px] uppercase tracking-wide text-slate-500 block">
                    LUNA
                  </span>
                  <span
                    className={`font-mono text-lg font-semibold ${
                      psnrImproved ? "text-emerald-400" : "text-slate-200"
                    }`}
                  >
                    {lunaMetrics ? lunaMetrics.psnr.toFixed(2) : "—"}
                  </span>
                </div>
              </div>
              {baseMetrics && lunaMetrics && (
                <p
                  className={`mt-2 text-[11px] font-mono ${
                    psnrImproved ? "text-emerald-400" : "text-slate-400"
                  }`}
                >
                  {lunaMetrics.psnr - baseMetrics.psnr >= 0 ? "+" : ""}
                  {(lunaMetrics.psnr - baseMetrics.psnr).toFixed(2)} dB vs Baseline
                </p>
              )}
            </div>

            {/* MSE */}
            <div className="rounded-xl border border-slate-800 bg-[#0d131f] p-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span className="font-medium">MSE</span>
                <span className="text-[10px] text-slate-500">Lower is better</span>
              </div>
              <div className="mt-2.5 flex items-baseline justify-between gap-2">
                <div>
                  <span className="text-[10px] uppercase tracking-wide text-slate-500 block">
                    Baseline
                  </span>
                  <span className="font-mono text-lg font-semibold text-slate-300">
                    {baseMetrics ? baseMetrics.mse.toFixed(5) : "—"}
                  </span>
                </div>
                <div className="text-right">
                  <span className="text-[10px] uppercase tracking-wide text-slate-500 block">
                    LUNA
                  </span>
                  <span
                    className={`font-mono text-lg font-semibold ${
                      mseImproved ? "text-emerald-400" : "text-slate-200"
                    }`}
                  >
                    {lunaMetrics ? lunaMetrics.mse.toFixed(5) : "—"}
                  </span>
                </div>
              </div>
              {baseMetrics && lunaMetrics && (
                <p
                  className={`mt-2 text-[11px] font-mono ${
                    mseImproved ? "text-emerald-400" : "text-slate-400"
                  }`}
                >
                  {mseImproved ? "Reduced error" : "Delta"}:{" "}
                  {(lunaMetrics.mse - baseMetrics.mse).toFixed(5)}
                </p>
              )}
            </div>

            {/* Craters Detected */}
            <div className="rounded-xl border border-slate-800 bg-[#0d131f] p-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span className="font-medium">Craters Detected</span>
                <span className="text-[10px] text-slate-500">
                  conf ≥ {confThreshold.toFixed(2)}
                </span>
              </div>
              <div className="mt-2.5 flex items-baseline justify-between gap-2">
                <div>
                  <span className="text-[10px] uppercase tracking-wide text-slate-500 block">
                    Baseline
                  </span>
                  <span className="font-mono text-lg font-semibold text-slate-300">
                    {baseMetrics ? baseMetrics.crater_count : "—"}
                  </span>
                </div>
                <div className="text-right">
                  <span className="text-[10px] uppercase tracking-wide text-slate-500 block">
                    LUNA
                  </span>
                  <span
                    className={`font-mono text-lg font-semibold ${
                      cratersDelta >= 0 && lunaMetrics
                        ? "text-emerald-400"
                        : "text-slate-200"
                    }`}
                  >
                    {lunaMetrics ? lunaMetrics.crater_count : "—"}
                  </span>
                </div>
              </div>
              {baseMetrics && lunaMetrics && (
                <p
                  className={`mt-2 text-[11px] font-mono ${
                    cratersDelta >= 0 ? "text-emerald-400" : "text-slate-400"
                  }`}
                >
                  {cratersDelta >= 0 ? `+${cratersDelta}` : cratersDelta} detections vs
                  Baseline
                </p>
              )}
            </div>

            {/* Latency */}
            <div className="rounded-xl border border-slate-800 bg-[#0d131f] p-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span className="font-medium">Latency (ms)</span>
                <span className="text-[10px] text-slate-500">Chunk Pipeline</span>
              </div>
              <div className="mt-2.5 flex items-baseline justify-between gap-2">
                <div>
                  <span className="text-[10px] uppercase tracking-wide text-slate-500 block">
                    Baseline
                  </span>
                  <span className="font-mono text-lg font-semibold text-slate-300">
                    {baseMetrics ? `${baseMetrics.latency_ms.toFixed(1)}` : "—"}
                  </span>
                </div>
                <div className="text-right">
                  <span className="text-[10px] uppercase tracking-wide text-slate-500 block">
                    LUNA
                  </span>
                  <span
                    className={`font-mono text-lg font-semibold ${
                      latencyImproved ? "text-emerald-400" : "text-slate-200"
                    }`}
                  >
                    {lunaMetrics ? `${lunaMetrics.latency_ms.toFixed(1)}` : "—"}
                  </span>
                </div>
              </div>
              {baseMetrics && lunaMetrics && (
                <p
                  className={`mt-2 text-[11px] font-mono ${
                    latencyImproved ? "text-emerald-400" : "text-slate-400"
                  }`}
                >
                  {latencyImproved
                    ? `${(baseMetrics.latency_ms - lunaMetrics.latency_ms).toFixed(1)} ms faster`
                    : `${(lunaMetrics.latency_ms - baseMetrics.latency_ms).toFixed(1)} ms delta`}
                </p>
              )}
            </div>
          </section>

          {/* 2x2 Image Grid */}
          {result ? (
            <section className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {gridPanels.map((panel) => (
                <div
                  key={panel.id}
                  className={`group rounded-xl border ${panel.accent} bg-[#0d131f] overflow-hidden flex flex-col`}
                >
                  <div className="px-4 py-2.5 border-b border-slate-800/80 flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <h2 className="text-sm font-medium text-slate-100 truncate">
                        {panel.title}
                      </h2>
                      <p className="text-[11px] text-slate-400 truncate">
                        {panel.subtitle}
                      </p>
                    </div>
                    <span
                      className={`shrink-0 text-[10px] font-mono px-2 py-0.5 rounded ${panel.badgeStyle}`}
                    >
                      {panel.badge}
                    </span>
                  </div>

                  <button
                    type="button"
                    onClick={() =>
                      setZoomTarget({
                        title: panel.title,
                        subtitle: panel.subtitle,
                        src: panel.src,
                      })
                    }
                    className="relative aspect-square w-full bg-black overflow-hidden cursor-zoom-in"
                  >
                    <img
                      src={panel.src}
                      alt={panel.title}
                      className="h-full w-full object-contain transition duration-200 group-hover:scale-[1.01]"
                    />
                    <span className="opacity-0 group-hover:opacity-100 transition absolute bottom-3 right-3 rounded-lg bg-slate-950/80 border border-slate-700 px-2.5 py-1.5 text-[11px] text-slate-200 flex items-center gap-1.5">
                      <ZoomIn className="h-3.5 w-3.5 text-emerald-400" />
                      Inspect
                    </span>
                  </button>
                </div>
              ))}
            </section>
          ) : (
            <div className="rounded-xl border border-slate-800 bg-[#0d131f] p-16 text-center">
              <ImageIcon className="h-10 w-10 text-slate-600 mx-auto mb-3" />
              <p className="text-sm font-medium text-slate-300">
                {loading ? "Streaming chunks through pipeline..." : "No pipeline output yet"}
              </p>
              <p className="text-xs text-slate-500 mt-1">
                Select a .raw payload or upload an image and click Run Pipeline.
              </p>
            </div>
          )}
        </main>
      </div>

      {/* Full-Size Zoom Modal */}
      {zoomTarget && (
        <div
          onClick={() => setZoomTarget(null)}
          className="fixed inset-0 z-50 bg-black/85 backdrop-blur-sm flex items-center justify-center p-4 sm:p-8"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="relative max-w-4xl w-full rounded-2xl border border-slate-700 bg-[#0b1019] overflow-hidden shadow-2xl"
          >
            <div className="px-5 py-3.5 border-b border-slate-800 flex items-center justify-between">
              <div>
                <h3 className="text-sm font-semibold text-white">
                  {zoomTarget.title}
                </h3>
                <p className="text-xs text-slate-400">{zoomTarget.subtitle}</p>
              </div>
              <button
                type="button"
                onClick={() => setZoomTarget(null)}
                className="rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-slate-300 hover:text-white hover:border-slate-600 transition cursor-pointer"
                aria-label="Close zoom modal"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="bg-black p-4 flex items-center justify-center max-h-[82vh]">
              <img
                src={zoomTarget.src}
                alt={zoomTarget.title}
                className="max-h-[76vh] w-auto object-contain rounded"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
