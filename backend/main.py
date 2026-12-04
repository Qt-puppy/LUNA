import base64
import io
import math
import os
import re
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from typing import Any, Literal

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field
from torch.utils.data import DataLoader, Subset

from models.crater_detector import CraterDetector
from models.destripe_unet import DestripeUNet
from models.zero_dce import ZERO_DCE
from utils.baselines import apply_clahe_and_median
from utils.dataset import MMapPlanetaryDataset
from utils.noise_injector import inject_pushbroom_noise

Image.MAX_IMAGE_PIXELS = None

BENCHMARK_RAW_PATH = "real_benchmark_data.raw"
BENCHMARK_HEIGHT = 2048
BENCHMARK_WIDTH = 2048

PSR_RAW_PATH = "lroc_psr_image.raw"
PSR_HEIGHT = 30000
PSR_WIDTH = 25000

TILE_SIZE = 512
CHUNK_BATCH_SIZE = 4
UPLOAD_CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB streaming buffer for 1.5 GB+ .raw files


class TileAnalyzeRequest(BaseModel):
    dataset_id: Literal["benchmark", "psr", "custom"] = "benchmark"
    tile_index: int = Field(0, ge=0)
    chunk_grid: int = Field(1, ge=1, le=2)
    conf_threshold: float = Field(0.25, ge=0.05, le=0.95)
    darken_factor: float = Field(1.0, ge=0.2, le=1.0)
    inject_noise: bool = True


class RawLoadRequest(BaseModel):
    filepath: str
    width: int | None = Field(None, gt=0)
    height: int | None = Field(None, gt=0)


def _select_verified_device(destripe_weights: str, zero_dce_weights: str, yolo_weights: str) -> str:
    """Use MPS on Apple Silicon if both PyTorch networks and YOLOv8 execute cleanly."""
    if not torch.backends.mps.is_available():
        return "cpu"

    try:
        destripe = DestripeUNet().to("mps")
        destripe.load_state_dict(torch.load(destripe_weights, map_location="mps"))
        destripe.eval()

        zero_dce = ZERO_DCE().to("mps")
        zero_dce.load_state_dict(torch.load(zero_dce_weights, map_location="mps"))
        zero_dce.eval()

        dummy = torch.zeros((1, 1, TILE_SIZE, TILE_SIZE), device="mps")
        with torch.no_grad():
            d_out, _ = destripe(dummy)
            z_out, _ = zero_dce(d_out)
        torch.mps.synchronize()

        detector = CraterDetector(weights_path=yolo_weights, conf_threshold=0.25, device="mps")
        detector.detect_and_draw(z_out)
        return "mps"
    except Exception:
        return "cpu"


def _sync_device(device: str) -> None:
    if device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _gray_u8_to_png_base64(gray_u8: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", gray_u8)
    if not ok:
        raise RuntimeError("Failed to encode grayscale PNG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _rgb_to_png_base64(rgb_img: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode RGB PNG")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _compute_psnr_mse_np(truth_np: np.ndarray, pred_np: np.ndarray) -> tuple[float, float]:
    mse = float(np.mean((truth_np - pred_np) ** 2))
    psnr = 100.0 if mse == 0.0 else float(20.0 * np.log10(1.0 / np.sqrt(mse)))
    return round(psnr, 2), round(mse, 6)


def _infer_raw_dimensions(
    file_size_bytes: int,
    width: int | None,
    height: int | None,
) -> tuple[int, int]:
    """Resolve (height, width) for a 16-bit raw grayscale payload."""
    if file_size_bytes < TILE_SIZE * TILE_SIZE * 2 or file_size_bytes % 2 != 0:
        raise HTTPException(
            status_code=400,
            detail="Invalid .raw file size (must be even-byte 16-bit payload >= 512x512).",
        )

    if width is not None and height is not None:
        required = width * height * 2
        if required > file_size_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"Dimensions {height}x{width} require {required} bytes, but file is {file_size_bytes} bytes.",
            )
        return height, width

    if width is not None:
        inferred_h = (file_size_bytes // 2) // width
        if inferred_h < TILE_SIZE:
            raise HTTPException(status_code=400, detail="Inferred height is smaller than 512px.")
        return inferred_h, width

    if height is not None:
        inferred_w = (file_size_bytes // 2) // height
        if inferred_w < TILE_SIZE:
            raise HTTPException(status_code=400, detail="Inferred width is smaller than 512px.")
        return height, inferred_w

    if file_size_bytes == PSR_HEIGHT * PSR_WIDTH * 2:
        return PSR_HEIGHT, PSR_WIDTH
    if file_size_bytes == BENCHMARK_HEIGHT * BENCHMARK_WIDTH * 2:
        return BENCHMARK_HEIGHT, BENCHMARK_WIDTH

    pixels = file_size_bytes // 2
    side = math.isqrt(pixels)
    if side * side == pixels and side >= TILE_SIZE:
        return side, side

    best_dims: tuple[int, int] | None = None
    best_score = -1e9
    limit = min(side, pixels // TILE_SIZE)
    for d in range(TILE_SIZE, limit + 1):
        if pixels % d != 0:
            continue
        other = pixels // d
        if other / d > 16.0:
            continue
        for h, w in ((d, other), (other, d)):
            align = 0
            for div, pts in ((512, 100), (128, 40), (64, 30), (16, 15), (8, 5), (1000, 50), (100, 20)):
                if h % div == 0 and w % div == 0:
                    align += pts
            aspect_penalty = abs(math.log(w / h)) * 30.0
            land_bonus = 0.5 if w >= h else 0.0
            score = align - aspect_penalty + land_bonus
            if score > best_score:
                best_score = score
                best_dims = (h, w)

    if best_dims is not None:
        return best_dims

    raise HTTPException(
        status_code=400,
        detail=(
            f"Could not auto-infer dimensions from {file_size_bytes} bytes ({pixels} 16-bit pixels); "
            "please specify width and height."
        ),
    )


def _parse_pds3_header(filepath: str) -> dict[str, Any] | None:
    """Parse PDS3 ASCII label from the start of a .img file if present."""
    with open(filepath, "rb") as f:
        head = f.read(65536)

    if b"LINES" not in head or b"LINE_SAMPLES" not in head:
        return None

    text = head.decode("latin-1", errors="ignore")
    end_match = re.search(r"(?m)^\s*END\s*$", text)
    label_text = text[: end_match.end()] if end_match else text

    def _int_val(key: str) -> int | None:
        m = re.search(rf"(?m)^\s*{re.escape(key)}\s*=\s*(\d+)", label_text)
        return int(m.group(1)) if m else None

    def _str_val(key: str) -> str | None:
        m = re.search(rf"(?m)^\s*{re.escape(key)}\s*=\s*([^\r\n/*]+)", label_text)
        return m.group(1).strip().strip('"').strip("'") if m else None

    lines = _int_val("LINES")
    samples = _int_val("LINE_SAMPLES")
    sample_bits = _int_val("SAMPLE_BITS") or 16
    if not lines or not samples or sample_bits not in (8, 16, 32):
        return None

    record_bytes = _int_val("RECORD_BYTES")
    label_records = _int_val("LABEL_RECORDS")
    sample_type = (_str_val("SAMPLE_TYPE") or "UNSIGNED_INTEGER").upper()

    offset = 0
    ptr_bytes = re.search(r"(?m)^\s*\^IMAGE\s*=\s*(\d+)\s*<BYTES>", label_text, re.IGNORECASE)
    ptr_rec = re.search(r"(?m)^\s*\^IMAGE\s*=\s*(?:\([^,]+,\s*)?(\d+)\s*\)?", label_text)
    if ptr_bytes:
        offset = max(0, int(ptr_bytes.group(1)) - 1)
    elif ptr_rec and record_bytes:
        offset = max(0, (int(ptr_rec.group(1)) - 1) * record_bytes)
    elif label_records and record_bytes:
        offset = label_records * record_bytes
    else:
        file_size = os.path.getsize(filepath)
        expected_data = lines * samples * (sample_bits // 8)
        if file_size >= expected_data:
            offset = file_size - expected_data

    return {
        "height": lines,
        "width": samples,
        "sample_bits": sample_bits,
        "sample_type": sample_type,
        "offset": offset,
    }


def _pds_numpy_dtype(sample_bits: int, sample_type: str) -> np.dtype:
    is_msb = any(tag in sample_type for tag in ("MSB", "MAC", "SUN", "IEEE_REAL")) and "PC" not in sample_type
    endian = ">" if is_msb else "<"
    if sample_bits == 8:
        return np.dtype("i1" if ("INTEGER" in sample_type and "UNSIGNED" not in sample_type) else "u1")
    if sample_bits == 16:
        return np.dtype(f"{endian}i2" if ("INTEGER" in sample_type and "UNSIGNED" not in sample_type) else f"{endian}u2")
    if "REAL" in sample_type or "FLOAT" in sample_type:
        return np.dtype(f"{endian}f4")
    return np.dtype(f"{endian}i4" if ("INTEGER" in sample_type and "UNSIGNED" not in sample_type) else f"{endian}u4")


def _open_raw_or_img_entry(
    filepath: str,
    width: int | None,
    height: int | None,
    is_temp: bool,
    display_name: str,
) -> dict[str, Any]:
    """Open .raw or .img (PDS3 headered or headerless) as a C++ MMap dataset."""
    file_size = os.path.getsize(filepath)
    is_img = display_name.lower().endswith(".img")
    pds = _parse_pds3_header(filepath) if is_img else None

    if pds is None:
        h, w = _infer_raw_dimensions(file_size, width, height)
        return _open_mmap_entry(
            "custom",
            filepath,
            h,
            w,
            is_temp=is_temp,
            display_name=display_name,
        )

    src_h = height or pds["height"]
    src_w = width or pds["width"]
    bits = pds["sample_bits"]
    stype = pds["sample_type"]
    offset = pds["offset"]
    dtype = _pds_numpy_dtype(bits, stype)

    expected_bytes = offset + src_h * src_w * dtype.itemsize
    if expected_bytes > file_size:
        raise HTTPException(
            status_code=400,
            detail=f"PDS .img expects {expected_bytes} bytes ({src_h}x{src_w}), file has {file_size} bytes.",
        )

    # Zero-copy fast path if already headerless little-endian uint16 >= 512x512
    if offset == 0 and dtype == np.dtype("<u2") and src_h >= TILE_SIZE and src_w >= TILE_SIZE:
        return _open_mmap_entry(
            "custom",
            filepath,
            src_h,
            src_w,
            is_temp=is_temp,
            display_name=display_name,
        )

    pad_h = max(TILE_SIZE, math.ceil(src_h / TILE_SIZE) * TILE_SIZE)
    pad_w = max(TILE_SIZE, math.ceil(src_w / TILE_SIZE) * TILE_SIZE)
    mm = np.memmap(filepath, dtype=dtype, mode="r", offset=offset, shape=(src_h, src_w))

    # Estimate scaling bounds across sampled rows for float / signed PDS payloads
    lo, hi = 0.0, 65535.0
    if dtype.kind == "f" or dtype.kind == "i" or bits == 32:
        step = max(1, src_h // 64)
        sample = np.asarray(mm[::step], dtype=np.float32)
        valid = np.isfinite(sample) & (np.abs(sample) < 1e30)
        if dtype.kind == "i" and bits == 16:
            valid &= sample > -32760.0
        vals = sample[valid]
        if vals.size > 0:
            lo = float(np.percentile(vals, 0.5))
            hi = float(np.percentile(vals, 99.5))
            if hi <= lo:
                hi = lo + 1.0

    tmp_fd, norm_path = tempfile.mkstemp(prefix="luna_pds_", suffix=".raw")
    try:
        with os.fdopen(tmp_fd, "wb") as out_f:
            slab_rows = TILE_SIZE
            for y0 in range(0, pad_h, slab_rows):
                rows_here = min(slab_rows, pad_h - y0)
                slab_u16 = np.zeros((rows_here, pad_w), dtype="<u2")
                if y0 < src_h:
                    valid_rows = min(rows_here, src_h - y0)
                    chunk = np.asarray(mm[y0 : y0 + valid_rows, :src_w])
                    if dtype == np.dtype("u1"):
                        slab_u16[:valid_rows, :src_w] = chunk.astype("<u2") * 257
                    elif dtype.str.endswith("u2"):
                        slab_u16[:valid_rows, :src_w] = chunk.astype("<u2")
                    else:
                        fchunk = chunk.astype(np.float32)
                        mask = ~np.isfinite(fchunk) | (np.abs(fchunk) >= 1e30)
                        if dtype.kind == "i" and bits == 16:
                            mask |= fchunk <= -32760.0
                        scaled = np.clip((fchunk - lo) / (hi - lo), 0.0, 1.0) * 65535.0
                        scaled[mask] = 0.0
                        slab_u16[:valid_rows, :src_w] = scaled.astype("<u2")
                slab_u16.tofile(out_f)
    except Exception as exc:
        if os.path.exists(norm_path):
            os.remove(norm_path)
        raise HTTPException(status_code=500, detail="Failed decoding PDS .img payload.") from exc
    finally:
        del mm
        if is_temp and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except OSError:
                pass

    return _open_mmap_entry(
        "custom",
        norm_path,
        pad_h,
        pad_w,
        is_temp=True,
        display_name=display_name,
        orig_height=src_h,
        orig_width=src_w,
        reported_size_bytes=file_size,
    )


def _open_mmap_entry(
    dataset_id: str,
    filepath: str,
    height: int,
    width: int,
    is_temp: bool = False,
    display_name: str | None = None,
    orig_height: int | None = None,
    orig_width: int | None = None,
    reported_size_bytes: int | None = None,
) -> dict[str, Any]:
    ds = MMapPlanetaryDataset(filepath, height, width, TILE_SIZE)
    return {
        "id": dataset_id,
        "filepath": filepath,
        "filename": display_name or os.path.basename(filepath),
        "height": orig_height or height,
        "width": orig_width or width,
        "padded_height": height,
        "padded_width": width,
        "file_size_bytes": reported_size_bytes if reported_size_bytes is not None else os.path.getsize(filepath),
        "tile_count": len(ds),
        "rows": ds.rows,
        "cols": ds.cols,
        "dataset": ds,
        "is_temp": is_temp,
    }


def _close_mmap_entry(entry: dict[str, Any] | None) -> None:
    if not entry:
        return
    try:
        entry["dataset"].engine.close_file()
    except Exception:
        pass
    if entry.get("is_temp") and os.path.exists(entry["filepath"]):
        try:
            os.remove(entry["filepath"])
        except OSError:
            pass


def _dataset_summary(entry: dict[str, Any] | None) -> dict[str, Any] | None:
    if not entry:
        return None
    return {
        "id": entry["id"],
        "filename": entry["filename"],
        "width": entry["width"],
        "height": entry["height"],
        "file_size_bytes": entry["file_size_bytes"],
        "tile_count": entry["tile_count"],
        "rows": entry["rows"],
        "cols": entry["cols"],
    }


def _convert_image_to_mmap_entry(image_bytes: bytes, filename: str) -> dict[str, Any]:
    """Pad any uploaded image to 512px chunk boundaries and mount via C++ MMap."""
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("L")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image file.") from exc

    orig_w, orig_h = img.size
    grid_cols = max(1, math.ceil(orig_w / TILE_SIZE))
    grid_rows = max(1, math.ceil(orig_h / TILE_SIZE))
    padded_w = grid_cols * TILE_SIZE
    padded_h = grid_rows * TILE_SIZE

    if padded_w != orig_w or padded_h != orig_h:
        canvas = Image.new("L", (padded_w, padded_h), 0)
        canvas.paste(img, (0, 0))
        img = canvas

    u16_arr = np.asarray(img, dtype=np.uint16) * 257
    tmp_fd, tmp_path = tempfile.mkstemp(prefix="luna_img_", suffix=".raw")
    try:
        with os.fdopen(tmp_fd, "wb") as out_f:
            u16_arr.tofile(out_f)
    except Exception as exc:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise HTTPException(status_code=500, detail="Failed writing chunked image buffer.") from exc

    return _open_mmap_entry(
        dataset_id="custom",
        filepath=tmp_path,
        height=padded_h,
        width=padded_w,
        is_temp=True,
        display_name=filename,
        orig_height=orig_h,
        orig_width=orig_w,
        reported_size_bytes=len(image_bytes),
    )


def _run_chunked_analysis(
    state: Any,
    clean_chunks: list[torch.Tensor],
    grid_rows: int,
    grid_cols: int,
    crop_h: int,
    crop_w: int,
    conf_threshold: float,
    darken_factor: float,
    inject_noise: bool,
    chunk_meta: dict[str, Any],
) -> dict[str, Any]:
    """Execute Baseline and LUNA pipelines across 512x512 chunks and stitch outputs."""
    total_chunks = len(clean_chunks)
    if total_chunks != grid_rows * grid_cols:
        raise ValueError("Chunk count does not match grid dimensions.")

    full_h = grid_rows * TILE_SIZE
    full_w = grid_cols * TILE_SIZE

    with state.inference_lock:
        device = state.device
        degraded_chunks: list[torch.Tensor] = []
        for chunk in clean_chunks:
            c_dev = chunk.unsqueeze(0).to(device)
            deg = torch.clamp(c_dev * darken_factor, 0.0, 1.0)
            if inject_noise:
                deg = inject_pushbroom_noise(deg)
            degraded_chunks.append(deg[0])

        # Baseline pipeline: chunk-by-chunk Median + CLAHE + YOLOv8
        t_base_start = time.perf_counter()
        base_tensors: list[torch.Tensor] = []
        base_det_rgb_tiles: list[np.ndarray] = []
        base_boxes: list[dict[str, Any]] = []

        for idx, deg in enumerate(degraded_chunks):
            r = idx // grid_cols
            c = idx % grid_cols
            base_out = apply_clahe_and_median(deg).unsqueeze(0)
            base_tensors.append(base_out[0])
            det = state.detector.detect_and_draw(base_out, conf_threshold=conf_threshold)
            base_det_rgb_tiles.append(det["annotated_rgb"])
            ox, oy = c * TILE_SIZE, r * TILE_SIZE
            for b in det["boxes"]:
                x1, y1 = b["x1"] + ox, b["y1"] + oy
                x2, y2 = b["x2"] + ox, b["y2"] + oy
                if x1 < crop_w and y1 < crop_h:
                    base_boxes.append({
                        "x1": min(x1, crop_w),
                        "y1": min(y1, crop_h),
                        "x2": min(x2, crop_w),
                        "y2": min(y2, crop_h),
                        "conf": b["conf"],
                    })
        base_latency_ms = round((time.perf_counter() - t_base_start) * 1000.0, 2)

        # LUNA pipeline: batched chunk inference (Destripe-Net -> ZERO-DCE) + YOLOv8
        _sync_device(device)
        t_luna_start = time.perf_counter()
        luna_tensors: list[torch.Tensor] = []
        luna_det_rgb_tiles: list[np.ndarray] = []
        luna_boxes: list[dict[str, Any]] = []

        with torch.no_grad():
            for start in range(0, total_chunks, CHUNK_BATCH_SIZE):
                batch = torch.stack(degraded_chunks[start : start + CHUNK_BATCH_SIZE], dim=0)
                destriped, _ = state.destripe_net(batch)
                enhanced, _ = state.zero_dce(destriped)
                enhanced = torch.clamp(enhanced, 0.0, 1.0)
                for j in range(enhanced.size(0)):
                    luna_tensors.append(enhanced[j])

        for idx, enhanced_tile in enumerate(luna_tensors):
            r = idx // grid_cols
            c = idx % grid_cols
            det = state.detector.detect_and_draw(enhanced_tile.unsqueeze(0), conf_threshold=conf_threshold)
            luna_det_rgb_tiles.append(det["annotated_rgb"])
            ox, oy = c * TILE_SIZE, r * TILE_SIZE
            for b in det["boxes"]:
                x1, y1 = b["x1"] + ox, b["y1"] + oy
                x2, y2 = b["x2"] + ox, b["y2"] + oy
                if x1 < crop_w and y1 < crop_h:
                    luna_boxes.append({
                        "x1": min(x1, crop_w),
                        "y1": min(y1, crop_h),
                        "x2": min(x2, crop_w),
                        "y2": min(y2, crop_h),
                        "conf": b["conf"],
                    })
        _sync_device(device)
        luna_latency_ms = round((time.perf_counter() - t_luna_start) * 1000.0, 2)

    gt_canvas = np.zeros((full_h, full_w), dtype=np.float32)
    noisy_canvas = np.zeros((full_h, full_w), dtype=np.float32)
    base_canvas = np.zeros((full_h, full_w), dtype=np.float32)
    luna_canvas = np.zeros((full_h, full_w), dtype=np.float32)
    base_det_canvas = np.zeros((full_h, full_w, 3), dtype=np.uint8)
    luna_det_canvas = np.zeros((full_h, full_w, 3), dtype=np.uint8)

    for idx in range(total_chunks):
        r = idx // grid_cols
        c = idx % grid_cols
        y0, y1 = r * TILE_SIZE, (r + 1) * TILE_SIZE
        x0, x1 = c * TILE_SIZE, (c + 1) * TILE_SIZE

        gt_canvas[y0:y1, x0:x1] = clean_chunks[idx].squeeze().clamp(0.0, 1.0).cpu().numpy()
        noisy_canvas[y0:y1, x0:x1] = degraded_chunks[idx].squeeze().clamp(0.0, 1.0).cpu().numpy()
        base_canvas[y0:y1, x0:x1] = base_tensors[idx].squeeze().clamp(0.0, 1.0).cpu().numpy()
        luna_canvas[y0:y1, x0:x1] = luna_tensors[idx].squeeze().clamp(0.0, 1.0).cpu().numpy()
        base_det_canvas[y0:y1, x0:x1] = base_det_rgb_tiles[idx]
        luna_det_canvas[y0:y1, x0:x1] = luna_det_rgb_tiles[idx]

    gt_crop = gt_canvas[:crop_h, :crop_w]
    noisy_crop = noisy_canvas[:crop_h, :crop_w]
    base_crop = base_canvas[:crop_h, :crop_w]
    luna_crop = luna_canvas[:crop_h, :crop_w]

    psnr_base, mse_base = _compute_psnr_mse_np(gt_crop, base_crop)
    psnr_luna, mse_luna = _compute_psnr_mse_np(gt_crop, luna_crop)

    return {
        "ground_truth": _gray_u8_to_png_base64(np.clip(gt_crop * 255.0, 0, 255).astype(np.uint8)),
        "noisy_input": _gray_u8_to_png_base64(np.clip(noisy_crop * 255.0, 0, 255).astype(np.uint8)),
        "baseline_raw": _gray_u8_to_png_base64(np.clip(base_crop * 255.0, 0, 255).astype(np.uint8)),
        "baseline_detected": _rgb_to_png_base64(base_det_canvas[:crop_h, :crop_w]),
        "luna_raw": _gray_u8_to_png_base64(np.clip(luna_crop * 255.0, 0, 255).astype(np.uint8)),
        "luna_detected": _rgb_to_png_base64(luna_det_canvas[:crop_h, :crop_w]),
        "metrics": {
            "baseline": {
                "psnr": psnr_base,
                "mse": mse_base,
                "crater_count": len(base_boxes),
                "latency_ms": base_latency_ms,
            },
            "luna": {
                "psnr": psnr_luna,
                "mse": mse_luna,
                "crater_count": len(luna_boxes),
                "latency_ms": luna_latency_ms,
            },
        },
        "boxes": {
            "baseline": base_boxes,
            "luna": luna_boxes,
        },
        "chunk_info": {
            **chunk_meta,
            "chunks_processed": total_chunks,
            "grid_rows": grid_rows,
            "grid_cols": grid_cols,
            "chunk_size": TILE_SIZE,
            "output_width": crop_w,
            "output_height": crop_h,
        },
    }


def _stream_mmap_chunks(entry: dict[str, Any], tile_index: int, chunk_grid: int) -> tuple[list[torch.Tensor], int, int, int]:
    """Stream 1x1 or 2x2 contiguous 512x512 chunks via PyTorch DataLoader + C++ MMap."""
    ds: MMapPlanetaryDataset = entry["dataset"]
    if tile_index < 0 or tile_index >= len(ds):
        raise HTTPException(
            status_code=400,
            detail=f"tile_index must be between 0 and {len(ds) - 1} for {entry['filename']}.",
        )

    eff_grid = min(chunk_grid, ds.rows, ds.cols)
    r0 = min(tile_index // ds.cols, ds.rows - eff_grid)
    c0 = min(tile_index % ds.cols, ds.cols - eff_grid)
    start_idx = r0 * ds.cols + c0

    chunk_indices = [
        (r0 + dr) * ds.cols + (c0 + dc)
        for dr in range(eff_grid)
        for dc in range(eff_grid)
    ]

    subset = Subset(ds, chunk_indices)
    loader = DataLoader(subset, batch_size=CHUNK_BATCH_SIZE, shuffle=False, num_workers=0)
    chunks: list[torch.Tensor] = []
    for batch in loader:
        for i in range(batch.size(0)):
            chunks.append(batch[i])

    return chunks, eff_grid, eff_grid, start_idx


@asynccontextmanager
async def lifespan(app: FastAPI):
    destripe_weights = "weights/destripe_net.pth"
    zero_dce_weights = "weights/zero_dce.pth"
    yolo_weights = "weights/crater_yolov8.pt"

    device = _select_verified_device(destripe_weights, zero_dce_weights, yolo_weights)
    app.state.device = device
    app.state.inference_lock = threading.Lock()

    destripe_net = DestripeUNet().to(device)
    destripe_net.load_state_dict(torch.load(destripe_weights, map_location=device))
    destripe_net.eval()
    app.state.destripe_net = destripe_net

    zero_dce = ZERO_DCE().to(device)
    zero_dce.load_state_dict(torch.load(zero_dce_weights, map_location=device))
    zero_dce.eval()
    app.state.zero_dce = zero_dce

    app.state.detector = CraterDetector(weights_path=yolo_weights, conf_threshold=0.25, device=device)

    datasets: dict[str, dict[str, Any] | None] = {
        "benchmark": None,
        "psr": None,
        "custom": None,
    }
    if os.path.exists(BENCHMARK_RAW_PATH):
        datasets["benchmark"] = _open_mmap_entry("benchmark", BENCHMARK_RAW_PATH, BENCHMARK_HEIGHT, BENCHMARK_WIDTH)
    if os.path.exists(PSR_RAW_PATH):
        datasets["psr"] = _open_mmap_entry("psr", PSR_RAW_PATH, PSR_HEIGHT, PSR_WIDTH)

    app.state.datasets = datasets

    yield

    for key in list(datasets.keys()):
        _close_mmap_entry(datasets.get(key))


app = FastAPI(title="LUNA Planetary Vision API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    datasets = getattr(app.state, "datasets", {})
    benchmark = datasets.get("benchmark")
    psr = datasets.get("psr")
    custom = datasets.get("custom")
    return {
        "status": "ok",
        "device": app.state.device,
        "tile_count": benchmark["tile_count"] if benchmark is not None else 0,
        "raw_file_loaded": benchmark is not None or psr is not None,
        "datasets": {
            "benchmark": _dataset_summary(benchmark),
            "psr": _dataset_summary(psr),
            "custom": _dataset_summary(custom),
        },
    }


@app.post("/api/raw/load")
def load_raw_dataset(req: RawLoadRequest):
    filepath = os.path.expanduser(req.filepath.strip())
    if not filepath or not os.path.isfile(filepath):
        raise HTTPException(status_code=404, detail=f".raw/.img file not found: {req.filepath}")

    _close_mmap_entry(app.state.datasets.get("custom"))
    entry = _open_raw_or_img_entry(
        filepath,
        width=req.width,
        height=req.height,
        is_temp=False,
        display_name=os.path.basename(filepath),
    )
    app.state.datasets["custom"] = entry
    return _dataset_summary(entry)


@app.post("/api/analyze/tile")
def analyze_tile(req: TileAnalyzeRequest):
    entry = app.state.datasets.get(req.dataset_id)
    if entry is None:
        raise HTTPException(status_code=503, detail=f"Dataset '{req.dataset_id}' is not loaded.")

    chunks, grid_rows, grid_cols, start_idx = _stream_mmap_chunks(
        entry, tile_index=req.tile_index, chunk_grid=req.chunk_grid
    )
    return _run_chunked_analysis(
        app.state,
        clean_chunks=chunks,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        crop_h=grid_rows * TILE_SIZE,
        crop_w=grid_cols * TILE_SIZE,
        conf_threshold=req.conf_threshold,
        darken_factor=req.darken_factor,
        inject_noise=req.inject_noise,
        chunk_meta={
            "dataset_id": entry["id"],
            "filename": entry["filename"],
            "source_width": entry["width"],
            "source_height": entry["height"],
            "file_size_bytes": entry["file_size_bytes"],
            "total_dataset_chunks": entry["tile_count"],
            "start_tile_index": start_idx,
            "mmap_zero_copy": True,
        },
    )


@app.post("/api/analyze/upload")
async def analyze_upload(
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.25),
    darken_factor: float = Form(1.0),
    inject_noise: bool = Form(True),
    tile_index: int = Form(0),
    chunk_grid: int = Form(1),
    raw_width: int | None = Form(None),
    raw_height: int | None = Form(None),
):
    if not (0.05 <= conf_threshold <= 0.95):
        raise HTTPException(status_code=400, detail="conf_threshold must be between 0.05 and 0.95.")
    if not (0.2 <= darken_factor <= 1.0):
        raise HTTPException(status_code=400, detail="darken_factor must be between 0.2 and 1.0.")
    if not (1 <= chunk_grid <= 2):
        raise HTTPException(status_code=400, detail="chunk_grid must be 1 or 2.")

    filename = file.filename or "upload"
    lower_name = filename.lower()
    is_raw_like = lower_name.endswith(".raw") or lower_name.endswith(".img")

    if is_raw_like:
        # Stream .raw/.img file directly to disk in 4 MB chunks to support 1.5 GB+ files in O(1) RAM
        suffix = ".img" if lower_name.endswith(".img") else ".raw"
        tmp_fd, tmp_path = tempfile.mkstemp(prefix="luna_psr_", suffix=suffix)
        try:
            with os.fdopen(tmp_fd, "wb") as out_f:
                while True:
                    buf = await file.read(UPLOAD_CHUNK_BYTES)
                    if not buf:
                        break
                    out_f.write(buf)
        except Exception as exc:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise HTTPException(status_code=500, detail="Failed streaming .raw/.img upload to disk.") from exc

        try:
            entry = _open_raw_or_img_entry(
                tmp_path,
                width=raw_width,
                height=raw_height,
                is_temp=True,
                display_name=filename,
            )
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

        _close_mmap_entry(app.state.datasets.get("custom"))
        app.state.datasets["custom"] = entry
    else:
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        _close_mmap_entry(app.state.datasets.get("custom"))
        entry = _convert_image_to_mmap_entry(image_bytes, filename)
        app.state.datasets["custom"] = entry

    chunks, grid_rows, grid_cols, start_idx = _stream_mmap_chunks(
        entry, tile_index=tile_index, chunk_grid=chunk_grid
    )
    return _run_chunked_analysis(
        app.state,
        clean_chunks=chunks,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        crop_h=grid_rows * TILE_SIZE,
        crop_w=grid_cols * TILE_SIZE,
        conf_threshold=conf_threshold,
        darken_factor=darken_factor,
        inject_noise=inject_noise,
        chunk_meta={
            "dataset_id": "custom",
            "filename": entry["filename"],
            "source_width": entry["width"],
            "source_height": entry["height"],
            "file_size_bytes": entry["file_size_bytes"],
            "total_dataset_chunks": entry["tile_count"],
            "start_tile_index": start_idx,
            "mmap_zero_copy": True,
        },
    )
