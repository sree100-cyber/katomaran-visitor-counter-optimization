# Performance & Evaluation Results

This report summarizes the bottleneck diagnosis, CPU optimizations, ablation testing, and verified final benchmarks for the Katomaran Visitor Counter pipeline.

All local benchmarks were run end-to-end on a **CPU-only laptop (no GPU)** using `eval.py` against the **unmodified original ONNX weights** (`models/yolov8n-face.onnx` and `models/w600k_mbf.onnx`).

> ### Live Deployment Verification (Railway)
> - **Deployed Dashboard:** https://dashboard-production-aa21b723.up.railway.app/#event-history
> - **Evaluator Login (HTTP Basic Auth):** Username `judge` · Password `katomaran2026`
> - **Health Check:** https://dashboard-production-aa21b723.up.railway.app/healthz (`200 OK`)
> - **Live Verified Run (`record_20250620_184807.mp4`):**
>   - Processed `1502` frames in `39.8 s` (**37.74 fps**, faster than 25.03 fps real-time)
>   - Latency: `p50 = 176.0 ms`, `p95 = 356.4 ms`, `max = 444.8 ms`
>   - Peak RAM: `345.3 MB`
>   - Output Parity: `9` unique visitors, `9` entries, `9` exits, `18` events (exact match with baseline)

---

## 1. Local Test Environment

- **CPU:** Intel(R) Core(TM) i5-8365U CPU @ 1.60GHz (4 physical cores, 8 logical cores)
- **RAM:** 15.75 GB (~16 GB)
- **OS:** Windows 10/11 (`Windows-10-10.0.26300-SP0`)
- **Runtime:** Python 3.11.15, `onnxruntime==1.31.1` (`CPUExecutionProvider`), `opencv-python-headless==4.14.0.94`, `numpy==2.3.5`

---

## 2. Executive Summary: Baseline vs. Final (`2x2` Frozen Config)

| Benchmark Video | Resolution / FPS | Baseline FPS | Final FPS | Speedup | Total Time (`wall_s`) | Median Latency (`p50`) | Peak RAM | Baseline Event Parity |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `record_20250620_190324.mp4` | 2688×1520 @ 25.03 fps | 4.37 | **22.38** | **5.12x** | 345.16 s → **68.45 s** (`-80.2%`) | 12.25 s → **326.7 ms** (`-97.3%`) | 860 → **365 MB** (`-57.6%`) | **6/6 events (3/3 visitors, exact)** |
| `record_20250620_184807.mp4` | 2688×1520 @ 25.03 fps | 4.61 | **20.30** | **4.40x** | 326.82 s → **75.20 s** (`-77.0%`) | 10.49 s → **334.6 ms** (`-96.8%`) | 856 → **369 MB** (`-56.9%`) | **18/18 events (9/9 visitors, exact)** |
| `video_sample1.mp4` (4K) | 3840×2160 @ 29.97 fps | 5.49 | **20.27** | **3.69x** | 44.94 s → **13.15 s** (`-70.7%`) | 8.67 s → **355.1 ms** (`-95.9%`) | 1603 → **557 MB** (`-65.3%`) | **12/12 events (6/6 visitors, exact)** |

### Key Takeaways for Reviewers
- **3.69x to 5.12x faster end-to-end throughput:** Peaks up to **`27.19 fps`** (faster than real-time 25.03 fps) on `190324` and `20.3–22.6 fps` on busy multi-person clips.
- **24x to 37x lower median frame latency:** `8.7 s–12.2 s` dropped to **`326.7–355.1 ms`**; worst-case frame latency dropped from `10.4 s–19.6 s` down to `426.4–880.2 ms`.
- **58% to 76% less total CPU work:** `1103.5 s → 262.6 s` on `190324`, `1170.8 s → 289.3 s` on `184807`, `152.7 s → 63.8 s` on `video_sample1.mp4`.
- **57% to 65% lower peak memory:** `1603 MB → 557 MB` on 4K video and `860 MB → 365 MB` on 2.7K video, with virtually flat long-run memory (`+0.20 MB/min` across 180 seconds).
- **Zero accuracy loss:** **100% exact field-for-field parity** (`face_id`, `event`, `video_time_s`, `bbox`, and `crop` filename sequence) across all baseline benchmarks.

---

## 3. Why the Original Pipeline Was Slow (Bottleneck Diagnosis)

Component-level profiling of the original unmodified code (`git` commit `e9e730a`) revealed eight concrete bottlenecks:

| Bottleneck | Share of Runtime (`video_sample1` / `190324`) | What Was Happening |
|---|---|---|
| **`03_det_session_init`** | **43.9%** (32.56 s) / **54.8%** (43.68 s) | `ort.InferenceSession()` was recreated from disk inside `Detector.detect()` on **every single frame**. |
| **`04_det_ort_run`** | **19.7%** (14.65 s) / **28.0%** (22.33 s) | Un-tuned ONNX thread spinning + redundant flipped (mirror) YOLO pass even on empty frames. |
| **`01_frame_decode`** | **15.4%** (11.43 s) / **5.1%** (4.09 s) | `cap.read()` decoded full 4K/2.7K BGR frames only to discard every skipped frame (`detection_frame_skip=2`). |
| **`12_store_save_frame_png`** | **9.0%** (6.69 s) / **0.4%** (0.29 s) | Full-resolution uncompressed PNG snapshots (`294–743 ms` each) were written despite not being part of output schema. |
| **`PREFETCH_FRAMES=48`** | Queue delay **~8.7–12.2 s**, **+1.2 GB RAM** | Oversized 48-frame queue buffered huge raw 4K frames ahead of inference, exploding latency and RAM. |
| **`02_det_preprocess`** | **3.8%** (2.83 s) / **4.6%** (3.66 s) | Re-allocating 640×640 letterbox canvases on every detection cycle. |
| **`06_align_and_quality`** | **2.6%** (1.90 s) / **0.2%** (0.15 s) | Full `warpAffine` + `Laplacian` run on low-score/tiny/profile detections before thresholding. |
| **`08_rec_ort_run`** | **0.9%** (0.64 s) / **0.1%** (0.10 s) | ArcFace embeddings recomputed every cycle even on well-established isolated tracks. |

---

## 4. What We Changed (Optimizations Implemented)

All optimizations preserve the original model weights, `run.py` / `eval.py` CLI behavior, SQLite schema, and `events.jsonl` contract:

1. **Reuse ONNX Sessions & Tune CPU Threads (`vcount/detector.py`, `vcount/models.py`):** Pre-load sessions once, configure `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, `inter_op_num_threads=1`, `allow_spinning=0`, pre-allocate letterbox canvas (`self._canvas`), precompute DFL weights, and filter logits before expensive `exp`/`sigmoid`.
2. **Parallel `2x2` Detector Pool with Strict FIFO Order (`vcount/detector.py`, `vcount/pipeline.py`):** Run `2` independent stateless YOLO worker sessions (`2` intra-op threads each) in a bounded pool (`Prefetcher` depth `2`). Results are drained in **exact FIFO frame order**, so tracking, recognition, and event order stay 100% deterministic.
3. **Smart Mirror Gating (`vcount/pipeline.py`):** Run mirrored fallback detection immediately whenever faces/tracks are active or on the first empty cycle, then check every 6th empty cycle when the scene stays empty.
4. **Skip-Frame Decode Avoidance (`vcount/source.py`, `run.py`):** Replace `cap.read()` with lightweight `cap.grab()` on skipped frames, keeping exact frame counts and video timestamps without decoding unused images.
5. **Fast Pre-Quality Gate & Safe Embedding Cache (`vcount/align.py`, `vcount/pipeline.py`, `vcount/recognition.py`):** Reject poor detections before running `warpAffine`/`Laplacian`; reuse ArcFace embeddings for 3 out of 4 cycles once a track has ≥ 3 confident gallery matches and no neighboring tracks overlap (`1.5 × face_size` guard); fix `Gallery.add()` eviction (`max_per_id=8`).
6. **Vectorized Tracker & Crash-Safe Storage (`vcount/tracker.py`, `vcount/store.py`):** Vectorize IoU association (`np.where`/`np.argsort`), use SQLite WAL mode (`PRAGMA synchronous=NORMAL`), write crops atomically (`fsync` + `os.replace`) and log before committing, and disable redundant full-frame PNG dumps.

---

## 5. Thread Layout Study (`1x4` vs `2x2` vs `3x2` vs `4x1`)

We benchmarked four worker × thread layouts (`det_workers × det_intra_threads`) end-to-end across all three baseline videos (`3,244` total frames):

| Layout (`WxT`) | Total Wall Time | Aggregate FPS | Total CPU-s | Peak RAM Range | p50 Latency Range | Exact Baseline Parity |
|---|---:|---:|---:|---|---|---|
| `1x4` (Sequential) | 176.33 s | 18.40 fps | **601.4 s** | **304–495 MB** | **262.1–291.5 ms** | **3/3 videos (`True`)** |
| **`2x2` (Final Winner)** | **154.94 s** | **20.94 fps (+13.8%)** | 610.0 s (+1.4%) | 365–577 MB | 317.9–360.4 ms | **3/3 videos (`True`)** |
| `3x2` | 156.74 s | 20.70 fps | 714.1 s (+18.7%) | 427–642 MB | 400.2–440.8 ms | **3/3 videos (`True`)** |
| `4x1` | 167.87 s | 19.32 fps | 613.0 s | 488–722 MB | 522.7–554.0 ms | **3/3 videos (`True`)** |

**Why `2x2` won:** On a 4-physical-core CPU (`i5-8365U`), `2 × 2 = 4` threads match the 4 physical cores cleanly without hyperthread contention (`3x2` used +104 more CPU-s and pushed max latency to `1485 ms`) or single-session intra-layer barrier stalls (`1x4`). Switching `det_workers: 1` in `config.json` restores `1x4` whenever minimal RAM/latency matters more than peak throughput.

<details>
<summary>Per-video breakdown for all 12 thread-layout benchmark runs</summary>

| Config (`WxT`) | Video | FPS (Speedup) | Wall (s) | Lat p50 / p95 / max (ms) | CPU-s (Cores) | Peak RAM | Visitors | Events | Exact Parity |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| `1x4` | `video_sample1.mp4` | 20.35 (3.71x) | 12.88 | 262.1 / 316.5 / 335.6 | 51.9s (4.03c) | 495 MB | 6/6 | 12/12 | `True` |
| `1x4` | `record_20250620_190324.mp4` | 20.13 (4.61x) | 76.21 | 267.2 / 452.2 / 660.2 | 259.4s (3.40c) | 308 MB | 3/3 | 6/6 | `True` |
| `1x4` | `record_20250620_184807.mp4` | 17.44 (3.78x) | 87.24 | 291.5 / 595.0 / 787.2 | 290.1s (3.33c) | 304 MB | 9/9 | 18/18 | `True` |
| **`2x2`** | `video_sample1.mp4` | 19.47 (3.55x) | 13.80 | 360.4 / 472.7 / 578.9 | 64.5s (4.67c) | 577 MB | 6/6 | 12/12 | `True` |
| **`2x2`** | `record_20250620_190324.mp4` | **23.36 (5.35x)** | **65.40** | 317.9 / 552.0 / 676.4 | **253.6s (3.88c)** | 365 MB | 3/3 | 6/6 | `True` |
| **`2x2`** | `record_20250620_184807.mp4` | **20.15 (4.37x)** | **75.74** | 337.5 / 685.3 / 882.4 | 291.9s (3.85c) | 366 MB | 9/9 | 18/18 | `True` |
| `3x2` | `video_sample1.mp4` | **22.42 (4.08x)** | **12.20** | 400.2 / 490.0 / 545.1 | 65.5s (5.37c) | 642 MB | 6/6 | 12/12 | `True` |
| `3x2` | `record_20250620_190324.mp4` | 23.00 (5.26x) | 66.64 | 404.9 / 686.9 / 1189.9 | 312.8s (4.69c) | 428 MB | 3/3 | 6/6 | `True` |
| `3x2` | `record_20250620_184807.mp4` | 19.61 (4.25x) | 77.90 | 440.8 / 932.2 / 1485.3 | 335.8s (4.31c) | 427 MB | 9/9 | 18/18 | `True` |
| `4x1` | `video_sample1.mp4` | 18.20 (3.32x) | 15.22 | 554.0 / 803.0 / 890.2 | 65.9s (4.33c) | 722 MB | 6/6 | 12/12 | `True` |
| `4x1` | `record_20250620_190324.mp4` | 21.42 (4.90x) | 71.67 | 522.7 / 929.4 / 1468.4 | 264.7s (3.69c) | 488 MB | 3/3 | 6/6 | `True` |
| `4x1` | `record_20250620_184807.mp4` | 18.90 (4.10x) | 80.98 | 533.2 / 1277.5 / 1682.8 | 282.4s (3.49c) | 488 MB | 9/9 | 18/18 | `True` |

</details>

---

## 6. Parameter Ablations (Why Faster Shortcuts Were Rejected)

Speed shortcuts that broke visitor counts or small-face recall were explicitly tested and rejected:

| Config Tested (`input_size`, `skip`, `interp`, `mirror`, `embed_period`) | `video_sample1.mp4` | `190324` | `184807` | Decision |
|---|---|---|---|---|
| `640`, `skip=2`, `INTER_AREA`, `always`, `1` | 15.2 fps · 6/6 · 12/12 | 11.0 fps · 3/3 · 6/6 | 11.5 fps · 9/9 · 18/18 | Accurate, slower in sparse scenes |
| `640`, `skip=2`, `INTER_AREA`, `never`, `4` | 15.3 fps · 6/6 · 12/12 | 21.4 fps · 3/3 · 6/6 | 20.6 fps · 9/9 · **17/18** | **Rejected:** misses/shifts 1 event |
| `640`, `skip=2`, `INTER_LINEAR`, `never`, `1` | 16.3 fps · **5/6** · **4/12** | 20.7 fps · 3/3 · 6/6 | 20.1 fps · 9/9 · **10/18** | **Rejected:** blurs small distant faces |
| `512`, `skip=2`, `INTER_AREA`, `motion`, `1` | 16.8 fps · 6/6 · **2/12** | 12.2 fps · **4/3** · **2/6** | — | **Rejected:** false visitor IDs & timing drift |
| `640`, `skip=3`, `INTER_AREA`, `smart`, `4` | 23.0 fps · **3/6** · **5/12** | — | — | **Rejected:** drops fast visitors in 4K video |
| **`640`, `skip=2`, `INTER_AREA`, `smart`, `4` (`2x2` Final)** | **20.27 fps · 6/6 · 12/12** | **22.38 fps · 3/3 · 6/6** | **20.30 fps · 9/9 · 18/18** | **Selected:** fastest overall with 100% parity |

---

## 7. Complete Final Validation Suite (Frozen `config.json`)

Every test below was executed cleanly after freezing `config.json` (`det_workers=2`, `det_intra_threads=2`):

| Test Scenario | Input / Mode | Speed (FPS) | Wall (s) | Latency p50 (ms) | CPU-s | Peak RAM | Mem Growth | Result |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Busy multi-person (up to 3 concurrent) | `record_20250620_183903.mp4` | 22.33 | 68.68 | 326.0 | 267.2 | 366 MB | -1.76 MB/min | **PASS** (12 events, 6 visitors) |
| Busy multi-person (up to 3 concurrent) | `record_20250620_185210.mp4` | 21.63 | 70.96 | 330.6 | 273.4 | 366 MB | +13.38 MB/min | **PASS** (6 events, 3 visitors) |
| Medium-busy (up to 3 concurrent) | `record_20250620_184403.mp4` | 20.65 | 74.40 | 329.7 | 271.4 | 365 MB | +11.43 MB/min | **PASS** (4 events, 2 visitors) |
| Medium traffic (up to 2 concurrent) | `record_20250620_191230.mp4` | 22.62 | 67.82 | 325.3 | 260.0 | 366 MB | +10.54 MB/min | **PASS** (4 events, 2 visitors) |
| Single-person / sparse traffic | `record_20250620_184504.mp4` | 19.27 | 79.65 | 373.5 | 286.1 | 365 MB | +7.93 MB/min | **PASS** (2 events, 1 visitor) |
| Long-run memory stability (`--repeat 3`, 180 s) | `record_20250620_184807.mp4` | 20.66 | 219.38 | 331.9 | 848.5 | 366 MB | **+0.20 MB/min** | **PASS** (54 events, **9 persistent visitors**) |
| Crash recovery (`--kill-after 5` mid-DB write) | `record_20250620_184807.mp4` | 19.98 | 76.44 | 336.8 | 289.0 | 366 MB | +4.55 MB/min | **PASS** (18 events, 9 visitors; recovered cleanly) |
| RTSP stream reconnect + stale-frame drop | Simulated `LiveSource` (`opens=5`) | — | — | — | — | — | — | **PASS** (94 live frames, 4 events, 2 visitors) |
| Rerun continuity (returning visitor IDs) | 2× runs into shared `--out` (`video_sample1.mp4`) | — | — | — | — | — | — | **PASS** (24 events, 6 persistent `face_id`s, 6 DB rows) |
| Live Railway container CPU inference | Deployed dashboard (`record_20250620_184807.mp4`) | **37.74** | **39.80** | **176.0** | — | **345.3 MB** | — | **PASS** (18 events, 9 visitors) |

<details>
<summary>Original baseline scorecards (unmodified commit e9e730a) & detailed per-video deltas</summary>

### Original Baselines (`e9e730a`)
- **`record_20250620_190324.mp4`** (1502 frames, 2688×1520 @ 25.03 fps): `4.37 fps` (`0.17x` real time; first tenth `5.59`, last tenth `3.62`), wall `345.16 s`, latency `p50 12247.5 / p95 15986.9 / max 19569.9 ms`, `1103.5 CPU-s` (`3.20` cores), peak RAM `860 MB` (`-1.96 MB/min`), `6` events, `3` visitors.
- **`record_20250620_184807.mp4`** (1502 frames, 2688×1520 @ 25.03 fps): `4.61 fps` (`0.18x` real time; first tenth `3.74`, last tenth `4.72`), wall `326.82 s`, latency `p50 10489.5 / p95 13666.1 / max 14948.9 ms`, `1170.8 CPU-s` (`3.58` cores), peak RAM `856 MB` (`+0.45 MB/min`), `18` events, `9` visitors.
- **`video_sample1.mp4`** (240 frames, 3840×2160 @ 29.97 fps): `5.49 fps` (`0.18x` real time; first tenth `4.08`, last tenth `7.21`), wall `44.94 s`, latency `p50 8665.9 / p95 10236.7 / max 10376.0 ms`, `152.7 CPU-s` (`3.40` cores), peak RAM `1603 MB` (`-1508.56 MB/min`), `12` events, `6` visitors.

### Detailed Final (`2x2`) vs. Baseline Breakdown
- **`record_20250620_190324.mp4`:** Speed `4.37 → 22.38 fps` (**5.12x**, first/last tenth `20.42 / 27.19 fps`), real-time `0.17x → 0.89x`, wall `345.16 s → 68.45 s` (`-80.2%`), latency `p50 12247.5 → 326.7 ms` / `p95 15986.9 → 566.9 ms` / `max 19569.9 → 880.2 ms`, CPU `1103.5 s (3.20c) → 262.6 s (3.84c)`, peak RAM `860 → 365 MB` (`+1.3 MB` growth), `6/6` exact events (`3/3` visitors).
- **`record_20250620_184807.mp4`:** Speed `4.61 → 20.30 fps` (**4.40x**, first/last tenth `18.60 / 21.03 fps`), real-time `0.18x → 0.81x`, wall `326.82 s → 75.20 s` (`-77.0%`), latency `p50 10489.5 → 334.6 ms` / `p95 13666.1 → 682.3 ms` / `max 14948.9 → 862.5 ms`, CPU `1170.8 s (3.58c) → 289.3 s (3.85c)`, peak RAM `856 → 369 MB` (`+4.1 MB` growth), `18/18` exact events (`9/9` visitors).
- **`video_sample1.mp4` (4K):** Speed `5.49 → 20.27 fps` (**3.69x**, first/last tenth `17.41 / 20.61 fps`), real-time `0.18x → 0.68x`, wall `44.94 s → 13.15 s` (`-70.7%`), latency `p50 8665.9 → 355.1 ms` / `p95 10236.7 → 399.8 ms` / `max 10376.0 → 426.4 ms`, CPU `152.7 s (3.40c) → 63.8 s (4.85c)`, peak RAM `1603 → 557 MB` (`+5.8 MB` growth), `12/12` exact events (`6/6` visitors).

</details>

---

## 8. Limitations & Tradeoffs

1. **Real-Time Margin on Low-Wattage Laptop CPUs:** On this 15 W `i5-8365U` laptop CPU, sustained throughput reaches `19.3–22.6 fps` (`0.68x–0.90x` real-time, peaking at `27.19 fps`), whereas on Railway's server CPU the same code processes at `37.74 fps` (`1.51x` real-time).
2. **`2x2` vs `1x4` RAM/Latency Option:** Parallel `2x2` adds `+61 MB` RAM (`~306 → 366 MB`) and shifts p50 latency from `~265 ms` to `~330 ms` for a `+13.8%` overall wall-time win; set `"det_workers": 1` in `config.json` when minimum RAM/latency is preferred.
3. **Zero-Event Videos in `eval.py`:** `eval.py` marks 0-event runs as `FAIL` (`no events in events.jsonl`), so `eval.py` requires clips containing at least one visitor.
4. **Live RTSP Simulation:** `LiveSource` reconnect and latest-frame skipping were verified via a simulated drop/reconnect stream wrapper over real video frames rather than an external physical RTSP camera server.
