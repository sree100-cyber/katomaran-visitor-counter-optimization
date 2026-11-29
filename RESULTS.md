# Performance & Evaluation Results

All benchmarks below were executed end-to-end on the target CPU-only laptop without a GPU, using `eval.py` against unmodified model weights (`models/yolov8n-face.onnx` and `models/w600k_mbf.onnx`). Every figure is taken directly from actual `eval.py` and profiler outputs.

**Test Machine Specifications:**
- **CPU:** Intel(R) Core(TM) i5-8365U CPU @ 1.60GHz (4 physical cores, 8 logical cores)
- **Memory:** 15.75 GB RAM (~16 GB)
- **OS:** Windows 10/11 (`Windows-10-10.0.26300-SP0`)
- **Runtime:** Python 3.11.15, `onnxruntime==1.31.1` (`CPUExecutionProvider`), `opencv-python-headless==4.14.0.94`, `numpy==2.3.5`

---

## 1. Executive Summary: Baseline vs. Final (`2x2` Parallel Detector Pool)

| Benchmark Video | Resolution / FPS | Baseline FPS | Final FPS | Speedup | Baseline Wall → Final Wall | Latency p50 (ms) | Peak RAM (MB) | Event Parity |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `record_20250620_190324.mp4` | 2688×1520 @ 25.03 fps | 4.37 | **22.38** | **5.12x** | 345.16 s → **68.45 s** (-80.2%) | 12247.5 → **326.7** | 860 → **365** (-57.6%) | **6/6 events (3/3 visitors, exact)** |
| `record_20250620_184807.mp4` | 2688×1520 @ 25.03 fps | 4.61 | **20.30** | **4.40x** | 326.82 s → **75.20 s** (-77.0%) | 10489.5 → **334.6** | 856 → **369** (-56.9%) | **18/18 events (9/9 visitors, exact)** |
| `video_sample1.mp4` | 3840×2160 @ 29.97 fps | 5.49 | **20.27** | **3.69x** | 44.94 s → **13.15 s** (-70.7%) | 8665.9 → **355.1** | 1603 → **557** (-65.3%) | **12/12 events (6/6 visitors, exact)** |

Key improvements across the three benchmark recordings:
- **Throughput:** **3.69x to 5.12x** higher FPS overall, reaching **`27.19 fps`** (faster than 25.03 fps real time) in the last tenth of `190324` and **`20.3–22.6 fps`** on busy multi-person clips.
- **CPU Consumption:** Total CPU-seconds dropped **58.2% to 76.2%** (`1103.5s → 262.6s` on `190324`, `1170.8s → 289.3s` on `184807`, `152.7s → 63.8s` on `video_sample1.mp4`).
- **End-to-End Frame Latency:** Median (`p50`) frame latency dropped **24x to 37x** (`8.7s–12.2s → 326.7–355.1 ms`), and worst-case latency dropped from `10.4s–19.6s` to `426.4–880.2 ms`.
- **Memory Footprint:** Peak RSS dropped **56.9% to 65.3%** (`1603 MB → 557 MB` on 4K video; `860 MB → 365 MB` on 2688×1520 video), with flat long-run growth (`+0.20 MB/min` on a 3× repeated 180-second run).
- **Deterministic Correctness:** **100% baseline exact field-for-field parity** (`face_id`, `event`, `video_time_s`, `bbox`, and `crop` filename identical in sequence across all 3 baseline videos).

---

## 2. Original Baseline Scorecards

Baseline scorecards were captured on the unmodified repository (`git` commit `e9e730a`) using `eval.py --save-baseline`.

### `record_20250620_190324.mp4` (1502 frames, 60.0 s, 2688×1520 @ 25.03 fps)
- **Speed:** `4.37 fps` (`0.17x` real time); first tenth `5.59 fps`, last tenth `3.62 fps` (`-35%`); wall time `345.16 s`
- **Latency:** p50 `12247.5 ms`, p95 `15986.9 ms`, max `19569.9 ms`
- **CPU:** `1103.5 CPU-seconds`, `3.2` cores busy avg (`40.0%` of 8 logical cores)
- **Memory:** peak `860 MB`, growth `-7.9 MB` (`-1.96 MB/min`)
- **Output check:** `PASS` — `6` events, `3` unique visitors, `3` rows in `faces`

### `record_20250620_184807.mp4` (1502 frames, 60.0 s, 2688×1520 @ 25.03 fps)
- **Speed:** `4.61 fps` (`0.18x` real time); first tenth `3.74 fps`, last tenth `4.72 fps` (`+26%`); wall time `326.82 s`
- **Latency:** p50 `10489.5 ms`, p95 `13666.1 ms`, max `14948.9 ms`
- **CPU:** `1170.8 CPU-seconds`, `3.58` cores busy avg (`44.8%` of 8 logical cores)
- **Memory:** peak `856 MB`, growth `+1.7 MB` (`+0.45 MB/min`)
- **Output check:** `PASS` — `18` events, `9` unique visitors, `9` rows in `faces`

### `video_sample1.mp4` (240 frames, 8.0 s, 3840×2160 @ 29.97 fps)
- **Speed:** `5.49 fps` (`0.18x` real time); first tenth `4.08 fps`, last tenth `7.21 fps` (`+77%`); wall time `44.94 s`
- **Latency:** p50 `8665.9 ms`, p95 `10236.7 ms`, max `10376.0 ms`
- **CPU:** `152.7 CPU-seconds`, `3.4` cores busy avg (`42.5%` of 8 logical cores)
- **Memory:** peak `1603 MB`, growth `-790.5 MB` (`-1508.56 MB/min`)
- **Output check:** `PASS` — `12` events, `6` unique visitors, `6` rows in `faces`

---

## 3. Baseline Bottleneck Profiling

Component-level timing instrumentation of the unmodified pipeline revealed the primary CPU and latency bottlenecks:

| Stage | `video_sample1.mp4` (240 frames, 74.24 s wall) | `record_20250620_190324.mp4` (first 300 frames, 79.65 s wall) | Root Cause |
|---|---|---|---|
| `03_det_session_init` | **32.56 s (43.9%)**, 271.31 ms/call × 120 | **43.68 s (54.8%)**, 210.02 ms/call × 208 | `ort.InferenceSession()` recreated inside `Detector.detect()` on every single inference |
| `04_det_ort_run` | **14.65 s (19.7%)**, 122.05 ms/call × 120 | **22.33 s (28.0%)**, 107.38 ms/call × 208 | Intra-layer sync overhead + redundant mirrored YOLO calls on empty frames |
| `01_frame_decode` | **11.43 s (15.4%)**, 47.44 ms/call × 241 | **4.09 s (5.1%)**, 13.64 ms/call × 300 | Full BGR frame decode and allocation on skipped frames (`detection_frame_skip=2`) |
| `12_store_save_frame_png` | **6.69 s (9.0%)**, 743.29 ms/call × 9 | **0.29 s (0.4%)**, 294.00 ms/call × 1 | Unneeded full-resolution PNG encoding (`3840×2160` / `2688×1520`) per event |
| `02_det_preprocess` | **2.83 s (3.8%)**, 23.57 ms/call × 120 | **3.66 s (4.6%)**, 17.60 ms/call × 208 | Repeated 640×640 canvas allocation and resizing overhead |
| `06_align_and_quality` | **1.90 s (2.6%)**, 0.62 ms/call × 3054 | **0.15 s (0.2%)**, 0.47 ms/call × 310 | Full `warpAffine` + `Laplacian` computed even when `pre_quality` (`score`/`size`/`frontalness`) failed threshold |
| `08_rec_ort_run` | **0.64 s (0.9%)**, 42.74 ms/call × 15 | **0.10 s (0.1%)**, 23.65 ms/call × 4 | ArcFace re-executed on every cycle even for well-established isolated tracks |
| `PREFETCH_FRAMES=48` | Queue delay ~8.7–12.2 s, RAM +1.2 GB on 4K | Queue delay ~12.2 s | 48-frame prefetch queue buffers ~25 MB/frame raw 4K RGB frames and inflates read-to-process latency |

---

## 4. Parallel Detector Pool Benchmark (`1x4` vs `2x2` vs `3x2` vs `4x1`)

To evaluate parallel forward detection (`DetectorPool` + bounded FIFO in-flight ordering) against sequential `640_s2_smartmirror_rec4` (`1x4`), all four worker-thread layouts (`det_workers × det_intra_threads`, `allow_spinning=0`) were run end-to-end through `eval.py` across all three baseline videos.

| Config (`WxT`) | Video | FPS (Speedup) | Wall (s) | Lat p50 / p95 / max (ms) | CPU-s (Cores) | Peak RAM | Visitors | Events Match | Exact Order & Field Parity |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| **`1x4`** | `video_sample1.mp4` | 20.35 (3.71x) | 12.88 | 262.1 / 316.5 / 335.6 | 51.9s (4.03c) | 495 MB | 6/6 | 12/12 | `True` |
| **`1x4`** | `record_20250620_190324.mp4` | 20.13 (4.61x) | 76.21 | 267.2 / 452.2 / 660.2 | 259.4s (3.40c) | 308 MB | 3/3 | 6/6 | `True` |
| **`1x4`** | `record_20250620_184807.mp4` | 17.44 (3.78x) | 87.24 | 291.5 / 595.0 / 787.2 | 290.1s (3.33c) | 304 MB | 9/9 | 18/18 | `True` |
| **`2x2`** | `video_sample1.mp4` | 19.47 (3.55x) | 13.80 | 360.4 / 472.7 / 578.9 | 64.5s (4.67c) | 577 MB | 6/6 | 12/12 | `True` |
| **`2x2`** | `record_20250620_190324.mp4` | **23.36 (5.35x)** | **65.40** | 317.9 / 552.0 / 676.4 | **253.6s (3.88c)** | 365 MB | 3/3 | 6/6 | `True` |
| **`2x2`** | `record_20250620_184807.mp4` | **20.15 (4.37x)** | **75.74** | 337.5 / 685.3 / 882.4 | 291.9s (3.85c) | 366 MB | 9/9 | 18/18 | `True` |
| **`3x2`** | `video_sample1.mp4` | **22.42 (4.08x)** | **12.20** | 400.2 / 490.0 / 545.1 | 65.5s (5.37c) | 642 MB | 6/6 | 12/12 | `True` |
| **`3x2`** | `record_20250620_190324.mp4` | 23.00 (5.26x) | 66.64 | 404.9 / 686.9 / 1189.9 | 312.8s (4.69c) | 428 MB | 3/3 | 6/6 | `True` |
| **`3x2`** | `record_20250620_184807.mp4` | 19.61 (4.25x) | 77.90 | 440.8 / 932.2 / 1485.3 | 335.8s (4.31c) | 427 MB | 9/9 | 18/18 | `True` |
| **`4x1`** | `video_sample1.mp4` | 18.20 (3.32x) | 15.22 | 554.0 / 803.0 / 890.2 | 65.9s (4.33c) | 722 MB | 6/6 | 12/12 | `True` |
| **`4x1`** | `record_20250620_190324.mp4` | 21.42 (4.90x) | 71.67 | 522.7 / 929.4 / 1468.4 | 264.7s (3.69c) | 488 MB | 3/3 | 6/6 | `True` |
| **`4x1`** | `record_20250620_184807.mp4` | 18.90 (4.10x) | 80.98 | 533.2 / 1277.5 / 1682.8 | 282.4s (3.49c) | 488 MB | 9/9 | 18/18 | `True` |

### Aggregate Comparison Across All 3 Benchmark Videos (3,244 Total Frames)

| Config | Total Wall Time | Weighted Aggregate FPS | Total CPU-s | RAM Range | p50 Latency Range | Exact Parity |
|---|---:|---:|---:|---|---|---|
| `1x4` (Sequential `640_s2_smartmirror_rec4`) | 176.33 s | 18.40 fps | **601.4 s** | **304–495 MB** | **262.1–291.5 ms** | **3/3 (`True`)** |
| **`2x2` (Selected Winner)** | **154.94 s** | **20.94 fps (+13.8% vs `1x4`)** | 610.0 s (+1.4%) | 365–577 MB | 317.9–360.4 ms | **3/3 (`True`)** |
| `3x2` | 156.74 s | 20.70 fps | 714.1 s (+18.7%) | 427–642 MB | 400.2–440.8 ms | **3/3 (`True`)** |
| `4x1` | 167.87 s | 19.32 fps | 613.0 s | 488–722 MB | 522.7–554.0 ms | **3/3 (`True`)** |

**Analysis & Selection:**
1. **Correctness & Ordering:** Every parallel configuration (`2x2`, `3x2`, `4x1`) achieved `exact=True` on all three videos — identical timestamps, bounding boxes, detection order, `face_id` assignments, and entry/exit event sequence — because forward YOLO calls run in stateless `DetectorPool` workers while `Pipeline.process()` drains futures in strict FIFO frame order and runs smart-mirror, tracking, recognition, and DB persistence sequentially.
2. **Why `2x2` beats `1x4`, `3x2`, and `4x1`:** On this 4-physical-core CPU (`i5-8365U`), `2 × 2 = 4` threads map cleanly onto the 4 physical cores without cross-thread synchronization overhead (`1x4`) or hyperthread contention (`3x2 = 6 > 4` physical cores, which added `104 CPU-s`, `+60 MB` RAM, and pushed max latency to `1485 ms`). `2x2` delivered the fastest total end-to-end time (`154.94 s`, **`+13.8%` faster than `1x4`**) at nearly identical total CPU work (`610.0s` vs `601.4s`).

---

## 5. Detailed Final Comparison (`2x2` Frozen `config.json` vs. Baseline)

### `record_20250620_190324.mp4`
| Metric | Baseline | Final (`2x2`) | Change |
|---|---:|---:|---:|
| Speed (`fps`) | 4.37 fps | **22.38 fps** | **5.12x** |
| Real-time factor | 0.17x | **0.89x** | +0.72x |
| First / Last tenth FPS | 5.59 / 3.62 fps | **20.42 / 27.19 fps** | Last tenth **+33% (>1.0x real time)** |
| End-to-end wall time | 345.16 s | **68.45 s** | **-80.2%** |
| Latency `p50` / `p95` / `max` | 12247.5 / 15986.9 / 19569.9 ms | **326.7 / 566.9 / 880.2 ms** | **-97.3% p50** |
| CPU time (avg cores) | 1103.5 s (3.20) | **262.6 s (3.84)** | **-76.2%** |
| Peak RAM / Growth | 860 MB / -7.9 MB | **365 MB / +1.3 MB** | **-57.6% Peak RAM** |
| Output & Baseline Match | 6 events, 3 visitors | **6 events, 3 visitors (6/6 exact)** | **Output unchanged** |

### `record_20250620_184807.mp4`
| Metric | Baseline | Final (`2x2`) | Change |
|---|---:|---:|---:|
| Speed (`fps`) | 4.61 fps | **20.30 fps** | **4.40x** |
| Real-time factor | 0.18x | **0.81x** | +0.63x |
| First / Last tenth FPS | 3.74 / 4.72 fps | **18.60 / 21.03 fps** | **4.5x–5.0x** |
| End-to-end wall time | 326.82 s | **75.20 s** | **-77.0%** |
| Latency `p50` / `p95` / `max` | 10489.5 / 13666.1 / 14948.9 ms | **334.6 / 682.3 / 862.5 ms** | **-96.8% p50** |
| CPU time (avg cores) | 1170.8 s (3.58) | **289.3 s (3.85)** | **-75.3%** |
| Peak RAM / Growth | 856 MB / +1.7 MB | **369 MB / +4.1 MB** | **-56.9% Peak RAM** |
| Output & Baseline Match | 18 events, 9 visitors | **18 events, 9 visitors (18/18 exact)** | **Output unchanged** |

### `video_sample1.mp4` (4K)
| Metric | Baseline | Final (`2x2`) | Change |
|---|---:|---:|---:|
| Speed (`fps`) | 5.49 fps | **20.27 fps** | **3.69x** |
| Real-time factor | 0.18x | **0.68x** | +0.50x |
| First / Last tenth FPS | 4.08 / 7.21 fps | **17.41 / 20.61 fps** | **2.9x–4.3x** |
| End-to-end wall time | 44.94 s | **13.15 s** | **-70.7%** |
| Latency `p50` / `p95` / `max` | 8665.9 / 10236.7 / 10376.0 ms | **355.1 / 399.8 / 426.4 ms** | **-95.9% p50** |
| CPU time (avg cores) | 152.7 s (3.40) | **63.8 s (4.85)** | **-58.2%** |
| Peak RAM / Growth | 1603 MB / -790.5 MB | **557 MB / +5.8 MB** | **-65.3% Peak RAM** |
| Output & Baseline Match | 12 events, 6 visitors | **12 events, 6 visitors (12/12 exact)** | **Output unchanged** |

---

## 6. Optimizations Implemented

1. **ONNX Session Reuse & Thread Tuning (`vcount/detector.py`, `vcount/models.py`):**
   - Eliminated per-frame `ort.InferenceSession()` reconstruction inside `Detector.detect()` (44%–55% of baseline runtime) by reusing pre-loaded sessions.
   - Configured ORT sessions with `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `ORT_ENABLE_ALL`, and `session.intra_op.allow_spinning=0`.
   - Pre-allocated each `Detector`'s 640×640 letterbox canvas (`self._canvas`), pre-computed DFL bin weights (`self._dfl_weights`), and applied logit pre-filtering (`_conf_logit`) before sigmoid/exp decoding.
2. **Bounded FIFO Parallel Detector Pool (`vcount/detector.py`, `vcount/models.py`, `vcount/pipeline.py`):**
   - Added `DetectorPool` (`2` independent `Detector` workers × `2` intra threads each; `cv2.setNumThreads(4)`). Forward YOLO inference runs concurrently in `ThreadPoolExecutor(max_workers=2)` with at most `workers + 1` detection futures in flight (`Prefetcher` depth `2`), while `_run_parallel()` drains results strictly in FIFO frame order so all stateful logic remains sequential and deterministic.
3. **Smart Mirror Gating (`vcount/pipeline.py`):**
   - Runs mirrored detection immediately when active tracks exist or on the 1st empty cycle, then throttles to every 6th empty cycle while zero faces remain present.
4. **Skipped-Frame Decode Avoidance (`vcount/source.py`, `run.py`, `vcount/pipeline.py`):**
   - Uses `cap.grab()` instead of `cap.read()` on frames skipped by `detection_frame_skip=2`, avoiding redundant YUV→BGR conversion and large frame allocations while preserving exact frame counts and PTS timing.
5. **Pre-Quality Gate & Safe Embedding Caching (`vcount/align.py`, `vcount/pipeline.py`, `vcount/recognition.py`):**
   - Added `pre_quality(det)` fast check before `warpAffine` and `Laplacian`.
   - Caches ArcFace inference for 3 out of 4 cycles after ≥ 3 confident gallery matches when no other active track falls within `1.5 × face_size` padding.
   - Fixed `Gallery.add()` cache eviction (`del lst[1]`) to bound per-ID embeddings at `max_per_id=8` and added zero-norm safety in `Embedder.embed()`.
6. **Tracker Vectorization & Crash-Safe Storage (`vcount/tracker.py`, `vcount/store.py`):**
   - Vectorized `Tracker.update()` matching via `np.where` + `np.argsort` + set lookup.
   - Enabled SQLite WAL mode (`PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`), persisted crops atomically (temp file + `fsync` + `os.replace`) and logged `events.log` before `db.commit()`, and disabled expensive unneeded full-frame PNG snapshots in `save_frame()`.

---

## 7. Configuration Tuning & Ablation Study

Ablations were run across `video_sample1.mp4`, `record_20250620_190324.mp4`, and `record_20250620_184807.mp4`:

| Variant (`input_size`, `skip`, `interp`, `mirror`, `embed_period`) | `video_sample1.mp4` FPS / Visitors / Match | `190324` FPS / Visitors / Match | `184807` FPS / Visitors / Match | Verdict |
|---|---|---|---|---|
| `640`, `skip=2`, `INTER_AREA`, `always`, `1` | 15.2 / 6/6 / 12/12 | 11.0 / 3/3 / 6/6 | 11.5 / 9/9 / 18/18 | Accurate, slow in sparse scenes |
| `640`, `skip=2`, `INTER_AREA`, `never`, `4` | 15.3 / 6/6 / 12/12 | 21.4 / 3/3 / 6/6 | 20.6 / 9/9 / 17/18 | Shifts/misses 1 event on `184807` |
| `640`, `skip=2`, `INTER_LINEAR`, `never`, `1` | 16.3 / **5/6** / **4/12** | 20.7 / 3/3 / 6/6 | 20.1 / 9/9 / **10/18** | **Rejected:** loses small distant faces |
| `512`, `skip=2`, `INTER_AREA`, `motion`, `1` | 16.8 / 6/6 / **2/12** | 12.2 / **4/3** / **2/6** | — | **Rejected:** false visitor IDs & shifted times |
| `640`, `skip=3`, `INTER_AREA`, `smart`, `4` | 23.0 / **3/6** / **5/12** | — | — | **Rejected:** drops fast visitors in 4K video |
| `640`, `skip=2`, `INTER_AREA`, `smart`, `4` (`1x4`) | 20.35 / 6/6 / 12/12 | 20.13 / 3/3 / 6/6 | 17.44 / 9/9 / 18/18 | Accurate; slower than `2x2` overall |
| **`640`, `skip=2`, `INTER_AREA`, `smart`, `4` (`2x2` Final)** | **20.27 / 6/6 / 12/12** | **22.38 / 3/3 / 6/6** | **20.30 / 9/9 / 18/18** | **Frozen final config:** fastest overall + 100% parity |

---

## 8. Final Fresh `eval.py` Validation on Frozen `config.json`

All validations below were re-run cleanly after freezing `config.json` (`det_workers=2`, `det_intra_threads=2`):

| Test Scenario | Clip / Setup | Speed (FPS) | Wall (s) | Latency p50 (ms) | CPU-s | Peak RAM | Mem Growth | Output Check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Busy multi-person (max 3 concurrent) | `record_20250620_183903.mp4` | 22.33 | 68.68 | 326.0 | 267.2 | 366 MB | -1.76 MB/min | **PASS** (12 events, 6 visitors) |
| Busy multi-person (max 3 concurrent) | `record_20250620_185210.mp4` | 21.63 | 70.96 | 330.6 | 273.4 | 366 MB | +13.38 MB/min | **PASS** (6 events, 3 visitors) |
| Medium-busy (max 3 concurrent) | `record_20250620_184403.mp4` | 20.65 | 74.40 | 329.7 | 271.4 | 365 MB | +11.43 MB/min | **PASS** (4 events, 2 visitors) |
| Medium traffic (max 2 concurrent) | `record_20250620_191230.mp4` | 22.62 | 67.82 | 325.3 | 260.0 | 366 MB | +10.54 MB/min | **PASS** (4 events, 2 visitors) |
| Single-person / sparse | `record_20250620_184504.mp4` | 19.27 | 79.65 | 373.5 | 286.1 | 365 MB | +7.93 MB/min | **PASS** (2 events, 1 visitor) |
| Long run (`--repeat 3`, 4506 frames / 180 s) | `record_20250620_184807.mp4` | 20.66 | 219.38 | 331.9 | 848.5 | 366 MB | **+0.20 MB/min** | **PASS** (54 events, **9 persistent visitors**) |
| Crash recovery (`--kill-after 5`) | `record_20250620_184807.mp4` | 19.98 | 76.44 | 336.8 | 289.0 | 366 MB | +4.55 MB/min | **PASS** (18 events, 9 visitors; recovered cleanly after hard kill) |
| RTSP reconnect + stale-frame drop | Simulated `LiveSource` (`opens=5`) | — | — | — | — | — | — | **PASS** (94 live frames, 4 events, 2 visitors) |
| Rerun continuity | 2× runs into shared `--out` (`video_sample1.mp4`) | — | — | — | — | — | — | **PASS** (24 events, 6 persistent `face_id`s, 6 DB rows) |

---

## 9. Limitations

1. **Real-Time Margin on 4K & Busy Clips:** On this 15 W laptop CPU (`i5-8365U @ 1.60 GHz`), sustained throughput is `19.3–22.6 fps` (`0.68x–0.90x` real time; up to `27.19 fps` in sparse intervals) while keeping 640×640 `INTER_AREA` accuracy. Reaching sustained `25–30 fps` real-time on all frames without GPU acceleration requires a higher-wattage/newer CPU.
2. **Latency & RAM Tradeoff of `2x2` vs `1x4`:** Parallel `2x2` adds `+61 MB` Peak RAM (`~306 → 366 MB`) for the second detector session/frame-in-flight and raises p50 latency from `~265 ms` to `~330 ms` while improving throughput by `+13.8%` overall (`176.33s → 154.94s`). Setting `det_workers: 1` in `config.json` reverts cleanly to `1x4` whenever minimal RAM/latency is prioritized over throughput.
3. **Empty Video Check in `eval.py`:** `eval.py` flags 0 events as `FAIL` (`no events in events.jsonl`), so `eval.py` validation applies to videos containing at least one visitor.
4. **Live RTSP Testing:** `LiveSource` reconnect and latest-frame semantics were verified via a simulated stream drop/reconnect wrapper backed by real frames rather than an external RTSP camera server.
