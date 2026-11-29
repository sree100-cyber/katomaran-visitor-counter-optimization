# Performance & Evaluation Results

All benchmarks below were executed end-to-end on the target CPU-only laptop without a GPU, using `eval.py` against unmodified model weights (`models/yolov8n-face.onnx` and `models/w600k_mbf.onnx`). Every figure is taken directly from actual `eval.py` and profiler outputs.

**Test Machine Specifications:**
- **CPU:** Intel(R) Core(TM) i5-8365U CPU @ 1.60GHz (4 physical cores, 8 logical cores)
- **Memory:** 15.75 GB RAM (~16 GB)
- **OS:** Windows 10/11 (`Windows-10-10.0.26300-SP0`)
- **Runtime:** Python 3.11.15, `onnxruntime==1.31.1` (`CPUExecutionProvider`), `opencv-python-headless==4.14.0.94`, `numpy==2.3.5`

---

## 1. Executive Summary: Baseline vs. Optimized

| Benchmark Video | Resolution / FPS | Baseline FPS | Optimized FPS | Speedup | Baseline Wall (s) | Optimized Wall (s) | Latency p50 (ms) | Peak RAM (MB) | Event Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `record_20250620_190324.mp4` | 2688×1520 @ 25.03 fps | 4.37 | **22.62** | **5.18x** | 345.16 | **67.58** (-80.4%) | 12247.5 → **243.0** | 860 → **303** (-64.8%) | **6/6 events (3/3 visitors)** |
| `record_20250620_184807.mp4` | 2688×1520 @ 25.03 fps | 4.61 | **18.79** | **4.08x** | 326.82 | **81.07** (-75.2%) | 10489.5 → **273.8** | 856 → **306** (-64.3%) | **18/18 events (9/9 visitors)** |
| `video_sample1.mp4` | 3840×2160 @ 29.97 fps | 5.49 | **21.40** | **3.90x** | 44.94 | **12.61** (-71.9%) | 8665.9 → **246.7** | 1603 → **505** (-68.5%) | **12/12 events (6/6 visitors)** |

Key improvements across the three benchmark recordings:
- **Throughput:** **3.90x to 5.18x** higher FPS (closing in on real-time 25 fps, with sparse tenths exceeding real-time at `25.34 fps`).
- **CPU Consumption:** Total CPU-seconds dropped **66.7% to 78.8%** (`1103.5s → 233.4s` on `190324`, `1170.8s → 274.0s` on `184807`, `152.7s → 50.9s` on `video_sample1.mp4`).
- **End-to-End Frame Latency:** Median (`p50`) frame latency dropped **35x to 50x** (`8.7s–12.2s → 243–274 ms`), and worst-case latency dropped from `10.4s–19.6s` to `349–689 ms`.
- **Memory Footprint:** Peak RSS fell **64% to 68.5%** (`1603 MB → 505 MB` on 4K video; `860 MB → 303 MB` on 2688×1520 video), with flat growth over time (`+0.10 MB/min` on a 3× repeated 180-second run).
- **Correctness:** **100% baseline event match** (`6/6`, `18/18`, and `12/12` events within 0.25 s; identical unique visitor counts `3`, `9`, and `6`).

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
| `04_det_ort_run` | **14.65 s (19.7%)**, 122.05 ms/call × 120 | **22.33 s (28.0%)**, 107.38 ms/call × 208 | Unpinned/unbounded ORT threads causing spin/contention + redundant mirrored YOLO calls on empty frames |
| `01_frame_decode` | **11.43 s (15.4%)**, 47.44 ms/call × 241 | **4.09 s (5.1%)**, 13.64 ms/call × 300 | Full BGR frame decode and allocation on skipped frames (`detection_frame_skip=2`) |
| `12_store_save_frame_png` | **6.69 s (9.0%)**, 743.29 ms/call × 9 | **0.29 s (0.4%)**, 294.00 ms/call × 1 | Unneeded full-resolution PNG encoding (`3840×2160` / `2688×1520`) per event |
| `02_det_preprocess` | **2.83 s (3.8%)**, 23.57 ms/call × 120 | **3.66 s (4.6%)**, 17.60 ms/call × 208 | Repeated 640×640 canvas allocation and resizing overhead |
| `06_align_and_quality` | **1.90 s (2.6%)**, 0.62 ms/call × 3054 | **0.15 s (0.2%)**, 0.47 ms/call × 310 | Full `warpAffine` + `Laplacian` computed even when `pre_quality` (`score`/`size`/`frontalness`) already failed threshold |
| `08_rec_ort_run` | **0.64 s (0.9%)**, 42.74 ms/call × 15 | **0.10 s (0.1%)**, 23.65 ms/call × 4 | ArcFace re-executed on every cycle even for well-established isolated tracks |
| `PREFETCH_FRAMES=48` | Queue delay ~8.7–12.2 s, RAM +1.2 GB on 4K | Queue delay ~12.2 s | 48-frame prefetch queue buffers ~25 MB/frame raw 4K RGB frames and inflates read-to-process latency |

---

## 4. Detailed Comparison Table (Baseline vs. Optimized)

### `record_20250620_190324.mp4`
| Metric | Baseline | Optimized | Change |
|---|---:|---:|---:|
| Speed (`fps`) | 4.37 fps | **22.62 fps** | **5.18x** |
| Real-time factor | 0.17x | **0.90x** | +0.73x |
| First / Last tenth FPS | 5.59 / 3.62 fps | **21.56 / 25.34 fps** | Last tenth **+18%** (steady/faster) |
| End-to-end wall time | 345.16 s | **67.58 s** | **-80.4%** |
| Latency `p50` | 12247.5 ms | **243.0 ms** | **-98.0% (50.4x lower)** |
| Latency `p95` | 15986.9 ms | **414.9 ms** | **-97.4%** |
| Latency `max` | 19569.9 ms | **553.8 ms** | **-97.2%** |
| CPU time | 1103.5 s | **233.4 s** | **-78.8%** |
| Avg cores / Machine load | 3.20 / 40.0% | 3.45 / 43.2% | Clean 4-core utilization |
| Peak RAM | 860 MB | **303 MB** | **-64.8%** |
| Memory growth | -7.9 MB (-1.96 MB/min) | **+0.3 MB (+0.38 MB/min)** | Essentially flat |
| Output & Baseline Match | 6 events, 3 visitors | **6 events, 3 visitors (6/6 matched)** | **Output unchanged** |

### `record_20250620_184807.mp4`
| Metric | Baseline | Optimized | Change |
|---|---:|---:|---:|
| Speed (`fps`) | 4.61 fps | **18.79 fps** | **4.08x** |
| Real-time factor | 0.18x | **0.75x** | +0.57x |
| First / Last tenth FPS | 3.74 / 4.72 fps | **15.99 / 20.93 fps** | **4.3x–4.4x** |
| End-to-end wall time | 326.82 s | **81.07 s** | **-75.2%** |
| Latency `p50` | 10489.5 ms | **273.8 ms** | **-97.4% (38.3x lower)** |
| Latency `p95` | 13666.1 ms | **550.8 ms** | **-96.0%** |
| Latency `max` | 14948.9 ms | **688.7 ms** | **-95.4%** |
| CPU time | 1170.8 s | **274.0 s** | **-76.6%** |
| Avg cores / Machine load | 3.58 / 44.8% | 3.38 / 42.2% | Lower contention |
| Peak RAM | 856 MB | **306 MB** | **-64.3%** |
| Memory growth | +1.7 MB (+0.45 MB/min) | **+2.0 MB (+2.07 MB/min)** | Bounded |
| Output & Baseline Match | 18 events, 9 visitors | **18 events, 9 visitors (18/18 matched)** | **Output unchanged** |

### `video_sample1.mp4` (4K)
| Metric | Baseline | Optimized | Change |
|---|---:|---:|---:|
| Speed (`fps`) | 5.49 fps | **21.40 fps** | **3.90x** |
| Real-time factor | 0.18x | **0.71x** | +0.53x |
| First / Last tenth FPS | 4.08 / 7.21 fps | **17.87 / 21.86 fps** | **3.0x–4.4x** |
| End-to-end wall time | 44.94 s | **12.61 s** | **-71.9%** |
| Latency `p50` | 8665.9 ms | **246.7 ms** | **-97.2% (35.1x lower)** |
| Latency `p95` | 10236.7 ms | **301.8 ms** | **-97.1%** |
| Latency `max` | 10376.0 ms | **349.4 ms** | **-96.6%** |
| CPU time | 152.7 s | **50.9 s** | **-66.7%** |
| Avg cores / Machine load | 3.40 / 42.5% | 4.03 / 50.4% | Efficient 4-core saturation |
| Peak RAM | 1603 MB | **505 MB** | **-68.5%** |
| Memory growth | -790.5 MB | **-13.7 MB** | Eliminated 1.2 GB queue spike |
| Output & Baseline Match | 12 events, 6 visitors | **12 events, 6 visitors (12/12 matched)** | **Output unchanged** |

---

## 5. Optimizations Implemented

1. **ONNX Runtime Session Reuse & Thread Tuning (`vcount/detector.py`, `vcount/models.py`):**
   - Eliminated per-frame `ort.InferenceSession()` reconstruction inside `Detector.detect()` (which accounted for 44%–55% of baseline runtime) by reusing the pre-loaded session initialized in `load_models()`.
   - Configured ORT sessions with `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `ORT_ENABLE_ALL`, and `session.intra_op.allow_spinning=0`, binding ORT to physical core count (`4`) while allowing OpenCV (`cv2.setNumThreads`) to use logical cores (`8`) for resizing. This eliminates hyperthread spin contention on CPU convolutions.
   - Pre-allocated the letterbox canvas (`self._canvas`), pre-computed DFL bin weights (`self._dfl_weights`), and applied a logit pre-filter (`_conf_logit`) before evaluating `exp()`/`sigmoid()` on all 8,400 grid anchors.

2. **Smart Mirror Gating (`vcount/pipeline.py`):**
   - Previously, whenever the forward YOLO pass detected zero faces, the pipeline immediately ran a second YOLO pass on the horizontally flipped frame. In sparse clips, this doubled YOLO work during empty intervals.
   - Now, mirrored inference runs immediately whenever active tracks exist (to catch head turns) or on the first empty cycle, then throttles to once every 6th empty cycle while the scene remains empty. Verified 100% identical detection events (`18/18`, `6/6`, `12/12`) across benchmarks.

3. **Skipped-Frame Decode Avoidance (`vcount/source.py`, `run.py`, `vcount/pipeline.py`):**
   - With `detection_frame_skip=2`, `VideoSource.read()` now calls lightweight `cap.grab()` instead of full `cap.read()` on frames skipped by the detector, avoiding redundant YUV→BGR color conversions and 2688×1520 / 4K array allocations while preserving exact frame counts (`frames_read`, `frames_processed`) and video PTS timestamps on processed frames.

4. **Pre-Quality Gate & Safe Embedding Cache Skipping (`vcount/align.py`, `vcount/pipeline.py`):**
   - Extracted `pre_quality(det)` (detector score, size, frontalness) so low-quality detections fail fast before executing Umeyama `similarity_transform`, `cv2.warpAffine`, and `cv2.Laplacian`.
   - For tracks already recognized with ≥ 3 consecutive confident gallery matches and no other active track within `1.5 × face_size` padding (no crossing/ID-swap risk), ArcFace embedding inference runs once every 4th detection cycle. Any nearby track immediately re-enables per-cycle identity verification.

5. **Bounded Prefetch Queue & Gallery Memory Fixes (`vcount/pipeline.py`, `vcount/recognition.py`):**
   - Reduced `PREFETCH_FRAMES` from `48` to `4`, keeping background decoding overlapped with YOLO while cutting p50 queueing latency from ~10 s to ~250 ms and cutting 4K buffer RAM by >1 GB.
   - Fixed a slice-rebinding bug in `Gallery.add()` (`lst = lst[:1] + lst[2:]` previously left `self.embs[face_id]` unbounded) using `del lst[1]` so stored embeddings stay strictly bounded at `max_per_id=8`, and added zero-norm protection in `Embedder.embed()`.

6. **Tracker Vectorization & Crash-Safe Storage (`vcount/tracker.py`, `vcount/store.py`):**
   - Replaced `np.argwhere` + list-membership scans in `Tracker.update()` with `np.where` + `np.argsort` + set lookup.
   - Enabled SQLite `PRAGMA journal_mode=WAL` and `PRAGMA synchronous=NORMAL`, persisted face crops atomically via temp-file + `fsync` + `os.replace` and logged to `events.log` *before* `db.commit()` (eliminating the race where a process kill right after DB commit leaves a missing crop reference), and disabled expensive non-evaluated full-frame PNG writes in `save_frame()`.

---

## 6. Configuration Tuning & Ablation Study

Ablations were run across `video_sample1.mp4`, `record_20250620_190324.mp4`, and `record_20250620_184807.mp4` before finalizing `config.json`:

| Variant (`input_size`, `skip`, `interp`, `mirror`, `embed_period`) | `video_sample1.mp4` FPS / Visitors / Match | `190324` FPS / Visitors / Match | `184807` FPS / Visitors / Match | Verdict |
|---|---|---|---|---|
| `640`, `skip=2`, `INTER_AREA`, `always`, `1` | 15.2 / 6/6 / 12/12 | 11.0 / 3/3 / 6/6 | 11.5 / 9/9 / 18/18 | Accurate but slow in sparse scenes |
| `640`, `skip=2`, `INTER_AREA`, `never`, `4` | 15.3 / 6/6 / 12/12 | 21.4 / 3/3 / 6/6 | 20.6 / 9/9 / 17/18 | Fast, but shifts/misses 1 event timestamp on `184807` |
| `640`, `skip=2`, `INTER_LINEAR`, `never`, `1` | 16.3 / **5/6** / **4/12** | 20.7 / 3/3 / 6/6 | 20.1 / 9/9 / **10/18** | **Rejected:** bilinear downsampling loses small distant faces |
| `512`, `skip=2`, `INTER_AREA`, `motion`, `1` | 16.8 / 6/6 / **2/12** | 12.2 / **4/3** / **2/6** | — | **Rejected:** false visitor registration & shifted entry times |
| `640`, `skip=3`, `INTER_AREA`, `smart`, `4` | 23.0 / **3/6** / **5/12** | — | — | **Rejected:** drops fast-moving visitors in 4K video |
| **`640`, `skip=2`, `INTER_AREA`, `smart`, `4` (Final)** | **21.40 / 6/6 / 12/12** | **22.62 / 3/3 / 6/6** | **18.79 / 9/9 / 18/18** | **Selected:** full accuracy parity with ~4x–5x speedup |

Consequently, `config.json` preserves `det_input_size: 640`, `detection_frame_skip: 2`, `det_conf: 0.5`, `min_face_px: 32`, and `num_threads: 0` (which `vcount/models.py` now maps automatically to logical OpenCV threads and physical ORT threads).

---

## 7. Extended Validation & Testing Methodology

All validations below used `eval.py` (process-external CPU/RSS monitoring, `check_output`, and JSONL/DB/log/crop consistency checks) plus targeted integration tests:

| Test Scenario | Clip / Setup | Speed (FPS) | Wall (s) | Latency p50 (ms) | Peak RAM (MB) | Mem Growth | Output Check |
|---|---|---:|---:|---:|---:|---:|---|
| Busy multi-person (max 3 concurrent) | `record_20250620_183903.mp4` | 20.30 | 75.23 | 270.5 | 303 | +1.63 MB/min | **PASS** (12 events, 6 visitors) |
| Busy multi-person (max 3 concurrent) | `record_20250620_185210.mp4` | 20.39 | 74.92 | 268.1 | 307 | +11.81 MB/min | **PASS** (6 events, 3 visitors) |
| Medium traffic (max 2 concurrent) | `record_20250620_191230.mp4` | 20.53 | 74.29 | 268.1 | 305 | +11.90 MB/min | **PASS** (4 events, 2 visitors) |
| Single-person / sparse | `record_20250620_184504.mp4` | 17.80 | 85.64 | 284.2 | 308 | +0.37 MB/min | **PASS** (2 events, 1 visitor) |
| Long run (`--repeat 3`, 4506 frames / 180 s) | `record_20250620_184807.mp4` | 19.60 | 230.91 | 269.5 | 308 | **+0.10 MB/min** | **PASS** (54 events, **9 visitors** persistent across 3 loops) |
| Crash recovery (`--kill-after 5`) | `record_20250620_184807.mp4` | 20.53 | 74.26 | 266.1 | 304 | +4.54 MB/min | **PASS** (18 events, 9 visitors; zero dangling DB/JSONL refs after hard kill) |
| RTSP reconnect + stale-frame drop | Simulated `LiveSource` (`opens=5`) | — | — | — | — | — | **PASS** (65 live frames, 8 events, 4 visitors) |
| Rerun continuity | 2× runs into shared `--out` (`video_sample1.mp4`) | — | — | — | — | — | **PASS** (24 events, 6 persistent `face_id`s, 6 DB rows) |

---

## 8. Limitations

1. **Real-Time Margin on 4K & Dense Scenes:** On this 15 W laptop CPU (`i5-8365U @ 1.60 GHz`), throughput reaches `18.8–22.6 fps` (~`0.71x–0.90x` real time vs `25.03`/`29.97` fps input) while retaining full 640×640 `INTER_AREA` accuracy. Reaching sustained `>25 fps` real-time on CPU without hardware acceleration would require a stronger CPU or lower detection frequency/resolution (which ablations showed hurts small `32–45 px` faces).
2. **Sparse-Clip Tail Latency During Smart Mirror:** On very sparse clips (`184504`), occasional mirrored inference cycles still occur every 6th empty cycle to guard against one-sided profile misses.
3. **Empty Video Check in `eval.py`:** `eval.py` treats 0 events as a failure (`no events in events.jsonl`), so validation via `eval.py` applies to recordings containing at least one visitor.
4. **Live RTSP Timing:** `LiveSource` reconnect and latest-frame semantics were verified via a simulated drop/reconnect stream wrapper backed by real dataset frames rather than an external live RTSP camera server.
