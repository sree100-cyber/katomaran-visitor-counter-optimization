# Visitor Counter — CPU-Optimized Face Analytics

Counts unique visitors in a video file or live RTSP stream by face recognition, and records every **entry** and **exit** with bounding boxes, face crops, SQLite WAL persistence, and structured `events.jsonl` logs — running **100% on CPU** using the original unmodified ONNX weights.

> ### Quick Access for Reviewers
> - **Live Deployed Dashboard:** https://dashboard-production-aa21b723.up.railway.app/#event-history
> - **Login Credentials (HTTP Basic Auth):** Username `judge` · Password `katomaran2026`
> - **LOOM DEMO VIDEO :** https://www.loom.com/share/f8130ae9730448d5b98e3451d58a4926
> - **Health Check Endpoint:** https://dashboard-production-aa21b723.up.railway.app/healthz (`200 OK`, unauthenticated)
> - **Pre-generated Sample Outputs:** [sample_output/](sample_output/) (`events.jsonl`, `events.log`, `visitors.db`, `metrics.json`, and 18 entry/exit face crops)
> - **Full Benchmark Report:** [RESULTS.md](RESULTS.md) (**3.69x–5.12x** CPU speedup locally, **37.74 FPS** on Railway, **100% baseline event parity**)

---

## Key Results at a Glance

Measured end-to-end via `eval.py` on a 4-core CPU-only laptop (`Intel Core i5-8365U @ 1.60 GHz`, no GPU) with unchanged ONNX model weights:

| Benchmark Video | Baseline FPS → Final FPS | Speedup | Latency p50 | Peak RAM | Baseline Event Parity |
|---|---:|---:|---:|---:|---|
| `record_20250620_190324.mp4` (2688×1520) | `4.37` → **`22.38 fps`** | **5.12x** | `12.25 s` → **`326.7 ms`** (-97.3%) | `860` → **`365 MB`** (-57.6%) | **6/6 events (3/3 visitors, exact)** |
| `record_20250620_184807.mp4` (2688×1520) | `4.61` → **`20.30 fps`** | **4.40x** | `10.49 s` → **`334.6 ms`** (-96.8%) | `856` → **`369 MB`** (-56.9%) | **18/18 events (9/9 visitors, exact)** |
| `video_sample1.mp4` (3840×2160 4K) | `5.49` → **`20.27 fps`** | **3.69x** | `8.67 s` → **`355.1 ms`** (-95.9%) | `1603` → **`557 MB`** (-65.3%) | **12/12 events (6/6 visitors, exact)** |

On the **live Railway deployment** (`record_20250620_184807.mp4`), the pipeline processed all `1502` frames in `39.8 s` (**37.74 fps**, faster than 25.03 fps real-time), `176.0 ms` p50 latency, `345.3 MB` peak RAM, recording `9` visitors and `18` entry/exit events.

See [RESULTS.md](RESULTS.md) for the full bottleneck breakdown, threading comparison (`1x4` vs `2x2` vs `3x2` vs `4x1`), ablation study, crash recovery, and RTSP reconnect results.

---

## Live Public Demo (Railway)

You can inspect the system directly in your browser without installing anything:

1. Open **https://dashboard-production-aa21b723.up.railway.app/#event-history**
2. Sign in when prompted:
   - **Username:** `judge`
   - **Password:** `katomaran2026`
3. Inspect the pre-loaded `record_20250620_184807.mp4` run (`9` visitors, `18` events, face crop gallery, event-time video bounding boxes, and performance metrics), or upload another video to run live CPU inference.

> **Deployment Note:** Runs and uploads on Railway use container storage unless a Railway Volume is attached at `/data` (`DASHBOARD_OUT_DIR=/data/out`, `DASHBOARD_UPLOAD_DIR=/data/uploads`). This deployment is strictly for non-commercial hackathon demonstration and evaluation per the model licenses below.

---

## How the Pipeline Works

Every frame flows through five stages on CPU using ONNX Runtime and OpenCV:

```
Video/RTSP Source (cap.grab skip optimization / LiveSource latest-frame reader)
   │
   ▼  Prefetcher (depth = 2) + DetectorPool (2 parallel YOLO workers × 2 ORT intra threads)
Pipeline.process(frame, video_time_s, prefetched_dets)  [strict FIFO frame order]
   ├── 1. Face Detection      YOLOv8n-face + Conditional Smart-Mirror Fallback (INTER_AREA @ 640px)
   ├── 2. IoU Tracking        Vectorized association with video-timestamp track aging
   ├── 3. Quality & Align     Fast pre_quality gate → Umeyama 5-point warpAffine → sharpness check
   ├── 4. Recognition         ArcFace (w600k_mbf) + confident-track embed caching + bounded gallery
   └── 5. Visit State Machine Entry on registration/recognition, exit after exit_grace_s
   │
   ▼
Crash-Safe Store (atomic JPEG crops → events.log → SQLite WAL commit → fsync events.jsonl)
```

---

## Optimizations Implemented

All speedups and memory reductions preserve the original model weights, `run.py` / `eval.py` CLI behavior, SQLite schema, and `events.jsonl` contract:

1. **Eliminated Per-Frame ONNX Session Rebuilds (`vcount/detector.py`, `vcount/models.py`):** Reuses pre-loaded ONNX Runtime sessions instead of reconstructing `ort.InferenceSession()` on every frame (which cost 44%–55% of baseline runtime), pre-allocates the 640×640 letterbox canvas and DFL weights, pre-filters logits before `exp`/`sigmoid`, and configures `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, `inter_op_num_threads=1`, and `allow_spinning=0`.
2. **Bounded FIFO Parallel `2x2` Detector Pool (`vcount/detector.py`, `vcount/pipeline.py`):** Runs `2` parallel stateless YOLOv8n-face workers (`2` ORT intra threads each, aligned to 4 physical cores) with a bounded `Prefetcher` (`depth=2`). Detections are drained sequentially in **strict FIFO frame order** so tracking, IDs, and events stay 100% deterministic.
3. **Skipped-Frame Decode Avoidance (`vcount/source.py`, `run.py`):** Uses lightweight `cap.grab()` instead of full `cap.read()` decode on frames skipped by `detection_frame_skip=2`, keeping exact frame numbers and PTS timestamps without decoding discarded 4K/2.7K frames.
4. **Smart Mirror Gating (`vcount/pipeline.py`):** Runs mirrored detection immediately whenever faces/tracks are active or on the first empty cycle, then checks every 6th empty cycle when the scene remains empty.
5. **Pre-Quality Gate & Safe Embedding Cache (`vcount/align.py`, `vcount/pipeline.py`, `vcount/recognition.py`):** Rejects weak/tiny/profile detections via `pre_quality` before running `warpAffine`/`Laplacian`; reuses ArcFace embeddings for 3 out of 4 cycles once a track has ≥ 3 confident gallery matches and zero nearby neighbor tracks (`1.5 × face_size` safety guard); bounds `Gallery` cache (`max_per_id=8`).
6. **Vectorized IoU Tracker & Atomic Crash-Safe Storage (`vcount/tracker.py`, `vcount/store.py`):** Vectorized tracker matching (`np.where`/`np.argsort`), enabled SQLite WAL mode (`PRAGMA synchronous=NORMAL`), enforced atomic JPEG crop writes (`fsync` + `os.replace`) and `events.log` logging before SQLite commit plus startup crash reconciliation, and removed unneeded full-frame PNG dumps (`294–743 ms` per event).
7. **Live Web Dashboard Bonus (`dashboard.py`, `dashboard/`):** Added a zero-modification web dashboard (local & public on Railway) displaying live KPIs, visitor gallery, paginated `events.jsonl` history, source video with event bounding boxes, and performance telemetry.

---

## Local Setup & Run Commands

### 1. Test Machine Hardware & Environment

Tested on a CPU-only laptop without discrete GPU acceleration:
- **CPU:** Intel(R) Core(TM) i5-8365U CPU @ 1.60GHz (4 physical cores, 8 logical cores)
- **GPU:** None used (100% CPU-only execution via ONNX Runtime `CPUExecutionProvider`)
- **RAM:** 15.75 GB (~16 GB)
- **OS / Python:** Windows 10/11 (`Windows-10-10.0.26300-SP0`) and Linux containers, Python 3.11 / 3.12 (tested on Python 3.11.15)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py    # verifies SHA-256 of models/ weights (or downloads if missing)
```

Pinned dependencies ([requirements.txt](requirements.txt)): `numpy==2.3.5`, `onnx==1.23.2`, `onnxruntime==1.31.1`, `opencv-python-headless==4.14.0.94`, `psutil==7.2.2`, `pytest==9.1.1`.

### 2. Models (Unmodified Original Weights)

Both model files are included in `models/` with original weights preserved:
- `models/yolov8n-face.onnx`: YOLOv8n-face by derronqi (GPL-3.0), exported with dynamic height/width via `scripts/download_models.py` (SHA-256 verified).
- `models/w600k_mbf.onnx`: ArcFace MobileFaceNet from InsightFace `buffalo_s` (SHA-256 `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f`, non-commercial research license).

### 3. Dataset Setup

Download the 23 test videos (**Video Datasets** folder — 22 `record_20250620_*.mp4` 2688×1520@25fps clips and `video_sample1.mp4` 3840×2160@29.97fps) from Google Drive:  
https://drive.google.com/drive/folders/1ItGjsE9Txn2nJzQ8VAMUNOMkwaDMzCw8  
Place them in `data/` (git-ignored).

### 4. Run Visitor Counting (`run.py`)

```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

- `--source` accepts a video file path or an `rtsp://` live stream URL.
- **Files:** processes to completion and exits with code `0`.
- **RTSP streams:** runs until `Ctrl+C` or `SIGTERM`, automatically reconnects on drop, flushes pending events, and writes `metrics.json`.
- **Returning visitors:** running again into an existing `--out` directory reloads `visitors.db` so returning visitors keep their original `face_id`.

### 5. Run Evaluation Scorecard (`eval.py`)

```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

Compare directly against a saved baseline scorecard (`baseline.json`, `baseline_184807.json`, `baseline_sample1.json`):

```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --baseline baseline.json
```

Useful `eval.py` flags:
- `--save-baseline <file.json>` — saves a reference scorecard and exact event trace.
- `--repeat N` — repeats a video back-to-back N times to test long-run memory stability (requires `ffmpeg` on `PATH`).
- `--kill-after S` — abruptly kills `run.py` mid-database write after S seconds, restarts into `--out`, and verifies crash recovery consistency.

| Scorecard Metric | What `eval.py` Measures |
|---|---|
| Speed | Overall FPS, real-time ratio, first-tenth vs last-tenth FPS, and speedup vs `--baseline`. |
| Latency | Per-frame read-to-complete latency (`p50`, `p95`, and `max`). |
| CPU | Total CPU-seconds consumed and average active cores. |
| Memory | Peak resident memory (RSS) and MB/min growth across the run. |
| Output check | Entry/exit pairing, decodable face crop JPEGs, SQLite rows, `events.log` lines, and exact baseline event matching. |

### 6. Run the Web Dashboard Locally (`dashboard.py`)

```powershell
python dashboard.py
```

Open `http://127.0.0.1:8000` to upload videos (`MP4`, `MOV`, `AVI`, `MKV`, `WEBM`, `M4V` up to 2 GB), inspect visitor cards, filter event history, view bounding boxes on video playback, and monitor live CPU/RAM metrics. Run dashboard unit tests with `pytest tests/test_dashboard.py -v`.

---

## Sample Output & Required Schema

A clean pre-generated sample output from `record_20250620_184807.mp4` is committed under **[sample_output/](sample_output/)**:

```
events.jsonl                                   # 18 JSONL records (exact 5-field schema)
events.log                                     # Human-readable log: tracking, recognition, entry, exit
visitors.db                                    # SQLite database: 9 unique faces, 18 events
metrics.json                                   # Run speed and per-frame latency telemetry
logs/entries/YYYY-MM-DD/<face_id>_entry_<t>.jpg
logs/exits/YYYY-MM-DD/<face_id>_exit_<t>.jpg
```

### `events.jsonl` Schema (Unchanged)

```json
{"face_id": 1, "event": "entry", "video_time_s": 12.62, "bbox": [665, 0, 706, 37], "crop": "logs/entries/2026-11-29/1_entry_12.62.jpg"}
```

- `face_id` (`int`): Unique visitor ID, persistent across revisits and reruns in the same `--out`.
- `event` (`"entry" | "exit"`): Timestamped when first seen (`entry`) or last seen (`exit`).
- `video_time_s` (`float`): Stream timestamp in seconds from start.
- `bbox` (`[x1, y1, x2, y2]`): Bounding box in source-frame pixels.
- `crop` (`str`): Relative path to the saved face JPEG under `--out`.

### `visitors.db` Schema (SQLite WAL Mode)

```sql
faces(face_id INTEGER PRIMARY KEY, created_video_s REAL, created_at TEXT, embedding BLOB)
events(id INTEGER PRIMARY KEY, face_id INTEGER, event TEXT, video_time_s REAL,
       x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, crop TEXT, created_at TEXT)
```

---

## Final Frozen Configuration (`config.json`)

```json
{
  "num_threads": 0,
  "det_workers": 2,
  "det_intra_threads": 2,
  "detection_frame_skip": 2,
  "det_input_size": 640,
  "det_conf": 0.5,
  "min_face_px": 32,
  "track_max_age_s": 1.0,
  "exit_grace_s": 2.0,
  "registration_min_quality": 0.5,
  "match_threshold": 0.4,
  "models": {
    "detector": "models/yolov8n-face.onnx",
    "recognizer": "models/w600k_mbf.onnx"
  }
}
```

| Parameter | Value | Role |
|---|---:|---|
| `det_workers` | `2` | Parallel stateless YOLO worker sessions (keeps strict FIFO frame ordering; set to `1` for minimal RAM/latency). |
| `det_intra_threads` | `2` | ONNX Runtime intra-op threads per detector worker (`2 × 2 = 4` aligned to physical CPU cores). |
| `num_threads` | `0` | Auto-detect CPU thread count when `det_workers=1`. |
| `detection_frame_skip` | `2` | Run detector every 2nd frame using `cap.grab()` decode skipping in between. |
| `det_input_size` | `640` | Detector letterbox input size (`640px` preserves `32–45 px` distant faces). |
| `det_conf` / `min_face_px` | `0.5` / `32` | Minimum detection confidence and minimum face size in pixels. |
| `track_max_age_s` / `exit_grace_s` | `1.0` / `2.0` | Track timeout and exit grace period in video seconds. |
| `registration_min_quality` / `match_threshold` | `0.5` / `0.4` | Minimum registration quality and ArcFace cosine similarity match threshold. |

---

## Self-Hosting Options (Docker + Caddy or PaaS)

### Docker Compose + Caddy HTTPS (Production VM)

Deploy on an x86-64 Ubuntu 24.04 VM (recommended: 4 vCPU, 8 GB RAM, 50 GB disk):

1. Copy `.env.example` to `.env`, and set `DOMAIN`, `ACME_EMAIL`, and `DASHBOARD_USER`.
2. Generate a Caddy password hash:
   ```sh
   docker run --rm -it caddy:2 caddy hash-password
   ```
   Paste the hash into `DASHBOARD_PASSWORD_HASH` inside `.env`.
3. Launch behind HTTPS reverse proxy:
   ```sh
   docker compose config && docker compose up -d --build
   ```

### Managed PaaS (Railway / Render)

Deploy [Dockerfile](Dockerfile) directly with environment variables:
- `DASHBOARD_HOST=0.0.0.0` (container `$PORT` is picked up automatically)
- `DASHBOARD_USER` and `DASHBOARD_PASSWORD` to protect routes via HTTP Basic Auth (`/healthz` stays unauthenticated for health checks)
- Mount a persistent volume at `/data` with `DASHBOARD_OUT_DIR=/data/out` and `DASHBOARD_UPLOAD_DIR=/data/uploads`

---

## Repository Structure

```
run.py                  CLI pipeline entrypoint, signal handling, metrics.json
eval.py                 Benchmark harness (--baseline, --repeat, --kill-after)
dashboard.py            Web UI backend, Basic Auth, /healthz, job runner
dashboard/              Frontend UI (index.html, app.js, styles.css)
vcount/source.py        Video file (cap.grab skipping) and RTSP LiveSource reader
vcount/models.py        ONNX Runtime CPU thread tuning and session builder
vcount/detector.py      YOLOv8n-face Detector & parallel DetectorPool
vcount/align.py         Fast pre_quality gate & Umeyama 5-point alignment
vcount/recognition.py   ArcFace embedder and bounded gallery
vcount/tracker.py       Vectorized IoU tracker
vcount/visits.py        Visitor entry/exit state machine
vcount/pipeline.py      FIFO parallel detector pipeline, smart-mirror, embed cache
vcount/store.py         Crash-safe SQLite WAL store, atomic crops, events.jsonl/log
sample_output/          Clean pre-generated sample output snapshot (record_20250620_184807.mp4)
models/                 Original unmodified ONNX weights
tests/                  Dashboard unit tests
```

---

## Demo Verification Workflow

```bash
# 1. Run optimized pipeline and generate outputs
python run.py --source "..\Video Datasets\record_20250620_184807.mp4" --config config.json --out out/

# 2. Verify speedup & exact parity vs original baseline
python eval.py --source "..\Video Datasets\record_20250620_190324.mp4" --config config.json --out out/ --baseline baseline.json

# 3. Verify crash recovery & long-run memory stability
python eval.py --source "..\Video Datasets\record_20250620_184807.mp4" --config config.json --out out/ --kill-after 5
python eval.py --source "..\Video Datasets\record_20250620_184807.mp4" --config config.json --out out/ --repeat 3
```

---

## Known Assumptions & Model Licenses

- Faces smaller than `min_face_px` (`32 px`) are ignored, and consecutive detections across `detection_frame_skip` (`2` frames) must overlap by `iou >= 0.3`.
- Unused full-frame `Store.save_frame()` PNG saves (`294–743 ms` per event) were disabled; face crops and schema outputs remain identical.
- **`w600k_mbf.onnx` (InsightFace `buffalo_s`):** available for **non-commercial research purposes only** — https://github.com/deepinsight/insightface#license.
- **`yolov8n-face.onnx`:** YOLOv8n-face by derronqi (GPL-3.0, Ultralytics YOLOv8 AGPL-3.0); ONNX export from https://github.com/hpc203/yolov8-face-landmarks-opencv-dnn.

This project is a part of a hackathon run by https://katomaran.com
