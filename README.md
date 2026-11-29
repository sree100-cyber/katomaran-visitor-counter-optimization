# Visitor Counter

Counts unique visitors in a video file or a live RTSP stream by their faces, and logs when each one enters and leaves.

Each frame goes through: face detection (YOLOv8n-face, with 5 landmarks) → IoU tracking → ArcFace embedding (InsightFace `w600k_mbf`) → matching against known faces, or registering a new one → entry and exit events. Everything runs on the CPU with ONNX Runtime and OpenCV.

## System Architecture

```
Video/RTSP Source (cap.grab skip optimization / LiveSource latest-frame reader)
   │
   ▼  Prefetcher (depth = 2) + DetectorPool (2 parallel YOLO workers × 2 ORT intra threads)
Pipeline.process(frame, video_time_s, prefetched_dets)  [strict FIFO frame order]
   ├── YOLOv8n-face Forward + Conditional Smart-Mirror Fallback (INTER_AREA @ 640px)
   ├── IoU Tracker (np.where vectorized association, track lifetime in video seconds)
   ├── Quality Gate & Alignment (fast pre_quality check → Umeyama 5-pt warpAffine → sharpness check)
   ├── ArcFace Embedder & Gallery (confident-track embed caching with proximity guard, bounded gallery)
   └── Visit State Machine (entry on registration/recognition, exit after exit_grace_s)
   │
   ▼
Store (atomic crop write → events.log → SQLite WAL commit → fsync events.jsonl + crash reconciliation)
```

## Requirements & Test Environment

Tested on a CPU-only laptop without a GPU:
- **CPU:** Intel(R) Core(TM) i5-8365U CPU @ 1.60GHz (4 physical cores, 8 logical cores)
- **RAM:** 15.75 GB (~16 GB)
- **OS:** Windows 10/11 (`Windows-10-10.0.26300-SP0`)
- **Python:** 3.11 or 3.12 (tested on Python 3.11.15)
- **Dependencies:** `numpy==2.3.5`, `onnx==1.23.2`, `onnxruntime==1.31.1`, `opencv-python-headless==4.14.0.94`, `psutil==7.2.2`, `pytest==9.1.1`

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py    # downloads into models/ and checks sha256
```

## Dataset Setup

Open https://drive.google.com/drive/folders/1ItGjsE9Txn2nJzQ8VAMUNOMkwaDMzCw8 and download the 23 videos in its **Video Datasets** folder (22 `record_20250620_*.mp4` 2688×1520@25fps recordings and `video_sample1.mp4` 3840×2160@29.97fps) into `data/` (or another local folder). Video files are git-ignored.

## Models

Original model weights are preserved unchanged (no weight replacement or external model substitution):
- `models/yolov8n-face.onnx`: YOLOv8n-face by derronqi (GPL-3.0), exported with dynamic height/width via `scripts/download_models.py` (SHA-256 verified on download).
- `models/w600k_mbf.onnx`: ArcFace MobileFaceNet from InsightFace `buffalo_s` (SHA-256 `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f`, non-commercial research license).

## Run

```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

`--source` takes a video file or an `rtsp://` URL; `--out` is the output directory.

- A file is processed to the end, then the program exits with code 0.
- A live stream runs until Ctrl+C or SIGTERM.
- If a live stream drops, it is reconnected.
- Ctrl+C or SIGTERM stops cleanly at any time: pending events are written and `metrics.json` is saved.
- Running again into an existing output directory continues it: known faces are loaded from `visitors.db`, so a returning visitor keeps their `face_id`.

Speed figures for each run (FPS and per-frame latency) are written to `out/metrics.json`, described below.

## Local Dashboard

Start the dashboard from the project directory with the project's virtual environment activated:

```powershell
python dashboard.py
```

Open `http://127.0.0.1:8000`. The dashboard runs locally, accepts MP4, MOV, AVI, MKV, WEBM, and M4V uploads up to 2 GB, and starts the unchanged `run.py` pipeline with the existing `config.json`. Each upload gets its own folder under `out/dashboard-<run-id>/`; uploaded source videos are kept in the ignored `uploads/` folder so they can be previewed alongside the results.

The overview reads visitor counts, occupancy, event history, and crop paths from the run's `events.jsonl`, and performance values from `metrics.json`. The dashboard samples peak resident memory while the pipeline runs and adds `peak_ram_mb` to that run's metrics file. Video overlays show the bounding boxes and visitor IDs recorded at entry and exit events; the pipeline does not export continuous per-frame detections. Earlier output folders can be selected from the run picker.

The event JSONL format, SQLite schema, detector/tracker/recognition logic, and `config.json` are unchanged. Stop the local server with Ctrl+C.

## Public Deployment (Docker + Caddy)

For a public deployment, use an Ubuntu 24.04 x86-64 VM with Docker Compose, a domain name, and a persistent disk. A starting size of 4 vCPU, 8 GB RAM, and 50 GB disk gives the CPU pipeline room to process video while retaining uploads and results. The dashboard handles face crops and source videos, so keep it behind HTTPS and authentication; do not publish port 8000 directly.

1. Install Docker Engine and the Compose plugin on the VM. Point the domain's DNS A record to the VM and allow inbound TCP ports 80/443 (plus SSH restricted to your IP) in the cloud firewall.
2. Copy or clone this project onto the VM. Copy `.env.example` to `.env`, then set `DOMAIN`, `ACME_EMAIL`, and a unique `DASHBOARD_USER`.
3. Generate a password hash. Caddy reads the password without echoing it when attached to a terminal:
   ```sh
   docker run --rm -it caddy:2 caddy hash-password
   ```
   Paste the resulting hash into `DASHBOARD_PASSWORD_HASH` in `.env`. Keep `.env` private; it is ignored by Git.
4. Start and check the deployment:
   ```sh
   docker compose config
   docker compose up -d --build
   docker compose ps
   docker compose logs -f app caddy
   ```
   Once DNS resolves and ports 80/443 are reachable, Caddy obtains and renews the HTTPS certificate. Sign in with the configured dashboard username and password at `https://<DOMAIN>`.

The image includes the repository-pinned ONNX model weights (`models/`) and installs the pinned Python dependencies (`scripts/download_models.py` stays available as a SHA-256 presence check). Docker named volumes retain `out/`, uploaded videos, and Caddy certificates across container updates. Back up the `visitor_output` and `visitor_uploads` volumes; `docker compose down` preserves them, while `docker compose down -v` deletes them. `DASHBOARD_HOST`, `DASHBOARD_PORT` (and `PORT`), `DASHBOARD_OUT_DIR`, and `DASHBOARD_UPLOAD_DIR` are configurable for container/PaaS use; the normal local default remains `127.0.0.1:8000`.

### Live Public Demo (Railway)

- **Dashboard URL:** https://dashboard-production-aa21b723.up.railway.app/#event-history
- **Health endpoint:** https://dashboard-production-aa21b723.up.railway.app/healthz (`200 OK`, unauthenticated)
- **Evaluator credentials (HTTP Basic Auth):** username `judge`, password `katomaran2026`
- **Pre-loaded sample run:** `record_20250620_184807.mp4` (`1502` frames processed in `39.8 s` at `37.74 fps` CPU, `9` unique visitors, `18` entry/exit events, `345.3 MB` peak RAM). The deployment is intended solely for non-commercial hackathon demonstration and evaluation per the model licenses below.

### Managed Container PaaS (e.g. Railway / Render) or Authenticated Tunnel

If deploying [Dockerfile](Dockerfile) directly on a managed platform without Caddy (`compose.yaml`):
1. Provide a persistent volume (for example mounted at `/data`) and set `DASHBOARD_OUT_DIR=/data/out` and `DASHBOARD_UPLOAD_DIR=/data/uploads`.
2. Set `DASHBOARD_USER` and `DASHBOARD_PASSWORD` so built-in HTTP Basic Auth protects all routes while `/healthz` stays open for platform health checks (`$PORT` is respected automatically).
3. Allocate at least **4 vCPU / 4–8 GB RAM** for smooth high-resolution CPU inference. Note that Cloudflare Quick Tunnels (`cloudflared tunnel --url http://127.0.0.1:8000`, recommended only alongside `--auth-password`) enforce a 100 MB per-upload proxy limit on free tiers.

## Scorecard (`eval.py`)

```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

`eval.py` deletes earlier results in `--out`, runs `run.py` on the video as a separate process, measures it from outside, and prints the scorecard (also saved as `out/scorecard.json`):

| Row | What it reports |
| --- | --- |
| Speed | Frames per second, as a multiple of real time, and the first and last tenth of the run (a pipeline that slows down as it runs shows here). With `--baseline`, the speedup over the baseline. |
| Latency | Per frame, from read to processed: typical (p50), p95 and worst case. |
| CPU | CPU-seconds used, and the average number of cores busy. |
| Memory | Peak resident memory, and growth from early in the run to the end. |
| Output check | Every entry has an exit, and every event has its face crop (present and decodable), its database row and its `events.log` line. With `--baseline`, whether the events still match the baseline's. |

Options:

- `--save-baseline baseline.json` saves this scorecard and its events. Run it once on the unmodified code, then compare every later run with `--baseline baseline.json`: it shows the speedup and whether your changes altered the output.
- `--repeat N` plays the video N times back to back in one run, to see a longer run (needs `ffmpeg` on `PATH`).
- `--kill-after S` waits S seconds, then kills the run without warning the moment it next writes to its database, reruns into the same `--out` to the end, then checks the output: a crash must not leave broken or inconsistent output.

For example, to verify speedup against the saved baseline scorecards in this repository:

```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --baseline baseline.json
```

See [RESULTS.md](RESULTS.md) for the `1x4` vs `2x2` vs `3x2` vs `4x1` benchmark study and full baseline vs. final scorecards (`3.69x–5.12x` speedup, `95.9%–97.3%` lower p50 latency, `56.9%–65.3%` peak RAM reduction, 100% exact baseline event parity).

## Configuration (`config.json`)

Final frozen `config.json`:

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

| Key | Meaning |
| --- | --- |
| `detection_frame_skip` | Run detection on every N-th frame (1 = every frame; `2` balances speed without dropping fast visitors). |
| `det_input_size` | Detector input size in pixels; a multiple of 32 (`640` preserves `32–45 px` distant faces). |
| `det_conf` | Minimum detector confidence (`0.5`). |
| `min_face_px` | Faces whose shorter side is smaller than this are ignored (`32`). |
| `track_max_age_s` | Seconds a track is kept without a matching detection (`1.0`). |
| `match_threshold` | Cosine similarity at or above which a face matches a known visitor (`0.4`). |
| `registration_min_quality` | Crop quality threshold (`0.5`, lowest of detector score, face size, sharpness and frontalness). |
| `exit_grace_s` | Grace period for exits, in seconds (`2.0`). |
| `num_threads` | CPU thread base (`0` = auto-detect logical/physical core counts). |
| `det_workers` | Parallel stateless YOLO detector sessions (`2` yields fastest overall throughput on 4 physical cores while preserving strict FIFO ordering; set to `1` for lowest RAM/latency). |
| `det_intra_threads` | ONNX Runtime `intra_op_num_threads` per detector worker (`2` for `2x2` alignment on 4 physical cores). |
| `models` | Paths to the detector and recogniser ONNX files, relative to `config.json`. |

## Output (`--out` directory)

```
events.jsonl            one JSON object per event
events.log              human-readable log: tracking, embedding, recognition, registration, entry, exit
visitors.db             SQLite (WAL mode): faces and events
metrics.json            speed figures, written at shutdown
logs/entries/YYYY-MM-DD/<face_id>_entry_<video_time_s>.jpg
logs/exits/YYYY-MM-DD/<face_id>_exit_<video_time_s>.jpg
```

A clean pre-generated sample snapshot from `record_20250620_184807.mp4` (`9` visitors, `18` entry/exit events, `events.jsonl`, `events.log`, `visitors.db`, `metrics.json`, and all 18 face crops) is included in [sample_output/](sample_output/) so reviewers can inspect outputs immediately before running `run.py`.

`events.jsonl`:

```json
{"face_id": 7, "event": "entry", "video_time_s": 12.48, "bbox": [412, 188, 498, 290], "crop": "logs/entries/2026-12-01/7_entry_12.48.jpg"}
```

- `face_id`: the visitor's id, the same across visits and reruns into the same output directory.
- `event`: `entry` or `exit`. Each visit has one of each; visits still open when a live stream is stopped have no exit.
- `video_time_s`: seconds from the start of the source, from the stream's timestamps. An entry is stamped when the face is first seen, an exit when it was last seen.
- `bbox`: `[x1, y1, x2, y2]` in source-frame pixels.
- `crop`: the saved face image, relative to the output directory.

`visitors.db`:

```sql
faces(face_id INTEGER PRIMARY KEY, created_video_s REAL, created_at TEXT, embedding BLOB)
events(id INTEGER PRIMARY KEY, face_id INTEGER, event TEXT, video_time_s REAL,
       x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER, crop TEXT, created_at TEXT)
```

Unique visitors: `SELECT COUNT(*) FROM faces`. Embeddings are 512 float32 values.

`metrics.json`:

```json
{"frames_read": 1502, "frames_processed": 1502, "wall_s": 81.73, "fps": 18.38, "latency_ms_p50": 367.0, "latency_ms_p95": 873.3}
```

Latency is per frame, from when the frame is read to when its processing finishes. `metrics.json` also has `latency_ms_max` (worst frame) and `fps_by_tenth` (throughput over each tenth of the run), which `eval.py` reads.

## Code

```
run.py                  command line, signals, metrics.json
eval.py                 the scorecard
vcount/source.py        video file (cap.grab skip) and live RTSP stream input
vcount/models.py        model loading and parallel/sequential CPU thread settings
vcount/detector.py      YOLOv8n-face detector and DetectorPool (session & buffer reuse)
vcount/align.py         face crops for the recogniser, and fast pre_quality / crop quality
vcount/recognition.py   ArcFace embeddings and bounded face gallery
vcount/tracker.py       IoU tracker
vcount/visits.py        entry and exit logic
vcount/pipeline.py      ordered parallel forward detection, smart-mirror, embed caching, prefetcher
vcount/store.py         crash-safe SQLite WAL store, atomic crops, events.jsonl, events.log
```

## Demo Workflow

1. **Run the pipeline on a busy test recording:**
   ```bash
   python run.py --source "..\Video Datasets\record_20250620_184807.mp4" --config config.json --out out/
   ```
2. **Inspect the generated outputs:**
   - Show `out/events.jsonl` (18 entry/exit records for 9 unique visitors matching exact schema).
   - Open face crops in `out/logs/entries/YYYY-MM-DD/` and `out/logs/exits/YYYY-MM-DD/`.
   - Query `out/visitors.db` (`SELECT COUNT(*) FROM faces;` and `SELECT face_id, event, video_time_s, crop FROM events;`).
   - Show `out/events.log` and `out/metrics.json`.
3. **Run the evaluation scorecard against baseline:**
   ```bash
   python eval.py --source "..\Video Datasets\record_20250620_190324.mp4" --config config.json --out out/ --baseline baseline.json
   ```
4. **Verify crash recovery & long-run memory stability (optional):**
   ```bash
   python eval.py --source "..\Video Datasets\record_20250620_184807.mp4" --config config.json --out out/ --kill-after 5
   python eval.py --source "..\Video Datasets\record_20250620_184807.mp4" --config config.json --out out/ --repeat 3
   ```

## Known Assumptions & Limitations

- Detection relies on faces larger than `min_face_px` (`32 px`) and assumes consecutive detections of a moving person within `detection_frame_skip` (`2` frames) maintain `iou >= 0.3`.
- Full-frame `Store.save_frame()` PNG snapshots were disabled because writing uncompressed full-frame PNGs costs `294–743 ms` per event and is not part of the evaluation schema.
- Real-time (>25 fps) processing on CPU-only hardware depends on single-thread convolution speed; on a 4-core laptop (`i5-8365U @ 1.60 GHz`), the `2x2` detector pool achieves `19.3–22.6 fps` (`3.7x–5.1x` faster than the `4.4–5.5 fps` baseline) without sacrificing accuracy on `32–45 px` faces.

## Model licences

- `w600k_mbf.onnx` (InsightFace `buffalo_s`): InsightFace's pretrained models are available for **non-commercial research purposes only**. See https://github.com/deepinsight/insightface#license.
- `yolov8n-face.onnx`: YOLOv8-face by derronqi (https://github.com/derronqi/yolov8-face), GPL-3.0, built on Ultralytics YOLOv8 (AGPL-3.0). The ONNX export comes from https://github.com/hpc203/yolov8-face-landmarks-opencv-dnn.

This project is a part of a hackathon run by https://katomaran.com
