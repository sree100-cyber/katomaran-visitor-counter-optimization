"""Local web dashboard for the visitor-counter pipeline."""
import argparse
import base64
import hmac
import json
import mimetypes
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import defaultdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

import psutil


ROOT = Path(__file__).resolve().parent
WEB_ROOT = ROOT / "dashboard"
OUT_ROOT = ROOT / "out"
UPLOAD_ROOT = ROOT / "uploads"
ALLOWED_EXTENSIONS = {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024
EVENT_FIELDS = {"face_id", "event", "video_time_s", "bbox", "crop"}
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


def _within(path, parent):
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _run_directories(out_root):
    if not out_root.is_dir():
        return []
    directories = [out_root]
    directories.extend(path for path in out_root.iterdir() if path.is_dir())
    return [path for path in directories if (path / "events.jsonl").is_file()]


def _read_events(run_dir):
    path = run_dir / "events.jsonl"
    if not path.exists():
        return []
    events = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in events.jsonl at line {line_number}: {error}") from error
        if not isinstance(event, dict) or not EVENT_FIELDS.issubset(event):
            raise ValueError(f"Invalid event schema in events.jsonl at line {line_number}")
        if event["event"] not in ("entry", "exit") or not isinstance(event["bbox"], list) or len(event["bbox"]) != 4:
            raise ValueError(f"Invalid event values in events.jsonl at line {line_number}")
        events.append(event)
    return events


class DashboardApplication:
    def __init__(self, root=ROOT, out_root=None, upload_root=None):
        self.root = Path(root).resolve()
        self.out_root = Path(out_root or self.root / "out").resolve()
        self.upload_root = Path(upload_root or self.root / "uploads").resolve()
        self.lock = threading.RLock()
        self.state = {
            "status": "idle",
            "run_id": None,
            "error": None,
            "message": "Ready to process a video.",
            "log": [],
            "started_at": None,
            "peak_ram_mb": 0.0,
        }

    def list_runs(self):
        runs = []
        for directory in _run_directories(self.out_root):
            run_id = "latest" if directory == self.out_root else directory.name
            try:
                events = _read_events(directory)
                stat_path = directory / "metrics.json"
                if not stat_path.exists():
                    stat_path = directory / "events.jsonl"
                event_stat = (directory / "events.jsonl").stat()
                metric_path = directory / "metrics.json"
                metric_revision = metric_path.stat().st_mtime_ns if metric_path.exists() else 0
                metadata = self._metadata(directory)
                runs.append({
                    "run_id": run_id,
                    "label": metadata.get("video_name") or ("Existing run" if directory == self.out_root else directory.name),
                    "event_count": len(events),
                    "modified": stat_path.stat().st_mtime,
                    "revision": f"{event_stat.st_size}:{event_stat.st_mtime_ns}:{metric_revision}",
                })
            except (OSError, ValueError):
                continue
        return sorted(runs, key=lambda run: run["modified"], reverse=True)

    @staticmethod
    def _metadata(run_dir):
        path = run_dir / "dashboard.json"
        if not path.exists():
            return {}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}

    def _resolve_run(self, run_id):
        if run_id == "latest":
            directory = self.out_root
        elif RUN_ID_PATTERN.fullmatch(run_id or ""):
            directory = self.out_root / run_id
        else:
            raise ValueError("Invalid run ID.")
        if not _within(directory, self.out_root) or not directory.is_dir():
            raise FileNotFoundError("Run results were not found.")
        return directory

    def results(self, run_id, offset=0, limit=25):
        directory = self._resolve_run(run_id)
        events = _read_events(directory)
        metrics_path = directory / "metrics.json"
        metrics = {}
        if metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if not isinstance(metrics, dict):
                raise ValueError("metrics.json must contain a JSON object.")

        visitor_events = defaultdict(lambda: {"entries": [], "exits": []})
        occupancy = set()
        for event in events:
            event_type = event["event"]
            face_id = event["face_id"]
            if not isinstance(face_id, int):
                raise ValueError("events.jsonl contains a non-integer face_id.")
            visitor_events[face_id]["entries" if event_type == "entry" else "exits"].append(event)
            if event_type == "entry":
                occupancy.add(face_id)
            else:
                occupancy.discard(face_id)

        visitor_cards = []
        for face_id, grouped in visitor_events.items():
            latest = (grouped["entries"] + grouped["exits"])
            latest.sort(key=lambda event: float(event["video_time_s"]))
            visitor_cards.append({
                "face_id": face_id,
                "entry_count": len(grouped["entries"]),
                "exit_count": len(grouped["exits"]),
                "last_event": latest[-1] if latest else None,
                "entry": grouped["entries"][-1] if grouped["entries"] else None,
                "exit": grouped["exits"][-1] if grouped["exits"] else None,
            })
        visitor_cards.sort(key=lambda visitor: visitor["face_id"])

        page = list(reversed(events))[offset:offset + limit]
        for event in page:
            event["crop_url"] = self._crop_url(run_id, event["crop"])
        for visitor in visitor_cards:
            for key in ("entry", "exit", "last_event"):
                event = visitor[key]
                if event is not None:
                    event["crop_url"] = self._crop_url(run_id, event["crop"])

        metadata = self._metadata(directory)
        source_url = None
        upload_name = metadata.get("upload_file")
        if isinstance(upload_name, str):
            upload_path = self.upload_root / upload_name
            if _within(upload_path, self.upload_root) and upload_path.is_file():
                source_url = f"/api/source/{quote(run_id, safe='')}"

        return {
            "run_id": run_id,
            "output_dir": str(directory),
            "video_name": metadata.get("video_name"),
            "source_url": source_url,
            "summary": {
                "visitors": len(visitor_events),
                "entries": sum(event["event"] == "entry" for event in events),
                "exits": sum(event["event"] == "exit" for event in events),
                "occupancy": len(occupancy),
                "events": len(events),
            },
            "metrics": metrics,
            "events": page,
            "detections": [
                {
                    "face_id": event["face_id"],
                    "event": event["event"],
                    "video_time_s": event["video_time_s"],
                    "bbox": event["bbox"],
                }
                for event in events
            ],
            "event_offset": offset,
            "event_limit": limit,
            "visitors": visitor_cards,
        }

    def _crop_url(self, run_id, crop):
        parts = Path(str(crop)).parts
        if Path(str(crop)).is_absolute() or ".." in parts:
            raise ValueError("Unsafe crop path in events.jsonl.")
        quoted_path = "/".join(quote(part, safe="") for part in parts)
        return f"/api/files/{quote(run_id, safe='')}/{quoted_path}"

    def file_path(self, run_id, relative_path):
        run_dir = self._resolve_run(run_id)
        path = (run_dir / relative_path).resolve()
        if not _within(path, run_dir) or not path.is_file():
            raise FileNotFoundError("Output file was not found.")
        return path

    def source_path(self, run_id):
        run_dir = self._resolve_run(run_id)
        upload_name = self._metadata(run_dir).get("upload_file")
        if not isinstance(upload_name, str):
            raise FileNotFoundError("This run has no uploaded source video.")
        path = (self.upload_root / upload_name).resolve()
        if not _within(path, self.upload_root) or not path.is_file():
            raise FileNotFoundError("The uploaded source video is no longer available.")
        return path

    def status(self):
        with self.lock:
            result = dict(self.state)
            if result["started_at"] is not None and result["status"] == "processing":
                result["elapsed_s"] = round(time.time() - result["started_at"], 1)
            if result["run_id"]:
                directory = self.out_root / result["run_id"]
                revision = []
                for name in ("events.jsonl", "metrics.json"):
                    try:
                        stat = (directory / name).stat()
                        revision.extend((stat.st_size, stat.st_mtime_ns))
                    except OSError:
                        revision.extend((0, 0))
                result["result_revision"] = ":".join(str(value) for value in revision)
            result["runs"] = self.list_runs()
            return result

    def start_job(self, temp_path, filename):
        with self.lock:
            if self.state["status"] in ("uploading", "processing"):
                raise RuntimeError("A video is already being processed.")

            run_id = "dashboard-" + datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
            output_dir = self.out_root / run_id
            upload_name = f"{run_id}{Path(filename).suffix.lower()}"
            upload_path = self.upload_root / upload_name
            self.upload_root.mkdir(parents=True, exist_ok=True)
            self.out_root.mkdir(parents=True, exist_ok=True)
            os.replace(temp_path, upload_path)
            output_dir.mkdir(parents=True)
            (output_dir / "dashboard.json").write_text(json.dumps({
                "video_name": filename,
                "upload_file": upload_name,
            }, indent=2), encoding="utf-8")
            self.state = {
                "status": "processing",
                "run_id": run_id,
                "error": None,
                "message": f"Processing {filename}",
                "log": [],
                "started_at": time.time(),
                "peak_ram_mb": 0.0,
            }
            venv_python = self.root / (".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python")
            self.python_executable = str(venv_python) if venv_python.is_file() else sys.executable
            thread = threading.Thread(
                target=self._run_pipeline,
                args=(run_id, upload_path, output_dir),
                daemon=True,
                name=f"visitor-counter-{run_id}",
            )
            thread.start()
            return run_id

    def _append_log(self, line):
        with self.lock:
            self.state["log"] = (self.state["log"] + [line.rstrip()])[-80:]

    def _run_pipeline(self, run_id, upload_path, output_dir):
        command = [
            self.python_executable,
            str(self.root / "run.py"),
            "--source", str(upload_path),
            "--config", str(self.root / "config.json"),
            "--out", str(output_dir),
        ]
        process = None
        reader = None
        try:
            process = subprocess.Popen(
                command,
                cwd=self.root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )

            def read_output():
                for line in process.stdout:
                    self._append_log(line)

            reader = threading.Thread(target=read_output, daemon=True)
            reader.start()
            monitored = psutil.Process(process.pid)
            peak_ram = 0.0
            while process.poll() is None:
                total_rss = 0
                try:
                    for child in [monitored] + monitored.children(recursive=True):
                        try:
                            total_rss += child.memory_info().rss
                        except psutil.Error:
                            continue
                except psutil.Error:
                    pass
                peak_ram = max(peak_ram, total_rss / (1024 * 1024))
                with self.lock:
                    if self.state["run_id"] == run_id:
                        self.state["peak_ram_mb"] = round(peak_ram, 1)
                time.sleep(0.2)

            return_code = process.wait()
            if reader is not None:
                reader.join(timeout=3)
            if return_code != 0:
                raise RuntimeError(f"run.py exited with code {return_code}.")

            metrics_path = output_dir / "metrics.json"
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            metrics["peak_ram_mb"] = round(peak_ram, 1)
            temporary_metrics = metrics_path.with_name("metrics.json.dashboard.tmp")
            temporary_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            os.replace(temporary_metrics, metrics_path)
            with self.lock:
                if self.state["run_id"] == run_id:
                    self.state["status"] = "complete"
                    self.state["message"] = "Video processing complete."
                    self.state["error"] = None
        except Exception as error:
            if process is not None and process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
            if reader is not None:
                reader.join(timeout=3)
            with self.lock:
                if self.state["run_id"] == run_id:
                    self.state["status"] = "error"
                    self.state["message"] = "Video processing failed."
                    self.state["error"] = str(error)


def _is_authorized(header_value, expected_user, expected_password):
    """Verify an HTTP Basic Authorization header using constant-time comparison."""
    if not header_value or not header_value.startswith("Basic "):
        return False
    try:
        decoded = base64.b64decode(header_value[6:].strip(), validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return False
    if ":" not in decoded:
        return False
    user, password = decoded.split(":", 1)
    return hmac.compare_digest(user, expected_user) and hmac.compare_digest(password, expected_password)


def make_handler(application, auth_user="", auth_password=""):
    class DashboardHandler(BaseHTTPRequestHandler):
        server_version = "VisitorCounterDashboard/1.0"

        def log_message(self, fmt, *args):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        def send_security_headers(self):
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")

        def _require_auth(self):
            if not auth_password:
                return True
            if _is_authorized(self.headers.get("Authorization", ""), auth_user or "admin", auth_password):
                return True
            body = json.dumps({"error": "Authentication required."}).encode("utf-8")
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="Katomaran Visitor Counter", charset="UTF-8"')
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_security_headers()
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
            return False

        def send_json(self, payload, status=200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_security_headers()
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def send_file(self, path):
            size = path.stat().st_size
            start, end = 0, size - 1
            status = 200
            byte_range = self.headers.get("Range")
            if byte_range:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", byte_range.strip())
                if not match:
                    self.send_error(416, "Invalid byte range")
                    return
                left, right = match.groups()
                if left:
                    start = int(left)
                    end = min(int(right), size - 1) if right else size - 1
                elif right:
                    start = max(0, size - int(right))
                if start >= size or end < start:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = 206
            length = max(0, end - start + 1)
            self.send_response(status)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self.send_security_headers()
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if self.command == "HEAD":
                return
            with path.open("rb") as stream:
                stream.seek(start)
                remaining = length
                while remaining:
                    chunk = stream.read(min(64 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def do_HEAD(self):
            path_only = urlsplit(self.path).path
            if path_only == "/healthz":
                self.send_json({"status": "ok"})
                return
            if not self._require_auth():
                return
            if path_only == "/":
                self.send_file(WEB_ROOT / "index.html")
                return
            self.send_error(404)

        def do_GET(self):
            parsed = urlsplit(self.path)
            if parsed.path == "/healthz":
                self.send_json({"status": "ok"})
                return
            if not self._require_auth():
                return
            parts = [unquote(part) for part in parsed.path.split("/") if part]
            try:
                if parsed.path == "/":
                    self.send_file(WEB_ROOT / "index.html")
                elif parsed.path.startswith("/assets/") and len(parts) == 2:
                    path = (WEB_ROOT / parts[1]).resolve()
                    if not _within(path, WEB_ROOT) or not path.is_file():
                        raise FileNotFoundError
                    self.send_file(path)
                elif parsed.path == "/api/status":
                    self.send_json(application.status())
                elif parsed.path == "/api/runs":
                    self.send_json({"runs": application.list_runs()})
                elif len(parts) == 3 and parts[:2] == ["api", "results"]:
                    query = parse_qs(parsed.query)
                    offset = max(0, int(query.get("offset", ["0"])[0]))
                    limit = min(200, max(1, int(query.get("limit", ["25"])[0])))
                    self.send_json(application.results(parts[2], offset, limit))
                elif len(parts) >= 4 and parts[:2] == ["api", "files"]:
                    self.send_file(application.file_path(parts[2], "/".join(parts[3:])))
                elif len(parts) == 3 and parts[:2] == ["api", "source"]:
                    self.send_file(application.source_path(parts[2]))
                else:
                    self.send_error(404)
            except FileNotFoundError as error:
                self.send_json({"error": str(error) or "Not found."}, 404)
            except (ValueError, json.JSONDecodeError) as error:
                self.send_json({"error": str(error)}, 400)
            except (OSError, sqlite3.Error) as error:
                self.send_json({"error": str(error)}, 500)

        def do_POST(self):
            if not self._require_auth():
                return
            if urlsplit(self.path).path != "/api/process":
                self.send_error(404)
                return
            temp_path = None
            try:
                filename = unquote(self.headers.get("X-File-Name", "")).replace("\\", "/").split("/")[-1]
                extension = Path(filename).suffix.lower()
                if not filename or extension not in ALLOWED_EXTENSIONS:
                    self.send_json({"error": "Choose a supported video file (MP4, MOV, AVI, MKV, WEBM, or M4V)."}, 400)
                    return
                try:
                    content_length = int(self.headers.get("Content-Length", ""))
                except ValueError:
                    self.send_json({"error": "A valid Content-Length header is required."}, 411)
                    return
                if content_length <= 0 or content_length > MAX_UPLOAD_BYTES:
                    self.send_json({"error": "Video must be between 1 byte and 2 GB."}, 413)
                    return

                application.upload_root.mkdir(parents=True, exist_ok=True)
                temp_path = application.upload_root / f".upload-{uuid.uuid4().hex}.tmp"
                remaining = content_length
                with temp_path.open("wb") as stream:
                    while remaining:
                        chunk = self.rfile.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise ValueError("Upload ended before all video bytes were received.")
                        stream.write(chunk)
                        remaining -= len(chunk)
                run_id = application.start_job(temp_path, filename)
                temp_path = None
                self.send_json({"run_id": run_id, "status": "processing"}, 202)
            except RuntimeError as error:
                self.send_json({"error": str(error)}, 409)
            except (OSError, ValueError) as error:
                self.send_json({"error": str(error)}, 400)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)

    return DashboardHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host",
        default=os.environ.get("DASHBOARD_HOST", "127.0.0.1"),
        help="bind address (defaults to localhost)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("DASHBOARD_PORT") or os.environ.get("PORT") or "8000"),
    )
    parser.add_argument(
        "--auth-user",
        default=os.environ.get("DASHBOARD_USER", "admin"),
        help="optional HTTP Basic Auth username when DASHBOARD_PASSWORD is set",
    )
    parser.add_argument(
        "--auth-password",
        default=os.environ.get("DASHBOARD_PASSWORD", ""),
        help="optional HTTP Basic Auth password (recommended for non-Caddy public exposure)",
    )
    args = parser.parse_args()

    out_root = os.environ.get("DASHBOARD_OUT_DIR")
    upload_root = os.environ.get("DASHBOARD_UPLOAD_DIR")
    application = DashboardApplication(out_root=out_root, upload_root=upload_root)
    server = ThreadingHTTPServer(
        (args.host, args.port),
        make_handler(application, auth_user=args.auth_user, auth_password=args.auth_password),
    )
    print(f"Visitor Counter dashboard: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
