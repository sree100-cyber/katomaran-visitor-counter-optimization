import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

from dashboard import DashboardApplication, make_handler


class _MemorySocket:
    def __init__(self, raw_request):
        self._in = io.BytesIO(raw_request)
        self._out = io.BytesIO()

    def makefile(self, mode, *_args, **_kwargs):
        return self._in if "r" in mode else self._out

    def sendall(self, data):
        self._out.write(data)

    def raw_response(self):
        return self._out.getvalue()


def _dispatch(handler_cls, raw_request):
    sock = _MemorySocket(raw_request)
    handler_cls(sock, ("127.0.0.1", 12345), None)
    head, _, body = sock.raw_response().partition(b"\r\n\r\n")
    lines = head.decode("iso-8859-1").split("\r\n")
    status = int(lines[0].split(" ", 2)[1])
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status, headers, body


class DashboardResultsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.out = self.root / "out"
        self.uploads = self.root / "uploads"
        self.run_dir = self.out / "run-a"
        self.run_dir.mkdir(parents=True)
        (self.run_dir / "logs" / "entries").mkdir(parents=True)
        (self.run_dir / "logs" / "exits").mkdir(parents=True)
        events = [
            {"face_id": 1, "event": "entry", "video_time_s": 1.0, "bbox": [1, 2, 30, 40], "crop": "logs/entries/1.jpg"},
            {"face_id": 1, "event": "exit", "video_time_s": 4.0, "bbox": [2, 3, 31, 41], "crop": "logs/exits/1.jpg"},
            {"face_id": 2, "event": "entry", "video_time_s": 5.0, "bbox": [4, 5, 33, 43], "crop": "logs/entries/2.jpg"},
        ]
        self.events = events
        self.events_path = self.run_dir / "events.jsonl"
        self.events_path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        (self.run_dir / "metrics.json").write_text(json.dumps({
            "frames_read": 100,
            "frames_processed": 100,
            "wall_s": 5.0,
            "fps": 20.0,
            "latency_ms_p50": 45.0,
            "latency_ms_p95": 90.0,
            "peak_ram_mb": 321.5,
        }), encoding="utf-8")
        (self.run_dir / "dashboard.json").write_text(json.dumps({
            "video_name": "sample.mp4",
            "upload_file": "sample.mp4",
        }), encoding="utf-8")
        self.uploads.mkdir()
        (self.uploads / "sample.mp4").write_bytes(b"video")
        self.app = DashboardApplication(self.root, self.out, self.uploads)

    def tearDown(self):
        self.temp.cleanup()

    def test_results_use_events_jsonl_and_metrics(self):
        result = self.app.results("run-a")

        self.assertEqual(result["summary"], {
            "visitors": 2,
            "entries": 2,
            "exits": 1,
            "occupancy": 1,
            "events": 3,
        })
        self.assertEqual(result["metrics"]["peak_ram_mb"], 321.5)
        self.assertEqual(result["visitors"][0]["entry"]["crop"], "logs/entries/1.jpg")
        self.assertEqual(result["visitors"][0]["exit"]["crop"], "logs/exits/1.jpg")
        self.assertEqual(result["source_url"], "/api/source/run-a")
        self.assertEqual(result["detections"][0]["bbox"], [1, 2, 30, 40])
        self.assertEqual(json.loads(self.events_path.read_text(encoding="utf-8").splitlines()[0]), self.events[0])

    def test_event_history_paginates_newest_first(self):
        result = self.app.results("run-a", offset=1, limit=1)

        self.assertEqual(result["events"][0]["video_time_s"], 4.0)
        self.assertEqual(result["events"][0]["crop_url"], "/api/files/run-a/logs/exits/1.jpg")
        self.assertEqual(result["event_offset"], 1)

    def test_rejects_output_path_traversal(self):
        with self.assertRaises(FileNotFoundError):
            self.app.file_path("run-a", "../outside.txt")

    def test_invalid_jsonl_is_reported(self):
        self.events_path.write_text("{broken json\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "line 1"):
            self.app.results("run-a")

    def test_optional_basic_auth_and_healthz(self):
        protected = make_handler(self.app, auth_user="judge", auth_password="secret")

        status, headers, body = _dispatch(protected, b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"status": "ok"})
        self.assertEqual(headers.get("x-frame-options"), "DENY")
        self.assertEqual(headers.get("x-content-type-options"), "nosniff")

        status, headers, body = _dispatch(protected, b"HEAD /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n")
        self.assertEqual(status, 200)
        self.assertEqual(body, b"")

        for req in (
            b"GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n",
            b"POST /api/process HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n",
        ):
            status, headers, _ = _dispatch(protected, req)
            self.assertEqual(status, 401)
            self.assertIn("Basic", headers.get("www-authenticate", ""))

        token = base64.b64encode(b"judge:secret").decode("ascii")
        status, _, body = _dispatch(
            protected,
            f"GET /api/status HTTP/1.1\r\nHost: localhost\r\nAuthorization: Basic {token}\r\n\r\n".encode("ascii"),
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["runs"][0]["run_id"], "run-a")

        unprotected = make_handler(self.app)
        status, _, body = _dispatch(unprotected, b"GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["runs"][0]["run_id"], "run-a")


if __name__ == "__main__":
    unittest.main()
