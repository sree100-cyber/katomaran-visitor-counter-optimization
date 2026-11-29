"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""
import os

import cv2
import onnxruntime as ort
import psutil

from .detector import Detector, DetectorPool
from .recognition import Embedder


def set_threads(num_threads, det_workers=1, det_intra_threads=0):
    """Configure OpenCV threads and return (det_intra, rec_intra).

    When num_threads == 0 (auto) and det_workers == 1, OpenCV scales across logical cores for fast
    resizing while ONNX Runtime uses physical cores (avoids hyperthread contention on CPU convolutions).
    When det_workers > 1, OpenCV threads per resize call are scaled down to avoid oversubscribing cores.
    """
    logical = os.cpu_count() or 1
    physical = psutil.cpu_count(logical=False) or logical

    if num_threads > 0:
        cv_threads = num_threads
        rec_intra = num_threads
        det_intra = det_intra_threads if det_intra_threads > 0 else max(1, num_threads // max(1, det_workers))
    else:
        if det_workers <= 1:
            cv_threads = logical
            det_intra = det_intra_threads if det_intra_threads > 0 else physical
        else:
            cv_threads = max(2, logical // det_workers)
            det_intra = det_intra_threads if det_intra_threads > 0 else max(1, physical // det_workers)
        rec_intra = physical

    cv2.setNumThreads(cv_threads)
    return det_intra, rec_intra


def _session(path, num_threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_models(cfg):
    det_workers = max(1, int(cfg.get("det_workers", 1)))
    det_intra_cfg = int(cfg.get("det_intra_threads", 0))
    det_intra, rec_intra = set_threads(cfg["num_threads"], det_workers=det_workers, det_intra_threads=det_intra_cfg)

    if det_workers == 1:
        det_session = _session(cfg["models"]["detector"], det_intra)
        detector = Detector(cfg["models"]["detector"], cfg["det_input_size"], cfg["det_conf"], session=det_session)
    else:
        detectors = [
            Detector(
                cfg["models"]["detector"],
                cfg["det_input_size"],
                cfg["det_conf"],
                session=_session(cfg["models"]["detector"], det_intra),
            )
            for _ in range(det_workers)
        ]
        detector = DetectorPool(detectors)

    embedder = Embedder(_session(cfg["models"]["recognizer"], rec_intra))
    return detector, embedder
