"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""
import os

import cv2
import onnxruntime as ort
import psutil

from .detector import Detector
from .recognition import Embedder


def set_threads(num_threads):
    """Configure OpenCV and return (ort_intra_threads, cv_threads).

    When num_threads == 0 (auto), OpenCV scales across logical cores for fast image resizing,
    while ONNX Runtime uses physical cores (avoids hyperthread contention on CPU convolutions).
    """
    logical = os.cpu_count() or 1
    if num_threads > 0:
        cv_threads = num_threads
        ort_threads = num_threads
    else:
        cv_threads = logical
        ort_threads = psutil.cpu_count(logical=False) or logical
    cv2.setNumThreads(cv_threads)
    return ort_threads


def _session(path, num_threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_models(cfg):
    n = set_threads(cfg["num_threads"])
    det_session = _session(cfg["models"]["detector"], n)
    detector = Detector(cfg["models"]["detector"], cfg["det_input_size"], cfg["det_conf"], session=det_session)
    embedder = Embedder(_session(cfg["models"]["recognizer"], n))
    return detector, embedder
