"""Background vision worker + frame sources.

The camera, MediaPipe and the AI models run on ONE worker thread; the OpenCV
dashboard window (main thread) only draws the latest snapshot, so the UI
never blocks on inference. WhatsApp requests run on their own thread
(notifications/whatsapp_alert.py).
"""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

from detection.engine import FrameResult, SilentSOSEngine
from detection.features import arrays_from_csv_row
from utils.configuration import Config, FRAME_HEIGHT, FRAME_WIDTH

log = logging.getLogger(__name__)


@dataclass
class Snapshot:
    frame: Optional[np.ndarray] = None
    result: Optional[FrameResult] = None
    fps: float = 0.0
    camera_ok: bool = False
    tracker_ok: bool = False
    tracker_error: str = ""
    face: bool = False
    body: bool = False
    left_card: bool = False      # dashboard "LEFT HAND" card (original mapping)
    right_card: bool = False
    blendshapes: int = 0
    source_name: str = "camera"
    updated: float = 0.0


def open_camera(index: int, use_msmf: bool):
    """Same strategy as the original scripts: MSMF first, then default backend."""
    backends = []
    if use_msmf and hasattr(cv2, "CAP_MSMF"):
        backends.append(cv2.CAP_MSMF)
    if hasattr(cv2, "CAP_DSHOW"):
        backends.append(cv2.CAP_DSHOW)      # works on many USB cameras when MSMF fails
    backends.append(None)                   # OpenCV default
    for backend in backends:
        cam = cv2.VideoCapture(index) if backend is None else cv2.VideoCapture(index, backend)
        if cam.isOpened():
            ok, frame = cam.read()          # must really deliver a frame
            if ok and frame is not None:
                return cam
        cam.release()
    return None


class CsvReplaySource:
    """Replays a recorded CSV through the full application (no camera needed).
    Used for demos/tests: landmarks from the CSV are drawn on a blank canvas."""

    def __init__(self, csv_path: str, speed: float = 1.0, sequence: Optional[int] = None):
        import pandas as pd
        df = pd.read_csv(csv_path, low_memory=False)
        if sequence is not None:
            df = df[df["sequence_id"] == sequence]
        self.rows = df.sort_values(["session_id", "sequence_id", "frame_number"]).reset_index(drop=True)
        self.speed = max(0.1, speed)
        self._i = 0
        self._t0_wall = None
        self._t0_data = None
        self.labels = self.rows["label"].tolist() if "label" in self.rows else []
        self.name = f"replay:{csv_path.split('/')[-1]}"

    def read(self):
        if self._i >= len(self.rows):
            return None
        row = self.rows.iloc[self._i]
        t = float(row["timestamp_ms"]) / 1000.0
        if self._t0_wall is None:
            self._t0_wall, self._t0_data = time.perf_counter(), t
        wait = (t - self._t0_data) / self.speed - (time.perf_counter() - self._t0_wall)
        if wait > 0:
            time.sleep(min(wait, 0.2))
        self._i += 1
        pose, left, right = arrays_from_csv_row(row.to_dict())
        canvas = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), np.uint8)
        canvas[:] = (34, 20, 10)
        return canvas, pose, left, right, t, str(row.get("label", ""))


class VisionWorker(threading.Thread):
    def __init__(self, cfg: Config, engine: SilentSOSEngine, annotate: Callable,
                 replay: Optional[CsvReplaySource] = None, tracker=None):
        super().__init__(name="vision-worker", daemon=True)
        self._preloaded_tracker = tracker      # created in the MAIN thread (safer on Windows)
        self.cfg, self.engine, self.annotate, self.replay = cfg, engine, annotate, replay
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._snap = Snapshot(source_name=replay.name if replay else "camera")
        self.replay_finished = False

    def snapshot(self) -> Snapshot:
        with self._lock:
            return self._snap

    def stop(self) -> None:
        self._stop_event.set()

    def _publish(self, snap: Snapshot) -> None:
        snap.updated = time.time()
        with self._lock:
            self._snap = snap

    def run(self) -> None:  # noqa: C901 - one linear loop
        tracker = self._preloaded_tracker
        cam = None
        snap = Snapshot(source_name=self._snap.source_name)
        fps_n, fps_t, fps = 0, time.perf_counter(), 0.0
        last_open_try = 0.0
        try:
            if self.replay is None:
                from utils.configuration import HOLISTIC_MODEL_PATH
                from detection.pose_detection import HolisticTracker
                if tracker is not None:
                    snap.tracker_ok = True
                elif not HOLISTIC_MODEL_PATH.is_file():
                    snap.tracker_error = f"{HOLISTIC_MODEL_PATH.name} not found next to main.py"
                    log.error(snap.tracker_error)
                else:
                    try:
                        tracker = HolisticTracker(HOLISTIC_MODEL_PATH)
                        snap.tracker_ok = True
                    except Exception as exc:  # noqa: BLE001
                        snap.tracker_error = f"{type(exc).__name__}: {exc}"
                        log.error("MediaPipe tracker failed: %s", snap.tracker_error)
            else:
                snap.tracker_ok = True
            self._publish(snap)

            while not self._stop_event.is_set():
                if self.replay is not None:
                    item = self.replay.read()
                    if item is None:
                        self.replay_finished = True
                        time.sleep(0.2)
                        continue
                    frame, pose, left, right, t, _ = item
                    result_raw = None
                    snap.camera_ok = True
                else:
                    if cam is None:
                        if time.time() - last_open_try < 2.0:
                            time.sleep(0.1)
                            continue
                        last_open_try = time.time()
                        cam = open_camera(self.cfg.camera_index, self.cfg.use_msmf_backend)
                        if cam is None:
                            snap.camera_ok = False
                            snap.frame = None
                            self._publish(snap)
                            continue
                        cam.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
                        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
                        log.info("Camera %d opened", self.cfg.camera_index)
                    ok, frame = cam.read()
                    if not ok or frame is None:
                        log.warning("Camera frame unavailable; will try to reconnect")
                        cam.release()
                        cam = None
                        snap.camera_ok = False
                        self._publish(snap)
                        self.engine.manager.tick()        # countdown keeps running without video
                        continue
                    snap.camera_ok = True
                    frame = cv2.flip(frame, 1)             # mirror BEFORE detection, as the recorder
                    if tracker is None:
                        snap.frame = frame
                        self._publish(snap)
                        time.sleep(0.03)
                        continue
                    result_raw, pose, left, right, t = tracker.process(frame)

                res = self.engine.process(t, pose, left, right)
                self.annotate(frame, result_raw, pose, left, right, res)
                snap.frame, snap.result = frame, res
                snap.body = not np.isnan(pose[:, :2]).all()
                # dashboard keeps the ORIGINAL display mapping: LEFT card <- right_hand_landmarks
                snap.left_card = not np.isnan(right[:, :2]).any()
                snap.right_card = not np.isnan(left[:, :2]).any()
                snap.face = bool(result_raw is not None and result_raw.face_landmarks)
                snap.blendshapes = _count_blendshapes(result_raw)
                fps_n += 1
                if time.perf_counter() - fps_t >= 1.0:
                    fps = fps_n / (time.perf_counter() - fps_t)
                    fps_n, fps_t = 0, time.perf_counter()
                snap.fps = fps
                self._publish(snap)
        except Exception:  # noqa: BLE001
            log.exception("vision worker crashed")
            snap.tracker_ok = False
            snap.tracker_error = "worker crashed - see logs/silentsos.log"
            self._publish(snap)
        finally:
            if cam is not None:
                cam.release()
            if tracker is not None:
                tracker.close()


def _count_blendshapes(result) -> int:
    if result is None:
        return 0
    data = getattr(result, "face_blendshapes", None)
    if not data:
        return 0
    try:
        first = data[0]
        return len(data) if hasattr(first, "category_name") else len(first)
    except Exception:  # noqa: BLE001
        return 0
