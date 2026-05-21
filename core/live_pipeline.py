"""Live camera pipeline: capture, inference, annotation, alerts."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

import cv2

from core.alert_system import AlertSystem
from core.face_engine import FaceEngine, draw_face_results
from core.person_detector import PersonDetector
from core.rtmp_capture import RtmpCaptureThread


@dataclass
class PipelineMetrics:
    camera_id: str
    connected: bool = False
    capture_fps: float = 0.0
    inference_fps: float = 0.0
    people_count: int = 0
    faces_count: int = 0
    last_statuses: list[str] = field(default_factory=list)
    last_error: str = ""


class CameraPipeline:
    def __init__(
        self,
        *,
        camera_id: str,
        rtmp_url: str,
        face_engine: FaceEngine,
        person_detector: PersonDetector | None,
        colors: dict[str, tuple[int, int, int]],
        alert_system: AlertSystem | None,
        face_every_n_frames: int,
        frame_queue_size: int,
        result_queue_size: int,
        reconnect_base_seconds: float,
        reconnect_max_seconds: float,
        engine_lock: threading.Lock,
    ):
        self.camera_id = camera_id
        self.rtmp_url = rtmp_url
        self.face_engine = face_engine
        self.person_detector = person_detector
        self.colors = colors
        self.alert_system = alert_system
        self.face_every_n_frames = max(1, face_every_n_frames)
        self.frame_queue: queue.Queue = queue.Queue(maxsize=frame_queue_size)
        self.result_queue: queue.Queue = queue.Queue(maxsize=result_queue_size)
        self.metrics = PipelineMetrics(camera_id=camera_id)
        self.engine_lock = engine_lock
        self._stop_event = threading.Event()
        self._inference_thread = threading.Thread(target=self._run_inference, daemon=True)
        self._capture_thread = RtmpCaptureThread(
            camera_id=camera_id,
            rtmp_url=rtmp_url,
            frame_queue=self.frame_queue,
            reconnect_base_seconds=reconnect_base_seconds,
            reconnect_max_seconds=reconnect_max_seconds,
        )

    def start(self) -> None:
        self._capture_thread.start()
        self._inference_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._capture_thread.stop()

    def latest_result(self):
        latest = None
        while True:
            try:
                latest = self.result_queue.get_nowait()
            except queue.Empty:
                break
        return latest

    def _run_inference(self) -> None:
        frame_index = 0
        last_face_results = []
        last_tick = time.perf_counter()
        frames = 0

        while not self._stop_event.is_set():
            try:
                _, frame = self.frame_queue.get(timeout=0.25)
            except queue.Empty:
                self._sync_capture_status()
                continue

            annotated = frame.copy()
            people = []
            if self.person_detector is not None:
                with self.engine_lock:
                    people = self.person_detector.detect(annotated)
                self.person_detector.draw_detections(annotated, people)

            if frame_index % self.face_every_n_frames == 0:
                with self.engine_lock:
                    last_face_results = self.face_engine.identify_faces(frame, self.camera_id)

            draw_face_results(annotated, last_face_results, self.colors)
            self._handle_alerts(last_face_results, frame)

            frames += 1
            now = time.perf_counter()
            elapsed = now - last_tick
            if elapsed >= 1.0:
                self.metrics.inference_fps = frames / elapsed
                frames = 0
                last_tick = now

            self._sync_capture_status()
            self.metrics.people_count = len(people)
            self.metrics.faces_count = len(last_face_results)
            self.metrics.last_statuses = [item["status"] for item in last_face_results]

            self._put_latest((self.camera_id, annotated, self.metrics))
            frame_index += 1

    def _sync_capture_status(self) -> None:
        capture_status = self._capture_thread.status
        self.metrics.connected = capture_status.connected
        self.metrics.capture_fps = capture_status.fps
        self.metrics.last_error = capture_status.last_error

    def _handle_alerts(self, face_results: list[dict], frame) -> None:
        if self.alert_system is None:
            return

        for result in face_results:
            if result["status"] in {"NO_AUTORIZADO", "DESCONOCIDO", "CUBIERTO"}:
                self.alert_system.send_alert(
                    result["status"],
                    result["name"],
                    self.camera_id,
                    frame,
                )

    def _put_latest(self, item) -> None:
        while self.result_queue.full():
            try:
                self.result_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self.result_queue.put_nowait(item)
        except queue.Full:
            pass

