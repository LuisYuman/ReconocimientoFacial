"""Threaded RTMP capture with small queues for low latency."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass

import cv2


@dataclass
class CaptureStatus:
    camera_id: str
    connected: bool = False
    last_error: str = ""
    fps: float = 0.0


class RtmpCaptureThread(threading.Thread):
    def __init__(
        self,
        *,
        camera_id: str,
        rtmp_url: str,
        frame_queue: queue.Queue,
        reconnect_base_seconds: float = 1.0,
        reconnect_max_seconds: float = 10.0,
    ):
        super().__init__(daemon=True)
        self.camera_id = camera_id
        self.rtmp_url = rtmp_url
        self.frame_queue = frame_queue
        self.reconnect_base_seconds = reconnect_base_seconds
        self.reconnect_max_seconds = reconnect_max_seconds
        self.status = CaptureStatus(camera_id=camera_id)
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        delay = self.reconnect_base_seconds
        while not self._stop_event.is_set():
            cap = cv2.VideoCapture(self.rtmp_url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not cap.isOpened():
                self.status.connected = False
                self.status.last_error = f"Cannot open {self.rtmp_url}"
                time.sleep(delay)
                delay = min(delay * 2, self.reconnect_max_seconds)
                continue

            self.status.connected = True
            self.status.last_error = ""
            delay = self.reconnect_base_seconds
            last_tick = time.perf_counter()
            frames = 0

            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    self.status.connected = False
                    self.status.last_error = "Stream read failed"
                    break

                self._put_latest((self.camera_id, frame))
                frames += 1
                now = time.perf_counter()
                elapsed = now - last_tick
                if elapsed >= 1.0:
                    self.status.fps = frames / elapsed
                    frames = 0
                    last_tick = now

            cap.release()

    def _put_latest(self, item) -> None:
        while self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self.frame_queue.put_nowait(item)
        except queue.Full:
            pass

