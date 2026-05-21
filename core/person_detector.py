"""YOLOv8 person detection wrapper."""

from __future__ import annotations

import cv2
import torch
from ultralytics import YOLO

PERSON_CLASS_ID = 0
CONFIDENCE_THRESHOLD = 0.45
BOX_COLOR = (0, 255, 0)
BOX_THICKNESS = 2
LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_SCALE = 0.55
LABEL_THICKNESS = 1


def get_device() -> str:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"[INFO] GPU detected: {name} - using CUDA")
        return "cuda"

    print("[WARN] CUDA not available - falling back to CPU")
    return "cpu"


class PersonDetector:
    def __init__(self, model_name: str):
        self.device = get_device()
        print(f"[INFO] Loading YOLO model '{model_name}' ...")
        self.model = YOLO(model_name)
        self.model.to(self.device)
        self._warmup()
        print("[INFO] YOLO model ready.")

    def _warmup(self) -> None:
        dummy = torch.zeros((1, 3, 640, 640), device=self.device)
        self.model.predict(source=dummy, verbose=False)

    def detect(self, frame) -> list[dict]:
        results = self.model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            classes=[PERSON_CLASS_ID],
            device=self.device,
            verbose=False,
            stream=False,
        )

        detections = []
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detections.append(
                    {
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "conf": float(box.conf[0]),
                    }
                )
        return detections

    def draw_detections(self, frame, detections: list[dict]):
        for det in detections:
            x1, y1, x2, y2 = det["x1"], det["y1"], det["x2"], det["y2"]
            conf = det["conf"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)

            label = f"Person {conf:.0%}"
            (tw, th), baseline = cv2.getTextSize(
                label, LABEL_FONT, LABEL_SCALE, LABEL_THICKNESS
            )
            cv2.rectangle(frame, (x1, y1 - th - baseline - 4), (x1 + tw, y1), BOX_COLOR, -1)
            cv2.putText(
                frame,
                label,
                (x1, y1 - baseline - 2),
                LABEL_FONT,
                LABEL_SCALE,
                (0, 0, 0),
                LABEL_THICKNESS,
                cv2.LINE_AA,
            )
        return frame

