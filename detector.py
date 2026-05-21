"""
detector.py
Encapsulates YOLOv8 person detection logic.
Automatically uses CUDA if available, falls back to CPU otherwise.
"""

import cv2
import torch
from ultralytics import YOLO

# COCO class index for "person"
PERSON_CLASS_ID = 0

# Detection settings
CONFIDENCE_THRESHOLD = 0.45
BOX_COLOR = (0, 255, 0)   # Green (BGR)
BOX_THICKNESS = 2
LABEL_FONT = cv2.FONT_HERSHEY_SIMPLEX
LABEL_SCALE = 0.55
LABEL_THICKNESS = 1


def get_device() -> str:
    """Return 'cuda' if a CUDA-capable GPU is available, otherwise 'cpu'."""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"[INFO] GPU detected: {name} — using CUDA")
        return "cuda"
    print("[WARN] CUDA not available — falling back to CPU")
    return "cpu"


class PersonDetector:
    """
    Wraps a YOLOv8 model configured for real-time person detection.
    """

    def __init__(self, model_name: str = "yolov8n.pt"):
        self.device = get_device()
        print(f"[INFO] Loading model '{model_name}' ...")
        self.model = YOLO(model_name)
        self.model.to(self.device)
        # Warm-up: run one dummy inference to initialise CUDA kernels
        self._warmup()
        print("[INFO] Model ready.")

    def _warmup(self) -> None:
        """Run a single blank-frame inference to pre-load GPU kernels."""
        dummy = torch.zeros((1, 3, 640, 640), device=self.device)
        self.model.predict(source=dummy, verbose=False)

    def detect(self, frame) -> list[dict]:
        """
        Run inference on a BGR frame (numpy array).

        Returns a list of dicts:
            {"x1": int, "y1": int, "x2": int, "y2": int, "conf": float}
        """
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
                conf = float(box.conf[0])
                detections.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "conf": conf})

        return detections

    def draw_detections(self, frame, detections: list[dict]):
        """
        Draw green bounding boxes + confidence labels on the frame (in-place).
        Returns the annotated frame.
        """
        for det in detections:
            x1, y1, x2, y2, conf = det["x1"], det["y1"], det["x2"], det["y2"], det["conf"]

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, BOX_THICKNESS)

            # Label background + text
            label = f"Person {conf:.0%}"
            (tw, th), baseline = cv2.getTextSize(label, LABEL_FONT, LABEL_SCALE, LABEL_THICKNESS)
            cv2.rectangle(frame, (x1, y1 - th - baseline - 4), (x1 + tw, y1), BOX_COLOR, -1)
            cv2.putText(
                frame, label,
                (x1, y1 - baseline - 2),
                LABEL_FONT, LABEL_SCALE,
                (0, 0, 0),          # Black text on green bg
                LABEL_THICKNESS, cv2.LINE_AA,
            )

        return frame