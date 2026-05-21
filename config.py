"""Central configuration for Project Argos."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # The app can still run without Telegram/.env support installed.
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")

RTMP_STREAMS = {
    "cam_principal": os.getenv("ARGOS_RTMP_CAM_PRINCIPAL", "rtmp://localhost:1935/live/cam1"),
}

DB_PATH = BASE_DIR / "database" / "argos.db"
MODEL_NAME = str(BASE_DIR / "yolov8n.pt")

FACE_THRESHOLD = float(os.getenv("ARGOS_FACE_THRESHOLD", "0.45"))
DET_SIZE = (640, 640)
GPU_CTX_ID = int(os.getenv("ARGOS_GPU_CTX_ID", "0"))
FACE_EVERY_N_FRAMES = int(os.getenv("ARGOS_FACE_EVERY_N_FRAMES", "3"))

CAPTURE_QUEUE_SIZE = int(os.getenv("ARGOS_CAPTURE_QUEUE_SIZE", "2"))
RESULT_QUEUE_SIZE = int(os.getenv("ARGOS_RESULT_QUEUE_SIZE", "2"))
RTMP_RECONNECT_BASE_SECONDS = float(os.getenv("ARGOS_RTMP_RECONNECT_BASE_SECONDS", "1.0"))
RTMP_RECONNECT_MAX_SECONDS = float(os.getenv("ARGOS_RTMP_RECONNECT_MAX_SECONDS", "10.0"))

TELEGRAM_TOKEN = os.getenv("ARGOS_TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("ARGOS_TELEGRAM_CHAT_ID", "")
ALERT_COOLDOWN_SECONDS = int(os.getenv("ARGOS_ALERT_COOLDOWN_SECONDS", "10"))

COLORES = {
    "AUTORIZADO": (0, 255, 0),
    "NO_AUTORIZADO": (0, 0, 255),
    "DESCONOCIDO": (0, 165, 255),
    "CUBIERTO": (255, 0, 255),
}

