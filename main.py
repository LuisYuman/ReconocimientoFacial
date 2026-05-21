"""Project Argos entry point."""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time

import cv2

import config
from core.alert_system import AlertSystem
from core.face_engine import FaceEngine, draw_face_results
from core.live_pipeline import CameraPipeline
from core.person_detector import PersonDetector
from core.windows_cuda import add_torch_cuda_dll_directory
from database.db_manager import DatabaseManager

add_torch_cuda_dll_directory()


def check_env() -> int:
    import onnxruntime as ort
    import torch

    print(f"Python: {sys.version.split()[0]}")
    print(f"Torch: {torch.__version__}")
    print(f"Torch CUDA available: {torch.cuda.is_available()}")
    print(f"Torch CUDA version: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Capability: {torch.cuda.get_device_capability(0)}")
    print(f"ONNX Runtime: {ort.__version__}")
    print(f"ONNX providers: {ort.get_available_providers()}")

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        print("[ERROR] CUDAExecutionProvider is not available.")
        return 1
    return 0


def capture_enrollment_frames(camera_index: int = 0) -> list:
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index}.")

    prompts = [
        "Frontal - SPACE",
        "Perfil izquierdo - SPACE",
        "Perfil derecho - SPACE",
    ]
    frames = []
    window = "Project Argos - Registro"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    try:
        while len(frames) < 3:
            ret, frame = cap.read()
            if not ret:
                continue

            cv2.putText(
                frame,
                prompts[len(frames)],
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                frames.append(frame.copy())
                print(f"[INFO] Captured sample {len(frames)}/3")
            elif key == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyWindow(window)

    return frames


def mode_register(args) -> int:
    nombre = args.name or input("Nombre: ").strip()
    if not nombre:
        print("[ERROR] Nombre vacio.")
        return 1

    allowed = args.allowed_cameras or input(
        "Camaras permitidas separadas por coma "
        f"({', '.join(config.RTMP_STREAMS.keys())}): "
    ).strip()
    cameras = [item.strip() for item in allowed.split(",") if item.strip()]
    if not cameras:
        print("[ERROR] Debes indicar al menos una camara.")
        return 1

    db = DatabaseManager(config.DB_PATH)
    face_engine = FaceEngine(
        db,
        threshold=config.FACE_THRESHOLD,
        det_size=config.DET_SIZE,
        gpu_ctx_id=config.GPU_CTX_ID,
    )
    frames = capture_enrollment_frames(args.camera_index)
    if len(frames) != 3:
        print("[INFO] Registro cancelado.")
        return 1

    user_id = face_engine.enroll(nombre, frames, cameras)
    print(f"[OK] Usuario registrado: id={user_id}, nombre={nombre}")
    return 0


def mode_dashboard() -> int:
    from gui.dashboard import run_dashboard

    run_dashboard()
    return 0


def mode_monitor() -> int:
    db = DatabaseManager(config.DB_PATH)
    face_engine = FaceEngine(
        db,
        threshold=config.FACE_THRESHOLD,
        det_size=config.DET_SIZE,
        gpu_ctx_id=config.GPU_CTX_ID,
    )
    person_detector = PersonDetector(config.MODEL_NAME)
    alert_system = AlertSystem(
        config.TELEGRAM_TOKEN,
        config.TELEGRAM_CHAT_ID,
        config.ALERT_COOLDOWN_SECONDS,
    )
    engine_lock = threading.Lock()
    pipelines = [
        CameraPipeline(
            camera_id=camera_id,
            rtmp_url=url,
            face_engine=face_engine,
            person_detector=person_detector,
            colors=config.COLORES,
            alert_system=alert_system,
            face_every_n_frames=config.FACE_EVERY_N_FRAMES,
            frame_queue_size=config.CAPTURE_QUEUE_SIZE,
            result_queue_size=config.RESULT_QUEUE_SIZE,
            reconnect_base_seconds=config.RTMP_RECONNECT_BASE_SECONDS,
            reconnect_max_seconds=config.RTMP_RECONNECT_MAX_SECONDS,
            engine_lock=engine_lock,
        )
        for camera_id, url in config.RTMP_STREAMS.items()
    ]

    for pipeline in pipelines:
        pipeline.start()

    try:
        while True:
            shown = False
            for pipeline in pipelines:
                result = pipeline.latest_result()
                if result is None:
                    continue
                camera_id, frame, metrics = result
                cv2.putText(
                    frame,
                    f"{camera_id} | cap {metrics.capture_fps:.1f} | inf {metrics.inference_fps:.1f}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(camera_id, frame)
                shown = True

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            if not shown:
                time.sleep(0.05)
    finally:
        for pipeline in pipelines:
            pipeline.stop()
        cv2.destroyAllWindows()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Project Argos")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("check-env", help="Validate Python, CUDA and ONNX Runtime.")
    sub.add_parser("dashboard", help="Launch the graphical dashboard.")
    sub.add_parser("monitor", help="Launch OpenCV RTMP monitor windows.")

    register = sub.add_parser("register", help="Register a new user from local camera.")
    register.add_argument("--name", help="User name.")
    register.add_argument("--allowed-cameras", help="Comma-separated camera ids.")
    register.add_argument("--camera-index", type=int, default=0)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "check-env":
        return check_env()
    if args.command == "register":
        return mode_register(args)
    if args.command == "monitor":
        return mode_monitor()
    if args.command in {None, "dashboard"}:
        return mode_dashboard()

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
