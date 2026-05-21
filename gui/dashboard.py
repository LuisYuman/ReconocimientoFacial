"""Project Argos desktop dashboard - Enhanced UI."""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import ttk

import config
from core.alert_system import AlertSystem
from core.face_engine import FaceEngine
from core.live_pipeline import CameraPipeline
from core.person_detector import PersonDetector
from database.db_manager import DatabaseManager
from gui.enroll_module import EnrollFrame
from gui.monitor_module import MonitorFrame


class ArgosDashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Project Argos - Vigilancia Inteligente")
        self.geometry("1400x800")
        self.minsize(1024, 720)
        
        # Configure window icon and appearance
        try:
            self.iconbitmap('default')
        except:
            pass
        
        # Set custom colors
        self.bg_color = "#1e1e1e"
        self.configure(bg=self.bg_color)
        
        # Initialize components
        self.db = DatabaseManager(config.DB_PATH)
        self.face_engine = FaceEngine(
            self.db,
            threshold=config.FACE_THRESHOLD,
            det_size=config.DET_SIZE,
            gpu_ctx_id=config.GPU_CTX_ID,
        )
        self.person_detector = PersonDetector(config.MODEL_NAME)
        self.alert_system = AlertSystem(
            config.TELEGRAM_TOKEN,
            config.TELEGRAM_CHAT_ID,
            config.ALERT_COOLDOWN_SECONDS,
        )
        self.engine_lock = threading.Lock()
        self.pipelines = self._build_pipelines()
        for pipeline in self.pipelines:
            pipeline.start()

        # Create notebook with enhanced styling
        self._setup_styles()
        self._create_ui()
        
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _setup_styles(self) -> None:
        """Configure custom theme."""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure tab styling
        style.configure(
            'TNotebook',
            background=self.bg_color,
            borderwidth=0,
        )
        style.configure(
            'TNotebook.Tab',
            padding=[20, 10],
            font=("Segoe UI", 11),
        )
        style.map(
            'TNotebook.Tab',
            background=[('selected', '#0078d4'), ('', '#2a2a2a')],
            foreground=[('selected', 'white'), ('', '#aaaaaa')],
        )

    def _create_ui(self) -> None:
        """Build the main UI."""
        # Create notebook for tabs
        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=0, pady=0)
        
        # Monitor tab
        monitor_frame = MonitorFrame(notebook, self.pipelines)
        notebook.add(monitor_frame, text="  🎥 Monitor en Vivo  ")
        
        # Enrollment tab
        enroll_frame = EnrollFrame(
            notebook, 
            self.face_engine, 
            list(config.RTMP_STREAMS.keys())
        )
        notebook.add(enroll_frame, text="  👤 Registro de Usuarios  ")

    def _build_pipelines(self) -> list[CameraPipeline]:
        """Build camera pipelines."""
        pipelines = []
        for camera_id, url in config.RTMP_STREAMS.items():
            pipelines.append(
                CameraPipeline(
                    camera_id=camera_id,
                    rtmp_url=url,
                    face_engine=self.face_engine,
                    person_detector=self.person_detector,
                    colors=config.COLORES,
                    alert_system=self.alert_system,
                    face_every_n_frames=config.FACE_EVERY_N_FRAMES,
                    frame_queue_size=config.CAPTURE_QUEUE_SIZE,
                    result_queue_size=config.RESULT_QUEUE_SIZE,
                    reconnect_base_seconds=config.RTMP_RECONNECT_BASE_SECONDS,
                    reconnect_max_seconds=config.RTMP_RECONNECT_MAX_SECONDS,
                    engine_lock=self.engine_lock,
                )
            )
        return pipelines

    def on_close(self) -> None:
        """Clean shutdown."""
        for pipeline in self.pipelines:
            pipeline.stop()
        self.destroy()


def run_dashboard() -> None:
    """Launch the dashboard."""
    app = ArgosDashboard()
    app.mainloop()


