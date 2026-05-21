"""Tkinter live monitor for camera pipelines - Improved UI."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from datetime import datetime
import cv2
from PIL import Image, ImageTk

from core.live_pipeline import CameraPipeline


class MonitorFrame(ttk.Frame):
    def __init__(self, parent, pipelines: list[CameraPipeline]):
        super().__init__(parent, padding=0)
        self.pipelines = pipelines
        self.image_refs: dict[str, ImageTk.PhotoImage] = {}
        self.video_labels: dict[str, ttk.Label] = {}
        self.metric_labels: dict[str, tk.Label] = {}
        self.status_indicators: dict[str, tk.Canvas] = {}

        # Main container with better styling
        self._setup_styles()
        self._create_layout()
        self.after(100, self.refresh)

    def _setup_styles(self):
        """Configure custom styles for better UI."""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Color scheme
        self.bg_color = "#1e1e1e"
        self.accent_color = "#0078d4"
        self.text_color = "#ffffff"
        self.online_color = "#10b981"
        self.offline_color = "#ef4444"
        
        self.configure(background=self.bg_color)

    def _create_layout(self):
        """Create improved layout with better organization."""
        # Header
        header = tk.Frame(self, bg=self.accent_color, height=60)
        header.pack(fill="x", padx=0, pady=0)
        
        title_label = tk.Label(
            header,
            text="🎥 Vigilancia en Vivo",
            font=("Segoe UI", 16, "bold"),
            bg=self.accent_color,
            fg=self.text_color,
            pady=10
        )
        title_label.pack(side="left", padx=20)
        
        time_label = tk.Label(
            header,
            text="",
            font=("Segoe UI", 10),
            bg=self.accent_color,
            fg=self.text_color,
            pady=10
        )
        time_label.pack(side="right", padx=20)
        self.time_label = time_label

        # Content area with dark background
        content_frame = tk.Frame(self, bg=self.bg_color)
        content_frame.pack(fill="both", expand=True, padx=12, pady=12)
        
        for idx, pipeline in enumerate(self.pipelines):
            self._create_camera_card(content_frame, pipeline)

    def _create_camera_card(self, parent, pipeline):
        """Create a card for each camera with improved styling."""
        card = tk.Frame(parent, bg="#2a2a2a", relief="flat", bd=1)
        card.pack(fill="both", expand=True, pady=8)
        
        # Header with camera name and status
        card_header = tk.Frame(card, bg="#0f0f0f", height=45)
        card_header.pack(fill="x", padx=0, pady=0)
        card_header.pack_propagate(False)
        
        # Status indicator (dot)
        status_canvas = tk.Canvas(
            card_header,
            width=12,
            height=12,
            bg="#0f0f0f",
            highlightthickness=0
        )
        status_canvas.pack(side="left", padx=10, pady=16)
        self.status_indicators[pipeline.camera_id] = status_canvas
        
        # Camera name
        name_label = tk.Label(
            card_header,
            text=pipeline.camera_id.upper(),
            font=("Segoe UI", 12, "bold"),
            bg="#0f0f0f",
            fg=self.text_color
        )
        name_label.pack(side="left", padx=8, pady=10)
        
        # Video display area
        video_container = tk.Frame(card, bg="#000000", height=360)
        video_container.pack(fill="both", expand=True, padx=8, pady=8)
        video_container.pack_propagate(False)
        
        video = ttk.Label(video_container, background="#000000")
        video.pack(fill="both", expand=True)
        self.video_labels[pipeline.camera_id] = video
        
        # Metrics panel
        metrics_frame = tk.Frame(card, bg="#1a1a1a", height=80)
        metrics_frame.pack(fill="x", padx=0, pady=0)
        metrics_frame.pack_propagate(False)
        
        metrics = tk.Label(
            metrics_frame,
            text="Inicializando...",
            font=("Consolas", 9),
            bg="#1a1a1a",
            fg="#90ee90",
            justify="left",
            wraplength=600
        )
        metrics.pack(anchor="w", padx=12, pady=8)
        self.metric_labels[pipeline.camera_id] = metrics

    def refresh(self) -> None:
        """Update video frames and metrics."""
        # Update time
        current_time = datetime.now().strftime("%H:%M:%S")
        if hasattr(self, 'time_label'):
            self.time_label.config(text=f"🕐 {current_time}")
        
        for pipeline in self.pipelines:
            result = pipeline.latest_result()
            if result is None:
                self._update_metrics_only(pipeline)
                self._update_status_indicator(pipeline, False)
                continue

            camera_id, frame, metrics = result
            
            # Update video frame
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)
            image.thumbnail((640, 360))
            photo = ImageTk.PhotoImage(image=image)
            self.image_refs[camera_id] = photo
            self.video_labels[camera_id].configure(image=photo)
            
            # Update metrics
            self.metric_labels[camera_id].configure(
                text=self._metrics_text(metrics)
            )
            
            # Update status indicator
            self._update_status_indicator(pipeline, metrics.connected)

        self.after(100, self.refresh)

    def _update_status_indicator(self, pipeline: CameraPipeline, is_online: bool) -> None:
        """Update the status indicator dot."""
        canvas = self.status_indicators[pipeline.camera_id]
        color = self.online_color if is_online else self.offline_color
        canvas.delete("all")
        canvas.create_oval(2, 2, 10, 10, fill=color, outline=color)

    def _update_metrics_only(self, pipeline: CameraPipeline) -> None:
        """Update metrics without frame."""
        self.metric_labels[pipeline.camera_id].configure(
            text=self._metrics_text(pipeline.metrics)
        )

    def _metrics_text(self, metrics) -> str:
        """Format metrics for display."""
        state = "● ONLINE" if metrics.connected else "● OFFLINE"
        statuses = ", ".join(metrics.last_statuses) if metrics.last_statuses else "sin rostros"
        error = f" | ⚠ {metrics.last_error}" if metrics.last_error else ""
        
        return (
            f"{state}\n"
            f"📷 Captura: {metrics.capture_fps:.1f} FPS | "
            f"⚡ Inferencia: {metrics.inference_fps:.1f} FPS\n"
            f"👥 Personas: {metrics.people_count} | "
            f"😊 Rostros: {metrics.faces_count}\n"
            f"Estado: {statuses}{error}"
        )

