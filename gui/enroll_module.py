"""Enrollment UI module - Enhanced Design."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk

import cv2

from core.face_engine import FaceEngine


class EnrollFrame(ttk.Frame):
    def __init__(self, parent, face_engine: FaceEngine, camera_ids: list[str]):
        super().__init__(parent, padding=0)
        self.face_engine = face_engine
        self.camera_ids = camera_ids
        self.permission_vars: dict[str, tk.BooleanVar] = {}
        
        self.bg_color = "#1e1e1e"
        self.configure(background=self.bg_color)
        
        self._create_layout()

    def _create_layout(self) -> None:
        """Create enrollment form layout."""
        # Header
        header = tk.Frame(self, bg="#0078d4", height=60)
        header.pack(fill="x", padx=0, pady=0)
        
        title = tk.Label(
            header,
            text="👤 Registro de Nuevos Usuarios",
            font=("Segoe UI", 14, "bold"),
            bg="#0078d4",
            fg="white",
            pady=15
        )
        title.pack(side="left", padx=20)
        
        # Content area
        content = tk.Frame(self, bg=self.bg_color)
        content.pack(fill="both", expand=True, padx=30, pady=30)
        
        # Name input
        name_label = tk.Label(
            content,
            text="Nombre del Usuario:",
            font=("Segoe UI", 11, "bold"),
            bg=self.bg_color,
            fg="white"
        )
        name_label.pack(anchor="w", pady=(0, 8))
        
        self.name_var = tk.StringVar()
        name_entry = tk.Entry(
            content,
            textvariable=self.name_var,
            font=("Segoe UI", 11),
            width=40,
            bg="#2a2a2a",
            fg="white",
            insertbackground="white",
            relief="solid",
            bd=1
        )
        name_entry.pack(anchor="w", pady=(0, 24), ipady=8)
        
        # Camera permissions
        perm_label = tk.Label(
            content,
            text="Cámaras Autorizadas:",
            font=("Segoe UI", 11, "bold"),
            bg=self.bg_color,
            fg="white"
        )
        perm_label.pack(anchor="w", pady=(0, 12))
        
        permissions_frame = tk.Frame(content, bg=self.bg_color)
        permissions_frame.pack(anchor="w", pady=(0, 30), fill="x")
        
        for idx, camera_id in enumerate(self.camera_ids):
            var = tk.BooleanVar(value=True)
            self.permission_vars[camera_id] = var
            
            check_frame = tk.Frame(permissions_frame, bg=self.bg_color)
            check_frame.pack(anchor="w", pady=8)
            
            cb = tk.Checkbutton(
                check_frame,
                text=camera_id.upper(),
                variable=var,
                font=("Segoe UI", 10),
                bg=self.bg_color,
                fg="white",
                selectcolor="#0078d4",
                activebackground=self.bg_color,
                activeforeground="white"
            )
            cb.pack(anchor="w")
        
        # Info box
        info_frame = tk.Frame(content, bg="#2a2a2a", relief="solid", bd=1)
        info_frame.pack(fill="x", pady=(0, 24), ipady=12, ipadx=12)
        
        info_text = tk.Label(
            info_frame,
            text="ℹ️ Se capturarán 3 fotos: Frontal, Perfil Izquierdo y Perfil Derecho\n"
                 "Presiona ESPACIO para capturar cada foto, Q para cancelar",
            font=("Segoe UI", 9),
            bg="#2a2a2a",
            fg="#90ee90",
            justify="left"
        )
        info_text.pack(anchor="w")
        
        # Capture button
        capture_btn = tk.Button(
            content,
            text="🎥 Capturar 3 Fotos e Inscribir",
            command=self.capture_and_enroll,
            font=("Segoe UI", 12, "bold"),
            bg="#10b981",
            fg="white",
            activebackground="#059669",
            activeforeground="white",
            relief="solid",
            bd=1,
            padx=20,
            pady=12,
            cursor="hand2"
        )
        capture_btn.pack(pady=(0, 12), fill="x")

    def capture_and_enroll(self) -> None:
        """Capture frames and enroll the user."""
        name = self.name_var.get().strip()
        if not name:
            messagebox.showerror("Error de Registro", "Por favor ingresa un nombre.")
            return

        permissions = [
            camera_id for camera_id, var in self.permission_vars.items() if var.get()
        ]
        if not permissions:
            messagebox.showerror("Error de Registro", "Selecciona al menos una cámara.")
            return

        frames = self._capture_three_frames()
        if len(frames) != 3:
            messagebox.showwarning("Registro Cancelado", "No se completó la captura de fotos.")
            return

        try:
            user_id = self.face_engine.enroll(name, frames, permissions)
            messagebox.showinfo(
                "✅ Registro Exitoso",
                f"Usuario '{name}' registrado correctamente.\nID: {user_id}"
            )
            self.name_var.set("")
        except Exception as exc:
            messagebox.showerror("Error de Registro", str(exc))

    def _capture_three_frames(self):
        """Capture three frames from local camera."""
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            messagebox.showerror("Error de Cámara", "No se pudo acceder a la cámara local.")
            return []

        prompts = [
            "Frontal - presiona ESPACIO",
            "Perfil Izquierdo - presiona ESPACIO",
            "Perfil Derecho - presiona ESPACIO",
        ]
        frames = []
        window = "Project Argos - Captura de Fotos"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 640, 480)

        try:
            while len(frames) < 3:
                ret, frame = cap.read()
                if not ret:
                    continue

                # Create display with overlay
                display = frame.copy()
                
                # Add semi-transparent overlay
                overlay = display.copy()
                cv2.rectangle(overlay, (10, 10), (630, 70), (0, 120, 215), -1)
                cv2.addWeighted(overlay, 0.3, display, 0.7, 0, display)
                
                # Add text
                cv2.putText(
                    display,
                    f"Foto {len(frames) + 1}/3: {prompts[len(frames)]}",
                    (20, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                
                # Add counter
                cv2.putText(
                    display,
                    "Q: Cancelar | ESPACIO: Capturar",
                    (20, display.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                
                cv2.imshow(window, display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    frames.append(frame.copy())
                elif key == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyWindow(window)

        return frames

