"""
face_db.py
Handles face embedding generation (InsightFace/ArcFace) and
persistent storage of registered identities.
"""

import os
import pickle
import numpy as np
import cv2
import insightface
from insightface.app import FaceAnalysis

DB_PATH = "faces_db"
DB_FILE = os.path.join(DB_PATH, "embeddings.pkl")

# Cosine similarity threshold — tune if needed (0.35–0.50 works well for ArcFace)
RECOGNITION_THRESHOLD = 0.40


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Lower = more similar. Range [0, 2]."""
    a = a / (np.linalg.norm(a) + 1e-8)
    b = b / (np.linalg.norm(b) + 1e-8)
    return float(1.0 - np.dot(a, b))


class FaceDatabase:
    """
    Stores named face embeddings on disk (pickle).
    Uses InsightFace (ArcFace) for 512-d embedding extraction.
    Runs on CUDA if available, otherwise CPU.
    """

    def __init__(self):
        os.makedirs(DB_PATH, exist_ok=True)
        self.records: list[dict] = self._load()

        # Determine execution provider
        try:
            import onnxruntime as ort
            providers = ort.get_available_providers()
            exec_provider = "CUDAExecutionProvider" if "CUDAExecutionProvider" in providers else "CPUExecutionProvider"
        except Exception:
            exec_provider = "CPUExecutionProvider"

        print(f"[INFO] InsightFace using: {exec_provider}")

        self.app = FaceAnalysis(
            name="buffalo_l",          # buffalo_l = best accuracy; buffalo_s = faster
            providers=[exec_provider],
        )
        self.app.prepare(ctx_id=0, det_size=(640, 640))

    # ── Persistence ──────────────────────────────────────────────────────────

    def _load(self) -> list[dict]:
        if os.path.exists(DB_FILE):
            with open(DB_FILE, "rb") as f:
                data = pickle.load(f)
            print(f"[INFO] Loaded {len(data)} registered face(s) from disk.")
            return data
        return []

    def _save(self) -> None:
        with open(DB_FILE, "wb") as f:
            pickle.dump(self.records, f)

    # ── Registration ─────────────────────────────────────────────────────────

    def register(self, name: str, frame: np.ndarray) -> bool:
        """
        Extract embedding from the largest detected face in `frame`
        and save it associated with `name`.
        Returns True on success.
        """
        faces = self.app.get(frame)
        if not faces:
            print("[WARN] No face detected in frame — try again.")
            return False

        # Use the face with the largest bounding box
        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        embedding = face.normed_embedding  # already L2-normalised

        self.records.append({"name": name, "embedding": embedding})
        self._save()
        print(f"[INFO] Registered '{name}' successfully ({len(self.records)} total).")
        return True

    # ── Recognition ──────────────────────────────────────────────────────────

    def identify(self, frame: np.ndarray) -> list[dict]:
        """
        Detect all faces in `frame` and match each against the database.

        Returns list of dicts:
            {
              "name": str,          # "Unknown" if no match
              "conf": float,        # similarity 0–1 (1 = identical)
              "bbox": [x1,y1,x2,y2]
            }
        """
        faces = self.app.get(frame)
        results = []

        for face in faces:
            x1, y1, x2, y2 = map(int, face.bbox)
            emb = face.normed_embedding

            name = "Desconocido"
            best_sim = 0.0

            for record in self.records:
                dist = _cosine_distance(emb, record["embedding"])
                sim = 1.0 - dist / 2.0  # map [0,2] → [1,0]; higher = more similar
                if dist < RECOGNITION_THRESHOLD and sim > best_sim:
                    best_sim = sim
                    name = record["name"]

            results.append({
                "name": name,
                "conf": best_sim,
                "bbox": [x1, y1, x2, y2],
            })

        return results