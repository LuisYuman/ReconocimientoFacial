"""InsightFace engine and vectorized recognition logic."""

from __future__ import annotations

import warnings

import cv2
import numpy as np

from core.access_control import AccessDecision, decide_access
from core.windows_cuda import add_torch_cuda_dll_directory
from database.db_manager import DatabaseManager, UserRecord

warnings.filterwarnings("ignore", category=FutureWarning, module="insightface")
add_torch_cuda_dll_directory()


def calculate_master_embedding(embeddings: list[np.ndarray]) -> np.ndarray:
    if not embeddings:
        raise ValueError("At least one embedding is required.")

    promedio = np.mean(np.stack(embeddings).astype(np.float32), axis=0)
    norma = np.linalg.norm(promedio)
    if norma <= 1e-8:
        raise ValueError("Cannot normalize a zero embedding.")
    return (promedio / norma).astype(np.float32)


def cosine_similarity(query: np.ndarray, db_embeddings: np.ndarray) -> np.ndarray:
    if db_embeddings.size == 0:
        return np.array([], dtype=np.float32)

    query = np.asarray(query, dtype=np.float32)
    db_embeddings = np.asarray(db_embeddings, dtype=np.float32)
    dot = db_embeddings @ query
    norms = np.linalg.norm(db_embeddings, axis=1) * np.linalg.norm(query)
    return dot / (norms + 1e-8)


class FaceEngine:
    def __init__(
        self,
        db: DatabaseManager,
        *,
        threshold: float,
        det_size: tuple[int, int] = (640, 640),
        gpu_ctx_id: int = 0,
    ):
        import onnxruntime as ort
        from insightface.app import FaceAnalysis

        providers = ort.get_available_providers()
        if "CUDAExecutionProvider" not in providers:
            print(f"[WARN] CUDAExecutionProvider unavailable. Providers: {providers}")
            selected = ["CPUExecutionProvider"]
        else:
            selected = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        print(f"[INFO] InsightFace providers: {selected}")
        self.app = FaceAnalysis(name="buffalo_l", providers=selected)
        self.app.prepare(ctx_id=gpu_ctx_id, det_size=det_size)

        self.db = db
        self.threshold = threshold
        self.records: list[UserRecord] = []
        self.embedding_matrix = np.empty((0, 512), dtype=np.float32)
        self.reload_users()

    def reload_users(self) -> None:
        self.records = self.db.list_users()
        if self.records:
            self.embedding_matrix = np.stack(
                [record.embedding.astype(np.float32) for record in self.records]
            )
        else:
            self.embedding_matrix = np.empty((0, 512), dtype=np.float32)
        print(f"[INFO] Loaded {len(self.records)} user embedding(s).")

    def extract_largest_face_embedding(self, frame: np.ndarray) -> np.ndarray | None:
        faces = self.app.get(frame)
        if not faces:
            return None

        face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return np.asarray(face.normed_embedding, dtype=np.float32)

    def enroll(
        self,
        nombre: str,
        frames: list[np.ndarray],
        camaras_permitidas: list[str],
    ) -> int:
        embeddings = []
        for frame in frames:
            embedding = self.extract_largest_face_embedding(frame)
            if embedding is None:
                raise ValueError("No face detected in one of the enrollment frames.")
            embeddings.append(embedding)

        master = calculate_master_embedding(embeddings)
        user_id = self.db.add_user(nombre, master, camaras_permitidas)
        self.reload_users()
        return user_id

    def identify_faces(self, frame: np.ndarray, camera_id: str) -> list[dict]:
        faces = self.app.get(frame)
        results = []

        for face in faces:
            x1, y1, x2, y2 = map(int, face.bbox)
            embedding = np.asarray(face.normed_embedding, dtype=np.float32)
            decision = self._match_embedding(embedding, camera_id)
            results.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "status": decision.status,
                    "name": decision.name,
                    "score": decision.score,
                    "user_id": decision.user_id,
                }
            )

        return results

    def _match_embedding(self, embedding: np.ndarray, camera_id: str) -> AccessDecision:
        if not self.records:
            return AccessDecision("DESCONOCIDO", None, 0.0, None)

        similarities = cosine_similarity(embedding, self.embedding_matrix)
        idx = int(np.argmax(similarities))
        score = float(similarities[idx])
        record = self.records[idx]
        return decide_access(
            score=score,
            threshold=self.threshold,
            name=record.nombre,
            camera_id=camera_id,
            allowed_cameras=record.camaras_permitidas,
            user_id=record.id,
        )


def draw_face_results(frame, results: list[dict], colors: dict[str, tuple[int, int, int]]):
    font = cv2.FONT_HERSHEY_SIMPLEX
    for result in results:
        x1, y1, x2, y2 = result["bbox"]
        status = result["status"]
        name = result["name"] or "Desconocido"
        score = result["score"]
        color = colors.get(status, (255, 255, 255))

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{status}: {name} ({score:.0%})" if score else f"{status}: {name}"
        (tw, th), baseline = cv2.getTextSize(label, font, 0.55, 1)
        label_y = max(y1, th + baseline + 4)
        cv2.rectangle(
            frame,
            (x1, label_y - th - baseline - 4),
            (x1 + tw, label_y),
            color,
            -1,
        )
        cv2.putText(
            frame,
            label,
            (x1, label_y - baseline - 2),
            font,
            0.55,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return frame

