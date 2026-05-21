"""SQLite persistence for registered users and face embeddings."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from collections.abc import Iterator
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class UserRecord:
    id: int
    nombre: str
    embedding: np.ndarray
    camaras_permitidas: list[str]
    fecha_registro: str


class DatabaseManager:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS usuarios (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    nombre TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    embedding_shape TEXT NOT NULL,
                    camaras_permitidas TEXT NOT NULL,
                    fecha_registro DATETIME DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def add_user(
        self,
        nombre: str,
        embedding: np.ndarray,
        camaras_permitidas: list[str],
    ) -> int:
        embedding = np.asarray(embedding, dtype=np.float32)
        shape = ",".join(str(part) for part in embedding.shape)
        permissions = json.dumps(camaras_permitidas, ensure_ascii=True)

        with self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO usuarios (nombre, embedding, embedding_shape, camaras_permitidas)
                VALUES (?, ?, ?, ?)
                """,
                (nombre, embedding.tobytes(), shape, permissions),
            )
            return int(cursor.lastrowid)

    def list_users(self) -> list[UserRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT id, nombre, embedding, embedding_shape, camaras_permitidas, fecha_registro
                FROM usuarios
                ORDER BY nombre COLLATE NOCASE
                """
            ).fetchall()

        return [self._row_to_record(row) for row in rows]

    def _row_to_record(self, row: sqlite3.Row) -> UserRecord:
        shape = tuple(int(part) for part in row["embedding_shape"].split(",") if part)
        embedding = np.frombuffer(row["embedding"], dtype=np.float32).reshape(shape)
        return UserRecord(
            id=int(row["id"]),
            nombre=str(row["nombre"]),
            embedding=embedding.copy(),
            camaras_permitidas=list(json.loads(row["camaras_permitidas"])),
            fecha_registro=str(row["fecha_registro"]),
        )
