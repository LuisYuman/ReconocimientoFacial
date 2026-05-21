import tempfile
import unittest
from pathlib import Path

import numpy as np

from database.db_manager import DatabaseManager


class DatabaseManagerTests(unittest.TestCase):
    def test_add_and_list_user_preserves_embedding_and_permissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = DatabaseManager(Path(tmp) / "argos.db")
            embedding = np.arange(512, dtype=np.float32)
            user_id = db.add_user("Carlos", embedding, ["cam_lobby", "cam_entrada"])

            users = db.list_users()

        self.assertEqual(user_id, 1)
        self.assertEqual(len(users), 1)
        self.assertEqual(users[0].nombre, "Carlos")
        self.assertEqual(users[0].camaras_permitidas, ["cam_lobby", "cam_entrada"])
        np.testing.assert_array_equal(users[0].embedding, embedding)


if __name__ == "__main__":
    unittest.main()

