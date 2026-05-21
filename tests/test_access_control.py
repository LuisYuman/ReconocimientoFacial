import unittest

from core.access_control import decide_access


class AccessControlTests(unittest.TestCase):
    def test_unknown_when_score_is_below_threshold(self):
        decision = decide_access(
            score=0.30,
            threshold=0.45,
            name="Ana",
            camera_id="cam_lobby",
            allowed_cameras=["cam_lobby"],
            user_id=1,
        )

        self.assertEqual(decision.status, "DESCONOCIDO")
        self.assertIsNone(decision.name)
        self.assertIsNone(decision.user_id)

    def test_authorized_when_camera_is_allowed(self):
        decision = decide_access(
            score=0.90,
            threshold=0.45,
            name="Ana",
            camera_id="cam_lobby",
            allowed_cameras=["cam_lobby"],
            user_id=1,
        )

        self.assertEqual(decision.status, "AUTORIZADO")
        self.assertEqual(decision.name, "Ana")
        self.assertEqual(decision.user_id, 1)

    def test_not_authorized_when_camera_is_not_allowed(self):
        decision = decide_access(
            score=0.90,
            threshold=0.45,
            name="Ana",
            camera_id="cam_entrada",
            allowed_cameras=["cam_lobby"],
            user_id=1,
        )

        self.assertEqual(decision.status, "NO_AUTORIZADO")


if __name__ == "__main__":
    unittest.main()

