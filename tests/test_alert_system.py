import unittest

from core.alert_system import AlertSystem


class AlertSystemTests(unittest.TestCase):
    def test_cooldown_blocks_repeated_event(self):
        alerts = AlertSystem("", "", cooldown_seconds=10)

        self.assertTrue(alerts.can_send("DESCONOCIDO:cam_lobby"))
        self.assertFalse(alerts.can_send("DESCONOCIDO:cam_lobby"))


if __name__ == "__main__":
    unittest.main()

