from __future__ import annotations

import unittest

from plugins.bai_motion import MotionController, MotionSettings


class _RecordingSender:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.closed = False

    def move(self, **kwargs) -> None:
        self.calls.append(dict(kwargs))

    def close(self) -> None:
        self.closed = True


class MotionPluginTests(unittest.TestCase):
    def _controller(self):
        now = [10.0]
        sender = _RecordingSender()
        controller = MotionController(
            sender,
            MotionSettings(tick_hz=20.0),
            clock=lambda: now[0],
        )
        return controller, sender, now

    def test_follow_turns_and_walks_toward_a_distant_target(self) -> None:
        controller, sender, _now = self._controller()
        controller.follow(bearing=0.5, distance=3.0)

        forward, turn, look_vertical = controller.tick()

        self.assertGreater(forward, 0.0)
        self.assertGreater(turn, 0.0)
        self.assertEqual(look_vertical, 0.0)
        self.assertEqual(sender.calls[-1]["vertical"], forward)
        self.assertEqual(sender.calls[-1]["look_horizontal"], turn)

    def test_follow_does_not_walk_backwards_when_too_close(self) -> None:
        controller, _sender, _now = self._controller()
        controller.follow(bearing=0.0, distance=0.5)

        forward, turn, _look_vertical = controller.tick()

        self.assertEqual(forward, 0.0)
        self.assertEqual(turn, 0.0)

    def test_lost_target_stops_immediately(self) -> None:
        controller, sender, now = self._controller()
        controller.follow(bearing=0.5, distance=3.0)
        controller.tick()
        before = len(sender.calls)

        now[0] += 2.0
        controller.tick()

        self.assertEqual(controller.mode, "idle")
        self.assertGreater(len(sender.calls), before)
        self.assertEqual(sender.calls[-1]["vertical"], 0.0)
        self.assertEqual(sender.calls[-1]["look_horizontal"], 0.0)

    def test_manual_input_is_rate_limited(self) -> None:
        controller, _sender, _now = self._controller()
        controller.manual(forward=0.8, turn=-0.8, look_vertical=0.5)

        forward, turn, look_vertical = controller.tick()

        self.assertLessEqual(abs(forward), controller.settings.max_forward)
        self.assertLessEqual(abs(turn), controller.settings.max_turn)
        self.assertGreater(look_vertical, 0.0)

    def test_stop_sends_immediate_neutral_input(self) -> None:
        controller, sender, _now = self._controller()
        controller.follow(bearing=0.5, distance=3.0)
        controller.tick()

        controller.stop()

        self.assertEqual(controller.mode, "idle")
        self.assertEqual(sender.calls[-1]["vertical"], 0.0)
        self.assertEqual(sender.calls[-1]["horizontal"], 0.0)
        self.assertEqual(sender.calls[-1]["look_horizontal"], 0.0)
        self.assertEqual(sender.calls[-1]["look_vertical"], 0.0)
        self.assertFalse(sender.calls[-1]["run"])


if __name__ == "__main__":
    unittest.main()
