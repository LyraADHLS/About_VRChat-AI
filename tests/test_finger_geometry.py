"""Hand shape, physical targets and backward compatibility without a live avatar."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from aiplayer.brain.prompt import motion_control_instructions
from aiplayer.config import Avatar, Safety
from aiplayer.motion.controller import Dispatcher
from aiplayer.motion.plan import Guard, parse_body_decision, parse_control_line

try:
    from aiplayer.motion.finger_kinematics import FingerModel
except ImportError:
    FingerModel = None


NAMES = tuple(f"F{i}" for i in range(14))
HANDS = {"left_fingers": NAMES[:7], "right_fingers": NAMES[7:]}


def synthetic_fingers():
    # Mirror a 10 mm diameter fingertip on each side. Only fully opposing
    # the thumb and curling both digits closes the distance to the index.
    grid = []
    for curl in (-1, 0, 1):
        for fan in (-1, 0, 1):
            for sign in (-1, 1):
                for k in range(5):
                    if k == 0:
                        pad = -.015 * (1 - fan)
                        end = pad + .005
                        y = -.09 + (1 - curl) * .014
                    else:
                        pad = .01 + .014 * (k - 1) + .014 * (1 - curl)
                        end = pad - .005
                        y = -.09 - .002 * fan
                    grid.extend((end * sign, y, 0., pad * sign, y, 0.))
    return dict(version=1, size=3, parameters=NAMES, radii=[.005] * 10, samples=grid)


def dispatch(avatar):
    d = Dispatcher(Mock(), avatar, Safety())
    d._start_motion = Mock()
    return d


class FingerAxesTests(unittest.IsolatedAsyncioTestCase):
    async def test_signed_paths_keep_the_other_hand_and_release(self):
        avatar = Avatar(body_axes=HANDS)
        d = dispatch(avatar)
        shape = (.57, -1., -1., 1., 1., .71, 1.)
        line = "<<silence right_fingers=500:0.57:-1:-1:1:1:0.71:1/hold>>"
        plan = parse_body_decision(line)
        self.assertEqual(plan, parse_control_line(line))
        with patch("aiplayer.motion.controller.time.monotonic", return_value=100.):
            result = await d.apply(Guard(Safety()).clamp(plan))
            self.assertEqual(result.dispatched, ("right_fingers",))
            d._advance_pose_paths(102.)
            d._publish_motion()
            self.assertEqual(d._pose_start("right_fingers"), shape)
            self.assertEqual(d._pose_start("left_fingers"), (0.,) * 7)
            self.assertIn("拇指对掌", d.body_state_text())
        with patch("aiplayer.motion.controller.time.monotonic", return_value=102.):
            await d.apply(parse_control_line("<<pose_path=650:right_fingers:-1:keep:1/hold>>"))
            d._advance_pose_paths(104.)
            self.assertEqual(d._pose_start("right_fingers"), (-1., -1., 1., *shape[3:]))
        with patch("aiplayer.motion.controller.time.monotonic", return_value=104.):
            await d.apply(parse_control_line("<<right_fingers=release>>"))
            d._advance_pose_paths(107.)
            self.assertFalse(any(d._pose_start("right_fingers")))

    async def test_legacy_grip_and_index_keep_their_original_meaning(self):
        for cmd in ("left_fingers=450:0.7:0.3/hold", "pose_path=450:left_fingers:0.7:0.3/hold"):
            d = dispatch(Avatar(body_axes=HANDS))
            with patch("aiplayer.motion.controller.time.monotonic", return_value=100.):
                await d.apply(parse_control_line(f"<<{cmd}>>"))
                d._advance_pose_paths(102.)
                self.assertEqual(d._pose_start("left_fingers"), (.7, .3, .7, .7, .7, 0., 0.))
        legacy = Avatar(body_axes={"left_fingers": ("Grip", "Index")})
        d = dispatch(legacy)
        for cmd in ("left_fingers=500:1:-1:1:1:1:0:0", "left_fingers=500:pinch:index:0",
                    "pose_path=500:left_fingers:0:-0.1"):
            reply = await d.apply(parse_control_line("<<" + cmd + ">>"))
            self.assertTrue(reply.blocked)
            self.assertFalse(reply.dispatched)
        prompt = motion_control_instructions(legacy, True)
        self.assertNotIn("pinch:", prompt)
        self.assertNotIn("拇指对掌", prompt)
        self.assertIn("食指弯曲", prompt)

    def test_invalid_parameters_cannot_reach_the_motion_loop(self):
        for target in ("pinch:thumb:0", "pinch:index:-1", "pinch:index:inf", "pinch:little:nan",
                       "pinch:ring:0:2", "1:0:0:0:0", "-2:0:1:0:1:0:0"):
            self.assertTrue(parse_control_line(f"<<right_fingers=400:{target}>>").blocked)
        for cfg in ({"finger_bits": [4] * 6}, {"arm_bits": [3, 4, 1, 5, 7, 3]},
                    {"finger_bits": [3] * 6 + [True]}, {"body_axes": {"right_fingers": NAMES[:5]}}):
            with self.assertRaises(ValueError):
                Avatar(**cfg)


@unittest.skipIf(FingerModel is None, "Finger calibration requires the optional NumPy dependency")
class FingerGeometryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "hand.json"
        self.path.write_text(json.dumps(synthetic_fingers()), encoding="utf-8")
        self.avatar = Avatar(body_axes=HANDS, finger_calibration=str(self.path), finger_bits=(4, 4, 3, 3, 3, 4, 3))

    def test_interpolation_is_per_digit_and_per_hand(self):
        m = self.avatar.finger_model
        pose = (0., -.5, 0., 0., 0., .2, -.5)
        left = m.points("left", pose)
        right = m.points("right", pose)
        self.assertAlmostEqual(left[1, 0, 0], -.026)
        self.assertAlmostEqual(right[1, 0, 0], .026)
        self.assertAlmostEqual(right[0, 1, 0], -.012)
        self.assertAlmostEqual(right[4, 1, 1], -.089)
        self.assertAlmostEqual(m.synced(pose)[1], -4/7)
        self.assertIn("pinch:", motion_control_instructions(self.avatar, True))
        with self.assertRaises(ValueError):
            FingerModel(str(self.path), NAMES[::-1])

    async def test_crossing_neutral_follows_distance_when_the_two_halves_have_different_ranges(self):
        data = synthetic_fingers()
        # A straight index is 2 mm from rest, a curled one 14 mm from rest.
        for fan in range(3):
            for side in range(2):
                start = (fan * 10 + side * 5 + 1) * 6
                for i in (start, start + 3):
                    data["samples"][i] -= (-1, 1)[side] * .012
        self.path.write_text(json.dumps(data))
        d = dispatch(self.avatar)
        with patch("aiplayer.motion.controller.time.monotonic", return_value=100.):
            await d.apply(parse_control_line("<<right_fingers=600:0:-1:0:0:0:0:0/hold>>"))
            d._advance_pose_paths(102.)
        with patch("aiplayer.motion.controller.time.monotonic", return_value=102.):
            await d.apply(parse_control_line("<<right_fingers=1800:0:1:0:0:0:0:0/hold>>"))
            d._advance_pose_paths(102.9)
            pose = d._pose_start("right_fingers")
            point = self.avatar.finger_model.points("right", pose)[1, 0]
            self.assertAlmostEqual(point[0], .013, places=5)

    async def test_pinch_is_solved_before_playback_and_missing_contact_is_not_asserted(self):
        d = dispatch(self.avatar)
        plan = parse_body_decision("<<silence left_fingers=650:pinch:index:0:-1/hold:1800>>")
        original = plan.body_paths["left_fingers"]
        with patch("aiplayer.motion.controller.time.monotonic", return_value=100.):
            reply = await d.apply(plan)
            self.assertEqual(reply.dispatched, ("left_fingers",))
            d._advance_pose_paths(101.4)
            d._publish_motion()
            shape = d._pose_start("left_fingers")
            self.assertLess(abs(self.avatar.finger_model.gaps("left", shape)[0]), .001)
            self.assertEqual(shape[2:5], (-1.,) * 3)
            self.assertEqual(plan.body_paths["left_fingers"], original)
            self.assertIn("接触未知", d.body_state_text())
            d._advance_pose_paths(105.)
            self.assertFalse(any(d._pose_start("left_fingers")))
        reply = await d.apply(parse_control_line("<<right_fingers=600:pinch:little:0>>"))
        self.assertEqual(dict(reply.blocked)["right_fingers"], "unreachable_fingertip_gap")
        self.assertNotIn("right_fingers", reply.dispatched)
