"""Exercise real parser, dispatcher and controller without UDP, a game or a private Avatar."""

import asyncio
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from aiplayer.brain.prompt import motion_control_instructions
from aiplayer.config import Avatar, Safety, load_config
from aiplayer.latency import LatencyLog
from aiplayer.motion.contact import PalmGoal
from aiplayer.motion.controller import Dispatcher
from aiplayer.motion.plan import ActionPlan, Guard, parse_control_line
from aiplayer.motion.posture import (
    BalanceGoal, PostureController, balance_origin, foot_placement_steps, support_transfer, support_waypoint,
)
from aiplayer.osc import query_motion_parameters

try:
    import numpy as np
    from aiplayer.motion.arm_kinematics import ArmModel
except ImportError:
    np = None


class BalanceTests(unittest.IsolatedAsyncioTestCase):
    async def test_listening_turn_only_changes_free_yaw_and_yields_when_busy(self):
        avatar = Avatar(torso_horizontal_param="Twist", torso_vertical_param="Lean",
                        neck_horizontal_param="Yaw", neck_vertical_param="Pitch",
                        capabilities={"torso": True}, right_arm_axes=("Lift", "Bend", "Wrist"),
                        body_axes={"pelvis": ("Shift", "Depth", "Drop"), "waist": ("Side",),
                                   "left_leg": ("Thigh", "Knee", "Ankle")})
        baseline, listener = [Dispatcher(Mock(), avatar, Safety()) for _ in range(2)]
        for d in (baseline, listener):
            self.addAsyncCleanup(d.aclose)
            d._start_motion = Mock()
            d.start_posture_control()
            d._balance._random.seed(21)
            d.set_listening(True)
        previous = 0.
        for i in range(240):
            # A reply interrupts the turn. The same voice must not trigger it again.
            listener.set_listening(True, voice_side=-1, busy=i == 90)
            for d in (baseline, listener):
                d._advance_posture(i / 60, i / 60, 1 / 60)
                d._publish_motion()
            for channel, pose in baseline._sent_joints.items():
                other = listener._sent_joints[channel]
                if channel in {"neck", "torso"}:
                    self.assertEqual(pose[1], other[1])
                    if i == 89:
                        self.assertLess(other[0], pose[0] - .1)
                else:
                    self.assertEqual(pose, other)
            yaw = listener._pose_start("neck")[0]
            self.assertLess(abs(yaw - previous), .012)
            previous = yaw
        self.assertEqual(baseline._sent_joints, listener._sent_joints)
        self.assertFalse(listener.finite_motion_active)
        listener._osc.move.assert_not_called()
        listener._osc.send.assert_not_called()

    async def test_voice_cannot_override_an_action_or_replay_after_it(self):
        avatar = Avatar(torso_horizontal_param="Twist", torso_vertical_param="Lean",
                        neck_horizontal_param="Yaw", neck_vertical_param="Pitch",
                        right_arm_axes=("Lift", "Bend", "Wrist"), capabilities={"torso": True, "head": True})
        for action in ("head=right:soft:500", "move=back:soft:500", "neck=right:soft:500",
                       "pose_path=600:right_arm:.55:.7:.3/400:right_arm:.55:.7:-.25/release",
                       "pose_path=600:neck:.35:.1+torso:.2:.1/hold", "idle=still", "idle=free"):
            now = 10.
            with self.subTest(action=action), patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                pair = [Dispatcher(Mock(), avatar, Safety(allow_move=True)) for _ in range(2)]
                for d in pair:
                    self.addAsyncCleanup(d.aclose)
                    d._start_motion = Mock()
                    d.start_posture_control()
                    d._balance._random.seed(10)
                    receipt = await d.apply(parse_control_line("<<" + action + ">>"))
                    self.assertTrue(receipt.dispatched)
                for _ in range(70):
                    now += .05
                    for d, side in zip(pair, (0, -1)):
                        d.set_listening(True, voice_side=side)
                        d._motion_tick(now, now - .05)
                    self.assertEqual(pair[0]._sent_joints, pair[1]._sent_joints)

    async def test_free_neck_partly_stabilizes_the_head_and_yields_to_explicit_poses(self):
        avatar = Avatar(torso_horizontal_param="Twist", torso_vertical_param="Lean", capabilities={"torso": True},
                        neck_horizontal_param="NeckYaw", neck_vertical_param="NeckPitch")
        osc = Mock()
        d = Dispatcher(osc, avatar, Safety())
        d._start_motion = Mock()
        d.start_posture_control()
        d.set_listening(True)
        at = 20.

        def tick(count):
            nonlocal at
            for _ in range(count):
                at += 1 / 60
                d._advance_motion(at)
                d._advance_posture(at, at, 1 / 60)
                d._publish_motion()

        with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: at):
            await d.apply(parse_control_line("<<pose_path=600:torso:0.4:0.5/hold>>"))
            tick(120)
            yaw, pitch = d._pose_start("neck")
            self.assertTrue(-.4 < yaw < -.1 and .1 < pitch < .6)
            self.assertFalse(d.finite_motion_active)
            await d.apply(parse_control_line("<<pose_path=600:neck:0.2:-0.2/hold>>"))
            tick(100)
            self.assertEqual(d._pose_start("neck"), (.2, -.2))
            await d.apply(parse_control_line("<<neck=left:soft:500>>"))
            self.assertEqual(d._pose_start("neck"), (.2, -.2))
            tick(24)
            self.assertLess(d._pose_start("neck")[0], 0)
            tick(110)
            self.assertAlmostEqual(d._pose_start("neck")[1], pitch, delta=.01)
            self.assertFalse(d.finite_motion_active)
            self.assertEqual(d._pose_start("torso"), (.4, .5))
            osc.move.assert_not_called()

    async def test_free_pose_shares_standing_motion_without_amplifying_keep_or_explicit_holds(self):
        avatar = Avatar(torso_horizontal_param="Yaw", torso_vertical_param="Pitch", capabilities={"torso": True})
        for autonomous in (False, True):
            d = Dispatcher(Mock(), avatar, Safety())
            d._start_motion = Mock()
            d.start_posture_control()
            d._standing_pose["torso"] = (.15, .14)
            d._pose_values["torso"] = (.29, .1)
            plan = parse_control_line("<<pose_path=650:torso:keep:0.35/hold:1600>>")
            await d.apply(plan, offer_pose_continuation=autonomous)
            start = d._pose_paths["torso"][0]
            d._advance_pose_paths(start + 1)
            a = d._pose_start("torso")
            d._standing_pose["torso"] = (-.15, -.14)
            d._advance_pose_paths(start + 1.6)
            b = d._pose_start("torso")
            self.assertEqual((a[0], b[0]), (.29, .29))
            if autonomous:
                self.assertGreater(a[1], b[1])
                self.assertGreater(a[1], .35)
            else:
                self.assertEqual((a[1], b[1]), (.35, .35))
            d._advance_pose_paths(start + 5)
            self.assertEqual(d._pose_start("torso"), d._standing_pose["torso"])

    async def test_beginning_a_walk_does_not_pull_a_returning_chest_back_into_a_bend(self):
        avatar = Avatar(torso_horizontal_param="Yaw", torso_vertical_param="Pitch",
                        capabilities={"torso": True}, motion_tick_ms=12)
        for direction in ("forward", "back", "left"):
            with self.subTest(direction=direction):
                d = Dispatcher(Mock(), avatar, Safety(allow_move=True))
                d._start_motion = Mock()
                d.start_posture_control()
                d._balance._random.seed(17)
                now = 30.

                def sample():
                    nonlocal now
                    now += .012
                    d._advance_motion(now, elapsed=.012)
                    d._advance_posture(now, d._sample_pose_time(now), .012)
                    return d._pose_start("torso")[1]

                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                    await d.apply(parse_control_line("<<pose_path=800:torso:0:.5/hold:400/release>>"))
                    for _ in range(200):
                        pitch = sample()
                        if now > 31.2 and .20 < pitch < .30:
                            break
                    else:
                        self.fail("The chest did not reach the middle of the return")
                    outcome = await d.apply(parse_control_line(f"<<move={direction}:normal:520>>"))
                    self.assertIn("move", outcome.dispatched)
                    angles = [pitch] + [sample() for _ in range(30)]
                    self.assertTrue(all(-.03 < b-a <= .001 for a, b in zip(angles, angles[1:])), angles)
                    self.assertAlmostEqual(angles[-1], 0, delta=.02)

    def test_only_free_upper_body_follows_the_voice(self):
        def replay(level, listening=False):
            c = PostureController()
            c._random.seed(17)
            c.enabled = True
            c.goal = BalanceGoal(sway=.55)
            return [c.step(1 / 60, left_effort=0, right_effort=0, walking=False, contact=0,
                           listening=listening, voice_level=level * (.55 + .42 * math.sin(i / 11)))
                    for i in range(900)]

        quiet, talking, listening = replay(0), replay(1), replay(0, True)
        for channel in ("pelvis", "left_leg", "right_leg"):
            self.assertEqual([v[channel] for v in quiet], [v[channel] for v in talking])
        for side in ("left", "right"):
            def travel(rows):
                return sum(math.dist(a[side], b[side]) for a, b in zip(rows, rows[1:]))
            self.assertGreater(travel(talking), travel(quiet))
            self.assertGreater(travel(quiet), travel(listening))
            self.assertGreater(travel(listening), .1)
        self.assertGreater(max(p["torso"][1] for p in talking), max(p["torso"][1] for p in quiet))

    def test_preparing_a_reply_only_opens_free_shoulders_and_chest_then_releases(self):
        def replay(prepare, speak):
            c = PostureController()
            c.enabled = True
            c.goal = BalanceGoal(sway=.55)
            c._random.seed(12)
            return [c.step(1 / 60, left_effort=0, right_effort=0, contact=float(i < 30),
                           walking=30 <= i < 60, listening=60 <= i < 90,
                           preparing=prepare and i < 210, voice_level=.7 if speak and i >= 210 else 0.)
                    for i in range(400)]

        for speak in (True, False):
            quiet, ready = replay(False, speak), replay(True, speak)
            self.assertEqual(ready[:90], quiet[:90])
            for channel in quiet[0]:
                delta = [math.dist(a[channel], b[channel]) for a, b in zip(ready, quiet)]
                if channel in {"torso", "left_shoulder", "right_shoulder"}:
                    self.assertGreater(delta[209], .045)
                    self.assertLess(max(abs(a - b) for a, b in zip(delta, delta[1:])), .003)
                    self.assertLess(delta[-1], .001)
                else:
                    self.assertEqual(max(delta), 0.)

    def test_planted_knees_yield_during_transfer_and_settle_regardless_of_voice(self):
        def transfer(volume):
            c = PostureController()
            c.enabled = True
            rows = []
            for i in range(540):
                c.goal = BalanceGoal(bias=.7 if i < 220 else -.7)
                pose = c.step(.012, left_effort=0, right_effort=0, walking=False, contact=0,
                              hip_scale=.75, standing_support=(.04, 0., .05, .04, .1),
                              voice_level=volume * (.55 + .42 * math.sin(i / 4)))
                rows.append((pose["pelvis"][2], pose["left_leg"][1], pose["right_leg"][1]))
            return rows

        rows = transfer(0)
        self.assertEqual(rows, transfer(1))
        before, after = rows[219], rows[-1]
        self.assertGreater(before[1], before[2])
        self.assertLess(after[1], after[2])
        self.assertAlmostEqual(before[0], after[0], delta=.005)
        self.assertGreater(max(row[0] for row in rows[220:]), before[0] + .03)

    async def _stance_samples(self, *timeline, calibrated=True, wide=False, arms=False):
        """Read the actual OSC outputs on a 12 ms clock, including the first walking input."""
        axes = {"pelvis": ("Side", "Forward", "Drop"), "left_leg": ("L", "K", "A"),
                "right_leg": ("R", "RK", "RA")}
        if wide:
            axes["left_leg"] += ("LW",)
            axes["right_leg"] += ("RW",)
            axes["waist"] = ("Waist",)
        avatar = Avatar(body_axes=axes, motion_tick_ms=12, support_per_drop=(-.45, .4, .9, .2),
                        left_arm_axes=("UpL", "BendL", "WristL") if arms else (),
                        right_arm_axes=("UpR", "BendR", "WristR") if arms else (),
                        foot_lift_param="Lift" if wide else "",
                        support_bend=(.10, -.01, .26, .20, .29) if calibrated and wide else (),
                        support_entry=(.04, 0., .05, .04, .1) if calibrated else (),
                        capabilities={"planted_stance": calibrated},
                        pelvis_drop_cm=((0., 0.), (.25, 2.), (1., 22.)))
        now = 30.
        values = {}
        osc = Mock()
        osc.set_param.side_effect = values.__setitem__
        osc.move.side_effect = lambda **inputs: values.update(inputs)
        d = Dispatcher(osc, avatar, Safety(allow_move=True))
        d._start_motion = Mock()
        samples = []
        with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
            for command, ticks in timeline:
                self.assertFalse((await d.apply(parse_control_line(f"<<{command}>>"))).blocked)
                for _ in range(ticks):
                    now += .012
                    stamp = d._sample_pose_time(now)
                    d._advance_view_path(now)
                    d._advance_motion(now, elapsed=.012)
                    d._advance_posture(now, stamp, .012)
                    d._publish_motion()
                    samples.append(values.copy())
        return samples

    async def test_leaving_planted_balance_unloads_hips_knees_and_ankles_together(self):
        for command in ("idle=free", "balance=off"):
            with self.subTest(command=command):
                rows = await self._stance_samples(("idle=active balance=.9:0", 350), (command, 100))
                start, release = rows[:350], rows[350:]
                self.assertTrue(all(abs(s["Side"]) < .005 for s in start if min(s["A"], s["RA"]) < .02))
                self.assertGreater(start[-1]["Side"], .4)
                joints = ("Side", "Drop", "K", "A", "RK", "RA")
                self.assertTrue(all(0. < release[15][k] < start[-1][k] for k in joints))
                self.assertTrue(all(min(s[k] for k in joints) > 0 for s in release if s["Side"] > .025))
                self.assertFalse(any(release[-1][k] for k in joints))
                # A shallow rise must not squeeze most of the sideways travel into its last quarter.
                self.assertLess(max(abs(b["Side"] - a["Side"]) for a, b in zip(release, release[1:])), .025)

    _squat = "pose_path=1150:pelvis:0:-.4:.86+left_leg:.32:.75:.15+right_leg:.32:.75:.15"

    async def test_standing_drop_does_not_feed_back_into_the_knees_after_a_squat(self):
        rows = await self._stance_samples(
            ("idle=active balance=0:0", 120), (self._squat + "/hold:500/release", 250),
            ("pose_path=900:pelvis:0:-.3:.65/hold:500/release", 235),
        )
        standing = [s for s in rows[270:370] if s["Drop"] == .04]
        self.assertGreater(len(standing), 20)
        for side in (("L", "K", "A"), ("R", "RK", "RA")):
            self.assertEqual({tuple(s[k] for k in side) for s in [rows[119], *standing]}, {(.05, .04, .1)})
            # A pelvis-only command still needs support all the way back up.
            knees = [s[side[1]] for s in rows[370:]]
            self.assertGreater(max(knees), .3)
            self.assertEqual(knees[-1], .04)
            rise = knees[knees.index(max(knees)):]
            self.assertEqual(rise, sorted(rise, reverse=True))

    async def test_standing_transfer_resumes_during_the_rise_without_unloading_both_knees(self):
        rows = await self._stance_samples(("idle=active balance=.7:0", 170), (self._squat + "/hold:850/release", 270))
        self.assertAlmostEqual(rows[320]["Drop"], .86)
        rise = rows[337:]
        self.assertGreater(rise[-1]["Side"], .2)
        self.assertTrue(any(s["Side"] > .01 and s["Drop"] > .2 for s in rise))
        self.assertGreater(min(min(s["K"], s["RK"]) for s in rise), .04)

    async def test_stopping_or_walking_unloads_both_legs_with_the_hips(self):
        for command in ("idle=still", "move=back:normal:520", "motion_path=move:left:.5:520"):
            for calibrated in (False, True):
                with self.subTest(command=command, calibrated=calibrated):
                    rows = await self._stance_samples((self._squat + "/hold", 120), (command, 100),
                                                      calibrated=calibrated)
                    self.assertAlmostEqual(rows[119]["Drop"], .86)
                    rise = rows[120:]
                    moving = [s for s in rise if s.get("vertical") or s.get("horizontal")]
                    self.assertEqual(bool(moving), command != "idle=still")
                    if moving:
                        self.assertLess(rise.index(moving[0]) * .012, .85)
                    for s in moving + rise[-1:]:
                        self.assertFalse(any(s[k] for k in ("Drop", "Forward", "L", "K", "A", "R", "RK", "RA")))
                    self.assertTrue(all(a["Drop"] >= b["Drop"] for a, b in zip(rise, rise[1:])))
                    self.assertTrue(all(min(s["K"], s["A"], s["RK"], s["RA"]) > 0 for s in rise if s["Drop"] > .01))
                    if calibrated:
                        self.assertLess(min(math.dist((s["Drop"], s["L"], s["K"], s["A"]), (.04, .05, .04, .1))
                                            for s in rise), .012)

    async def test_free_arms_follow_the_rise_without_delaying_or_overriding_a_held_arm(self):
        for command in ("move=back:normal:520", "motion_path=move:left:.5:520", "idle=still"):
            with self.subTest(command=command):
                timeline = (("idle=active balance=0:.55", 120),
                            (self._squat + "+left_arm:.45:.3:0/hold", 130), (command, 100))
                rows = await self._stance_samples(*timeline, arms=True)
                rise = rows[250:]
                self.assertAlmostEqual(rows[249]["UpL"], .45)
                self.assertGreater(rows[249]["UpR"], .01)
                self.assertTrue(all(s["UpR"] > .004 for s in rise if s["Drop"] > .3))
                if command == "idle=still":
                    self.assertEqual((rise[-1]["UpL"], rise[-1]["UpR"]), (0., 0.))
                else:
                    start = next(i for i, s in enumerate(rise) if s.get("vertical") or s.get("horizontal"))
                    self.assertLess(start * .012, .85)
                    self.assertEqual(rise[start]["UpR"], 0.)
                    self.assertTrue(all(s["UpL"] == .45 for s in rise))

    async def test_a_new_gesture_can_take_over_while_rising_to_walk(self):
        rows = await self._stance_samples(
            ("idle=active balance=0:.55", 120), (self._squat + "/hold", 130),
            ("move=back:normal:520", 20), ("pose_path=600:right_arm:.6:.35:0/hold", 85), arms=True,
        )
        self.assertGreater(rows[269]["Drop"], .3)
        start = next(i for i, s in enumerate(rows) if s.get("vertical"))
        self.assertGreater(rows[start]["UpR"], .45)
        self.assertEqual(rows[start]["Drop"], 0.)
        self.assertEqual(rows[-1]["UpR"], .6)

    async def test_already_balancing_feet_do_not_replant_before_walking(self):
        rows = await self._stance_samples(("idle=active balance=.75:0", 100), ("move=back:normal:520", 85),
                                          wide=True)
        rest = rows[99]
        self.assertGreater(rest["Side"], .45)
        self.assertGreater(rest["K"], rest["RK"])
        start = next(i for i, s in enumerate(rows) if s.get("vertical"))
        for joint in ("A", "RA", "K", "RK"):
            self.assertLessEqual(max(s[joint] for s in rows[100:start]), rest[joint] + .002)
            self.assertEqual(rows[start][joint], 0.)

    async def test_walking_out_of_a_wide_squat_passes_through_loaded_support_after_landing(self):
        wide = "pose_path=1080:left_leg:0:0:0:.54+right_leg:0:0:0:.54/hold"
        rows = await self._stance_samples(("idle=active balance=.7:0", 85), (wide, 415),
                                          (self._squat + "/hold", 120), ("move=back:normal:520", 425),
                                          wide=True)
        self.assertGreater(min(rows[619][key] for key in ("LW", "RW", "Drop")), .5)
        start = next(i for i, s in enumerate(rows) if s.get("vertical"))
        landed = 1 + max(i for i, s in enumerate(rows[:start]) if s.get("Lift"))
        self.assertGreater(landed, 620)
        rise = rows[landed:start]
        self.assertTrue(all(not (s["LW"] or s["RW"] or s["Lift"]) for s in rise))
        for leg in (("L", "K", "A"), ("R", "RK", "RA")):
            self.assertLess(min(math.dist((s["Drop"], *(s[k] for k in leg)), (.10, .26, .20, .29))
                                for s in rise), .018)
        self.assertFalse(any(rows[start][k] for k in ("Drop", "K", "A", "RK", "RA")))

    async def test_neutral_hold_returns_support_to_balance_without_a_straight_leg_frame(self):
        wide = "pose_path=1000:left_leg:0:0:0:.52+right_leg:0:0:0:.52/hold"
        close = "pose_path=900:left_leg:0:0:0:0+right_leg:0:0:0:0+waist:.3/hold"
        rows = await self._stance_samples(("idle=active balance=.5:0", 140), (wide, 410),
                                          (close, 410), wide=True)
        self.assertGreater(min(rows[549]["LW"], rows[549]["RW"]), .5)
        landed = 1 + max(i for i, s in enumerate(rows) if s.get("Lift"))
        self.assertTrue(550 < landed < len(rows) - 50)
        self.assertTrue(all(not (s["LW"] or s["RW"]) for s in rows[landed:]))
        # The held wide pose can leave knee axes at zero while foot IK carries the load.
        self.assertGreater(min(s["Drop"] for s in rows[landed:]), .02)
        self.assertGreater(min(rows[-1][key] for key in ("K", "RK", "Side")), .04)
        self.assertAlmostEqual(rows[-1]["Waist"], .3)

    async def test_explicit_rise_hands_neutral_support_back_only_when_balance_is_enabled(self):
        rise = "pose_path=900:pelvis:0:0:0+left_leg:0:0:0+right_leg:0:0:0"
        for goal in (".5:0", "off"):
            for ending in ("/hold", "", "/hold:200/release"):
                with self.subTest(goal=goal, ending=ending):
                    rows = await self._stance_samples(("idle=active balance=" + goal, 130),
                                                      (self._squat + "/hold", 120), (rise + ending, 205))
                    self.assertAlmostEqual(rows[249]["Drop"], .86)
                    if goal == "off":
                        self.assertFalse(any(rows[-1][key] for key in ("Drop", "L", "K", "A", "R", "RK", "RA")))
                    else:
                        self.assertGreater(min(s["Drop"] for s in rows[250:]), .02)
                        self.assertGreater(rows[-1]["Side"], .2)

    async def test_short_squat_respects_physical_travel_without_pausing_at_support(self):
        command = "pose_path=120:pelvis:0:-.2:.38+left_leg:.2:.36:.12+right_leg:.2:.36:.12/hold"
        for calibrated in (False, True):
            with self.subTest(calibrated=calibrated):
                rows = await self._stance_samples((command, 60), calibrated=calibrated)
                heights = [8 * d if d < .25 else 2 + 20 * (d - .25) / .75 for d in (s["Drop"] for s in rows)]
                arrival = next(i for i, s in enumerate(rows) if s["Drop"] == .38)
                self.assertLess(arrival * .012, .50)
                self.assertTrue(all(a < b for a, b in zip(heights, heights[1:arrival + 1])))
                self.assertLess(max(b - a for a, b in zip(heights, heights[1:])), .32)

    async def test_interrupting_descent_leaves_room_to_brake_before_straightening(self):
        rows = await self._stance_samples((self._squat + "/hold", 68), ("move=back:normal:520", 100))
        heights = [8 * d if d < .25 else 2 + 20 * (d - .25) / .75 for d in (s["Drop"] for s in rows)]
        self.assertGreater(max(heights[68:]), heights[67])
        self.assertLess(max(a - b for a, b in zip(heights, heights[1:])), .48)  # cm per tick
        self.assertLess(max(abs(a - 2 * b + c) for a, b, c in zip(heights, heights[1:], heights[2:])), .08)

    def test_full_query_refreshes_stationary_joints_and_uses_measured_descent(self):
        avatar = Avatar(
            pelvis_drop_cm=((0, 0), (.25, 2), (1, 22)), torso_horizontal_param="Twist", torso_vertical_param="Lean",
            body_axes={"pelvis": ("Shift", "Forward", "Drop"), "left_leg": ("Thigh", "Knee", "Ankle"),
                       "right_fingers": ("Grip", "Index")},
        )
        d = Dispatcher(Mock(), avatar, Safety())
        self.assertTrue({"Twist", "Lean", "Drop", "Knee", "Grip"} <= set(d.motion_feedback_parameters))
        self.assertNotIn("", d.motion_feedback_parameters)
        with patch("aiplayer.motion.controller.time.monotonic", return_value=25.):
            d.note_avatar_parameter("Drop", 1., observed_at=24.)
            self.assertNotIn("预计比直立时下沉", d.body_state_text())
            d.note_avatar_parameter("Drop", .6, observed_at=24.9)
            self.assertIn("预计比直立时下沉11.3厘米", d.body_state_text())
            d.note_avatar_parameter("Drop", 1.5, observed_at=25.)
            self.assertNotIn("预计比直立时下沉", d.body_state_text())

    def test_short_body_cue_distinguishes_knees_floor_and_movement(self):
        avatar = Avatar(
            capabilities={"torso": True}, torso_horizontal_param="Yaw", torso_vertical_param="Pitch",
            body_axes={"waist": ("Waist",), "pelvis": ("Side", "Forward", "Drop"),
                       "left_leg": ("L", "LK", "LA"), "right_leg": ("R", "RK", "RA")},
            foot_ground={"left_leg": ("Floor", .10)}, pelvis_drop_cm=((0., 0.), (.25, 2.), (1., 22.)),
        )
        d = Dispatcher(Mock(), avatar, Safety())
        sample = dict(Yaw=.25, Pitch=.4, Waist=-.2, Side=-.25, Forward=0., Drop=.6,
                      L=.2, LK=.4, LA=0., R=.2, RK=.5, RA=0., Floor=.16, Grounded=True,
                      VelocityX=0., VelocityZ=0.)
        d.note_avatar_sample(sample, observed_at=5.)
        cue = d.body_sense_text(5.1)
        for text in ("上身右转", "上身前俯", "腰向左弯", "骨盆偏左", "下沉约11.3厘米", "双膝弯曲", "左脚下方约6厘米"):
            self.assertIn(text, cue)
        self.assertNotIn("站稳", cue)
        d.note_avatar_sample(dict(sample, VelocityX=.4), observed_at=5.2)
        self.assertIn("正在移动", d.body_sense_text(5.2))
        self.assertNotIn("膝弯曲", d.body_sense_text(5.2))
        self.assertEqual(d.body_sense_text(6.), "")

    async def test_planted_rest_yields_before_a_single_leg_lift_and_stays_off_during_hold(self):
        axes = {"pelvis": ("Side", "Forward", "Drop"), "left_leg": ("L", "K", "A", "Out"),
                "right_leg": ("R", "RK", "RA", "ROut")}
        avatar = Avatar(body_axes=axes, support_per_drop=(-.45, .4, .9, .2), motion_tick_ms=12,
                        support_entry=(.04, 0., .05, .04, .1), foot_lift_param="Lift",
                        capabilities={"planted_stance": True})
        with self.assertRaisesRegex(ValueError, "planted_stance"):
            replace(avatar, support_entry=())
        for command in ("left_leg=800:0.38:0.65:0.22/hold", "pose_path=800:left_leg:0.38:0.65:0.22/hold"):
            with self.subTest(command=command):
                now = 10.
                params = {}
                osc = Mock()
                osc.set_param.side_effect = params.__setitem__
                d = Dispatcher(osc, avatar, Safety())
                d._start_motion = Mock()

                def tick():
                    nonlocal now
                    now += .012
                    d._motion_tick(now, now - .012)
                    return tuple(params.get(k, 0.) for k in ("Side", "Drop", "RA", "K"))

                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                    await d.apply(parse_control_line("<<idle=active balance=0.7:0>>"))
                    for _ in range(180):
                        side, drop, ankle, _ = tick()
                    self.assertGreater(side, .45)
                    self.assertGreaterEqual(drop, .04)
                    self.assertGreaterEqual(ankle, .1)
                    self.assertFalse((await d.apply(parse_control_line(f"<<{command}>>"))).blocked)
                    lift = [tick() for _ in range(220)]
                    # The rest point may land between two 12 ms samples.
                    self.assertLess(min(max(map(abs, row)) for row in lift), .001)
                    self.assertEqual(set(lift[-90:]), {(0., 0., 0., .65)})
                    await d.apply(parse_control_line("<<pose_path=850:left_leg:0:0:0/hold:200>>"))
                    rest = [tick() for _ in range(225)]
                    self.assertFalse(any(drop and knee > .4 for _, drop, _, knee in rest))
                    # After 850 ms travel + 200 ms hold, begin taking weight
                    # right away instead of waiting through a second rest.
                    self.assertGreater(rest[110][1], .005)
                    self.assertGreaterEqual(rest[-1][1], .04)
                    self.assertGreaterEqual(rest[-1][2], .1)

    async def test_crouching_mid_swing_finishes_only_the_airborne_step(self):
        avatar = Avatar(body_axes={"pelvis": ("Side", "Forward", "Drop"),
                                  "left_leg": ("L", "K", "A", "LeftOut"),
                                  "right_leg": ("R", "RK", "RA", "RightOut")},
                        foot_lift_param="Lift", motion_tick_ms=12,
                        support_per_drop=(-.45, .4, .9, .2), support_entry=(.04, 0., .05, .04, .1))
        squat = parse_control_line("<<pose_path=1150:pelvis:0:-.4:.8+left_leg:.3:.7:.1+right_leg:.3:.7:.1/hold>>")
        for swing, planted in (("left_leg", "right_leg"), ("right_leg", "left_leg")):
            with self.subTest(swing=swing):
                d = Dispatcher(Mock(), avatar, Safety())
                d._start_motion = Mock()
                now = 20.

                def sample():
                    nonlocal now
                    now += .012
                    d._advance_pose_paths(d._sample_pose_time(now))
                    return (d._pose_start(swing)[3], d._pose_start(planted)[3],
                            abs(d._pose_start("foot_lift")[0]), d._pose_start("pelvis")[2])

                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                    step = parse_control_line(f"<<pose_path=1000:{swing}:0:0:0:.65/900:{planted}:0:0:0:.65/hold>>")
                    self.assertFalse((await d.apply(step)).blocked)
                    old = sample()
                    for _ in range(200):
                        row = sample()
                        if .26 < row[0] < .39:
                            break
                        old = row
                    self.assertGreater(row[2], .4)
                    self.assertFalse((await d.apply(squat)).blocked)
                    rows = [sample() for _ in range(230)]
                    self.assertAlmostEqual(rows[0][0] - row[0], row[0] - old[0], delta=.005)
                    self.assertTrue(all(support == 0 for _, support, _, _ in rows))
                    self.assertTrue(all(lift > 0 or width == .65 for width, _, lift, _ in rows))
                    self.assertTrue(all(drop < .25 or lift == 0 for _, _, lift, drop in rows))
                    self.assertEqual(rows[-1], (.65, 0, 0, .8))

    async def test_lift_and_squat_pass_through_unloaded_feet_even_if_interrupted(self):
        avatar = Avatar(body_axes={"pelvis": ("Side", "Forward", "Drop"), "left_leg": ("L", "K", "A"),
                                   "right_leg": ("R", "RK", "RA")}, motion_tick_ms=12,
                        support_per_drop=(-.45, .4, .9, .2), support_entry=(.04, 0., .05, .04, .1))
        squat = parse_control_line("<<pose_path=1150:pelvis:0:-.4:.8+left_leg:.3:.7:.1+right_leg:.3:.7:.1/hold:900>>")
        lift = parse_control_line("<<right_leg=800:.5:.6:.2/hold>>")
        for interruption in (1, 12, 110):
            with self.subTest(tick=interruption):
                params = {}
                osc = Mock()
                osc.set_param.side_effect = params.__setitem__
                d = Dispatcher(osc, avatar, Safety())
                d._start_motion = Mock()
                now = 20.

                def sample(count):
                    nonlocal now
                    for _ in range(count):
                        now += .012
                        d._motion_tick(now, now - .012)
                        yield tuple(params.get(k, 0.) for k in ("Drop", "K", "RK"))

                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                    self.assertFalse((await d.apply(squat)).blocked)
                    list(sample(interruption))
                    self.assertFalse((await d.apply(lift)).blocked)
                    raised = list(sample(170))
                    self.assertEqual(raised[-1], (0., 0., .6))
                    self.assertFalse(any(drop and abs(l - r) > .01 for drop, l, r in raised))
                    self.assertFalse((await d.apply(squat)).blocked)
                    lowered = list(sample(150))
                    self.assertFalse(any(drop and abs(l - r) > .01 for drop, l, r in lowered))
                    self.assertAlmostEqual(lowered[-1][0], .8)

    async def test_each_change_of_support_in_one_path_uses_the_same_rest_marks(self):
        crouch = "1100:pelvis:0:-.4:.8+left_leg:.3:.7:.1+right_leg:.3:.7:.1"
        lift = "800:right_leg:.5:.6:.2"
        rise = "1200:pelvis:0:0:0+left_leg:0:0:0+right_leg:.5:.6:.2"
        for planted in (False, True):
            with self.subTest(planted=planted):
                avatar = Avatar(body_axes={"pelvis": ("X", "Z", "Drop"), "left_leg": ("L", "K", "A"),
                                           "right_leg": ("R", "RK", "RA"), "waist": ("Waist",)},
                                motion_tick_ms=12, capabilities={"planted_stance": planted},
                                support_per_drop=(-.45, .4, .9, .2), support_entry=(.04, 0., .05, .04, .1))
                values = {}
                osc = Mock()
                osc.set_param.side_effect = values.__setitem__
                d = Dispatcher(osc, avatar, Safety())
                d._start_motion = Mock()
                now = 30.

                def sample(count):
                    nonlocal now
                    for _ in range(count):
                        now += .012
                        d._motion_tick(now, now - .012)
                        yield tuple(values.get(k, 0.) for k in ("Drop", "K", "RK", "Waist"))

                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                    await d.apply(parse_control_line("<<idle=active balance=.6:0>>"))
                    list(sample(180))
                    path = f"700:waist:.3/hold:400/{lift}/hold:600/{crouch}/hold:600/{rise}/hold:600"
                    self.assertFalse((await d.apply(parse_control_line(f"<<pose_path={path}>>"))).blocked)
                    rows = list(sample(820))
                    if planted:
                        self.assertTrue(all(drop >= .04 for drop, *_ in rows[:80]))
                    squat = next(i for i, row in enumerate(rows) if row[0] >= .79)
                    raised = [i for i, row in enumerate(rows) if row == (0., 0., .6, .3)]
                    self.assertTrue(raised and raised[0] < squat < raised[-1])
                    # Restrict the check to the two actual transfers. While
                    # standing freely the knees can yield by different amounts.
                    for half in (rows[raised[0]:squat], rows[squat:raised[-1]]):
                        self.assertLess(min(max(row[:3]) for row in half), .001)
                        self.assertFalse(any(drop >= .04 and abs(l - r) > .01 for drop, l, r, _ in half))
                    if planted:
                        # A timed hold also lands the foot before resuming a loaded stance.
                        landing = rows[raised[-1]:]
                        self.assertLess(min(max(row[:3]) for row in landing), .001)
                        self.assertGreaterEqual(landing[-1][0], .04)

    def test_foot_ik_switch_preserves_lateral_weight_transfer_in_both_directions(self):
        entry = (.04, 0., .05, .04, .1)
        for sign in (-1, 1):
            up = dict(pelvis=(sign * .4, 0, 0), left_leg=(0., 0., 0.), right_leg=(0., 0., 0.))
            down = dict(pelvis=(sign * .41, -.36, .8), left_leg=(.32, .72, .16), right_leg=(.32, .72, .16))
            for a, b in ((up, down), (down, up)):
                via = support_waypoint(a, b, entry)
                self.assertAlmostEqual(via["pelvis"][0], sign * .4005)
                self.assertEqual(via["pelvis"][1:], (0., .04))

    def test_support_crossing_centres_a_straight_swing_leg_and_preserves_the_step_clock(self):
        entry = (.04, 0., .05, .04, .1)
        rest = dict(pelvis=(0., 0., 0.), left_leg=(0.,) * 4, right_leg=(0.,) * 4, foot_lift=(0.,))
        low = dict(rest, pelvis=(0., -.36, .8), left_leg=(.32, .72, .16, 0.), right_leg=(.32, .72, .16, 0.))
        swing = dict(rest, pelvis=(.28, 0., 0.), right_leg=(.64, .015, .1, 0.))
        land, down, _ = support_transfer(swing, low, entry, stepping=False, settling=False)
        _, up, lift = support_transfer(low, swing, entry, stepping=False, settling=False)
        self.assertEqual(land, rest)
        self.assertEqual(lift, rest)
        self.assertEqual(up, down)
        self.assertEqual(up["foot_lift"], (0.,))
        self.assertEqual(up["pelvis"], (0., 0., entry[0]))
        # A step in the same path provides its own intermediate footfalls.
        wide = dict(rest, left_leg=(0., 0., 0., .35))
        self.assertEqual(support_transfer(swing, wide, entry, stepping=True, settling=False), (rest, {}, {}))

    def test_closing_straight_legs_carries_the_ground_load_until_release(self):
        entry = (.04, 0., .05, .04, .1)
        bend = (.1, 0., .26, .2, .29)
        rest = dict(pelvis=(0.,) * 3, left_leg=(0.,) * 4, right_leg=(0.,) * 4, foot_lift=(0.,))
        wide = dict(rest, left_leg=(0., 0., 0., .42), right_leg=(0., 0., 0., .42))
        ordinary = foot_placement_steps(wide, rest, 900, entry)
        loaded = foot_placement_steps(wide, rest, 900, entry, bend)
        self.assertEqual(loaded[:-1], ordinary[:-1])
        landing = loaded[-1][1]
        self.assertEqual(landing["foot_lift"], (0.,))
        self.assertEqual(landing["left_leg"], landing["right_leg"])
        self.assertEqual(landing["left_leg"][3], 0.)
        self.assertAlmostEqual(landing["left_leg"][1], bend[3] * landing["pelvis"][2] / bend[0])
        self.assertTrue(support_waypoint(landing, rest, entry, bend))
        # An existing bend, an explicit target or an outward step stays authored.
        bent = dict(wide, left_leg=(.18, .37, .1, .42))
        for start, end in ((bent, rest), (rest, wide), (wide, dict(rest, pelvis=(0., 0., .3)))):
            self.assertEqual(foot_placement_steps(start, end, 900, entry, bend),
                             foot_placement_steps(start, end, 900, entry))

    def test_loaded_support_is_optional_and_continuous_at_partial_depth(self):
        entry = (.04, 0., .05, .04, .1)
        bend = (.1, -.01, .26, .2, .29)
        rest = {"pelvis": (0., 0., 0.), "left_leg": (0., 0., 0.), "right_leg": (0., 0., 0.)}

        def crouch(drop, knee):
            return {"pelvis": (.4, -.3, drop), "left_leg": (.3, knee, .1), "right_leg": (.3, knee, .1)}

        deep = crouch(.8, .7)
        forward = support_waypoint(rest, deep, entry, bend)
        self.assertEqual(forward, support_waypoint(deep, rest, entry, bend))
        self.assertEqual(forward["pelvis"], (.05, bend[1], bend[0]))
        self.assertEqual(forward["left_leg"], bend[2:])
        self.assertEqual(support_waypoint(rest, deep, entry)["left_leg"], entry[2:])
        self.assertFalse(support_waypoint(rest, dict(deep, right_leg=(0., 0., 0.)), entry, bend))
        for i in range(1, 100):
            low = crouch(.04 + i / 200, .04 + i / 100)
            via = support_waypoint(low, rest, entry, bend)
            self.assertLess(via["pelvis"][2], low["pelvis"][2])
            self.assertLess(via["left_leg"][1], low["left_leg"][1])
            if i > 1:
                self.assertLess(math.dist(previous, via["left_leg"]), .025)
            previous = via["left_leg"]

    def test_loaded_support_requires_a_measured_standing_entry(self):
        avatar = Avatar(support_per_drop=(-.45, .4, .9, .2))
        bend = (.1, -.01, .26, .2, .29)
        with self.assertRaisesRegex(ValueError, "support_bend"):
            replace(avatar, support_bend=bend)
        avatar = replace(avatar, support_entry=(.04, 0., .05, .04, .1))
        for bad in [(.1,), (.04, 0., .26, .2, .29), (.1, 0., .26, .04, .29), (*bend[:4], float("nan"))]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "support_bend"):
                replace(avatar, support_bend=bad)

    def test_alignment_leaves_held_axes_wide_stances_and_airborne_feet_alone(self):
        start = dict(pelvis=(.15, -.01, .001), left_leg=(.04, .08, .01, 0.),
                     right_leg=(0., .004, .001, 0.), foot_lift=(0.,))
        crouch = dict(start, pelvis=(.15, -.3, .7), left_leg=(.3, .68, .12, 0.), right_leg=(.3, .68, .12, 0.))
        self.assertEqual(balance_origin(start, crouch)["pelvis"], (.15, 0., 0.))
        self.assertFalse(balance_origin(crouch, start))
        wider = dict(start, left_leg=(0., 0., 0., .4))
        self.assertFalse(balance_origin(wider, crouch))
        self.assertFalse(balance_origin(dict(start, foot_lift=(-.25,)), wider))

    def test_calibrated_step_loads_both_soles_before_lifting_then_preserves_the_support_foot(self):
        entry = (.04, -.01, .05, .04, .1)
        start = dict(pelvis=(0., 0., 0.), left_leg=(0.,) * 4, right_leg=(0.,) * 4, foot_lift=(0.,))
        wide = dict(start, left_leg=(0., 0., 0., .3), right_leg=(0., 0., 0., .4))
        poses = [pose for _, pose in foot_placement_steps(start, wide, 1800, entry)]
        self.assertEqual(poses[0]["pelvis"], (0., -.01, .04))
        for side in ("left_leg", "right_leg"):
            self.assertEqual(poses[0][side], (*entry[2:], 0.))
        for direction, side, planted in ((-1, "left_leg", "right_leg"), (1, "right_leg", "left_leg")):
            swing = next(i for i, p in enumerate(poses) if direction * p["foot_lift"][0] > 0)
            self.assertEqual(poses[swing - 1]["foot_lift"], (0.,))
            self.assertLess(direction * poses[swing - 1]["pelvis"][0], -.3)
            self.assertEqual(poses[swing][side][3], 0.)
            travel = next(i for i, p in enumerate(poses) if p[side][3] == wide[side][3])
            self.assertGreater(direction * poses[travel]["foot_lift"][0], .2)
            self.assertEqual(poses[travel + 1]["foot_lift"], (0.,))
            self.assertEqual(poses[travel][planted], poses[swing - 1][planted])
        bent = dict(start, right_leg=(0., .5, 0., 0.))
        steps = foot_placement_steps(bent, dict(bent, left_leg=wide["left_leg"]), 900, entry)
        self.assertTrue(all(p["right_leg"] == bent["right_leg"] for _, p in steps))

    async def test_balance_crosses_foot_ik_at_rest_in_both_directions_while_waist_keeps_moving(self):
        axes = {"pelvis": ("Side", "Forward", "Drop"), "left_leg": ("L", "K", "A", "Out"),
                "right_leg": ("R", "RK", "RA", "ROut"), "waist": ("Waist",)}
        avatar = Avatar(standing_hip_scale=.25, support_per_drop=(-.45, .4, .9, .2),
                        support_entry=(.04, 0., .05, .04, .1), body_axes=axes, foot_lift_param="Lift")
        for goal in ("pelvis:0:-0.4:0.86+left_leg:0.32:0.75:0.15+right_leg:0.32:0.75:0.15", "left_leg:0:0:0:0.4"):
            d = Dispatcher(Mock(), avatar, Safety())
            d._start_motion = Mock()
            now = 20.

            def tick():
                nonlocal now
                now += .012
                pose = d._sample_pose_time(now)
                d._advance_motion(now, elapsed=.012)
                d._advance_pose_handoff(pose)
                d._advance_posture(now, pose, .012)

            with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                await d.apply(parse_control_line("<<idle=active balance=0.8:0.1>>"))
                for _ in range(150):
                    tick()
                self.assertGreater(d._pose_start("pelvis")[0], .08)
                initial_waist = d._pose_start("waist")[0]
                result = await d.apply(parse_control_line(f"<<pose_path=1000:{goal}+waist:0.4/hold:2000>>"))
                self.assertFalse(result.blocked)
                for _ in range(80):
                    tick()
                    if abs(d._pose_start("foot_lift")[0]) > .001 or d._pose_start("pelvis")[2] > .006:
                        break
                else:
                    self.fail("Never reached the planted motion")
                self.assertLess(abs(d._pose_start("pelvis")[0]), .005)
                self.assertLess(abs(d._pose_start("left_leg")[1] - d._pose_start("right_leg")[1]), .005)
                self.assertGreater(d._pose_start("waist")[0], initial_waist + .01)
                for _ in range(180):
                    tick()
                self.assertAlmostEqual(d._pose_start("waist")[0], .4)
                if goal.startswith("pelvis"):
                    self.assertAlmostEqual(d._pose_start("pelvis")[2], .86)
                else:
                    self.assertAlmostEqual(d._pose_start("left_leg")[3], .4)
                # A timed hold must also release support without a second command.
                rest_ticks = 0
                for _ in range(310):
                    tick()
                    if all(abs(v) < .003 for key in ("pelvis", "left_leg", "right_leg", "foot_lift")
                           for v in d._pose_start(key)):
                        rest_ticks += 1
                self.assertGreaterEqual(rest_ticks, 2)
                self.assertGreater(d._pose_start("pelvis")[0], .08)
                self.assertEqual(d._pose_start("left_leg")[3], 0.)
                self.assertEqual(d._pose_start("foot_lift"), (0.,))

                # An upper-body prelude is not the first step. Start aligning
                # at the actual leg command and keep the waist at its goal.
                result = await d.apply(parse_control_line(f"<<pose_path=750:waist:0.35/hold:1200/900:{goal}>>"))
                self.assertFalse(result.blocked)
                for _ in range(155):
                    tick()
                    self.assertLess(d._pose_start("pelvis")[2], .006)
                    self.assertEqual(d._pose_start("foot_lift"), (0.,))
                for _ in range(100):
                    tick()
                    if d._pose_start("pelvis")[2] > .006:
                        break
                else:
                    self.fail("The delayed leg motion did not start")
                self.assertAlmostEqual(d._pose_start("waist")[0], .35)
                self.assertLess(abs(d._pose_start("pelvis")[0]), .005)
                self.assertLess(abs(d._pose_start("left_leg")[1] - d._pose_start("right_leg")[1]), .005)

    async def test_holding_one_foot_does_not_hold_a_sample_of_free_balance(self):
        axes = {"pelvis": ("Side", "Forward", "Drop"), "left_leg": ("L", "K", "A", "Out"),
                "right_leg": ("R", "RK", "RA", "ROut")}
        avatar = Avatar(standing_hip_scale=.25, support_per_drop=(-.45, .4, .9, .2),
                        support_entry=(.04, 0., .05, .04, .1), body_axes=axes, foot_lift_param="Lift")
        d = Dispatcher(Mock(), avatar, Safety())
        d._start_motion = Mock()
        now = 10.

        def tick(count):
            nonlocal now
            for _ in range(count):
                now += .012
                pose = d._sample_pose_time(now)
                d._advance_motion(now, elapsed=.012)
                d._advance_posture(now, pose, .012)

        with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
            await d.apply(parse_control_line("<<idle=active balance=0.8:0>>"))
            tick(160)
            self.assertGreater(d._pose_start("pelvis")[0], .08)
            await d.apply(parse_control_line("<<left_leg=800:0:0:0:0.3/hold>>"))
            tick(260)
            await d.apply(parse_control_line("<<balance=-0.8:0>>"))
            tick(200)
            self.assertLess(d._pose_start("pelvis")[0], -.08)
            self.assertAlmostEqual(d._pose_start("left_leg")[3], .3)
            # A temporary closure returns to the held width. An explicit release stays closed.
            for command, width, minimum_rest in (("pose_path=800:left_leg:0:0:0:0/hold:240", .3, 18),
                                                 ("left_leg=release", 0., 2)):
                result = await d.apply(parse_control_line(f"<<{command}>>"))
                self.assertFalse(result.blocked)
                rest_ticks = 0
                depth = avatar.support_entry[0] if width else 0.
                for _ in range(380):
                    tick(1)
                    side, forward, drop = d._pose_start("pelvis")
                    if (max(abs(side), abs(forward), abs(drop - depth)) < .003
                            and all(abs(v) < .003 for key in ("left_leg", "right_leg", "foot_lift")
                                    for v in d._pose_start(key))):
                        rest_ticks += 1
                self.assertGreaterEqual(rest_ticks, minimum_rest)
                self.assertAlmostEqual(d._pose_start("left_leg")[3], width)
                self.assertLess(d._pose_start("pelvis")[0], -.08)

            # Releasing one foot must not pull an independently held foot back to centre.
            await d.apply(parse_control_line("<<right_leg=800:0:0:0:0.25/hold>>"))
            tick(250)
            for command in ("left_leg=800:0:0:0:0.3/hold", "left_leg=release"):
                result = await d.apply(parse_control_line(f"<<{command}>>"))
                self.assertFalse(result.blocked)
                for _ in range(250):
                    tick(1)
                    self.assertAlmostEqual(d._pose_start("right_leg")[3], .25)
            self.assertEqual(d._pose_start("left_leg")[3], 0.)

    async def test_changing_the_leading_foot_does_not_release_support_in_the_middle(self):
        axes = {"pelvis": ("Side", "Forward", "Drop"), "left_leg": ("L", "K", "A", "Out"),
                "right_leg": ("R", "RK", "RA", "ROut")}
        avatar = Avatar(support_per_drop=(-.45, .4, .9, .2), support_entry=(.04, -.01, .05, .04, .1),
                        body_axes=axes, foot_lift_param="Lift")
        d = Dispatcher(Mock(), avatar, Safety())
        d._start_motion = Mock()
        now = 10.
        with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
            result = await d.apply(parse_control_line(
                "<<pose_path=900:left_leg:0:0:0:0.32/hold:450/900:left_leg:0:0:0:0/hold:240/"
                "900:right_leg:0:0:0:0.28/hold:450>>"))
            self.assertFalse(result.blocked)
            samples = []
            for _ in range(800):
                now += .012
                d._advance_posture(now, d._sample_pose_time(now), .012)
                samples.append((d._pose_start("left_leg")[3], d._pose_start("right_leg")[3],
                                d._pose_start("pelvis")[2]))
        left = next(i for i, (l, _, _) in enumerate(samples) if l > .3)
        right = next(i for i, (_, r, _) in enumerate(samples) if r > .25)
        self.assertLess(left, right)
        closed = [depth for l, r, depth in samples[left:right] if l == r == 0.]
        self.assertGreaterEqual(len(closed), 18)
        self.assertGreaterEqual(min(closed), avatar.support_entry[0] - .001)
        self.assertEqual(samples[-1], (0., 0., 0.))

    async def test_planted_transition_uses_measured_descent_and_preserves_hold(self):
        axes = {"pelvis": ("Side", "Forward", "Drop"), "left_leg": ("L", "K", "A"),
                "right_leg": ("R", "RK", "RA")}
        avatar = Avatar(support_per_drop=(-.45, .4, .9, .2), pelvis_drop_cm=((0, 0), (.25, 2), (1, 22)),
                        support_entry=(.04, 0., .05, .04, .1), body_axes=axes)
        for bad in ([(0, 0), (.5, 2)], [(0, 0), (.7, 4), (1, 3)], [(0, 0), (1, math.nan)]):
            with self.assertRaises(ValueError):
                replace(avatar, pelvis_drop_cm=bad)

        async def samples(knee, *, direct=False):
            dispatcher = Dispatcher(Mock(), avatar, Safety())
            dispatcher._start_motion = Mock()
            command = f"<<pose_path=1200:pelvis:0:0:0.8+left_leg:0.4:0.75:0.1+right_leg:0.4:{knee}:0.1/hold:800>>"
            if direct:
                command = ("<<pelvis=1200:0:0:0.8/hold:800 left_leg=1200:0.4:0.75:0.1/hold:800 "
                           f"right_leg=1200:0.4:{knee}:0.1/hold:800>>")
            with patch("aiplayer.motion.controller.time.monotonic", return_value=10.):
                self.assertFalse((await dispatcher.apply(parse_control_line(command))).blocked)
            frames = []
            for tick in range(190):
                dispatcher._advance_pose_paths(10 + tick / 60)
                frames.append({key: dispatcher._pose_start(key) for key in axes})
            return frames

        frames = await samples(.75)
        self.assertEqual(frames, await samples(.75, direct=True))
        other = await samples(.749)
        self.assertLess(max(math.dist(a["pelvis"], b["pelvis"]) for a, b in zip(frames, other)), .001)
        for i in (72, 90, 119):
            self.assertEqual(frames[i]["pelvis"], (0, -.36, .8))
            self.assertEqual(frames[i]["left_leg"], (.32, .72, .16))
        self.assertEqual(frames[-1]["pelvis"], (0, 0, 0))
        knee_onset = next(v for v in frames if v["left_leg"][1] >= .03)
        self.assertLess(knee_onset["pelvis"][2], .05)
        self.assertGreater(knee_onset["left_leg"][2], .065)
        heights = [8*x if x < .25 else 2 + 20*(x-.25)/.75 for _, _, x in (v["pelvis"] for v in frames)]
        self.assertLess(max(abs(a - 2*b + c) for a, b, c in zip(heights, heights[1:], heights[2:])), .11)


class YawTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.avatar = Avatar(motion_tick_ms=12, motion_ramp_ms=260, look_horizontal_min_power=.6)
        self.safety = Safety(head_max_ms=3000)
        self.d = Dispatcher(Mock(), self.avatar, self.safety)
        self.d._start_motion = Mock()

    def turn(self, value):
        return Guard(self.safety).clamp(parse_control_line(f"<<head={value}>>"))

    async def start(self, command):
        with patch("aiplayer.motion.controller.time.monotonic", return_value=10.):
            return await self.d.apply(self.turn(command))

    def test_angle_is_not_a_timed_head_pulse_or_delayed_speech_cue(self):
        plan = self.turn("left:80°")
        self.assertEqual(plan.head_degrees, 80)
        first, later = plan.split_for_speech()
        self.assertEqual(first.head_degrees, 80)
        self.assertEqual(first.head_ms, 3000)
        self.assertFalse(later.has_body_action())
        for bad in ("up:90deg", "right:0deg", "left:361deg", "right:nandeg", "left:80deg:450", "left:80", "left:90degrees"):
            self.assertIn("view", self.turn(bad).blocked)
            self.assertEqual(self.turn(bad).head, "none")
        normal = self.turn("right:soft:650")
        self.assertEqual((normal.head_power, normal.head_ms, normal.head_degrees), (.35, 650, 0))
        combined = parse_control_line("<<move=forward:soft:500 head=left:80deg>>")
        initial, delayed = combined.split_for_speech()
        self.assertEqual((initial.move, initial.ms), ("forward", 500))
        self.assertFalse(delayed.has_body_action())

    def test_fast_yaw_query_accepts_zero_and_falls_back_to_the_parameter_tree(self):
        with patch("aiplayer.osc._query_json", return_value={"VALUE": [0.]}) as query:
            self.assertEqual(query_motion_parameters(9002, ("AngularY",)), {"AngularY": 0.})
            query.assert_called_once_with(9002, "/avatar/parameters/AngularY")
        tree = {"CONTENTS": {"AngularY": {"VALUE": [-85.]}, "Unused": {"VALUE": [1.]}}}
        with patch("aiplayer.osc._query_json", side_effect=[{}, tree]) as query:
            self.assertEqual(query_motion_parameters(9002, ("AngularY",)), {"AngularY": -85.})
            query.assert_called_with(9002, "/avatar/parameters")

    async def test_missing_feedback_releases_an_old_timed_turn(self):
        await self.start("right:normal:1200")
        self.d._advance_motion(10.)
        self.assertGreater(self.d._look.horizontal, 0)
        result = await self.start("left:80deg")
        self.assertIn(("view", "missing_live_angular_velocity"), result.blocked)
        self.d._advance_motion(10.012)
        self.assertEqual(self.d._look.horizontal, 0)
        self.assertNotIn("朝向与镜头输入：", self.d.body_state_text())

    async def test_horizontal_turn_never_inherits_the_previous_pitch_ramp(self):
        for command in ("head=left:normal:500", "head=right:180deg", "view_path=left:soft:900",
                        "motion_path=head:right:normal:400"):
            with self.subTest(command=command):
                self.setUp()
                await self.start("down:soft:700")
                for i in range(13):
                    self.d._advance_motion(10 + i * .012)
                self.assertLess(self.d._look.vertical, -.3)
                self.d.note_avatar_parameter("AngularY", 0., observed_at=10.16)
                with patch("aiplayer.motion.controller.time.monotonic", return_value=10.16):
                    plan = Guard(self.safety).clamp(parse_control_line(f"<<{command}>>"))
                    receipt = await self.d.apply(plan)
                self.assertTrue(receipt.any_dispatched)
                for i in range(14):
                    now = 10.16 + .012 * i
                    self.d.note_avatar_parameter("AngularY", 0., observed_at=now)
                    self.d._advance_motion(now)
                    self.assertEqual(self.d._look.vertical, 0.)
                self.assertNotEqual(self.d._look.horizontal, 0.)
                # A previous receipt must be valid input for the same control.
                again = parse_control_line(f"<<{receipt.details[0]}>>")
                self.assertFalse(again.blocked)
                self.assertEqual(again.head, plan.head)
                self.assertEqual(again.head_degrees, plan.head_degrees)
                self.assertEqual(again.view_path, plan.view_path)
                self.assertEqual(again.motion_path, plan.motion_path)

    async def test_results_follow_turn_completion_and_do_not_count_as_dialogue(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latency.jsonl"
            log = LatencyLog(path)
            self.d = Dispatcher(Mock(), self.avatar, self.safety, on_turn_end=log.add_turn_result)
            self.d._start_motion = Mock()
            yaw = await self.simulate_turn(-90, lambda s: 175 * s, lag=2)
            self.d.note_avatar_parameter("AngularY", 0., observed_at=14.)
            with patch("aiplayer.motion.controller.time.monotonic", return_value=14.):
                await self.d.apply(self.turn("right:180deg"))
                await self.d.apply(self.turn("center"))
            self.assertFalse(path.exists())
            records = (path.parent / "turns.jsonl").read_text(encoding="utf8").splitlines()
            turned, cancelled = map(json.loads, records)
            self.assertEqual(turned["target_deg"], -90.)
            self.assertAlmostEqual(turned["estimate_deg"], yaw, delta=.1)
            self.assertEqual(turned["result"], "已收住输入")
            self.assertGreater(turned["samples"], 10)
            self.assertEqual(cancelled["target_deg"], 180.)
            self.assertIsNone(cancelled["estimate_deg"])
            self.assertIn("停止", cancelled["result"])

    async def test_never_guesses_without_current_feedback(self):
        for at, rate in [(8., 0.), (10., math.nan), (10., True)]:
            self.d.note_avatar_parameter("AngularY", rate, observed_at=at)
            receipt = await self.start("right:90deg")
            self.assertIn(("view", "missing_live_angular_velocity"), receipt.blocked)
            self.assertFalse(receipt.any_dispatched)
        self.d.note_avatar_parameter("AngularY", 0., observed_at=10.)
        await self.start("left:90deg")
        self.d._advance_motion(10.6)
        self.assertFalse(self.d.tracking_turn)
        self.assertEqual(self.d._look.horizontal, 0)

    async def simulate_turn(self, target, speed, lag, start=10.):
        self.d.note_avatar_parameter("AngularY", 0., observed_at=start)
        side = "right" if target > 0 else "left"
        with patch("aiplayer.motion.controller.time.monotonic", return_value=start):
            response = await self.d.apply(self.turn(f"{side}:{abs(target)}deg"))
        self.assertTrue(response.any_dispatched)
        self.assertFalse(response.confirmed)
        yaw, queue = 0., [0.] * (lag + 1)
        for frame in range(260):
            now = start + frame * .012
            rate = speed(queue.pop(0))
            yaw += rate * .012
            self.d.note_avatar_parameter("AngularY", rate, observed_at=now)
            self.d._advance_motion(now)
            queue.append(self.d._look.horizontal)
            if not self.d.tracking_turn and not any(queue):
                break
        return yaw

    async def test_calibrated_turn_keeps_observation_and_input_estimates_separate(self):
        # The desktop starts moving above half input. The reported rate in
        # this simulation overstates the physical turn by 60 percent.
        def desktop(stick):
            return math.copysign(max(0., abs(stick) - .5) * 400., stick)

        avatar = replace(self.avatar, turn_deadzone=.5, turn_max_dps=200.)
        results = []
        self.d = Dispatcher(Mock(), avatar, self.safety, on_turn_end=lambda turn, at: results.append(turn))
        self.d._start_motion = Mock()
        for index, target in enumerate((-90, 180, -80)):
            observed = await self.simulate_turn(target, lambda s: desktop(s) * 1.6, lag=2, start=10.+4*index)
            self.assertEqual(results[-1].result, "已收住输入")
            self.assertAlmostEqual(observed / 1.6, target, delta=2.)
            self.assertAlmostEqual(results[-1].estimate, observed / 1.6, delta=.3)
            self.assertAlmostEqual(results[-1].angle, observed, delta=.3)
            self.assertAlmostEqual(results[-1].response_ratio, 1.6, delta=.01)
            self.assertIn("实际转角待确认", results[-1].describe())
        for i, factor in enumerate((.50, .75, 1., 1.25)):
            await self.simulate_turn(90, lambda s: desktop(s) * factor, lag=2, start=22.+4*i)
            self.assertAlmostEqual(results[-1].response_ratio, factor, delta=.01)
            self.assertEqual(results[-1].estimates_disagree, factor != 1.)
            self.assertAlmostEqual(results[-1].estimate, 90., delta=1.)
        await self.simulate_turn(90, lambda s: 0., lag=0, start=38.)
        self.assertIsNone(results[-1].response_ratio)
        self.assertIn("未检测到有效转速", results[-1].result)
        self.assertIsNone(results[-1].estimate)
        await self.simulate_turn(-90, lambda s: -desktop(s), lag=1, start=42.)
        self.assertIn("相反", results[-1].result)
        self.assertIsNone(results[-1].estimate)

    async def test_learns_braking_on_repeated_turns_and_resets_for_a_new_avatar(self):
        def digital(stick):
            return math.copysign(175., stick) if abs(stick) > .44 else 0.

        errors = []
        for i, target in enumerate([90, -80] * 3):
            yaw = await self.simulate_turn(target, digital, lag=2, start=10. + i * 4)
            errors.append(abs(yaw - target))
        self.assertLess(max(errors[-2:]), min(errors[:2]))
        self.assertLess(max(errors[-2:]), 2.)
        self.d.note_avatar_change()
        self.assertAlmostEqual(await self.simulate_turn(90, digital, lag=2), 90 + errors[0])

    async def test_angle_servo_against_independent_virtual_player(self):
        for target, gain, lag in ((90, 170, 0), (-80, 110, 2), (90, 245, 3), (-180, 195, 1)):
            with self.subTest(target=target, gain=gain):
                self.setUp()
                yaw = await self.simulate_turn(target, lambda s: gain * s if abs(s) > .54 else 0., lag)
                self.assertAlmostEqual(yaw, target, delta=3.5)
                self.assertFalse(self.d.tracking_turn)
                self.assertIn("按游戏转速累计估计", self.d.body_state_text())
                self.assertNotIn("确认到位", self.d.body_state_text())

    async def test_feedback_loss_and_interruption_release_the_stick(self):
        for kind in ("stale", "gap", "reverse", "no_motion", "new", "avatar", "stop"):
            with self.subTest(kind=kind):
                self.setUp()
                self.d.note_avatar_parameter("AngularY", 0., observed_at=10.)
                await self.start("left:80deg")
                for i in range(15):
                    at = 10. + .012 * i
                    self.d.note_avatar_parameter("AngularY", 0., observed_at=at)
                    self.d._advance_motion(at)
                self.assertLess(self.d._look.horizontal, 0)
                if kind == "avatar":
                    self.d.note_avatar_change()
                elif kind == "stop":
                    await self.d.apply(ActionPlan(idle="still"))
                elif kind == "new":
                    await self.start("center")
                elif kind == "reverse":
                    self.d.note_avatar_parameter("AngularY", 120., observed_at=10.20)
                elif kind == "no_motion":
                    for t in [10.25, 10.35, 10.46, 10.50]:
                        self.d.note_avatar_parameter("AngularY", 0., observed_at=t)
                        self.d._advance_motion(t)
                elif kind == "gap":
                    self.d.note_avatar_parameter("AngularY", -120., observed_at=10.40)
                self.d._advance_motion(10.21 if kind == "reverse" else 10.52)
                self.assertEqual(self.d._look.horizontal, 0.)
                self.assertFalse(self.d.tracking_turn)


def synthetic_arm(sign, *, shoulder_range=0.):
    """An artificial rig with two yaw joints and an independent wrist."""
    def y_rot(angle):
        return [0., math.sin(angle / 2), 0., math.cos(angle / 2)]

    values = [-1., 0., 1.]
    shoulder = [y_rot(sign * shoulder_range * i) for i in values]
    upper = [[[y_rot(0)] * 3 for _ in values] for _ in values]
    lower = [[[y_rot(sign * (.7 - i))] * 3 for _ in values] for i in (0., .5, 1.)]
    wrist = [y_rot(i) for i in values]
    return dict(
        base=[sign * .08, .15, 0.], offsets=[[0., 0., 0.], [0., -.19, .08],
                                          [-sign * .08, .19, .1], [0., 0., .03]],
        hand_axes=[[0, 1, 0], [-sign, 0, 0]], grid=[shoulder, upper, lower, wrist],
    )


def lifting_arm(sign, scale=1.):
    """A planar arm with a lift-dependent elbow and a rotating wrist."""
    def rotation(angle):
        return [0., 0., sign * math.sin(angle / 2), math.cos(angle / 2)]

    knots = [i / 4 for i in range(5)]
    shoulder = [rotation(.2 * (k - .5)) for k in knots]
    upper = [[[rotation(k * math.pi)] * 5] * 5 for k in knots]
    lower = [[[[rotation(2.65 * b + .16 * (1 - k))] * 5] * 5 for b in knots] for k in knots]
    wrist = [rotation(2 * k - 1) for k in knots]
    return dict(
        base=[sign * .085 * scale, .155 * scale, 0.],
        offsets=[[0., -length * scale, 0.] for length in (0., .21, .19, .04)],
        tip=[0., -.10 * scale, 0.], hand_axes=[[0, -1, 0], [-sign, 0, 0]],
        grid=[shoulder, upper, lower, wrist],
    )


def lifting_rig(parameters, scale=1.):
    def cm(*xyz):
        return [p * scale / 100 for p in xyz]

    head = dict(centre=cm(0, 31, 0), radii=cm(7, 9, 7), crown=cm(0, 40, 0),
                forehead=cm(0, 34, 6), left_cheek=cm(-4, 29, 5), right_cheek=cm(4, 29, 5))
    return dict(version=2, parameters=parameters, head=head,
                left=lifting_arm(-1, scale), right=lifting_arm(1, scale))


class PalmCommandTests(unittest.TestCase):
    def test_two_pairs_of_tips_share_a_bounded_hold(self):
        goal = PalmGoal.parse("frame:index:2200", 3000)
        self.assertEqual(goal.sides, ("left", "right"))
        self.assertEqual(goal.frame_digit, "index")
        self.assertEqual(goal.hold_ms, 2200)
        for text in ("frame:thumb", "frame:index:99", "frame:ring:3001", "frame:index+right:up"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                PalmGoal.parse(text, 3000)

    def test_mirrored_offsets_and_independent_targets(self):
        goal = PalmGoal.parse("both:cheek:2:1:3:in:800", 30000)
        self.assertTrue(goal.mirrored)
        self.assertEqual([t.offset_cm for t in goal.targets], [(-2, 1, 3), (2, 1, 3)])
        self.assertEqual([t.facing for t in goal.targets], ["in", "in"])
        self.assertEqual(goal.hold_ms, 800)
        goal = PalmGoal.parse("right:up+left:tips:forehead:-4:0:2:out:tipin:1800", 30000)
        self.assertEqual([t.side for t in goal.targets], ["left", "right"])
        self.assertFalse(goal.mirrored)
        self.assertTrue(goal.targets[0].tips)
        self.assertEqual(goal.targets[1].elbow, "straight")
        self.assertEqual(goal.hold_ms, 1800)
        self.assertEqual(PalmGoal.parse("0cm", 30000).gap_cm, 0)

    def test_reject_ambiguous_or_unbounded_targets(self):
        for value in ("both:up+left:up", "left:up+left:side", "right:tips", "both:tips:up",
                      "both:cheek:-2:1:3", "left:up:1500+right:forward", "both:up:99", "left:up:30001",
                      "right:cheek:1:2", "left:shoulder:0:1:2:wrong", "left:up+right:forward+both:up",
                      "left:tips:current:0:2:0", "right:index:current:1:1:1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                PalmGoal.parse(value, 30000)


@unittest.skipIf(np is None, "Arm calibration requires the optional NumPy and SciPy dependencies")
class PalmTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        axes = [f"A{i}" for i in range(12)]
        data = dict(version=1, parameters=axes, left=synthetic_arm(-1), right=synthetic_arm(1))
        (self.root / "rig.json").write_text(json.dumps(data), encoding="utf-8")
        (self.root / "rig.toml").write_text(
            '[motion]\narm_calibration="rig.json"\n[arm_axes.left]\nlift="A0"\nbend="A1"\nwrist="A2"\n'
            'reach="A3"\ntwist="A4"\n[arm_axes.right]\nlift="A6"\nbend="A7"\nwrist="A8"\nreach="A9"\n'
            'twist="A10"\n[body_axes]\nleft_shoulder=["A5"]\nright_shoulder=["A11"]\n'
            'left_fingers=["GripL","IndexL"]\nright_fingers=["GripR","IndexR"]\n', encoding="utf-8",
        )
        self.avatar = load_config(self.root / "config.toml", avatar_profile="rig.toml").avatar
        self.d = Dispatcher(Mock(), self.avatar, Safety())
        self.d._start_motion = Mock()

    def lifting_avatar(self, scale=1.):
        path = self.root / "lifting.json"
        path.write_text(json.dumps(lifting_rig(self.avatar.arm_model.parameters, scale)), encoding="utf-8")
        return replace(self.avatar, arm_calibration=str(path))

    def test_prepare_exports_the_configured_finger_layout(self):
        import sys
        from tools.calibrate_arms import main

        profile = self.root / "rig.toml"
        destination = self.root / "measure"
        for width in (2, 7):
            names = [f"Digit{i}" for i in range(width * 2)]
            profile.write_text(profile.read_text().partition("left_fingers=")[0]
                               + f"left_fingers={names[:width]}\nright_fingers={names[width:]}\n")
            with patch.object(sys, "argv", ["calibrate_arms", str(profile), str(destination), "--prepare"]):
                main()
            self.assertEqual((destination / "finger-axes.txt").read_text().splitlines(), names)

    def test_planner_sees_calibrated_direction_limits_before_reaching(self):
        restricted = motion_control_instructions(self.avatar, True)
        self.assertIn("向上 不可达/不可达", restricted)
        avatar = self.lifting_avatar()
        prompt = motion_control_instructions(avatar, True)
        self.assertIn("向上 0°/0°", prompt)
        goal = PalmGoal.parse("both:up:1800", 30000)
        model = avatar.arm_model
        _, axes, _ = model.path(goal, (0.,) * 12)
        self.assertEqual(model.result(goal, axes).count("最多0°"), 2)
        self.assertIsNone(self.avatar.arm_model.path(goal, (0.,) * 12))

    def test_coarse_axes_can_require_another_wrist_angle_even_for_an_easy_continuous_fit(self):
        avatar = replace(self.lifting_avatar(), arm_bits=(4, 4, 5, 4, 4, 4))
        model = avatar.arm_model
        for side, x in (("left", -27), ("right", 27)):
            with self.subTest(side=side):
                goal = PalmGoal.parse(f"{side}:tips:{x}:18:0:1200", 30000)
                for start in ((0.,) * 6, (1.,) * 6, (.1, .7, .9, .4, .2, -.8)):
                    via, axes, _ = model.path(goal, start)
                    self.assertNotIn((0.,) * 6, via)
                    arm = getattr(model, side)
                    self.assertLess(math.dist(arm.forward(axes).tip, (x / 100, .18, 0.)), .02 * arm.length)
                    for value, levels in zip(axes, model.levels):
                        self.assertAlmostEqual(value * levels, round(value * levels))

    async def test_reach_can_share_one_shape_or_leave_a_timed_hand_path_alone(self):
        d = Dispatcher(Mock(), self.lifting_avatar(), Safety())
        d._start_motion = Mock()
        plan = parse_control_line("<<palms=both:up:1700 left_fingers=400:0.7:0.2 right_fingers=300:1:0/hold>>")
        reply = await d.apply(plan)
        self.assertCountEqual(reply.dispatched, ("palms", "left_fingers", "right_fingers"))
        hold = d._palm_hold
        d._advance_pose_paths(hold.end - .1)
        self.assertEqual(d._pose_start("left_fingers"), (.7, .2))
        self.assertEqual(d._pose_start("right_fingers"), (1., 0.))
        d._observe_palms(hold.end - .1, hold.end - .1)
        self.assertIs(d._palm_hold, hold)
        d._advance_pose_paths(hold.end + 5.)
        self.assertEqual(d._pose_start("left_fingers"), (0., 0.))
        self.assertEqual(d._pose_start("right_fingers"), (1., 0.))

    async def test_named_tip_requires_calibration_and_a_stable_shape(self):
        command = "palms=right:index:16:14:25:1300"
        reply = await self.d.apply(parse_control_line(f"<<{command}>>"))
        self.assertEqual(dict(reply.blocked)["palms"], "missing_finger_calibration")
        self.assertNotIn("palms", reply.dispatched)
        d = Dispatcher(Mock(), self.lifting_avatar(), Safety())
        d._start_motion = Mock()
        reply = await d.apply(parse_control_line(
            "<<palms=right:tips:crown:0:1:0:out:tipin-down:1300 right_fingers=400:1:1/350:0:0>>"
        ))
        self.assertEqual(dict(reply.blocked)["palms"], "moving_fingertip_target")

    def frame_avatar(self, scale=1.):
        """Synthetic mirrored wrists and independent fingertips. No private calibration."""
        arms, samples = {}, []
        for sign, side in ((-1, "left"), (1, "right")):
            arm = synthetic_arm(sign, shoulder_range=.12)
            arm["base"] = [sign * .125 * scale, .12 * scale, 0.]
            offsets = [[0., 0., 0.], [sign * .045, -.18, .08],
                       [-sign * .11, .11, .12], [0., 0., .02]]
            arm["offsets"] = (scale * np.array(offsets)).tolist()
            arms[side] = arm
        rig = self.root / "paired.json"
        rig.write_text(json.dumps(dict(version=1, parameters=self.avatar.arm_model.parameters, **arms)))
        names = tuple(f"D{i}" for i in range(14))
        for curl in (-1., 0., 1.):
            for fan in (-1., 0., 1.):
                for sign in (-1., 1.):
                    for k in range(5):
                        x = -sign * (.06 - .018 * curl) if k < 2 else -sign * .02
                        y = (-.012 if k == 0 else .012) + .005 * fan
                        z = -.004 if k < 2 else -.03
                        samples.extend(scale * v for v in (x, y, z, x + sign * .0032, y + .0024, z))
        hand = self.root / "fingers.json"
        hand.write_text(json.dumps(dict(version=1, size=3, parameters=names,
                                        radii=[.004 * scale] * 10, samples=samples)))
        return replace(self.avatar, arm_calibration=str(rig), finger_calibration=str(hand),
                       body_axes={**self.avatar.body_axes, "left_fingers": names[:7], "right_fingers": names[7:]},
                       arm_bits=(5, 5, 6, 6, 5, 6), finger_bits=(4, 4, 3, 3, 3, 4, 3))

    async def test_two_pairs_of_tips_align_from_the_calibration_and_are_measured_together(self):
        for scale in (.7, 1., 1.4):
            with self.subTest(scale=scale):
                avatar = self.frame_avatar(scale)
                d = Dispatcher(Mock(), avatar, Safety())
                d._start_motion = Mock()
                receipt = await d.apply(parse_control_line("<<palms=frame:index:2200>>"))
                self.assertEqual(receipt.dispatched, ("palms",), receipt)
                hold = d._palm_hold
                self.assertEqual(set(hold.channels), {"left", "right", "left_shoulder", "right_shoulder",
                                                      "left_fingers", "right_fingers"})
                now = hold.arrival + .12
                d._advance_pose_paths(now)
                arm, finger = avatar.arm_model, avatar.finger_model
                poses = [d._pose_start(key) for key in ("left_fingers", "right_fingers")]
                tips = []
                for side, hand, pose in zip(("left", "right"), arm.hands(d._arm_positions()), poses):
                    self.assertEqual(pose, tuple(round(x, 4) for x in finger.synced(pose)))
                    tips.append(finger.points(side, pose)[:2, 0] @ hand.rotation.T + hand.wrist)
                    self.assertGreater(tips[-1][1, 1] - tips[-1][0, 1], .015 * scale)
                self.assertLess(np.max(np.linalg.norm(tips[0] - tips[1], axis=1)), .008 * scale)
                readings = dict(zip(arm.parameters + finger.parameters, (*d._arm_positions(), *poses[0], *poses[1])))
                # One missing finger invalidates the whole two-handed measurement.
                missing = finger.parameters[0]
                for name, value in readings.items():
                    if name != missing:
                        d.note_avatar_parameter(name, value, observed_at=now)
                d._observe_palms(now, now)
                self.assertFalse(hold.measured)
                d.note_avatar_parameter(missing, 1., observed_at=now)
                d._observe_palms(now, now)
                self.assertTrue(hold.measured)
                self.assertNotEqual(hold.measured_goal.targets[0].thumb_local, hold.goal.targets[0].thumb_local)
                self.assertIn("两拇指尖相距", hold.estimate(arm))
                self.assertIn("两食指尖相距", hold.estimate(arm))
                self.assertIn("末节", hold.estimate(arm))
                self.assertIn("接触未知", hold.estimate(arm))
                # Native tracking can take one hand back during the hold.
                # Neither the planned pose nor an older good sample is proof.
                readings.update(dict.fromkeys(finger.parameters[:7], 0.))
                d.note_avatar_sample(readings, observed_at=now + .1)
                d._observe_palms(now + .1, now + .1)
                self.assertIn("实际指尖位置未知", hold.estimate(arm))
                self.assertNotIn("相距", hold.estimate(arm))
                d._observe_palms(hold.end, hold.end)
                self.assertIn("实际指尖位置未知", d.body_state_text())

    def test_frame_intent_uses_only_capable_avatars_and_the_requested_kind_of_heart(self):
        from aiplayer.brain.motion_request import MotionRequest, target_steps
        avatar = self.frame_avatar()
        plan = parse_control_line("<<palms=frame:index:2200>>")
        wrong = parse_control_line("<<pose_path=800:left_arm:.4:.5+right_arm:.4:.5/hold:600>>")
        self.assertIn("palms=frame:index", motion_control_instructions(avatar, True))
        self.assertNotIn("palms=frame", motion_control_instructions(self.avatar, True))
        for text in ("双手在胸前比个心", "能在胸前用双手比一个爱心手势吗？", "再比个爱心",
                     "胸前双手比心，食指和拇指围出心形"):
            request = MotionRequest.parse([text])
            self.assertIn("palms=frame:index", request.hint(avatar))
            self.assertEqual(request.review(plan, avatar), (True, False))
            self.assertEqual(request.review(wrong, avatar), (False, True))
            self.assertNotIn("palms=frame", request.hint(self.avatar))
        one = parse_control_line("<<right_fingers=500:.4:.6:1:1:1:0:0/hold:1200>>")
        self.assertEqual(MotionRequest.parse(["比个心"]).review(one, avatar), (True, False))
        self.assertEqual(MotionRequest.parse(["用双手比心"]).review(one, avatar), (False, True))
        targets, _ = target_steps(plan, avatar, ("palms",))
        self.assertTrue({"left_arm", "right_arm", "left_fingers", "right_fingers"} <= targets)
        for text in ("用单手比心", "双手举过头顶比心", "不要比心", "你刚才比心了吗？", "比心理学难吗？"):
            self.assertNotIn("palms=frame", MotionRequest.parse([text]).hint(avatar))

    async def test_frame_refuses_to_guess_unavailable_geometry_or_override_a_finger_path(self):
        plan = parse_control_line("<<palms=frame:index:2200>>")
        self.assertIn(("palms", "missing_finger_calibration"), (await self.d.apply(plan)).blocked)
        d = Dispatcher(Mock(), self.frame_avatar(), Safety())
        d._start_motion = Mock()
        both = parse_control_line("<<palms=frame:index:2200 left_fingers=500:0:0:0:0:0:0:0>>")
        self.assertIn(("palms", "overlaps_arm_target"), (await d.apply(both)).blocked)
        self.assertIsNone(d._palm_hold)
        # A flat test rig has no way to produce this two-level opening.
        d = Dispatcher(Mock(), self.fingertip_avatar(), Safety())
        d._start_motion = Mock()
        self.assertIn(("palms", "unreachable_palm_target"), (await d.apply(plan)).blocked)
        self.assertIsNone(d._palm_hold)

    def fingertip_avatar(self):
        avatar = self.lifting_avatar()
        names = tuple(f"D{i}" for i in range(14))
        grid = []
        for curl in (-1., 0., 1.):
            for fan in (-1., 0., 1.):
                for side in (-1., 1.):
                    for k in range(5):
                        x = side * ((k - 1) * .01 + .005 * fan)
                        y = -.08 + .02 * curl
                        grid.extend((x, y, 0., x, y + .004, 0.))
        path = self.root / "hands.json"
        path.write_text(json.dumps(dict(version=1, size=3, parameters=names, radii=[.004]*10, samples=grid)))
        return replace(avatar, finger_calibration=str(path), body_axes={
            **avatar.body_axes, "left_fingers": names[:7], "right_fingers": names[7:],
        }, arm_bits=(8,) * 6, finger_bits=(4,) * 7)

    async def test_fingertip_reach_respects_held_shapes_and_releases_each_hand(self):
        avatar = self.fingertip_avatar()
        for suffix in ("/hold", "/hold:3900"):
            with self.subTest(suffix=suffix):
                d = Dispatcher(Mock(), avatar, Safety())
                d._start_motion = Mock()
                result = await d.apply(parse_control_line(
                    "<<palms=both:index:crown:0:1:0:out:tipin-down:1300 "
                    "left_fingers=500:0:-1:1:1:1:0:0/hold:200 "
                    f"right_fingers=500:0:-1:1:1:1:0:0{suffix}>>"
                ))
                self.assertFalse(result.blocked)
                self.assertCountEqual(result.dispatched, ("palms", "left_fingers", "right_fingers"))
                hold = d._palm_hold
                d._advance_pose_paths(hold.end - .1)
                d._observe_palms(hold.end - .1, hold.end - .1)
                self.assertIs(d._palm_hold, hold)
                self.assertEqual(d._pose_start("left_fingers")[1], -1.)
                self.assertEqual(d._pose_start("right_fingers")[1], -1.)
                d._advance_pose_paths(hold.arrival + 3.5)
                self.assertFalse(any(d._pose_start("left_fingers")))
                self.assertEqual(d._pose_start("right_fingers")[1], -1.)
                d._advance_pose_paths(hold.end + 10.)
                self.assertFalse(any(d._arm_positions()))
                self.assertEqual(d._pose_start("right_fingers")[1], -1. if suffix == "/hold" else 0.)

    async def test_coupled_fingers_use_both_hands_actual_axes_for_prediction_and_readback(self):
        avatar = self.lifting_avatar()
        names = avatar.body_axes["left_fingers"] + avatar.body_axes["right_fingers"]
        samples = []
        for grip in (0., .5, 1.):
            for index in (0., .5, 1.):
                for sign in (-1., 1.):
                    for digit in range(5):
                        x = sign * (digit - 1) * .01
                        y = -.1 + .04 * (index if digit == 1 else grip)
                        samples.extend((x, y, 0., x, y + .004, 0.))
        path = self.root / "grip.json"
        path.write_text(json.dumps(dict(version=1, size=3, parameters=names, radii=[.004]*10, samples=samples)))
        avatar = replace(avatar, finger_calibration=str(path))
        model = avatar.finger_model
        self.assertAlmostEqual(model.points("right", (.25, .75))[1, 0, 1], -.07)
        self.assertAlmostEqual(model.points("right", (.25, .75))[2, 0, 1], -.09)
        prompt = motion_control_instructions(avatar, True)
        self.assertIn("right:index:", prompt)
        self.assertNotIn("pinch:", prompt)
        d = Dispatcher(Mock(), avatar, Safety())
        d._start_motion = Mock()
        result = await d.apply(parse_control_line("<<right_fingers=500:pinch:index:0>>"))
        self.assertEqual(dict(result.blocked)["right_fingers"], "missing_independent_fingers")
        result = await d.apply(parse_control_line(
            "<<palms=both:index:crown:0:1:0:out:tipin-down:1300 "
            "left_fingers=500:0.7:0 right_fingers=500:0.8:0/hold>>"
        ))
        self.assertFalse(result.blocked)
        hold = d._palm_hold
        at = hold.arrival + .3
        d._advance_pose_paths(at)
        for name, x in zip(avatar.arm_model.parameters + names, (*d._arm_positions(), .2, .5, .8, 1.)):
            d.note_avatar_parameter(name, x, observed_at=at)
        d._observe_palms(at, at)
        self.assertAlmostEqual(hold.goal.targets[0].tip_local[1], -.1)
        self.assertAlmostEqual(hold.measured_goal.targets[0].tip_local[1], -.08)
        self.assertAlmostEqual(hold.measured_goal.targets[1].tip_local[1], -.06)
        with patch("aiplayer.motion.controller.time.monotonic", return_value=at):
            self.assertIn("右手（参数回读估计）", d.body_state_text())
        d.note_avatar_parameter(names[1], -.1, observed_at=at)
        self.assertFalse(d.feedback.arm(at, fingers=("left_fingers",)))

    async def test_fingertip_feedback_uses_one_sample_and_the_received_shape(self):
        avatar = self.fingertip_avatar()
        names = avatar.body_axes["left_fingers"] + avatar.body_axes["right_fingers"]
        d = Dispatcher(Mock(), avatar, Safety())
        d._start_motion = Mock()
        reply = await d.apply(parse_control_line(
            "<<palms=both:index:crown:0:1:0:out:tipin-down:1300 "
            "left_fingers=500:0:-1:1:1:1:0:0 right_fingers=500:0:-1:1:1:1:0:0>>"
        ))
        self.assertFalse(reply.blocked)
        hold = d._palm_hold
        at = hold.arrival + .25
        d._advance_pose_paths(at)
        d._publish_motion()
        axes = d._arm_positions()
        for i, (key, value) in enumerate(zip(avatar.arm_model.parameters, axes)):
            level = avatar.arm_model.levels[i % 6]
            self.assertAlmostEqual(value * level, round(value * level), delta=.014)
            d.note_avatar_parameter(key, value, observed_at=at)
        for key in names:
            d.note_avatar_parameter(key, 1., observed_at=at - .15)
        d._observe_palms(at, at)
        self.assertFalse(hold.measured)
        with patch("aiplayer.motion.controller.time.monotonic", return_value=at):
            self.assertIn("左手（控制器发出值估计）", d.body_state_text())
            for key in names:
                d.note_avatar_parameter(key, 1., observed_at=at)
            d._observe_palms(at, at)
            self.assertEqual(hold.measured_goal.targets[0].tip_local[1], -.06)
            self.assertEqual(hold.goal.targets[0].tip_local[1], -.1)
            text = d.body_state_text()
            self.assertIn("右手（参数回读估计）", text)
            self.assertIn("食指尖离目标", text)
            self.assertIn("接触未知", text)
            for key in names:
                d.note_avatar_parameter(key, 0., observed_at=at)
            text = d.body_state_text()
            self.assertEqual(text.count("放松时中指尖参考"), 2)
            self.assertNotIn("指腹最近", text)

    def test_fingertip_aim_follows_the_last_joint_instead_of_the_wrist(self):
        avatar = replace(self.fingertip_avatar(), arm_bits=())
        # Rotate the right index pad-to-tip direction 90° away from the hand.
        index = avatar.finger_model.grid[:, :, 1, 1]
        index[:, :, 1] = index[:, :, 0] - [.004, 0., 0.]
        goal = avatar.finger_model.bind(
            PalmGoal.parse("right:index:18:30:0:out:tipin:1800", 30000),
            {"right_fingers": (0.,) * 7},
        )
        _, axes, _ = avatar.arm_model.path(goal, (0.,) * 6)
        hand = avatar.arm_model.right.forward(axes, goal.targets[0].tip_local)
        self.assertLess(math.dist(hand.tip, (.18, .30, 0.)), .008)
        angle = math.degrees(math.acos(-hand.rotation[0, 0]))
        self.assertLess(angle, 25)
        self.assertIn(f"指尖朝向偏差{angle:.0f}°", avatar.arm_model.result(goal, axes))

    def test_head_landmarks_ignore_outliers_and_skip_incomplete_surfaces(self):
        from tools.calibrate_arms import head_landmarks

        cloud = np.random.default_rng(37).normal(size=(5000, 3))
        cloud /= np.linalg.norm(cloud, axis=1, keepdims=True)
        cloud = cloud * [.07, .09, .07] + [0, .31, 0]
        head = head_landmarks(np.vstack((cloud, [1, 2, 3])))
        self.assertLess(math.dist(head["crown"], (0, .4, 0)), .005)
        self.assertLess(head["left_cheek"][0], 0)
        self.assertGreater(head["right_cheek"][0], 0)
        self.assertGreater(head["forehead"][2], .05)
        self.assertIsNone(head_landmarks(cloud[:20]))
        self.assertIsNone(head_landmarks(cloud * [1, 1, 0]))

    async def test_bent_arms_clear_the_head_on_the_way_up_and_back(self):
        avatar = self.lifting_avatar()
        model = avatar.arm_model
        d = Dispatcher(Mock(), avatar, Safety())
        d._start_motion = Mock()
        with patch("aiplayer.motion.controller.time") as clock:
            clock.monotonic.return_value = 10.
            await d.apply(parse_control_line(
                "<<pose_path=1000:left_arm:0.6:1:0.5:0:0+right_arm:0.6:1:0.5:0:0/hold>>"))
            clock.monotonic.return_value = 15.
            d._advance_pose_paths(15.)
            start = d._arm_positions()
            await d.apply(parse_control_line("<<palms=both:tips:crown:0:1:0:out:tipin-down:1200>>"))
        hold = d._palm_hold
        reached = None
        clearance = []
        for at in np.arange(hold.started, hold.end + 3, 1 / 60):
            d._advance_pose_paths(at)
            if not d._pose_paths:
                break
            if reached is not None and at < hold.end:
                continue
            hands = model.hands(d._arm_positions())
            clearance.extend(model._head_clearance(h) for h in hands)
            if hold.arrival <= at < hold.end:
                reached = d._arm_positions()
        self.assertIsNotNone(reached)
        # Interpolating these joints directly would cut through the middle of the head.
        direct = [model._head_clearance(model.left.forward(x[:6])) for x in np.linspace(start, reached, 25)]
        self.assertLess(min(direct), .2)
        self.assertGreater(min(clearance), 1.)
        self.assertLess(math.dist(model.hands(reached)[0].tip, (0, .41, 0)), .004)
        self.assertFalse(any(d._arm_positions()))

    async def test_v1_does_not_invent_head_or_finger_landmarks(self):
        self.assertNotIn("crown", motion_control_instructions(self.avatar, True))
        for target, reason in (("both:crown:0:1:0", "missing_head_calibration"),
                               ("left:tips:0:20:20", "missing_fingertip_calibration")):
            out = await self.d.apply(parse_control_line(f"<<palms={target}>>"))
            self.assertIn(("palms", reason), out.blocked)
        self.assertFalse(self.d._pose_paths)

    async def test_dual_goal_is_atomic_and_orders_axes_by_side(self):
        d = Dispatcher(Mock(), self.lifting_avatar(), Safety())
        d._start_motion = Mock()
        for target in ("left:up+right:18:180:25", "both:crown:0:-9:0", "both:up pose_path=700:right_shoulder:0.5"):
            out = await d.apply(parse_control_line(f"<<palms={target}>>"))
            self.assertIn("palms", dict(out.blocked))
            self.assertNotIn("palms", out.dispatched)
            self.assertNotIn("left", d._pose_paths)
        out = await d.apply(parse_control_line("<<silence palms=right:shoulder:14:27:0+left:up:1700>>"))
        self.assertEqual(out.dispatched, ("palms",))
        hold = d._palm_hold
        self.assertAlmostEqual(hold.end - hold.arrival, 1.7)
        d._advance_pose_paths(hold.arrival + .2)
        left, right = d._arm_model.hands(d._arm_positions())
        self.assertGreater(left.point[1], .59)
        self.assertLess(math.dist(right.point, (.225, .425, 0)), .005)

    async def test_measured_overhead_goals_on_different_arm_lengths(self):
        for scale in (.72, 1.35):
            avatar = self.lifting_avatar(scale)
            m = avatar.arm_model
            self.assertIn("crown", motion_control_instructions(avatar, True))
            d = Dispatcher(Mock(), avatar, Safety())
            d._start_motion = Mock()
            for command in ("both:up", "both:tips:crown:0:1:0:out:tipin-down"):
                receipt = await d.apply(parse_control_line(f"<<silence palms={command}:1400>>"))
                self.assertEqual(receipt.dispatched, ("palms",))
                self.assertIn("标定预计", d.body_state_text())
                hold = d._palm_hold
                at = hold.arrival + .35
                d._advance_pose_paths(at)
                axes = d._arm_positions()
                left, right = m.hands(axes)
                for hand in (left, right):
                    self.assertAlmostEqual(math.dist(hand.elbow, hand.shoulder), .21 * scale)
                    self.assertAlmostEqual(math.dist(hand.elbow, hand.wrist), .19 * scale)
                    if command == "both:up":
                        self.assertGreater(hand.wrist[1] - hand.shoulder[1], .399 * scale)
                    else:
                        self.assertLess(math.dist(hand.tip, (0, .4 * scale + .01, 0)), .004)
                        self.assertGreater(hand.wrist[1], hand.tip[1])
                        self.assertGreater(abs(hand.elbow[0]), abs(hand.wrist[0]))
                for key, value in zip(m.parameters, axes):
                    d.note_avatar_parameter(key, value, observed_at=at)
                d._observe_palms(at, at)
                self.assertIn("按参数回读估计", d.body_state_text())
                self.assertNotIn("标定预计", d.body_state_text())
                d._advance_pose_paths(hold.end - .05)
                self.assertEqual(d._arm_positions(), axes)
                d._observe_palms(hold.end, hold.end)
                d._advance_pose_paths(hold.end + 6)
                self.assertFalse(any(d._arm_positions()))
                self.assertIn("偏离指定方向" if command == "both:up" else "两手指尖相距约",
                              d.body_state_text())
                d.clear_avatar_readback()

    async def test_one_palm_can_reach_a_measured_point_without_owning_the_free_arm(self):
        for side, offset in (("left", 0), ("right", 6)):
            with self.subTest(side=side):
                source = self.avatar.arm_model
                free = "right" if side == "left" else "left"
                plan = parse_control_line(f"<<palms={side}:0:15:21:1500>>")
                receipt = await self.d.apply(plan)
                self.assertEqual(receipt.dispatched, ("palms",))
                self.assertNotIn(free, self.d._pose_paths)
                hold = self.d._palm_hold
                at = hold.arrival + .4
                self.d._advance_pose_paths(at)
                axes = self.d._arm_positions((side,))
                point = getattr(source, side).forward(axes).point * 100
                self.assertLess(math.dist(point, (0, 15, 21)), .5)
                for name, value in zip(source.parameters[offset:offset+6], axes):
                    self.d.note_avatar_parameter(name, value, observed_at=at)
                self.d._observe_palms(at, at)
                self.d._observe_palms(hold.end, hold.end)
                self.d._advance_pose_paths(hold.end + 4)
                self.assertIn("离目标约", self.d.body_state_text())
                self.d.clear_avatar_readback()

    async def test_relative_palm_uses_the_observed_side_and_freezes_the_target(self):
        avatar = self.lifting_avatar()
        d = Dispatcher(Mock(), avatar, Safety())
        d._start_motion = Mock()
        plan = parse_control_line("<<palms=right:current:0:5:0:1600>>")
        receipt = await d.apply(plan)
        self.assertIn(("palms", "unknown_current_palm"), receipt.blocked)
        self.assertFalse(d._pose_paths)
        model = avatar.arm_model
        start = (.21, .45, .2, .0, .0, .0)
        d._pose_values["right"] = (.1, .3, 0., 0., 0.)
        with patch("aiplayer.motion.controller.time.monotonic", return_value=30.):
            d.note_avatar_sample(dict(zip(model.parameters[6:], start)), observed_at=29.95)
            receipt = await d.apply(plan)
        self.assertEqual(receipt.dispatched, ("palms",), receipt)
        self.assertIn("按参数回读估计起点", "".join(receipt.details))
        self.assertNotIn("left", d._pose_paths)
        hold = d._palm_hold
        before = model.right.forward(start).point
        target = before + [0., .05, 0.]
        np.testing.assert_allclose(model._point(hold.goal.targets[0]), target, atol=1e-4)
        d.note_avatar_sample(dict.fromkeys(model.parameters[6:], 0.), observed_at=hold.arrival)
        d._advance_pose_paths(hold.arrival + .2)
        after = model.right.forward(d._arm_positions(("right",))).point
        self.assertLess(math.dist(after, target), .008)
        self.assertEqual(plan.palms.targets[0].anchor, "current")

    def test_bilateral_shift_uses_each_palms_own_start_even_when_asymmetric(self):
        model = self.avatar.arm_model
        axes = (.14, .22, .3, .0, .0, .0, .48, .38, -.5, .0, .0, .1)
        goal = PalmGoal.parse("both:current:-2:1:0", 3000)
        moved = model.from_current(goal, goal.sides, axes)
        for sign, t, hand in zip((1, -1), moved.targets, model.hands(axes)):
            delta = model._point(t) - hand.point
            np.testing.assert_allclose(delta, [sign * .02, .01, 0.], atol=1e-4)

    async def test_invalid_or_conflicting_hand_goals_are_never_sent(self):
        for value in ("left", "left:1:2", "other:1:2:3", "right:0:inf:4", "left:0:5:-20", "left:0:0:150",
                      "right:5:6:7:0", "left:0:15:21 pose_path=600:left_arm:0.3/hold", "0 contact=chest"):
            with self.subTest(value=value):
                result = await self.d.apply(parse_control_line(f"<<palms={value}>>"))
                self.assertIn("palms", dict(result.blocked))
                self.assertNotIn("palms", result.dispatched)

    def test_clasp_intent_checks_the_measured_goal_before_spending_a_solve(self):
        from aiplayer.brain.motion_request import MotionRequest
        request = MotionRequest.parse(["双手合十"])
        for control in ("palms=20:1500", "palms=both:up:1500", "pose_path=500:left_arm:.5:.6:0+right_arm:.5:.6:0"):
            with self.subTest(control=control):
                plan = parse_control_line(f"<<{control}>>")
                self.assertEqual(request.review(plan, self.avatar), (False, True))
        self.assertEqual(request.review(parse_control_line("<<palms=0:1500>>"), self.avatar), (True, False))

    async def test_calibrated_sweep_uses_the_authored_rhythm_and_releases(self):
        for side, scale in (("left", .6), ("right", 1.4)):
            with self.subTest(side=side):
                avatar = replace(self.lifting_avatar(scale), arm_bits=(5, 5, 6, 6, 5, 6))
                d = Dispatcher(Mock(), avatar, Safety())
                d._start_motion = Mock()
                key = side + "_arm"
                plan = parse_control_line(
                    f"<<pose_path=500:{key}:.55:.35:.1:.2+{side}_fingers:0:0/hold:300/"
                    f"500:{key}:keep:.35:-.15/hold:300/500:{key}:keep:.35:.1/"
                    f"hold:300/500:{key}:.03:.06:0:0/release>>"
                )
                fitted = d.fit_arm_sweep(plan, side)
                self.assertTrue(fitted.pose_release)
                self.assertEqual(fitted.pose_path[-1], plan.pose_path[-1])
                for old, new in zip(plan.pose_path, fitted.pose_path, strict=True):
                    self.assertEqual((old.duration_ms, old.hold), (new.duration_ms, new.hold))
                    targets = old.targets.copy()
                    if key in targets:
                        targets[key] = (targets[key][0], new.targets[key][1], *targets[key][2:])
                    self.assertEqual(new.targets, targets)
                self.assertIs(d.fit_arm_sweep(fitted, side), fitted)
                receipt = await d.apply(fitted)
                self.assertEqual(receipt.dispatched, ("pose_path",))
                model = avatar.arm_model
                arm = getattr(model, side)
                start, _, frames = d._pose_paths[side]
                x = []
                for ms in np.cumsum([f.duration_ms for f in frames[:5]])[::2]:
                    d._advance_pose_paths(start + ms / 1000)
                    angles = np.array(d._arm_positions((side,)))
                    point = arm.forward(np.rint(angles * model.levels) / model.levels).point
                    x.append(point[0])
                self.assertLess((x[1] - x[0]) * (x[2] - x[1]), 0)
                self.assertGreater(min(abs(x[1] - x[0]), abs(x[2] - x[1])), .15 * arm.length)
                d._advance_pose_paths(start + 10)
                self.assertFalse(d.finite_motion_active)
                self.assertFalse(any(d._arm_positions()))

    def test_sweep_does_not_invent_beats_or_break_holds(self):
        d = Dispatcher(Mock(), self.lifting_avatar(), Safety())
        wide = parse_control_line("<<right_arm=500:.52:.55:0:.2/450:.76:.55:0:.2/450:.52:.55:0:.2>>")
        self.assertIs(d.fit_arm_sweep(wide, "right"), wide)
        for path in ("500:right_arm:.6:.3:0/hold:900",
                     "500:right_arm:.6:.3:0/400:right_arm:.62:.55:0/500:right_arm:0:0:0",
                     "500:right_arm:.55:.35:.1/400:right_arm:0:0:0/500:right_arm:.55:.35:-.15/"
                     "400:right_arm:0:0:0/500:right_arm:.55:.35:.1",
                     "550:right_arm:.55:.35:.1/350:right_arm:keep:keep:-.15/350:right_arm:.55:.35:.1",
                     "500:right_arm:.55:keep:.1/350:right_arm:keep:keep:-.15/350:right_arm:keep:keep:.1"):
            self.assertIsNone(d.fit_arm_sweep(parse_control_line(f"<<pose_path={path}>>"), "right"))
        plan = parse_control_line("<<right_arm=500:.55:.35:.1/350:.55:.35:-.15/350:.55:.35:.1/hold:400>>")
        fitted = d.fit_arm_sweep(plan, "right")
        self.assertNotEqual(fitted.arm_paths, plan.arm_paths)
        frames = fitted.arm_paths["right"]
        self.assertTrue(frames[-1].hold)
        self.assertEqual(frames[-2].pose, frames[-1].pose)
        plan = parse_control_line("<<right_arm=500:.55:.35:.1/350:.55:.35:-.15/350:.55:.35:.1/600:.95:.3:0>>")
        fitted = d.fit_arm_sweep(plan, "right")
        self.assertIsNot(fitted, plan)
        self.assertEqual(fitted.arm_paths["right"][-1], plan.arm_paths["right"][-1])

    async def test_both_hands_must_wave_before_a_single_dispatch(self):
        from aiplayer.brain.llm import DemoLLM
        from aiplayer.osc import VRChatOSC
        from aiplayer.runtime import Input, Player

        cfg = load_config(self.root / "config.toml")
        cfg = replace(cfg, memory=replace(cfg.memory, enabled=False), avatar=self.lifting_avatar())
        wave = "<<pose_path=" + "/".join(
            f"450:left_arm:.55:.35:{x}+right_arm:.55:.35:{x}" for x in (.1, -.15, .1)
        ) + "/release>>"
        partial = wave.replace("left_arm:.55:.35:-0.15", "left_arm:.55:.35:0.1")
        for replies, sent in (((wave + "\n看。",), True),
                              ((partial, "看。\n" + wave), True), ((partial, partial), False)):
            with self.subTest(attempts=len(replies), sent=sent):
                osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
                self.addCleanup(osc.close)
                p = Player(cfg, osc, DemoLLM(0, 0), latency=LatencyLog(), logger=lambda _: None)
                self.addAsyncCleanup(p.dispatcher.aclose)
                with patch("aiplayer.brain.llm._demo_reply", side_effect=replies) as generate:
                    await p._run_turn([Input("能双手挥挥吗？", "玩家")])
                report = p.latency._recent[-1]
                self.assertEqual(generate.call_count, len(replies))
                self.assertEqual("sweep_incomplete" in report["marks_s"], len(replies) > 1)
                self.assertEqual("sweep_adjusted" in report["marks_s"], sent)
                self.assertEqual([a["dispatched"] for a in report["actions"]], [["pose_path"]] if sent else [])
                if sent:
                    actual = parse_control_line("<<" + report["actions"][0]["details"][0] + ">>")
                    for key in ("left_arm", "right_arm"):
                        a, b, c = (stage.targets[key][1] for stage in actual.pose_path)
                        self.assertLess((b - a) * (c - b), 0)

    async def test_geometric_goal_and_coherent_readback(self):
        self.assertIn("palms=", motion_control_instructions(self.avatar, True))
        source = self.avatar.arm_model
        for gap in (0, 5):
            with self.subTest(gap=gap):
                plan = parse_control_line(f"<<palms={gap}:1700>>")
                first, other = plan.split_for_speech()
                self.assertFalse(other.has_body_action())
                receipt = await self.d.apply(first)
                self.assertEqual(receipt.dispatched, ("palms",))
                self.assertFalse(receipt.confirmed)
                start = self.d._pose_paths["left"][0]
                self.d._advance_pose_paths(start + 1.5)
                self.d._publish_motion()
                left, right = source.hands(self.d._arm_positions())
                self.assertAlmostEqual(np.linalg.norm(left.point - right.point) * 100, gap, delta=.6)
                self.assertLess(left.normal @ right.normal, -.95)
                self.assertEqual(self.d._pose_start("left_fingers"), (0., 0.))
                self.assertIn("控制器发出值", self.d.body_state_text())
                for name in source.parameters[:-1]:
                    self.d.note_avatar_parameter(name, 0)
                self.assertNotIn("几何估计（参数回读", self.d.body_state_text())
                self.d.note_avatar_parameter(source.parameters[-1], 0)
                self.assertIn("几何估计（参数回读", self.d.body_state_text())
                self.d.clear_avatar_readback()
                self.d._advance_pose_paths(start + 8)
                self.assertFalse(self.d._pose_paths)
                self.assertFalse(any(self.d._arm_positions()))

    def test_coarse_elbows_can_use_fine_shoulder_steps_to_centre_both_palms(self):
        # The nearest two shoulder steps cannot make up for the elbow's coarse grid.
        params = self.avatar.arm_model.parameters
        data = dict(version=1, parameters=params, left=synthetic_arm(-1, shoulder_range=.12),
                    right=synthetic_arm(1, shoulder_range=.12))
        path = self.root / "coarse.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        model = ArmModel(str(path), params, bits=(5, 3, 5, 5, 5, 6))
        for gap in (0, 1, 8):
            with self.subTest(gap=gap):
                result = model.path(PalmGoal.parse(f"{gap}:1200", 5000), (0.,) * 12)
                self.assertIsNotNone(result)
                _, axes, _ = result
                levels = np.array(model.levels * 2)
                np.testing.assert_allclose(axes * levels, np.rint(axes * levels), atol=1e-7)
                left, right = model.hands(axes)
                self.assertLess(np.linalg.norm(right.point - left.point - [gap / 100, 0, 0]), .003)
                self.assertLess(abs((left.point[0] + right.point[0]) / 2), .002)
                self.assertGreaterEqual(right.point[0], left.point[0])
                self.assertLess(left.normal @ right.normal, -.95)

    async def test_flat_clasp_uses_measured_pads_but_respects_explicit_fingers_and_gaps(self):
        # With a neutral thumb this rig would cross the other hand by 12 mm.
        names = tuple(f"D{i}" for i in range(14))
        grid = []
        for curl in (-1., 0., 1.):
            for fan in (-1., 0., 1.):
                for sign in (-1., 1.):
                    for digit in range(5):
                        x = -sign * ((.009 + .015 * fan) if not digit else (.01 * curl - .003 * digit))
                        y = .04 if not digit else .075
                        grid.extend((x, y + .005, .03, x, y, .03))
        path = self.root / "flat.json"
        path.write_text(json.dumps(dict(version=1, size=3, parameters=names, radii=[.004]*10, samples=grid)))
        avatar = replace(self.avatar, finger_calibration=str(path), finger_bits=(4,) * 7,
                         body_axes={**self.avatar.body_axes, "left_fingers": names[:7], "right_fingers": names[7:]})

        async def pose(command):
            d = Dispatcher(Mock(), avatar, Safety())
            d._start_motion = Mock()
            self.assertFalse((await d.apply(parse_control_line(f"<<{command}>>"))).blocked)
            d._advance_pose_paths(d._palm_hold.arrival + .1)
            return d

        d = await pose("palms=0:1500")
        fingers = avatar.finger_model
        hands = avatar.arm_model.hands(d._arm_positions())
        for k, side in enumerate(("left", "right")):
            shape = d._pose_start(side + "_fingers")
            self.assertLess(shape[5], 0)
            hand = hands[k]
            pads = fingers.points(side, shape)[:, 1] @ hand.rotation[0] + hand.wrist[0]
            self.assertTrue(np.all((1 - 2*k) * pads + fingers.radii[k] <= 0))
        gap = await pose("palms=8:1500")
        self.assertEqual(gap._pose_start("left_fingers"), (0.,) * 7)
        manual = await pose("palms=0:1500 right_fingers=500:0:.3:0:0:0:0:0")
        self.assertEqual(manual._pose_start("right_fingers"), (0., .3, 0., 0., 0., 0., 0.))
        self.assertEqual(manual._pose_start("left_fingers"), (0.,) * 7)

    def test_partial_osc_changes_do_not_destroy_an_intact_recent_arm_sample(self):
        d = self.d
        names = self.avatar.arm_model.parameters
        d.note_avatar_sample(dict.fromkeys(names, .2), observed_at=10.)
        d.note_avatar_parameter(names[0], .7, observed_at=10.13)
        d.note_avatar_sample({"AngularY": .8}, observed_at=10.14)
        d.note_avatar_sample(dict.fromkeys(names, .3), observed_at=9.9)
        self.assertEqual(d.feedback.arm(10.2), (.2,) * 12)
        self.assertEqual(d.feedback.observed_arm("left", 10.2), (.2,) * 5)
        self.assertEqual(d.feedback.value(names[0], 10.2), .7)
        self.assertFalse(d.feedback.arm(10.2, since=10.1))
        self.assertIn("按参数回读估计", d.body_sense_text(10.2))
        self.assertNotIn("厘米）", d.body_sense_text(10.2))
        self.assertEqual(d.body_sense_text(10.6), "")
        d.note_avatar_sample(dict.fromkeys(names[:6], .2), observed_at=11.)
        self.assertIn("左手", d.body_sense_text(11.))
        self.assertNotIn("双手", d.body_sense_text(11.))
        d.clear_avatar_readback()
        self.assertFalse(d.body_sense_text(11.1))

    def test_readback_cannot_extrapolate_beyond_the_measured_axes(self):
        for axis, bad in (("A0", -.2), ("A7", -.2), ("A10", 1.4), ("A5", -1.2)):
            for name in self.avatar.arm_model.parameters:
                self.d.note_avatar_parameter(name, bad if name == axis else 0., observed_at=100.)
            self.assertEqual(self.d.feedback.arm(100.), ())
        for name in self.avatar.arm_model.parameters:
            self.d.note_avatar_parameter(name, .2, observed_at=100.1 if name == "A7" else 100.)
        self.assertEqual(self.d.feedback.arm(100.12), ())
        self.assertEqual(self.d.feedback.arm(100.12, side="left"), (.2,) * 6)

    async def test_changing_finger_shape_interrupts_the_relaxed_palm_estimate(self):
        await self.d.apply(parse_control_line("<<palms=0:2000>>"))
        goal = self.d._palm_hold
        with patch("aiplayer.motion.controller.time.monotonic", return_value=goal.arrival + .2):
            await self.d.apply(parse_control_line("<<pose_path=400:left_fingers:0.7:0.6>>"))
        self.d._advance_posture(goal.arrival + .3, goal.arrival + .3, .02)
        self.assertIsNone(self.d._palm_hold)
        self.assertIn("中途被接替", self.d.body_state_text())

    async def test_no_pretend_contact_when_not_configured_or_unreachable(self):
        plain = Dispatcher(Mock(), Avatar(), Safety())
        self.assertNotIn("palms=", motion_control_instructions(Avatar(), True))
        plan = parse_control_line("<<palms=0>>")
        self.assertIn(("palms", "missing_arm_calibration"), (await plain.apply(plan)).blocked)
        for text in ("palms=-2", "palms=99", "palms=0:0", "palms=0:30001", "idle=still palms=5"):
            receipt = await self.d.apply(parse_control_line(f"<<{text}>>"))
            self.assertIn("palms", dict(receipt.blocked))
            self.assertNotIn("palms", receipt.dispatched)
        with self.assertWarns(UserWarning):
            self.assertIsNone(replace(self.avatar, left_arm_axes=tuple(reversed(self.avatar.left_arm_axes))).arm_model)

    async def test_after_release_reports_only_observations_from_the_hold(self):
        for observed in (True, False):
            with self.subTest(observed=observed):
                await self.d.apply(parse_control_line("<<palms=5:1800>>"))
                goal = self.d._palm_hold
                at = goal.arrival + .12
                self.d._advance_posture(at, at, .02)
                self.assertTrue(self.d.tracking_motion)
                for name, value in zip(self.avatar.arm_model.parameters, self.d._arm_positions()):
                    self.d.note_avatar_parameter(name, value, observed_at=at if observed else goal.arrival - .01)
                self.d._advance_posture(at+.02, at+.02, .02)
                self.d._advance_posture(goal.end+.01, goal.end+.01, .02)
                self.d._advance_posture(goal.end+4, goal.end+4, .02)
                with patch("aiplayer.motion.controller.time.monotonic", return_value=goal.end+4):
                    status = self.d.body_state_text()
                    self.assertIn("上次双掌间距目标5厘米", status)
                    self.assertIn("保持期间按参数回读估计" if observed else "保持期间缺完整回读", status)
                    self.assertEqual("标定预计" in status, not observed)
                    self.assertNotIn("上次双掌", self.d.body_state_text(include_history=False))
                    self.d.clear_avatar_readback()
                    self.assertNotIn("上次双掌", self.d.body_state_text())

    async def test_glance_during_a_palm_solve_keeps_both_commands(self):
        dispatcher = Dispatcher(Mock(), replace(self.avatar, capabilities={"gaze": True}), Safety())
        dispatcher._start_motion = Mock()
        self.addAsyncCleanup(dispatcher.aclose)

        async def glance_while_solving(function, *args):
            glance = await dispatcher.apply(parse_control_line("<<gaze=right:soft:200>>"))
            self.assertEqual(glance.dispatched, ("gaze",))
            return function(*args)

        with patch("aiplayer.motion.controller.asyncio.to_thread", side_effect=glance_while_solving):
            receipt = await dispatcher.apply(parse_control_line("<<palms=5:1300>>"))
        self.assertEqual(receipt.dispatched, ("palms",))
        self.assertFalse(receipt.blocked)

    async def test_a_late_solver_cannot_override_stop(self):
        async def stop_while_solving(function, *args):
            await self.d.apply(ActionPlan(idle="still"))
            return function(*args)

        with patch("aiplayer.motion.controller.asyncio.to_thread", side_effect=stop_while_solving):
            receipt = await self.d.apply(parse_control_line("<<palms=0:1300>>"))
        self.assertIn(("palms", "superseded"), receipt.blocked)
        self.assertFalse(receipt.any_dispatched)
        self.assertFalse(self.d._pose_paths)
