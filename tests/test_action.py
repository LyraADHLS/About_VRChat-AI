from __future__ import annotations

import asyncio
import math
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from aiplayer.brain.prompt import build_system, motion_control_instructions
from aiplayer.config import Avatar, Chatbox, Osc, Safety
from aiplayer.motion.contact import ContactAction, ContactControl, ContactTarget
from aiplayer.motion.controller import Dispatcher
from aiplayer.motion.plan import ActionPlan, Guard, PoseKeyframe, PoseStage, ViewSegment, parse_control_line
from aiplayer.motion.posture import foot_placement_steps
from aiplayer.motion.trajectory import sample_pose_frame
from aiplayer.osc import VRChatOSC


class ContinuationTests(unittest.TestCase):
    def test_arm_continuation_does_not_steal_the_other_hand_or_split_a_pose(self):
        arm = (PoseKeyframe(600, (.2, .3, .1)),)
        waist = (PoseKeyframe(400, (.1,)),)
        combined = (PoseStage(700, {"left_arm": (.1,), "right_arm": (.1,)}),)
        plan = ActionPlan(arm_paths={"left": arm, "right": arm}, body_paths={"waist": waist, "pelvis": arm},
                          pose_path=combined, move="forward", idle="active", blocked={"neck": "missing_axes"})
        continuation = plan.for_arm_continuation("left")
        self.assertEqual(continuation.arm_paths, {"left": arm})
        self.assertEqual(continuation.body_paths, {"waist": waist})
        self.assertEqual(continuation.pose_path, ())
        self.assertEqual(continuation.move, "none")
        self.assertEqual(continuation.idle, "")
        self.assertEqual(continuation.blocked, {"neck": "missing_axes", "pelvis": "outside_arm_continuation",
                                                "pose_path": "outside_arm_continuation"})
        self.assertEqual(plan.blocked, {"neck": "missing_axes"})
        self.assertEqual(plan.pose_path, combined)

    def test_view_continuation_can_stop_but_cannot_start_another_action(self):
        path = (ViewSegment("left", .3, 600),)
        plan = ActionPlan(view_path=path, move="forward", head="right", idle="still", activity="turn")
        self.assertEqual(plan.for_view_continuation(), ActionPlan(view_path=path, idle="still"))


class ActionControlTests(unittest.TestCase):
    def test_neck_trim_only_affects_output_and_releases_on_close(self):
        async def scenario():
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(neck_horizontal_param="Yaw", neck_vertical_param="Pitch", neck_rest_pitch=.006)
            dispatcher = Dispatcher(osc, avatar, Safety())
            for pitch in (0.0, -.5, -1.0, 1.0, 0.0):
                dispatcher._pose_values["neck"] = (0.0, pitch)
                dispatcher._publish_motion()
                self.assertEqual(dispatcher._pose_start("neck")[1], pitch)
            await dispatcher.aclose()
            values = [args[0] for _, address, args in osc.sent if address.endswith("/Pitch")]
            self.assertEqual(values, [.006, -.497, -1.0, 1.0, .006, 0.0])
            osc.close()

        asyncio.run(scenario())

    def test_standing_hip_scale_leaves_authored_poses_and_upper_body_free(self):
        async def scenario():
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(standing_hip_scale=.25, body_axes={
                "pelvis": ("Side", "Forward", "Drop"), "waist": ("Bend",),
            })
            dispatcher = Dispatcher(osc, avatar, Safety())
            try:
                await dispatcher.apply(parse_control_line("<<balance=0.5:0>>"))
                for _ in range(180):
                    dispatcher._advance_balance(time.monotonic(), .016)
                self.assertAlmostEqual(dispatcher._pose_start("pelvis")[0], .09, places=2)
                self.assertLess(dispatcher._pose_start("waist")[0], -.3)
                await dispatcher.apply(parse_control_line("<<pose_path=800:pelvis:0.5:0:0.3/hold>>"))
                now = time.monotonic() + 2
                dispatcher._advance_pose_paths(now)
                dispatcher._advance_balance(now, .016)
                self.assertEqual(dispatcher._pose_start("pelvis"), (.5, 0.0, .3))
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_pelvis_sends_a_complete_first_pose_then_only_changed_axes(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
        d = Dispatcher(osc, Avatar(body_axes={"pelvis": ("Side", "Forward", "Drop")}), Safety())
        try:
            for pose in [(0., 0., .1), (0., 0., .1), (0., 0., .3), (.15, 0., 0.)]:
                d._pose_values["pelvis"] = pose
                d._publish_motion()
            self.assertEqual([(path.rsplit("/", 1)[1], args[0]) for _, path, args in osc.sent], [
                ("Side", 0.), ("Forward", 0.), ("Drop", .1), ("Drop", .3), ("Side", .15), ("Drop", 0.),
            ])
        finally:
            asyncio.run(d.aclose())
            osc.close()

    def test_motion_clock_corrects_small_delays_without_bursting_after_a_stall(self) -> None:
        async def scenario():
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            d = Dispatcher(osc, Avatar(motion_tick_ms=20, body_axes={"waist": ("Waist",)}), Safety())
            now = 1000.
            waits = []

            async def wait(delay):
                nonlocal now
                waits.append(round(delay * 1000))
                if len(waits) == 5:
                    raise asyncio.CancelledError
                now += delay + (.002, .002, .15, .0)[len(waits) - 1]

            try:
                with patch("aiplayer.motion.controller.time") as clock, patch.object(d, "_wait_motion_tick", wait):
                    clock.monotonic.side_effect = lambda: now
                    await d.apply(parse_control_line("<<pose_path=700:waist:0.4/hold>>"))
                    with self.assertRaises(asyncio.CancelledError):
                        await d._motion_task
                self.assertEqual(waits, [20, 18, 18, 15, 20])
            finally:
                await d.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_fast_motion_keeps_refreshing_while_background_workers_are_busy(self) -> None:
        async def scenario():
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(motion_tick_ms=12, body_axes={"waist": ("Waist",)})
            dispatcher = Dispatcher(osc, avatar, Safety())
            loop = asyncio.get_running_loop()
            release = threading.Event()
            with ThreadPoolExecutor(1) as workers:
                loop.set_default_executor(workers)
                busy = loop.run_in_executor(None, release.wait, 3.)
                try:
                    await dispatcher.apply(parse_control_line("<<pose_path=250:waist:.35/hold>>"))

                    async def reached():
                        while not any(addr.endswith("/Waist") and args[0] >= .30 for _, addr, args in osc.sent):
                            await asyncio.sleep(.01)

                    await asyncio.wait_for(reached(), 1.5)
                    self.assertFalse(busy.done())
                finally:
                    await dispatcher.aclose()
                    release.set()
                    await busy
                sent = len(osc.sent)
                await asyncio.sleep(.04)
                self.assertEqual(len(osc.sent), sent)
                osc.close()

        asyncio.run(scenario())

    def test_balance_waits_until_the_tick_after_the_last_pose_sample(self) -> None:
        async def scenario():
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
            avatar = Avatar(motion_tick_ms=40, body_axes={"waist": ("Waist",)})
            dispatcher = Dispatcher(osc, avatar, Safety())
            now = 1000.0
            samples = []

            async def tick(_delay):
                nonlocal now
                values = [args[0] for _, addr, args in osc.sent if addr == "/avatar/parameters/Waist"]
                samples.append(values)
                osc.sent.clear()
                now += .04
                if len(samples) == 25:
                    await dispatcher.apply(parse_control_line("<<balance=-1:0>>"))
                if len(samples) == 35:
                    raise asyncio.CancelledError

            try:
                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now), \
                     patch.object(dispatcher, "_wait_motion_tick", tick):
                    await dispatcher.apply(parse_control_line("<<balance=0:0 pose_path=400:waist:0.3/hold:200>>"))
                    with self.assertRaises(asyncio.CancelledError):
                        await dispatcher._motion_task
            finally:
                await dispatcher.aclose()
                osc.close()
            self.assertEqual(len(samples), 35)
            self.assertLessEqual(max(map(len, samples)), 1)
            self.assertGreater(samples[-1][0], samples[-2][0])

        asyncio.run(scenario())

    def test_moving_one_joint_keeps_other_held_support_joints_through_release(self) -> None:
        async def scenario(held, movement, param, expected):
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
            avatar = Avatar(motion_tick_ms=40, foot_lift_param="Lift", body_axes={
                "pelvis": ("Side", "Forward", "Drop"),
                "left_leg": ("LSwing", "LKnee", "LAnkle", "LOut"),
                "right_leg": ("RSwing", "RKnee", "RAnkle", "ROut"),
            })
            dispatcher = Dispatcher(osc, avatar, Safety())
            now = 1000.0

            def advance():
                nonlocal now
                for _ in range(60):
                    now += .04
                    dispatcher._motion_tick(now, now - .04)

            try:
                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                    await dispatcher.apply(parse_control_line(f"<<balance=0:0 pose_path=900:{held}/hold>>"))
                    advance()
                    address = "/avatar/parameters/" + param
                    self.assertEqual([args[0] for _, addr, args in osc.sent if addr == address][-1], expected)
                    begin = len(osc.sent)
                    receipt = await dispatcher.apply(parse_control_line(f"<<pose_path=800:{movement}/hold:300>>"))
                    self.assertIn("pose_path", receipt.dispatched)
                    advance()
                    changes = [args[0] for _, addr, args in osc.sent[begin:] if addr == address and args[0] != expected]
                    self.assertEqual(changes, [])
            finally:
                await dispatcher.aclose()
                osc.close()

        for case in (
            ("pelvis:0.5:0.18:0.4", "left_leg:0.1:0.3:0", "Drop", .4),
            ("right_leg:0.1:0.45:0", "pelvis:0.15:0:0.2", "RKnee", .45),
        ):
            with self.subTest(held=case[0]):
                asyncio.run(scenario(*case))

    def test_waist_limit_applies_to_direct_coordinated_and_standing_motion(self) -> None:
        avatar = Avatar(body_axes={"waist": ("Waist",)})
        dispatcher = Dispatcher(VRChatOSC(Osc(), Chatbox(), dry_run=True), avatar, Safety(torso_max_power=.45))

        async def scenario():
            try:
                for command, expected in (
                    ("<<waist=100:0.9/hold>>", .45),
                    ("<<pose_path=100:waist:-0.9/hold>>", -.45),
                    ("<<pose_path=100:waist:0.08/hold>>", .08),
                ):
                    await dispatcher.apply(parse_control_line(command))
                    _, _, frames = dispatcher._pose_paths["waist"]
                    self.assertEqual(frames[0].pose, (expected,))
                    if abs(expected) == .45:
                        self.assertGreaterEqual(frames[0].duration_ms, 338)
                dispatcher._pose_paths.clear()
                await dispatcher.apply(parse_control_line("<<balance=1:0>>"))
                now = time.monotonic()
                for frame in range(90):
                    dispatcher._advance_balance(now + frame * .033, .033)
                self.assertEqual(dispatcher._pose_start("waist"), (-.45,))
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_short_desktop_turn_reaches_the_calibrated_power_before_it_expires(self) -> None:
        avatar = Avatar(motion_tick_ms=33, motion_ramp_ms=260, look_horizontal_min_power=.6)
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
        safety = Safety(allow_move=True)
        dispatcher = Dispatcher(osc, avatar, safety)

        async def scenario():
            try:
                start = 1000.0
                with patch("aiplayer.motion.controller.time.monotonic", return_value=start):
                    plan = Guard(safety).clamp(parse_control_line(
                        "<<silence head=right:soft:100 move=right:normal:500>>"
                    ))
                    await dispatcher.apply(plan)
                turns = []
                for i in range(1, 3):
                    dispatcher._advance_motion(start + i * .038, elapsed=.038)
                    turns.append(dispatcher._look.horizontal)
                    if i == 1:
                        self.assertAlmostEqual(dispatcher._walk.horizontal, .033 / .260)
                self.assertEqual(turns[-1], .6)
                self.assertLess(turns[0], turns[-1])
                dispatcher._advance_motion(start + .114, elapsed=.038)
                self.assertTrue(0 < dispatcher._look.horizontal < .6)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_pose_takes_over_from_moving_standing_balance(self) -> None:
        avatar = Avatar(left_arm_axes=("Lift", "Bend", "Wrist"))
        dispatcher = Dispatcher(VRChatOSC(Osc(), Chatbox(), dry_run=True), avatar, Safety())

        async def scenario():
            try:
                now = time.monotonic()
                dispatcher._balance_mode = True
                with patch.object(dispatcher._balance, "step", return_value={"left": (.5, 0.0, 0.0)}):
                    dispatcher._advance_balance(now, .04, pose_now=now)
                velocity = dispatcher._pose_velocity["left"][1][0]
                self.assertGreater(velocity, 0)
                with patch("aiplayer.motion.controller.time.monotonic", return_value=now):
                    await dispatcher.apply(parse_control_line("<<silence pose_path=600:left_arm:0.65>>"))
                _, start, frames = dispatcher._pose_paths["left"]
                self.assertGreater(start[0], 0)
                self.assertAlmostEqual(frames[0].start_velocity[0], velocity)
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_arm_release_and_next_gesture_share_the_moving_rest_pose(self) -> None:
        async def scenario(dt, explicit):
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(motion_tick_ms=round(dt * 1000),
                            left_arm_axes=("LL", "LB", "LW"), right_arm_axes=("RL", "RB", "RW"))
            dispatcher = Dispatcher(osc, avatar, Safety())
            now = 1000.0
            samples = []

            def tick():
                nonlocal now
                now += dt
                dispatcher._advance_posture(now, dispatcher._sample_pose_time(now), dt)
                samples.append(dispatcher._pose_start("left") + dispatcher._pose_start("right"))

            try:
                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                    dispatcher.start_posture_control()
                    hold = "hold" if explicit else "hold:300"
                    await dispatcher.apply(parse_control_line(f"<<right_arm=600:0.4:0.35:0.1/{hold}>>"))
                    if explicit:
                        for _ in range(round(.9 / dt)):
                            tick()
                        await dispatcher.apply(parse_control_line("<<right_arm=release>>"))
                    while dispatcher._pose_paths:
                        tick()
                    self.assertGreater(samples[-1][4], .05)
                    await dispatcher.apply(parse_control_line("<<pose_path=800:right_arm:0.55:0.5:0>>"))
                    for _ in range(4):
                        tick()
                    # Neither the returning arm nor its free counterpart should
                    # change velocity abruptly as the next gesture takes over.
                    for axis in zip(*samples[-9:]):
                        changes = [abs(c - 2 * b + a) / dt for a, b, c in zip(axis, axis[1:], axis[2:])]
                        self.assertLess(max(changes), .35, axis)
            finally:
                await dispatcher.aclose()
                osc.close()

        for dt in (.012, .033):
            for explicit in (True, False):
                with self.subTest(dt=dt, explicit=explicit):
                    asyncio.run(scenario(dt, explicit))

    def test_contact_requires_recent_samples_through_end_of_hold(self) -> None:
        target = ContactTarget("Chest", "left", (0.0, 0.0, 0.0), 0)
        control = ContactControl(target, target.pose, 10.0)
        contact = ContactAction({"left": ("chest", control)}, 0.3, 18.0)
        control.step(10.0, .05, (.85, 9.9))
        self.assertEqual(contact.update(10.0), "")
        self.assertIsNone(contact.reached_at)
        control.step(10.1, .05, (.85, 10.1))
        self.assertEqual(contact.update(10.1), "")
        control.step(10.45, .05, (.85, 10.1))
        self.assertEqual(contact.update(10.45), "")
        control.step(10.65, .05, (.85, 10.1))
        self.assertEqual(contact.update(10.65), "")
        self.assertIsNone(contact.reached_at)
        for now in (10.7, 10.8, 10.9, 11.01):
            control.step(now, .05, (.85, now))
            result = contact.update(now)
        self.assertEqual(result, "held")

    def test_positive_axis_sign_is_distinct_from_joint_separator(self) -> None:
        plan = parse_control_line("<<pose_path=700:torso:+0.3:-0.2+waist:+0.05>>")
        self.assertFalse(plan.blocked)
        self.assertEqual(plan.pose_path[0].targets, {"torso": (.3, -.2), "waist": (.05,)})
        ambiguous = parse_control_line("<<pose_path=700:torso:0.3+0.2>>")
        self.assertIn("pose_path", ambiguous.blocked)

    def test_coordinated_pose_preserves_unwritten_axes(self) -> None:
        avatar = Avatar(left_arm_axes=("Lift", "Bend", "Wrist", "Reach"))
        dispatcher = Dispatcher(VRChatOSC(Osc(), Chatbox(), dry_run=True), avatar, Safety())

        async def scenario():
            try:
                dispatcher._pose_values["left"] = (.2, .6, 0.0, .3)
                plan = parse_control_line("<<silence pose_path=500:left_arm:0.55/hold>>")
                receipt = await dispatcher.apply(plan)
                self.assertEqual(receipt.dispatched, ("pose_path",))
                self.assertEqual(dispatcher._pose_paths["left"][2][0].pose, (.55, .6, 0.0, .3))
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_contact_inherits_arm_velocity_and_passes_it_to_release(self) -> None:
        avatar = Avatar(
            left_arm_axes=("Lift", "Bend", "Wrist"), body_sensors={"Chest": "left"},
            contact_targets={"chest": ContactTarget("Chest", "left", (.1, 0.0, 0.0), 0)},
        )
        dispatcher = Dispatcher(VRChatOSC(Osc(), Chatbox(), dry_run=True), avatar, Safety())

        async def scenario():
            try:
                await dispatcher.apply(parse_control_line("<<silence pose_path=600:left_arm:0.9/hold>>"))
                start = dispatcher._pose_paths["left"][0]
                wall = time.monotonic()
                for i in range(1, 7):
                    now = wall + .05 * i
                    dispatcher._advance_pose_paths(dispatcher._sample_pose_time(now))
                self.assertGreater(dispatcher._pose_time(now), start)
                before_contact = dispatcher._pose_velocity["left"][1][0]
                with patch("aiplayer.motion.controller.time.monotonic", return_value=now):
                    await dispatcher.apply(parse_control_line("<<silence contact=chest>>"))
                control = dispatcher._contact.hands["left"][1]
                self.assertAlmostEqual(control.velocity[0], before_contact * 1000)
                self.assertEqual(dispatcher.motion_feedback_parameters[-1], "Chest")
                for _ in range(8):
                    now += .05
                    dispatcher._sample_pose_time(now)
                    dispatcher._advance_contact(now, .05)
                self.assertLess(control.velocity[0], 0)
                with patch("aiplayer.motion.controller.time.monotonic", return_value=now):
                    await dispatcher.apply(parse_control_line("<<silence contact=off>>"))
                self.assertLess(dispatcher._pose_paths["left"][2][0].start_velocity[0], 0)
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_measured_move_brakes_on_progress_and_stops_when_airborne(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
        dispatcher = Dispatcher(osc, Avatar(), Safety(allow_move=True))

        async def scenario():
            try:
                plan = Guard(Safety(allow_move=True)).clamp(parse_control_line("<<silence move=left:20cm>>"))
                receipt = await dispatcher.apply(plan)
                self.assertEqual(dict(receipt.blocked)["move"], "missing_live_ground_or_velocity")
                start = time.monotonic()

                def tick(now, *, grounded=True):
                    with patch("aiplayer.motion.controller.time.monotonic", return_value=now):
                        dispatcher.note_avatar_parameter("Grounded", grounded)
                        power = dispatcher._walk.horizontal
                        velocity = math.copysign(max(0.0, abs(power) - .1) * 3.33, power)
                        dispatcher.note_avatar_parameter("VelocityX", velocity)
                        dispatcher.note_avatar_parameter("VelocityZ", 0.0)
                        dispatcher._advance_motion(now)

                tick(start)
                with patch("aiplayer.motion.controller.time.monotonic", return_value=start):
                    receipt = await dispatcher.apply(plan)
                self.assertEqual(receipt.dispatched, ("move",))
                move = dispatcher._walk.goal
                for i in range(1, 70):
                    tick(start + i / 30)
                    if dispatcher._walk.goal is None:
                        break
                self.assertIsNone(dispatcher._walk.goal)
                self.assertIn("开始收步", dispatcher.body_state_text())
                self.assertAlmostEqual(move.distance, .2, delta=.025)

                now = start + 3
                tick(now)
                with patch("aiplayer.motion.controller.time.monotonic", return_value=now):
                    await dispatcher.apply(plan)
                move = dispatcher._walk.goal
                tick(now + .04)
                tick(now + .08, grounded=False)
                self.assertIn("离地", move.result)
                self.assertEqual(dispatcher._walk.horizontal, 0)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_swing_releases_its_stance_when_the_support_foot_is_off_ground(self) -> None:
        avatar = Avatar(
            foot_lift_param="StepLift",
            foot_ground={"right_leg": ("RightGround", .10)},
            body_axes={"pelvis": ("Side", "Fore", "Drop"),
                       "left_leg": ("LeftSwing", "LeftBend", "LeftAnkle", "LeftOut"),
                       "right_leg": ("RightSwing", "RightBend", "RightAnkle", "RightOut")},
        )
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
        dispatcher = Dispatcher(osc, avatar, Safety())

        async def scenario():
            try:
                plan = parse_control_line("<<silence pose_path=800:left_leg:0:0:0:0.45/hold>>")
                receipt = await dispatcher.apply(plan)
                self.assertEqual(receipt.dispatched, ("pose_path",))
                start, _, _ = dispatcher._pose_paths["foot_lift"]
                for i in range(70):
                    now = start + i / 30
                    with patch("aiplayer.motion.controller.time.monotonic", return_value=now):
                        dispatcher._advance_pose_paths(now)
                        dispatcher.note_avatar_parameter("Grounded", True)
                        dispatcher.note_avatar_parameter("RightGround", .17 if i >= 11 else .10)
                        dispatcher._check_step_support(now)
                    if dispatcher._stance_result:
                        break
                self.assertIn("失去可靠支撑", dispatcher.body_state_text())
                self.assertEqual(dispatcher._pose_paths["foot_lift"][2][-1].pose, (0.0,))
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_calibrated_contact_corrects_the_slipping_hand_and_waits_for_feedback(self) -> None:
        avatar = Avatar(
            left_arm_axes=("LeftLift", "LeftBend", "LeftWrist", "LeftReach"),
            right_arm_axes=("RightLift", "RightBend", "RightWrist", "RightReach"),
            body_sensors={"LeftChest": "左手靠近胸前", "RightChest": "右手靠近胸前"},
            contact_targets={
                "left": ContactTarget("LeftChest", "left", (0.0, 0.0, 0.0, 0.0), 0),
                "right": ContactTarget("RightChest", "right", (0.0, 0.5, 0.0, 0.0), 3, (
                    (0.15, 0.0, 0.0), (0.0, 0.30, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.15),
                )),
            },
        )
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
        dispatcher = Dispatcher(osc, avatar, Safety())

        async def scenario():
            try:
                await dispatcher.apply(parse_control_line("<<silence contact=left+right:1000>>"))
                start = time.monotonic()
                sensor_levels = {}

                def tick(seconds, **readings):
                    now = start + seconds
                    sensor_levels.update((name, value) for name, value in readings.items() if name in avatar.body_sensors)
                    with patch("aiplayer.motion.controller.time.monotonic", return_value=now):
                        for name, value in (readings | sensor_levels).items():
                            dispatcher.note_avatar_parameter(name, value)
                        dispatcher._advance_contact(now, 1 / 30)

                for i in range(61):
                    tick(i / 30)
                tick(2.1, LeftChest=.9, RightChest=.9)
                contact = dispatcher._contact
                self.assertIsNotNone(contact.reached_at)
                tick(2.2, RightChest=0, RightLift=0, RightBend=.55, RightWrist=0, RightReach=0)
                self.assertIsNone(contact.reached_at)
                self.assertIn("估计距目标 1.5 厘米", dispatcher.body_state_text())
                for frame in range(67, 115):
                    now = frame / 30
                    tick(now)
                    if dispatcher._pose_values["right"][1] < .475:
                        break
                self.assertLess(dispatcher._pose_values["right"][1], .475)
                self.assertEqual(dispatcher._pose_values["right"][3], 0)
                self.assertEqual(dispatcher._pose_values["left"], (0.0,) * 4)
                self.assertIsNone(contact.reached_at)
                tick(now + .01, RightChest=.9)
                for frame in range(1, 21):
                    tick(now + frame / 30)
                    if contact.reached_at is not None:
                        break
                self.assertIsNotNone(contact.reached_at)
                self.assertIn("传感器确认", dispatcher.body_state_text())
                resumed = contact.reached_at - start
                tick(resumed + .75)
                self.assertIs(dispatcher._contact, contact)
                tick(resumed + 1.05)
                self.assertIsNone(dispatcher._contact)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_two_hand_contact_holds_only_while_both_sensors_confirm(self) -> None:
        axes = ("Lift", "Bend", "Wrist", "Reach", "Twist")
        neutral = (0.0,) * len(axes)
        avatar = Avatar(
            left_arm_axes=tuple("Left" + axis for axis in axes),
            right_arm_axes=tuple("Right" + axis for axis in axes),
            body_sensors={"LeftChest": "左手贴近胸前", "RightChest": "右手贴近胸前"},
            contact_targets={
                "left_target": ContactTarget("LeftChest", "left", neutral, 4),
                "right_target": ContactTarget("RightChest", "right", neutral, 4),
            },
        )
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
        dispatcher = Dispatcher(osc, avatar, Safety())

        async def scenario():
            try:
                receipt = await dispatcher.apply(parse_control_line(
                    "<<silence contact=left_target+right_target:500>>"
                ))
                self.assertEqual(receipt.dispatched, ("contact",))
                start = time.monotonic()
                sensor_levels = {}

                def tick(seconds, **readings):
                    now = start + seconds
                    sensor_levels.update(readings)
                    with patch("aiplayer.motion.controller.time.monotonic", return_value=now):
                        for name, value in sensor_levels.items():
                            dispatcher.note_avatar_parameter(name, value)
                        dispatcher._advance_contact(now, 0.033)

                tick(.1, LeftChest=.8)
                tick(.8)
                self.assertIsNone(dispatcher._contact.reached_at)
                tick(.9, RightChest=.8)
                self.assertIsNotNone(dispatcher._contact.reached_at)
                contact = dispatcher._contact
                await dispatcher.apply(parse_control_line("<<silence contact=right_target+left_target:500>>"))
                self.assertIs(dispatcher._contact, contact)
                tick(1.2, RightChest=.25)
                self.assertIsNone(dispatcher._contact.reached_at)
                tick(1.3, RightChest=.8)
                for i in range(40, 80):
                    tick(i / 30)
                    if dispatcher._contact.reached_at is not None:
                        break
                resumed = dispatcher._contact.reached_at - start
                tick(resumed + .4)
                self.assertTrue(dispatcher.finite_motion_active)
                tick(resumed + .6)
                self.assertIsNone(dispatcher._contact)
                self.assertIn("保持 0.5 秒", dispatcher.body_state_text())

                receipt = await dispatcher.apply(parse_control_line(
                    "<<silence contact=left_target+right_target:500>>"
                ))
                self.assertEqual(receipt.dispatched, ("contact",))
                sensor_levels.clear()
                tick(11)
                self.assertIsNone(dispatcher._contact)
                self.assertIn("未能确认", dispatcher.body_state_text())
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_retargeting_an_airborne_foot_keeps_it_clear_until_the_new_landing(self) -> None:
        start = {"pelvis": (0.6, 0.0, 0.0), "left_leg": (0.0, 0.0, 0.0, 0.25),
                 "right_leg": (0.0, 0.0, 0.0, 0.0), "foot_lift": (-0.65,)}
        target = start | {"left_leg": (0.0, 0.0, 0.0, 0.5), "foot_lift": (0.0,)}
        steps = [pose for _, pose in foot_placement_steps(start, target, 600)]
        self.assertEqual(steps[0]["foot_lift"], (-0.65,))
        self.assertEqual(steps[1]["left_leg"][3], target["left_leg"][3])
        self.assertGreater(steps[1]["left_leg"][1], start["left_leg"][1])
        self.assertEqual(steps[1]["foot_lift"], (-0.65,))
        self.assertEqual(steps[-1]["foot_lift"], (0.0,))
        self.assertEqual(steps[-1]["left_leg"], target["left_leg"])
        self.assertTrue(all(pose["right_leg"] == start["right_leg"] for pose in steps))

    def test_stance_step_coordinates_pelvis_and_swing_knee(self) -> None:
        start = {"pelvis": (0.0, 0.0, 0.0), "left_leg": (0.0, 0.03, 0.0, 0.0),
                 "right_leg": (0.0, 0.05, 0.0, 0.0), "foot_lift": (0.0,)}
        target = start | {"left_leg": (0.0, 0.03, 0.0, 0.30)}
        _, transfer, lift, travel, land = [pose for _, pose in foot_placement_steps(start, target, 900)]
        self.assertGreater(transfer["pelvis"][0], .3)
        self.assertLess(transfer["pelvis"][0], .6)
        self.assertGreater(transfer["pelvis"][2], start["pelvis"][2])
        self.assertGreater(lift["left_leg"][1], start["left_leg"][1] + .1)
        self.assertEqual(travel["left_leg"][3], target["left_leg"][3])
        self.assertLess(lift["foot_lift"][0], travel["foot_lift"][0])
        self.assertLess(travel["foot_lift"][0], -.25)
        self.assertEqual(land["left_leg"], target["left_leg"])
        self.assertEqual(land["right_leg"], start["right_leg"])

    def test_planted_flexion_tracks_depth_through_hold_and_return(self):
        async def scenario():
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            ratios = (-.4/.86, .32/.86, .75/.86, .15/.86)
            avatar = Avatar(motion_tick_ms=12, support_per_drop=ratios,
                            foot_lift_param="Lift", body_axes={
                                "pelvis": ("Side", "Forward", "Drop"),
                                "left_leg": ("LSwing", "LKnee", "LAnkle", "LOut"),
                                "right_leg": ("RSwing", "RKnee", "RAnkle", "ROut")})
            dispatcher = Dispatcher(osc, avatar, Safety())
            now = 1000.0
            try:
                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                    for depth, knee in ((.55, .72), (.86, .75)):
                        result = await dispatcher.apply(parse_control_line(
                            f"<<balance=0:0 pose_path=1200:pelvis:0:-0.0078:{depth}"
                            f"+left_leg:0.3:{knee}:0.15:keep+right_leg:0.3:{knee}:0.15:keep/hold:1500>>"))
                        self.assertFalse(result.blocked)
                        for tick in range(300):
                            now += .012
                            dispatcher._advance_posture(now, dispatcher._sample_pose_time(now), .012)
                            _, forward, drop = dispatcher._pose_start("pelvis")
                            if 99 <= tick < 225:
                                self.assertAlmostEqual(drop, depth)
                            for leg in ("left_leg", "right_leg"):
                                thigh, bend, ankle, width = dispatcher._pose_start(leg)
                                for actual, scale in zip((forward, thigh, bend, ankle), ratios):
                                    self.assertAlmostEqual(actual, drop * scale, delta=.0002)
                                self.assertEqual(width, 0)
                        self.assertAlmostEqual(drop, 0)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_support_calibration_leaves_independent_joints_and_kept_axes_alone(self):
        async def scenario():
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(support_per_drop=(-.5, .4, .9, .2), body_axes={
                "pelvis": ("Side", "Forward", "Drop"),
                "left_leg": ("LSwing", "LKnee", "LAnkle"),
                "right_leg": ("RSwing", "RKnee", "RAnkle")})
            dispatcher = Dispatcher(osc, avatar, Safety())
            try:
                result = await dispatcher.apply(parse_control_line(
                    "<<pose_path=1000:pelvis:0.1:0.12:0.3+left_leg:0.3:0.6:0.1+right_leg:0.1:0.2:0"
                    "/1000:pelvis:keep:keep:0.5+left_leg:0.3:0.6:0.1+right_leg:0.3:0.6:0.1/hold>>"))
                self.assertFalse(result.blocked)
                start = dispatcher._pose_paths["pelvis"][0]
                dispatcher._advance_pose_paths(start + 1)
                self.assertEqual(dispatcher._pose_start("left_leg"), (.3, .6, .1))
                self.assertEqual(dispatcher._pose_start("right_leg"), (.1, .2, 0))
                dispatcher._advance_pose_paths(start + 2)
                self.assertEqual(dispatcher._pose_start("pelvis"), (.1, .12, .5))
                self.assertEqual(dispatcher._pose_start("left_leg"), (.2, .45, .1))
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_crouch_then_lean_preserves_the_crouch_through_a_second_pause(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
            avatar = Avatar(
                torso_horizontal_param="Twist", torso_vertical_param="Lean", capabilities={"torso": True},
                foot_lift_param="Lift", body_axes={
                    "pelvis": ("Side", "Forward", "Drop"),
                    "left_leg": ("LSwing", "LKnee", "LAnkle", "LOut"),
                    "right_leg": ("RSwing", "RKnee", "RAnkle", "ROut"),
                },
            )
            dispatcher = Dispatcher(osc, avatar, Safety())
            try:
                plan = parse_control_line(
                    "<<silence pose_path=900:pelvis:0:-0.4:0.86"
                    "+left_leg:0.32:0.75:0.15+right_leg:0.32:0.75:0.15"
                    "/hold:300/700:torso:keep:0.7/hold:1000/700:torso:keep:0"
                    "/800:pelvis:0:0:0+left_leg:0:0:0+right_leg:0:0:0/release>>"
                )
                self.assertFalse(plan.blocked)
                self.assertEqual(len(plan.pose_path), 6)
                self.assertEqual((await dispatcher.apply(plan)).dispatched, ("pose_path",))
                started = dispatcher._pose_paths["torso"][0]
                for offset, torso, squat in (
                    (1.1, 0.0, 0.86),
                    (2.4, 0.7, 0.86),
                    (3.6, 0.0, 0.86),
                    (4.5, 0.0, 0.0),
                ):
                    dispatcher._advance_pose_paths(started + offset)
                    self.assertEqual(dispatcher._pose_start("torso")[1], torso)
                    self.assertEqual(dispatcher._pose_start("pelvis")[2], squat)
                    for side in ("left_leg", "right_leg"):
                        self.assertEqual(dispatcher._pose_start(side)[1], .75 if squat else 0.0)
                    self.assertEqual(dispatcher._pose_start("foot_lift"), (0.0,))
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_coordinated_pose_limits_targets_separately_from_pauses(self) -> None:
        target = "500:torso:0:0.5"
        plan = parse_control_line("<<pose_path=" + "/".join([target] * 8 + ["hold:450"] * 4) + ">>")
        self.assertFalse(plan.blocked)
        self.assertEqual(len(plan.pose_path), 12)
        plan = parse_control_line("<<pose_path=" + "/".join([target] * 9) + ">>")
        self.assertIn("Too many pose targets", plan.blocked["pose_path"])
        plan = parse_control_line("<<pose_path=" + "/".join([target, *["hold:450"] * 5]) + ">>")
        self.assertIn("Too many pose pauses", plan.blocked["pose_path"])

    def test_pose_handoff_does_not_resample_a_separate_arm_path(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
            avatar = Avatar(left_arm_axes=("LeftLift", "LeftBend", "LeftWrist"),
                            right_arm_axes=("RightLift", "RightBend", "RightWrist"))
            dispatcher = Dispatcher(osc, avatar, Safety(), on_pose_continue=lambda *_: None)
            try:
                await dispatcher.apply(parse_control_line(
                    "<<activity=抬手看看 pose_path=600:right_arm:0.45:0.25:0/hold:2100>>"
                ), offer_pose_continuation=True)
                handoff = dispatcher._pose_handoff
                assert handoff is not None
                await dispatcher.apply(parse_control_line("<<left_arm=1800:0.5:0.45:0/hold>>"))
                dispatcher._advance_pose_handoff(handoff.end - 1)
                following = parse_control_line("<<pose_path=600:right_arm:0.6:0.25:0/hold>>").pose_path
                self.assertEqual(dispatcher.queue_pose_continuation(handoff.started, following), "")

                dispatcher._advance_pose_handoff(handoff.end + .06)
                self.assertFalse(any(addr.endswith("/LeftLift") for _, addr, _ in osc.sent))
                self.assertEqual(dispatcher._pose_paths["right"][1], (0.45, 0.25, 0.0))
                dispatcher._advance_pose_paths(handoff.end + .06)
                dispatcher._publish_motion()
                self.assertTrue(any(addr.endswith("/LeftLift") for _, addr, _ in osc.sent))
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_explicit_pose_release_prevents_another_continuation(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
            avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"))
            offers, finished = [], []
            dispatcher = Dispatcher(osc, avatar, Safety(), on_motion_settled=finished.append,
                                    on_pose_continue=lambda _, name: offers.append(name))
            try:
                start = parse_control_line("<<activity=挥手 pose_path=500:right_arm:0.45:0.25:0/hold:2050>>")
                ending = parse_control_line("<<activity=挥手 pose_path=2400:right_arm:0.35:0.2:0/hold:500/release>>")
                await dispatcher.apply(ending, offer_pose_continuation=True)
                self.assertIsNone(dispatcher._pose_handoff)
                self.assertEqual(dispatcher._motion_activity, "")
                self.assertEqual(dispatcher._arm_hold_activities, {})

                await dispatcher.apply(start, offer_pose_continuation=True)
                handoff = dispatcher._pose_handoff
                assert handoff is not None
                dispatcher._advance_pose_handoff(handoff.end - 1)
                self.assertEqual(offers, ["挥手"])
                self.assertEqual(dispatcher.queue_pose_continuation(handoff.started, ending.pose_path,
                                                                   release=ending.pose_release), "")
                dispatcher._advance_pose_handoff(handoff.end + .05)
                self.assertIsNone(dispatcher._pose_handoff)
                self.assertEqual(dispatcher._motion_activity, "")
                started, _, frames = dispatcher._pose_paths["right"]
                dispatcher._advance_pose_paths(started + sum(frame.duration_ms for frame in frames) / 1000 + .01)
                self.assertEqual(dispatcher._pose_start("right"), (0.0, 0.0, 0.0))
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_pose_continuation_keeps_unmentioned_joints_until_the_activity_releases(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
            avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"),
                            torso_horizontal_param="TorsoYaw", torso_vertical_param="TorsoPitch",
                            capabilities={"torso": True})
            dispatcher = Dispatcher(osc, avatar, Safety(), on_pose_continue=lambda *_: None)
            try:
                await dispatcher.apply(parse_control_line(
                    "<<activity=观察周围 pose_path=600:right_arm:0.5:0.3:0/hold:2100>>"
                ), offer_pose_continuation=True)
                handoff = dispatcher._pose_handoff
                assert handoff is not None
                dispatcher._advance_pose_handoff(handoff.end - 1)
                following = parse_control_line("<<pose_path=600:torso:0.35:0/hold:700/release>>")
                self.assertEqual(dispatcher.queue_pose_continuation(
                    handoff.started, following.pose_path, release=following.pose_release,
                ), "")
                dispatcher._advance_pose_handoff(handoff.end + .02)
                started, _, frames = dispatcher._pose_paths["right"]
                dispatcher._advance_pose_paths(started + .9)
                self.assertEqual(dispatcher._pose_start("right"), (0.5, 0.3, 0.0))
                self.assertGreater(dispatcher._pose_start("torso")[0], 0)
                end = started + sum(frame.duration_ms for frame in frames) / 1000
                dispatcher._advance_pose_paths(end + .01)
                self.assertEqual(dispatcher._pose_start("right"), (0.0, 0.0, 0.0))
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_late_pose_continuation_uses_the_current_return_pose_and_expires_after_it(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
            avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"))
            dispatcher = Dispatcher(osc, avatar, Safety(), on_pose_continue=lambda *_: None)
            start = parse_control_line("<<activity=抬手看看 pose_path=600:right_arm:0.55:0.25:0/hold:2100>>")
            following = parse_control_line("<<pose_path=600:right_arm:0.35:0.4:0.1/hold>>").pose_path
            try:
                for index, delay_fraction in enumerate((.5, 1.1)):
                    with patch("aiplayer.motion.controller.time.monotonic", return_value=1000 + 10 * index):
                        await dispatcher.apply(start, offer_pose_continuation=True)
                    handoff = dispatcher._pose_handoff
                    assert handoff is not None
                    dispatcher._advance_pose_handoff(handoff.end - 1)
                    dispatcher._advance_pose_handoff(handoff.end + .01)
                    late = handoff.end + delay_fraction * (handoff.release_end - handoff.end)
                    wall = handoff.started
                    while wall < late:
                        wall = min(late, wall + .033)
                        dispatcher._advance_pose_paths(dispatcher._sample_pose_time(wall))
                    current = dispatcher._pose_start("right")
                    with patch("aiplayer.motion.controller.time.monotonic", return_value=late):
                        outcome = dispatcher.queue_pose_continuation(handoff.started, following)
                        dispatcher._advance_pose_handoff(late)
                    if delay_fraction < 1:
                        self.assertEqual(outcome, "")
                        self.assertGreater(current[0], 0.0)
                        self.assertLess(current[0], 0.55)
                        self.assertEqual(dispatcher._pose_paths["right"][1], current)
                    else:
                        self.assertEqual(outcome, "pose_continuation_expired")
                        self.assertIsNone(dispatcher._pose_handoff)
                        self.assertNotIn("right", dispatcher._pose_paths)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_small_timing_jitter_does_not_halve_pose_speed(self) -> None:
        async def scenario():
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"), motion_tick_ms=10)
            dispatcher = Dispatcher(osc, avatar, Safety())
            wall = 1000.
            try:
                with patch("aiplayer.motion.controller.time.monotonic", return_value=wall):
                    await dispatcher.apply(parse_control_line("<<right_arm=800:0.6:0.5:0.3>>"))
                pose_time = dispatcher._sample_pose_time(wall)
                for gap, expected in (
                    (.0199, .0199), (.0201, .020), (.031, .020), (.095, .010), (.095, .015), (.3, .010),
                    # One stall after a normal tick must not double the first
                    # step back. Persistently slow updates retain two ticks.
                    (.010, .010), (.045, .010), (.045, .020), (.010, .010), (.025, .015),
                ):
                    wall += gap
                    sample = dispatcher._sample_pose_time(wall)
                    self.assertAlmostEqual(sample - pose_time, expected)
                    dispatcher._advance_pose_paths(sample)
                    pose_time = sample
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_pose_tick_gap_keeps_the_return_and_queued_handoff_on_one_clock(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"), motion_tick_ms=33)
            dispatcher = Dispatcher(osc, avatar, Safety(), on_pose_continue=lambda *_: None)
            try:
                with patch("aiplayer.motion.controller.time.monotonic", return_value=1000.0):
                    await dispatcher.apply(parse_control_line(
                        "<<pose_path=600:right_arm:0.65:0.25:0/hold:2100>>"
                    ), offer_pose_continuation=True)
                handoff = dispatcher._pose_handoff
                assert handoff is not None

                def tick(wall: float) -> None:
                    with patch("aiplayer.motion.controller.time.monotonic", return_value=wall):
                        pose_now = dispatcher._sample_pose_time(wall)
                        dispatcher._advance_pose_handoff(pose_now)
                        dispatcher._advance_pose_paths(pose_now)

                wall = handoff.started + .045
                tick(wall)
                self.assertAlmostEqual(dispatcher._pose_time(wall), wall)
                while wall + .033 < handoff.end + .05:
                    wall += .033
                    tick(wall)
                before = dispatcher._pose_start("right")[0]
                before_pose_time = dispatcher._pose_time(wall)
                predicted = dispatcher._pose_time(wall + .055)
                resumed = wall + .55
                tick(resumed)
                self.assertAlmostEqual(dispatcher._pose_time(resumed) - before_pose_time, .033)
                self.assertGreaterEqual(dispatcher._pose_time(resumed), predicted - 1e-9)
                self.assertLess(before - dispatcher._pose_start("right")[0], .15)
                self.assertGreater(resumed, handoff.release_end)
                with patch("aiplayer.motion.controller.time.monotonic", return_value=resumed):
                    self.assertGreater(dispatcher.motion_horizon(), resumed)
                    following = parse_control_line("<<pose_path=600:right_arm:0.5:0.4:0/hold>>").pose_path
                    self.assertEqual(dispatcher.queue_pose_continuation(handoff.started, following), "")
                tick(resumed + .033)
                self.assertNotEqual(dispatcher._pose_paths["right"][0], handoff.started)
                self.assertLess(dispatcher._pose_start("right")[0], before)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_pose_keeps_speed_through_an_intermediate_target_and_settles_into_balance(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"),
                            body_axes={"pelvis": ("Side", "Forward", "Drop")})
            dispatcher = Dispatcher(osc, avatar, Safety())
            try:
                dispatcher.start_posture_control()
                await dispatcher.apply(parse_control_line("<<balance=0.4:0.5>>"))
                plan = parse_control_line("<<pose_path=500:right_arm:0.2:0.2:0/500:right_arm:0.4:0.3:0>>")
                await dispatcher.apply(plan, offer_pose_continuation=True)
                started, _, frames = dispatcher._pose_paths["right"]
                samples = []
                for offset in (0.49, 0.5, 0.51):
                    dispatcher._advance_pose_paths(started + offset)
                    samples.append(dispatcher._pose_start("right")[0])
                self.assertAlmostEqual(samples[1], .2, places=4)
                self.assertGreater(samples[1] - samples[0], .003)
                self.assertAlmostEqual(samples[2] - samples[1], samples[1] - samples[0], places=3)

                end = started + sum(frame.duration_ms for frame in frames) / 1000
                for offset in range(53):
                    now = started + 0.033 * offset
                    dispatcher._advance_pose_paths(now)
                    dispatcher._advance_balance(now, .033)
                dispatcher._advance_pose_paths(end)
                base_arm = dispatcher._standing_pose["right"]
                self.assertGreater(base_arm[0], 0)
                self.assertEqual(dispatcher._pose_start("right"), base_arm)
                self.assertNotIn("right", dispatcher._pose_paths)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_coordinated_pose_at_neutral_still_blends_to_the_standing_target(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
            avatar = Avatar(body_axes={"pelvis": ("Side", "Forward", "Drop")})
            dispatcher = Dispatcher(osc, avatar, Safety(), on_pose_continue=lambda *_: None)
            try:
                dispatcher.start_posture_control()
                await dispatcher.apply(parse_control_line("<<balance=0.5:0>>"))
                await dispatcher.apply(parse_control_line(
                    "<<pose_path=650:pelvis:-0.3:0:0/650:pelvis:0:0:0/hold:1300>>"
                ), offer_pose_continuation=True)
                handoff = dispatcher._pose_handoff
                assert handoff is not None
                self.assertGreater(handoff.release_end, handoff.end)
                samples = []
                for index in range(9):
                    now = handoff.end + index * .04
                    dispatcher._advance_pose_handoff(now)
                    dispatcher._advance_pose_paths(now)
                    dispatcher._advance_balance(now, .04)
                    self.assertIn("pelvis", dispatcher._pose_paths)
                    samples.append(dispatcher._pose_start("pelvis")[0])
                self.assertEqual(samples[0], 0.0)
                self.assertGreater(samples[-1], 0.01)
                self.assertLess(max(abs(after - before) for before, after in zip(samples, samples[1:])), .04)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_standing_moves_the_torso_with_the_hips_while_the_arms_rest(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(
                left_arm_axes=("LeftLift", "LeftBend", "LeftWrist"),
                right_arm_axes=("RightLift", "RightBend", "RightWrist"),
                torso_horizontal_param="Turn", torso_vertical_param="Lean", capabilities={"torso": True},
                body_axes={"pelvis": ("Side", "Forward", "Drop"), "waist": ("Waist",)},
            )
            dispatcher = Dispatcher(osc, avatar, Safety())
            try:
                dispatcher._balance._random.seed(42)
                dispatcher.start_posture_control()
                start = time.monotonic()
                for frame in range(400):
                    dispatcher._advance_balance(start + frame * .033, .033)
                    dispatcher._publish_motion()
                values = {
                    param: [args[0] for _, addr, args in osc.sent if addr.endswith(f"/{param}")]
                    for param in ("Side", "Forward", "Waist", "Turn", "Lean", "LeftLift", "RightLift")
                }
                for param, travel in (("Side", .35), ("Forward", .10), ("Waist", .38), ("Turn", .28), ("Lean", .16)):
                    samples = values[param]
                    self.assertGreater(max(samples) - min(samples), travel, msg=param)
                    self.assertLessEqual(max(abs(b - a) for a, b in zip(samples, samples[1:])), .024, msg=param)
                self.assertLess(max(values["LeftLift"] + values["RightLift"]), .14)
                self.assertFalse(dispatcher.finite_motion_active)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_standing_lean_does_not_snap_hips_or_trigger_a_squat(self) -> None:
        async def scenario():
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
            avatar = Avatar(
                motion_tick_ms=40, right_arm_axes=("Lift", "Bend", "Wrist", "Reach"),
                torso_horizontal_param="Turn", torso_vertical_param="Lean", capabilities={"torso": True},
                body_axes={"pelvis": ("Side", "Forward", "Drop"),
                           "left_leg": ("LSwing", "LKnee", "LAnkle"), "right_leg": ("RSwing", "RKnee", "RAnkle")},
            )
            dispatcher = Dispatcher(osc, avatar, Safety())
            dispatcher._balance._random.seed(42)
            now = 1000.0
            samples = []
            try:
                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                    await dispatcher.apply(parse_control_line("<<balance=0:0.55 right_arm=500:1:0.6:0:1/hold>>"))
                    for frame in range(180):
                        if frame == 45:
                            await dispatcher.apply(parse_control_line("<<pose_path=600:torso:0:0.4/hold:500>>"))
                        if frame == 125:
                            await dispatcher.apply(parse_control_line(
                                "<<pose_path=800:pelvis:0:0:0.55+left_leg:0.3:0.6:0+right_leg:0.3:0.6:0/hold>>"
                            ))
                        now += .04
                        dispatcher._advance_pose_paths(now)
                        dispatcher._advance_balance(now, .04)
                        samples.append(dispatcher._pose_start("pelvis"))
                    forward = [pose[1] for pose in samples[:125]]
                    self.assertLess(min(forward), -.05)
                    self.assertLess(max(abs(a-b) for a, b in zip(forward, forward[1:])), .012)
                    self.assertLess(max(pose[2] for pose in samples[:125]), .02)
                    self.assertAlmostEqual(samples[-1][2], .55)
                    for leg in ("left_leg", "right_leg"):
                        self.assertAlmostEqual(dispatcher._pose_start(leg)[1], .6)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_chest_turn_transfers_weight_to_the_legs_even_with_limited_hip_travel(self):
        async def scenario():
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(
                motion_tick_ms=12, standing_hip_scale=.25, foot_lift_param="Lift",
                torso_horizontal_param="Turn", torso_vertical_param="Lean", capabilities={"torso": True},
                body_axes={"pelvis": ("Side", "Forward", "Drop"), "waist": ("Waist",),
                           "left_leg": ("LSwing", "LKnee", "LAnkle", "LOut"),
                           "right_leg": ("RSwing", "RKnee", "RAnkle", "ROut")},
            )
            dispatcher = Dispatcher(osc, avatar, Safety())
            now = 1000.0
            try:
                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                    for sign in (1, -1):
                        result = await dispatcher.apply(parse_control_line(
                            f"<<balance=0:0 pose_path=900:torso:{sign * .45}:0.1/hold>>"))
                        self.assertFalse(result.blocked)
                        for _ in range(240):
                            now += .012
                            dispatcher._advance_posture(now, dispatcher._sample_pose_time(now), .012)
                            self.assertFalse(any(dispatcher._pose_start("foot_lift")))
                            self.assertEqual(dispatcher._pose_start("left_leg")[3], 0)
                            self.assertEqual(dispatcher._pose_start("right_leg")[3], 0)
                        side, forward, drop = dispatcher._pose_start("pelvis")
                        self.assertGreater(sign * side, .025)
                        self.assertAlmostEqual(forward, 0, places=3)
                        self.assertLess(drop, .02)
                        self.assertLess(sign * dispatcher._pose_start("waist")[0], -.1)
                        knees = dispatcher._pose_start("left_leg")[1] - dispatcher._pose_start("right_leg")[1]
                        self.assertGreater(sign * knees, .01)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_free_legs_follow_the_hips_without_moving_planted_feet(self) -> None:
        async def scenario():
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
            avatar = Avatar(foot_lift_param="Lift", body_axes={
                "waist": ("Waist",), "pelvis": ("Side", "Forward", "Drop"),
                "left_leg": ("LSwing", "LKnee", "LAnkle", "LOut"),
                "right_leg": ("RSwing", "RKnee", "RAnkle", "ROut"),
            })
            dispatcher = Dispatcher(osc, avatar, Safety())
            now = 1000.0

            async def settle(command, *, check_support=False):
                nonlocal now
                await dispatcher.apply(parse_control_line(command))
                for _ in range(200):
                    now += .016
                    dispatcher._advance_posture(now, dispatcher._sample_pose_time(now), .016)
                    if check_support:
                        hip = dispatcher._pose_start("pelvis")[0]
                        if abs(hip) > .05:
                            knees = dispatcher._pose_start("left_leg")[1] - dispatcher._pose_start("right_leg")[1]
                            self.assertGreater(hip * knees, 0)

            try:
                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                    await settle("<<balance=0:0 pose_path=800:waist:0.5/hold>>")
                    self.assertLess(dispatcher._pose_start("pelvis")[0], -.1)
                    await settle("<<pose_path=900:pelvis:0.45:0:0.1/hold>>")
                    left = dispatcher._pose_start("left_leg")
                    right = dispatcher._pose_start("right_leg")
                    self.assertGreater(left[1] - right[1], .04)
                    self.assertGreater(left[2], right[2])
                    self.assertAlmostEqual(dispatcher._pose_start("waist")[0], .5)
                    await settle("<<pose_path=900:pelvis:-0.45:0:0.1/hold>>", check_support=True)
                    self.assertGreater(dispatcher._pose_start("right_leg")[1], left[1] - .01)
                    self.assertLess(dispatcher._pose_start("left_leg")[1], .02)
                    await settle("<<pose_path=800:right_leg:0.2:0.5:0:0/hold>>")
                    self.assertAlmostEqual(dispatcher._pose_start("right_leg")[1], .5)
                    self.assertAlmostEqual(dispatcher._pose_start("pelvis")[0], -.45)
                    self.assertFalse(any(addr.endswith("/Lift") and args[0] for _, addr, args in osc.sent))
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_standing_weight_transfer_leads_the_waist_and_chest(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(
                torso_horizontal_param="Turn", torso_vertical_param="Lean", capabilities={"torso": True},
                body_axes={"pelvis": ("Side", "Forward", "Drop"), "waist": ("Waist",)},
            )
            dispatcher = Dispatcher(osc, avatar, Safety())
            try:
                await dispatcher.apply(parse_control_line("<<balance=0.55:0>>"))
                start = time.monotonic()
                for frame in range(100):
                    dispatcher._advance_balance(start + frame * .033, .033)
                await dispatcher.apply(parse_control_line("<<balance=-0.55:0>>"))
                crossings = {}
                for frame in range(100):
                    dispatcher._advance_balance(start + (100 + frame) * .033, .033)
                    for joint, direction in (("pelvis", -1), ("waist", 1), ("torso", 1)):
                        if direction * dispatcher._pose_start(joint)[0] > 0:
                            crossings.setdefault(joint, frame)
                self.assertLess(crossings["pelvis"], crossings["waist"])
                self.assertLess(crossings["waist"], crossings["torso"])
                self.assertAlmostEqual(dispatcher._pose_start("torso")[0], .319, delta=.02)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_balance_coordinates_body_between_decisions_and_leaves_a_held_joint_alone(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
        avatar = Avatar(
            left_arm_axes=("LeftLift", "LeftBend", "LeftWrist"),
            right_arm_axes=("Lift", "Bend", "Wrist", "Reach"),
            torso_horizontal_param="TorsoYaw",
            torso_vertical_param="TorsoPitch",
            capabilities={"torso": True},
            body_axes={
                "pelvis": ("PelvisSide", "PelvisForward", "PelvisDrop"),
                "waist": ("Waist",),
                "left_leg": ("LeftSwing", "LeftKnee", "LeftAnkle"),
                "right_leg": ("RightSwing", "RightKnee", "RightAnkle"),
                "left_shoulder": ("LeftShoulder",),
                "right_shoulder": ("RightShoulder",),
            },
        )

        async def scenario() -> None:
            dispatcher = Dispatcher(osc, avatar, Safety())
            try:
                await dispatcher.apply(parse_control_line(
                    "<<silence balance=0:0.75 right_arm=450:0.6:0.3:0.2:0.5/hold>>"
                ))
                start = time.monotonic()
                for frame in range(200):
                    now = start + frame * 0.033
                    dispatcher._advance_pose_paths(now)
                    dispatcher._advance_balance(now, 0.033)
                    dispatcher._publish_motion()
                for param in ("PelvisSide", "Waist", "TorsoYaw", "TorsoPitch", "LeftKnee", "RightKnee", "LeftShoulder", "LeftBend"):
                    values = [args[0] for _, addr, args in osc.sent if addr == f"/avatar/parameters/{param}"]
                    self.assertGreater(len(set(values)), 5)
                    self.assertLess(max(abs(b-a) for a, b in zip(values, values[1:])), 0.027)
                self.assertEqual(dispatcher._pose_values["right"], (0.6, 0.3, 0.2, 0.5))
                await dispatcher.apply(parse_control_line("<<right_arm=500:0.6:0.3:0.2:0.5>>"))
                started, _, frames = dispatcher._pose_paths["right"]
                self.assertTrue(frames[-1].settle_into_standing)
                end = started + sum(frame.duration_ms or 0 for frame in frames) / 1000
                dispatcher._advance_pose_paths(end + .001)
                self.assertEqual(dispatcher._pose_start("right"), dispatcher._standing_pose["right"])
                await dispatcher.apply(parse_control_line("<<silence idle=still>>"))
                start = time.monotonic()
                for frame in range(60):
                    now = start + frame * 0.033
                    dispatcher._advance_pose_paths(now)
                    dispatcher._advance_balance(now, 0.033)
                self.assertTrue(all(not any(values) for values in dispatcher._pose_values.values()))
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_stepping_back_to_standing_does_not_pull_waist_through_zero(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(foot_lift_param="Lift", motion_tick_ms=33, body_axes={
                "waist": ("Waist",), "pelvis": ("Side", "Forward", "Drop"),
                "left_leg": ("LSwing", "LKnee", "LAnkle", "LOut"),
                "right_leg": ("RSwing", "RKnee", "RAnkle", "ROut"),
            })
            dispatcher = Dispatcher(osc, avatar, Safety())
            try:
                await dispatcher.apply(parse_control_line("<<balance=1:0>>"))
                for _ in range(150):
                    dispatcher._advance_balance(time.monotonic(), .033)
                await dispatcher.apply(parse_control_line(
                    "<<pose_path=700:waist:-0.5+left_leg:0:0:0:0.9/hold:450/release>>"
                ))
                start = dispatcher._pose_paths["waist"][0]
                waist = []
                width = []
                for tick in range(160):
                    now = start + tick * .033
                    dispatcher._advance_pose_paths(now)
                    dispatcher._advance_balance(now, .033)
                    waist.append(dispatcher._pose_start("waist")[0])
                    width.append(dispatcher._pose_start("left_leg")[3])
                self.assertEqual(max(width), .9)
                self.assertEqual(width[-1], 0)
                self.assertLess(max(waist), -.35)
                self.assertLess(max(abs(b - a) for a, b in zip(waist, waist[1:])), .04)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_pelvis_starts_returning_to_balance_while_the_release_path_still_owns_it(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(body_axes={"pelvis": ("Side", "Forward", "Drop"), "waist": ("Waist",)})
            dispatcher = Dispatcher(osc, avatar, Safety())
            try:
                await dispatcher.apply(parse_control_line("<<balance=0.45:0>>"))
                start = time.monotonic()
                for frame in range(90):
                    dispatcher._advance_balance(start + frame * .033, .033)
                self.assertGreater(dispatcher._pose_start("pelvis")[0], .3)

                with patch("aiplayer.motion.controller.time.monotonic", return_value=start + 3):
                    await dispatcher.apply(parse_control_line("<<pose_path=650:pelvis:-0.5:0:0/hold:750>>"))
                started, _, frames = dispatcher._pose_paths["pelvis"]
                self.assertTrue(frames[-1].settle_into_standing)
                release_at = sum(frame.duration_ms for frame in frames[:-1]) / 1000
                samples = []
                for frame in range(110):
                    elapsed = frame * .033
                    now = started + elapsed
                    dispatcher._advance_pose_paths(now)
                    dispatcher._advance_balance(now, .033)
                    if elapsed < release_at:
                        continue
                    samples.append(dispatcher._pose_start("pelvis")[0])
                    if release_at + .45 <= elapsed < release_at + .49:
                        self.assertIn("pelvis", dispatcher._pose_paths)
                        self.assertGreater(samples[-1], -.38)
                self.assertLess(max(abs(b - a) for a, b in zip(samples, samples[1:])), .045)
                self.assertAlmostEqual(samples[-1], .324, delta=.02)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_direct_torso_input_returns_to_standing_without_a_second_writer(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(torso_horizontal_param="Yaw", torso_vertical_param="Pitch", capabilities={"torso": True})
            safety = Safety(torso_max_power=0.35)
            dispatcher = Dispatcher(osc, avatar, safety)
            try:
                await dispatcher.apply(parse_control_line("<<balance=0.6:0>>"))
                for frame in range(35):
                    dispatcher._advance_balance(time.monotonic(), .033)
                standing_yaw = dispatcher._pose_start("torso")[0]
                self.assertLess(standing_yaw, -0.2)
                command = Guard(safety).clamp(parse_control_line("<<torso=right:0.35:850>>"))
                self.assertEqual((await dispatcher.apply(command)).dispatched, ("torso",))
                started, _, frames = dispatcher._pose_paths["torso"]
                samples = []
                for frame in range(55):
                    now = started + .033 * frame
                    dispatcher._advance_motion(now)
                    dispatcher._advance_pose_paths(now)
                    dispatcher._advance_balance(now, .033)
                    samples.append(dispatcher._pose_start("torso")[0])
                self.assertAlmostEqual(samples[0], standing_yaw, places=3)
                self.assertEqual(max(samples), 0.35)
                self.assertLess(max(abs(b-a) for a, b in zip(samples, samples[1:])), 0.12)
                self.assertEqual(dispatcher._pose_start("torso"), dispatcher._standing_pose["torso"])
                self.assertFalse(dispatcher.finite_motion_active)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_switching_to_less_activity_does_not_snap_a_returning_arm(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"))
            dispatcher = Dispatcher(osc, avatar, Safety())
            try:
                await dispatcher.apply(parse_control_line("<<balance=0.65:0.65 right_arm=500:0.7:0.45:0.1>>"))
                started, _, frames = dispatcher._pose_paths["right"]
                end = started + sum(frame.duration_ms for frame in frames) / 1000
                now = started
                while now < end - .1:
                    dispatcher._advance_pose_paths(now)
                    dispatcher._advance_balance(now, .02)
                    now += .02
                before = dispatcher._pose_start("right")[1]
                self.assertGreater(before, .25)

                await dispatcher.apply(parse_control_line("<<idle=free>>"))
                samples = [before]
                for frame in range(85):
                    tick = now + frame * .02
                    dispatcher._advance_pose_paths(tick)
                    dispatcher._advance_balance(tick, .02)
                    samples.append(dispatcher._pose_start("right")[1])
                self.assertLess(max(abs(b - a) for a, b in zip(samples, samples[1:])), .035)
                self.assertEqual(samples[-1], 0.0)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_reversing_mid_motion_brakes_across_ticks_without_delaying_the_goal(self) -> None:
        async def scenario(offset):
            avatar = Avatar(motion_tick_ms=40, right_arm_axes=("Lift", "Bend", "Wrist"),
                            body_axes={"waist": ("Waist",), "pelvis": ("Side", "Forward", "Drop")})
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
            dispatcher = Dispatcher(osc, avatar, Safety())
            now = 1000.0
            samples = []

            def sample(t):
                nonlocal now
                now = 1000.0 + t
                dispatcher._advance_pose_paths(dispatcher._sample_pose_time(now))
                samples.append(tuple(dispatcher._pose_start(k)[0] for k in ("right", "waist", "pelvis")))

            try:
                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                    await dispatcher.apply(parse_control_line(
                        "<<pose_path=800:right_arm:0.8+waist:0.8+pelvis:-0.8/hold>>"))
                    for i in range(11):
                        sample(i * .04)
                    now += offset
                    await dispatcher.apply(parse_control_line(
                        "<<right_arm=800:0.1:0:0/hold pose_path=800:waist:-0.5+pelvis:0.5/hold>>"))
                    for i in range(11, 31):
                        sample(i * .04)
                    sample(1.201 + offset)
                for positions in zip(*samples):
                    steps = [b - a for a, b in zip(positions, positions[1:])]
                    self.assertGreater(steps[9] * steps[10], 0)
                    self.assertLess(max(abs(b - a) for a, b in zip(steps[9:], steps[10:])), .04)
                    self.assertLess(max(map(abs, positions[10:16])), .54)
                self.assertEqual(samples[-1], (.1, -.5, .5))
            finally:
                await dispatcher.aclose()
                osc.close()

        for offset in (0, .025):
            with self.subTest(offset=offset):
                asyncio.run(scenario(offset))

    def test_short_reversal_keeps_limits_and_synchronizes_the_whole_stage(self) -> None:
        async def scenario():
            avatar = Avatar(motion_tick_ms=40, right_arm_axes=("Lift", "Bend", "Wrist"),
                            body_axes={"waist": ("Waist",)})
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
            dispatcher = Dispatcher(osc, avatar, Safety(torso_max_power=.45))
            now = 1000.0
            try:
                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                    await dispatcher.apply(parse_control_line(
                        "<<pose_path=400:right_arm:1:0.5:0+waist:-0.45/hold>>"))
                    for i in range(11):
                        now = 1000.0 + i * .04
                        dispatcher._advance_pose_paths(dispatcher._sample_pose_time(now))
                    bend = dispatcher._pose_start("right")[1]
                    now += .035
                    await dispatcher.apply(parse_control_line(
                        "<<pose_path=160:right_arm:0.9:keep:0+waist:-0.35/hold>>"))
                    started = now
                    for i in range(1, 51):
                        now = started + i * .01
                        dispatcher._advance_pose_paths(dispatcher._sample_pose_time(now))
                        waist = dispatcher._pose_start("waist")[0]
                        lift, elbow, _ = dispatcher._pose_start("right")
                        self.assertLessEqual(lift, 1)
                        self.assertGreaterEqual(waist, -.45)
                        self.assertEqual(elbow, bend)
                        self.assertEqual("waist" in dispatcher._held_poses, "right" in dispatcher._held_poses)
                        if i == 16:
                            self.assertNotIn("waist", dispatcher._held_poses)
                    self.assertEqual((waist, lift), (-.35, .9))
                    self.assertIn("waist", dispatcher._held_poses)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_drifting_standing_target_does_not_flip_the_incoming_tangent(self):
        # A gesture continues over a moving base. The destination can cross
        # both the start and the distance reserved for the next waypoint.
        for sign in (1, -1):
            for exit_speed in (0., sign * .000025):
                for elapsed in (36, 150, 516):
                    with self.subTest(sign=sign, exit_speed=exit_speed, elapsed=elapsed):
                        values = [
                            sample_pose_frame(
                                (.2,), (.2 + dy / 10000,), (sign * .0001,), (exit_speed,), elapsed, 1500,
                            )[0][0]
                            for dy in range(-200, 201)
                        ]
                        self.assertLess(max(abs(a - b) for a, b in zip(values, values[1:])), .00021)

    def test_nearby_slow_target_accepts_incoming_speed_without_overshooting(self):
        async def scenario():
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            dispatcher = Dispatcher(osc, Avatar(motion_tick_ms=12, body_axes={"waist": ("Side",)}), Safety())
            now = 1000.0
            samples = []
            try:
                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: now):
                    for command, ticks in (("800:waist:0.6/hold", 33),
                                           ("1440:waist:0.39/600:waist:0.48/hold", 170)):
                        result = await dispatcher.apply(parse_control_line(f"<<pose_path={command}>>"))
                        self.assertFalse(result.blocked)
                        for _ in range(ticks):
                            now += .012
                            dispatcher._advance_pose_paths(dispatcher._sample_pose_time(now))
                            samples.append(dispatcher._pose_start("waist")[0])
                self.assertAlmostEqual(samples[33] - samples[32], samples[32] - samples[31], delta=.002)
                self.assertEqual(samples, sorted(samples))
                self.assertAlmostEqual(samples[152], .39)
                self.assertGreater(samples[152], samples[151])
                self.assertAlmostEqual(samples[153] - samples[152], samples[152] - samples[151], delta=.0002)
                self.assertAlmostEqual(samples[-1], .48)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_retargeted_arm_keeps_speed_toward_the_new_goal(self) -> None:
        async def scenario(next_command: str) -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"))
            dispatcher = Dispatcher(osc, avatar, Safety())
            try:
                await dispatcher.apply(parse_control_line("<<right_arm=600:0.6:0.2:0/hold>>"))
                started, _, _ = dispatcher._pose_paths["right"]
                handoff = started + .3
                for frame in range(1, 8):
                    wall = started + .29 * frame / 7
                    dispatcher._advance_pose_paths(dispatcher._sample_pose_time(wall))
                before = dispatcher._pose_start("right")[0]
                dispatcher._advance_pose_paths(dispatcher._sample_pose_time(handoff))
                current = dispatcher._pose_start("right")[0]
                with patch("aiplayer.motion.controller.time.monotonic", return_value=handoff):
                    await dispatcher.apply(parse_control_line(next_command))
                dispatcher._advance_pose_paths(handoff)
                self.assertEqual(dispatcher._pose_start("right")[0], current)
                dispatcher._advance_pose_paths(dispatcher._sample_pose_time(handoff + .01))
                advance = dispatcher._pose_start("right")[0] - current
                self.assertAlmostEqual(advance, current - before, delta=.002)
                for frame in range(1, 9):
                    dispatcher._advance_pose_paths(dispatcher._sample_pose_time(handoff + frame * .05))
                self.assertEqual(dispatcher._pose_start("right")[0], .9)
            finally:
                await dispatcher.aclose()
                osc.close()

        for command in (
            "<<right_arm=350:0.9:0.2:0/hold>>",
            "<<pose_path=350:right_arm:0.9:0.2:0/hold>>",
        ):
            with self.subTest(command=command):
                asyncio.run(scenario(command))

    def test_locomotion_waits_for_a_held_stance_to_release(self) -> None:
        async def scenario(command: str) -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(body_axes={"pelvis": ("PelvisSide", "PelvisForward", "PelvisDrop"),
                                      "right_leg": ("Swing", "Knee", "Ankle")}, motion_tick_ms=20)
            dispatcher = Dispatcher(osc, avatar, Safety(allow_move=True))
            try:
                await dispatcher.apply(parse_control_line("<<pose_path=450:pelvis:0:0:0.8+right_leg:0.3:0.7:0/hold>>"))
                await asyncio.wait_for(dispatcher._motion_task, 2)
                osc.sent.clear()
                await dispatcher.apply(parse_control_line(command))
                await asyncio.wait_for(dispatcher._motion_task, 2)
                events = [(address, args[0]) for _, address, args in osc.sent]
                first_step = next(i for i, (address, value) in enumerate(events) if address == "/input/Vertical" and value > 0)
                for name in ("PelvisDrop", "Knee"):
                    latest = [value for address, value in events[:first_step] if address.endswith("/" + name)]
                    self.assertEqual(latest[-1], 0)
                self.assertLess(events[first_step][1], 0.18)
            finally:
                await dispatcher.aclose()
                osc.close()

        for command in ("<<move=forward:0.6:350>>", "<<motion_path=move:forward:0.6:350>>"):
            with self.subTest(command=command):
                asyncio.run(scenario(command))

    def test_walk_start_waits_for_delayed_stance_while_running_input_expires_on_wall_time(self) -> None:
        async def scenario(command: str) -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(body_axes={"pelvis": ("Side", "Forward", "Drop")}, motion_tick_ms=33)
            dispatcher = Dispatcher(osc, avatar, Safety(allow_move=True))
            wall = 1000.0
            try:
                with patch("aiplayer.motion.controller.time.monotonic", side_effect=lambda: wall):
                    await dispatcher.apply(parse_control_line("<<pose_path=600:pelvis:0:0:0.8/hold>>"))
                    dispatcher._advance_pose_paths(wall + 1)
                    wall += 1.1
                    await dispatcher.apply(parse_control_line(command))

                    def tick(elapsed: float) -> None:
                        nonlocal wall
                        wall += elapsed
                        pose_now = dispatcher._sample_pose_time(wall)
                        dispatcher._advance_view_path(wall)
                        dispatcher._advance_motion(wall)
                        dispatcher._advance_pose_paths(pose_now)
                        dispatcher._publish_motion()

                    for _ in range(8):
                        tick(.033)
                    tick(.4)
                    self.assertGreater(dispatcher._pose_start("pelvis")[2], 0)
                    self.assertEqual(dispatcher._walk.vertical, 0)

                    for _ in range(8):
                        tick(.033)
                        if dispatcher._walk.vertical > 0:
                            break
                    self.assertEqual(dispatcher._pose_start("pelvis")[2], 0)
                    self.assertGreater(dispatcher._walk.vertical, 0)
                    tick(.5)
                    self.assertAlmostEqual(dispatcher._walk.vertical, 0)
            finally:
                await dispatcher.aclose()
                osc.close()

        for command in ("<<move=forward:0.6:350>>", "<<motion_path=move:forward:0.6:350>>"):
            with self.subTest(command=command):
                asyncio.run(scenario(command))

    def test_control_assignments_require_a_complete_field_name(self) -> None:
        guard = Guard(Safety())
        for malformed in ("试试（pose_path=800:torso:0:0.4）", "先做LEFT_ARM=350:0.2", '{"move":"back"}'):
            self.assertEqual(guard.clean_text(malformed), "")
        for prose in ("pose_path 可以控制哪些关节？", "remove=2", "head == 1", "2 + 2 = 4"):
            self.assertEqual(guard.clean_text(prose), prose)

    def test_control_prefix_is_removed_from_spoken_text(self) -> None:
        guard = Guard(Safety())
        self.assertEqual(
            guard.clean_text("<<action=none>>\n我先试一下。\n<<action=none>> 手已经放下了。"),
            "我先试一下。\n手已经放下了。",
        )
        self.assertEqual(guard.strip_control_lines("<<display=zh>>\n我在。"), "<<display=zh>>\n我在。")
        self.assertEqual(guard.strip_control_lines("我在。\n<<silence pose_path=800:torso:0"), "我在。")
        self.assertEqual(guard.clean_text("你好<<pose_path=800:torso:0.1:0.2\n+neck:0:0>>呀。"), "你好呀。")
        self.assertEqual(guard.clean_text("I <<gesture=wave>> see you."), "I see you.")
        self.assertEqual(guard.clean_text("保留 <<普通文字>> 和 2 < 3。"), "保留 <<普通文字>> 和 2 < 3。")
        self.assertEqual(guard.clean_text("听见了。<<memory=remember memory_value=备注"), "听见了。")
        self.assertEqual(guard.clean_text("你好<<pose_path = 600:neck:0:0>呀。"), "你好呀。")
        self.assertEqual(guard.clean_text("<<memory_value=不可朗读>>\n听到了。"), "听到了。")
        command = "<<right_fingers=500:1:0/hold>>"
        for n in range(1, len(command) + 1):
            self.assertEqual(guard.strip_control_lines("还在。" + command[:n], streaming=True), "还在。")

    def test_overflow_in_optional_timing_does_not_abort_the_whole_reply(self):
        plan = parse_control_line(
            "<<move=left:soft:inf head=right:soft:1e400 torso=left:soft:nan "
            "hand=right:point:inf arm=left:wave:1e309 right_fingers=500:1:0>>"
        )
        self.assertEqual((plan.ms, plan.head_ms, plan.torso_ms, plan.hand_ms, plan.arm_ms), (0,) * 5)
        self.assertEqual(plan.body_paths["right_fingers"][0].pose, (1., 0.))

    def test_arm_hold_continues_from_the_held_pose_and_releases(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
        avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"), motion_tick_ms=10)

        async def scenario() -> None:
            callbacks = asyncio.Queue()
            dispatcher = Dispatcher(
                osc, avatar, Safety(),
                on_arm_hold=lambda side, started, activity: callbacks.put_nowait((side, started, activity)),
            )
            try:
                receipt = await dispatcher.apply(parse_control_line(
                    "<<right_arm=100:0.4:0.5:0.3/hold:650 activity=看手>>"
                ))
                self.assertTrue(receipt.details[0].endswith("/hold:650"))
                self.assertIn("right", parse_control_line(f"<<{receipt.details[0]}>>").arm_paths)
                side, started, activity = await asyncio.wait_for(callbacks.get(), 0.5)
                self.assertEqual((side, activity), ("right", "看手"))
                self.assertTrue(dispatcher.can_continue_arm(side, started))
                self.assertEqual(dispatcher._pose_values[side], (0.4, 0.5, 0.3))
                await asyncio.sleep(0.04)
                self.assertTrue(callbacks.empty())
                await dispatcher.apply(parse_control_line("<<right_arm=100:0.4:0.5:-0.3/hold:400>>"))
                self.assertEqual(dispatcher._pose_paths[side][1], (0.4, 0.5, 0.3))
                self.assertFalse(dispatcher.can_continue_arm(side, started))
                await asyncio.wait_for(dispatcher._motion_task, 1.5)
                self.assertEqual(dispatcher._pose_values[side], (0.0, 0.0, 0.0))
                self.assertTrue(callbacks.empty())
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())
        for path in ("hold:800", "100:0.4:0.2:0/hold:30001", "100:0:0:0/hold:1000"):
            self.assertEqual(parse_control_line(f"<<right_arm={path}>>").blocked["right_arm"], "invalid_arm_path")

    def test_large_arm_changes_respect_speed_limit_and_keep_the_shoulder_up(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
        dispatcher = Dispatcher(osc, Avatar(right_arm_axes=("Lift", "Bend", "Wrist")), Safety())

        async def scenario() -> None:
            try:
                receipt = await dispatcher.apply(parse_control_line(
                    "<<silence right_arm=100:0.8:0.7:-0.6/100:0.8:0.7:0.6>>"
                ))
                started, _, frames = dispatcher._pose_paths["right"]
                self.assertEqual([frame.duration_ms for frame in frames], [360, 540, 450])
                self.assertIn("540:0.8:0.7:0.6", receipt.details[0])
                dispatcher._advance_pose_paths(started + 0.630)
                self.assertEqual(dispatcher._pose_values["right"], (0.8, 0.7, 0.0))

                # A new instruction starts from the last transmitted pose even if the
                # event loop did not publish the rest of the old trajectory.
                await dispatcher.apply(parse_control_line("<<right_arm=release>>"))
                self.assertEqual(dispatcher._pose_paths["right"][1], (0.8, 0.7, 0.0))
                await asyncio.wait_for(dispatcher._motion_task, 1)
                self.assertEqual(dispatcher._pose_values["right"], (0.0, 0.0, 0.0))
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_arm_goal_stays_held_and_partial_updates_keep_the_other_axes(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
        avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist", "Reach"), motion_tick_ms=10)

        async def scenario() -> None:
            callbacks = asyncio.Queue()
            dispatcher = Dispatcher(
                osc, avatar, Safety(),
                on_arm_hold=lambda side, started, activity: callbacks.put_nowait((side, started, activity)),
            )
            try:
                await dispatcher.apply(parse_control_line("<<right_arm=320:0.6:0.5:0:0.2/hold activity=看手>>"))
                side, started, activity = await asyncio.wait_for(callbacks.get(), 1.5)
                self.assertEqual((side, activity), ("right", "看手"))
                await asyncio.wait_for(dispatcher._motion_task, 1)
                self.assertTrue(dispatcher.can_continue_arm(side, started, now=started + 20))
                self.assertIn("正在跨回合保持目标", dispatcher.body_state_text())
                self.assertEqual(dispatcher._pose_values[side], (0.6, 0.5, 0.0, 0.2))
                sent_count = len(osc.sent)
                dispatcher._idle_arm()
                self.assertFalse(dispatcher._pose_paths)
                self.assertEqual(len(osc.sent), sent_count)

                receipt = await dispatcher.apply(parse_control_line("<<right_arm=300:keep:keep:0.4:keep/hold>>"))
                self.assertTrue(receipt.details[0].endswith("300:0.6:0.5:0.4:0.2/hold"))
                self.assertFalse(dispatcher.can_continue_arm(side, started))
                await asyncio.wait_for(dispatcher._motion_task, 1)
                self.assertEqual(dispatcher._pose_values[side], (0.6, 0.5, 0.4, 0.2))
                self.assertTrue(callbacks.empty())

                await dispatcher.apply(parse_control_line("<<idle=still>>"))
                self.assertNotIn("正在跨回合保持目标", dispatcher.body_state_text())
                await asyncio.wait_for(dispatcher._motion_task, 1)
                self.assertEqual(dispatcher._pose_values[side], (0.0, 0.0, 0.0, 0.0))
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_optional_reach_axis_moves_independently_and_returns_to_zero(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
        avatar = Avatar(
            left_arm_axes=("LeftLift", "LeftBend", "LeftWrist"),
            right_arm_axes=("Lift", "Bend", "Wrist", "Reach"),
        )

        async def scenario() -> None:
            dispatcher = Dispatcher(osc, avatar, Safety())
            try:
                receipt = await dispatcher.apply(parse_control_line(
                    "<<left_arm=550:0.4:0.5:0:-0.5 right_arm=550:0.4:0.5:0.2:-0.5/600:0.4:0.5:0.2:0.5>>"
                ))
                self.assertEqual(receipt.dispatched, ("right_arm",))
                self.assertEqual(dict(receipt.blocked), {"left_arm": "missing_arm_reach_axis"})
                started, _, frames = dispatcher._pose_paths["right"]
                dispatcher._advance_pose_paths(started + frames[0].duration_ms / 1000 + 0.05)
                self.assertEqual(dispatcher._pose_values["right"][:3], (0.4, 0.5, 0.2))
                self.assertLess(dispatcher._pose_values["right"][3], 0)
                dispatcher._advance_pose_paths(started + 1.15)
                self.assertEqual(dispatcher._pose_values["right"], (0.4, 0.5, 0.2, 0.5))
                self.assertNotIn("上臂前后 0.50", dispatcher.body_state_text())
                dispatcher._publish_motion()
                self.assertIn("上臂前后 0.50", dispatcher.body_state_text())

                await dispatcher.apply(parse_control_line("<<right_arm=600:0.4:0.5:0.2>>"))
                started, start, frames = dispatcher._pose_paths["right"]
                self.assertEqual(start, (0.4, 0.5, 0.2, 0.5))
                self.assertEqual(frames[0].pose, (0.4, 0.5, 0.2, 0.0))
                dispatcher._advance_pose_paths(started + 1.10)
                self.assertEqual(dispatcher._pose_values["right"], (0.0, 0.0, 0.0, 0.0))
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_only_the_contact_being_maintained_steadies_the_trunk(self) -> None:
        avatar = Avatar(
            left_arm_axes=("Lift", "Bend", "Wrist"),
            body_sensors={"Hip": "手靠近胯部", "Chest": "手靠近胸部"},
            contact_targets={"chest": ContactTarget("Chest", "left", (.1, 0., 0.), 0)},
        )
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
        d = Dispatcher(osc, avatar, Safety())
        self.assertIn("Hip", d.motion_feedback_parameters)
        d._balance_mode = True
        now = time.monotonic()
        d.note_avatar_parameter("Hip", 1., observed_at=now)
        with patch.object(d, "_start_motion"), patch.object(d._balance, "step", wraps=d._balance.step) as step:
            d._advance_balance(now, .01)
            self.assertEqual(step.call_args.kwargs["contact"], 0.)
            asyncio.run(d.apply(parse_control_line("<<silence contact=chest>>")))
            d._advance_balance(now, .01)
            self.assertEqual(step.call_args.kwargs["contact"], 0.)
            d.note_avatar_parameter("Chest", .75, observed_at=now)
            d._advance_balance(now, .01)
            self.assertEqual(step.call_args.kwargs["contact"], .75)
            d._advance_balance(now + 2., .01)
            self.assertEqual(step.call_args.kwargs["contact"], 0.)
        osc.close()

    def test_body_sensor_reports_hits_and_clears_on_avatar_change(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
        avatar = Avatar(
            right_arm_axes=("Lift", "Bend", "Wrist"),
            body_sensors={"HandNearHip": "右手靠近右胯"},
        )
        dispatcher = Dispatcher(osc, avatar, Safety())
        self.assertIn("「右手靠近右胯」尚无游戏回读", dispatcher.body_state_text())

        dispatcher.note_avatar_parameter("Lift", 0.8)
        self.assertIn("「右手靠近右胯」尚无游戏回读", dispatcher.body_state_text())
        observed = time.monotonic()
        dispatcher.note_avatar_parameter("HandNearHip", True, observed_at=observed)
        self.assertIn("「右手靠近右胯」最近回读有命中", dispatcher.body_state_text())

        with patch("aiplayer.motion.controller.time.monotonic", return_value=observed + 5):
            self.assertIn("当前接触未知", dispatcher.body_state_text())
        dispatcher.note_avatar_parameter("HandNearHip", 0.0)
        self.assertIn("「右手靠近右胯」最近回读无命中", dispatcher.body_state_text())
        self.assertIn("秒前命中过", dispatcher.body_state_text())
        self.assertFalse(osc.sent)
        dispatcher.note_avatar_change()
        self.assertIn("「右手靠近右胯」尚无游戏回读", dispatcher.body_state_text())
        self.assertNotIn("命中过", dispatcher.body_state_text())

    def test_ambient_arm_can_adjust_without_resetting_and_releases_on_free(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
        avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"), motion_tick_ms=10)
        dispatcher = Dispatcher(osc, avatar, Safety())

        async def scenario() -> None:
            try:
                dispatcher.start_idle_arms(lambda: "")
                with patch("aiplayer.motion.controller.random.random", side_effect=(0.5, 0.8)):
                    dispatcher._idle_arm()
                    started, _, frames = dispatcher._pose_paths["right"]
                    self.assertLess(dispatcher._arm_idle_timer.when() - started, frames[0].duration_ms / 1000 + 1.4)
                    dispatcher._advance_pose_paths(started + (frames[0].duration_ms + 1) / 1000)
                    rest = dispatcher._pose_values["right"]
                    self.assertNotEqual(rest, (0, 0, 0))
                    self.assertFalse(dispatcher._pose_paths)
                    dispatcher._idle_arm()
                    self.assertEqual(dispatcher._pose_paths["right"][1], rest)
                await dispatcher.apply(ActionPlan(idle="free"))
                await asyncio.wait_for(dispatcher._motion_task, 1)
                self.assertEqual(dispatcher._pose_values["right"], (0, 0, 0))
                self.assertIsNone(dispatcher._arm_idle_timer)
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_active_alone_restarts_standing_after_the_motion_loop_stops(self) -> None:
        async def scenario(mode: str) -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            dispatcher = Dispatcher(osc, Avatar(body_axes={"waist": ("Waist",)}), Safety())
            try:
                dispatcher.start_posture_control()
                await asyncio.sleep(0)
                await dispatcher.apply(ActionPlan(idle=mode))
                await asyncio.wait_for(dispatcher._motion_task, 2)
                self.assertFalse(dispatcher._balance.enabled)

                await dispatcher.apply(ActionPlan(idle="active"))
                await asyncio.sleep(0)
                self.assertTrue(dispatcher._balance.enabled)
                self.assertFalse(dispatcher._motion_task.done())
            finally:
                await dispatcher.aclose()
                osc.close()

        for mode in ("still", "free"):
            with self.subTest(mode=mode):
                asyncio.run(scenario(mode))

    def test_idle_arm_yields_to_manual_motion_and_standing_still(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
        avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"), motion_tick_ms=10)
        dispatcher = Dispatcher(osc, avatar, Safety())

        async def scenario() -> None:
            try:
                dispatcher.start_idle_arms(lambda: "listen")
                dispatcher._idle_arm()
                await asyncio.sleep(0.14)
                self.assertGreater(dispatcher._pose_values["right"][1], 0)
                plan = parse_control_line("<<right_arm=800:0.8:0.7:0.4>>")
                await dispatcher.apply(plan)
                manual = dispatcher._pose_paths["right"]
                dispatcher._idle_arm()
                self.assertIs(dispatcher._pose_paths["right"], manual)
                await dispatcher.apply(ActionPlan(idle="free"))
                self.assertIs(dispatcher._pose_paths["right"], manual)
                self.assertIsNone(dispatcher._arm_idle_timer)
                stopped = await dispatcher.apply(parse_control_line("<<idle=still right_arm=release>>"))
                self.assertEqual(stopped.dispatched, ("idle",))
                self.assertFalse(stopped.blocked)
                await asyncio.wait_for(dispatcher._motion_task, 2)
                self.assertEqual(dispatcher._pose_values["right"], (0, 0, 0))
                await dispatcher.apply(ActionPlan(idle="active"))
                self.assertIsNotNone(dispatcher._arm_idle_timer)
            finally:
                await dispatcher.aclose()
            self.assertIsNone(dispatcher._arm_idle_timer)

        asyncio.run(scenario())

    def test_idle_gaze_between_turns_and_explicit_takeover(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
        dispatcher = Dispatcher(osc, Avatar(capabilities={"gaze": True}), Safety())
        eye_address = "/tracking/eye/CenterPitchYaw"

        async def scenario() -> None:
            loop = asyncio.get_running_loop()
            now = loop.time()

            async def advance(seconds):
                nonlocal now
                now += seconds
                await asyncio.sleep(0)
                await asyncio.sleep(0)

            def eyes():
                return [args for _, address, args in osc.sent if address == eye_address]

            with patch.object(loop, "time", lambda: now):
                try:
                    dispatcher.start_idle_gaze(lambda: "listen")
                    for _ in range(2):
                        for delay in (6.1, 0.04, 0.04, 1.3, 0.04, 0.04):
                            await advance(delay)
                        self.assertEqual(eyes()[-1], (0.0, 0.0))
                        self.assertTrue(3 <= abs(eyes()[-4][1]) <= 6.01)
                    self.assertEqual(len(eyes()), 12)
                    self.assertTrue(all(addr == eye_address for _, addr, _ in osc.sent))

                    # Interrupt mid-glance. A centered explicit hold owns the eyes too.
                    await advance(6.1)
                    await dispatcher.apply(parse_control_line("<<gaze=center:soft:1500>>"))
                    before = eyes()
                    await advance(1.4)
                    self.assertEqual(eyes(), before)
                    await advance(0.2)
                    await advance(6.1)
                    self.assertNotEqual(eyes()[-1], (0.0, 0.0))
                    await dispatcher.apply(ActionPlan(idle="still"))
                    self.assertEqual(eyes()[-1], (0.0, 0.0))
                    before = eyes()
                    await advance(10)
                    await dispatcher.apply(ActionPlan(idle="free"))
                    await advance(10)
                    self.assertEqual(eyes(), before)
                    await dispatcher.apply(ActionPlan(idle="active"))
                    await advance(6.1)
                    self.assertNotEqual(eyes(), before)
                finally:
                    await dispatcher.aclose()
                before = eyes()
                await advance(20)
                self.assertEqual(eyes(), before)

        asyncio.run(scenario())

    def test_neck_moves_without_changing_camera_or_held_arm(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
        avatar = Avatar(
            neck_horizontal_param="NeckYaw",
            neck_vertical_param="NeckPitch",
            left_arm_axes=("LeftLift", "LeftBend", "LeftWrist"),
            capabilities={"gaze": True},
            motion_tick_ms=10,
        )
        dispatcher = Dispatcher(osc, avatar, Safety())

        async def scenario() -> None:
            try:
                await dispatcher.apply(parse_control_line("<<left_arm=100:0.6:0.4:0.3/hold:1500>>"))
                await asyncio.sleep(0.48)
                held_pose = dispatcher._pose_values["left"]
                self.assertEqual(held_pose, (0.6, 0.4, 0.3))
                osc.sent.clear()

                receipt = await dispatcher.apply(parse_control_line(
                    "<<silence neck=right-up:soft:220 gaze=left:soft:200>>"
                ))
                self.assertEqual(set(receipt.dispatched), {"neck", "gaze"})
                async with asyncio.timeout(0.8):
                    while True:
                        yaws = [args[0] for _, addr, args in osc.sent if addr.endswith("/NeckYaw")]
                        if len(yaws) >= 2 and yaws[-1] == 0.0:
                            break
                        await asyncio.sleep(.01)

                samples = {}
                for _, address, args in osc.sent:
                    samples.setdefault(address, []).append(args)
                yaw = samples["/avatar/parameters/NeckYaw"]
                pitch = samples["/avatar/parameters/NeckPitch"]
                self.assertGreater(max(args[0] for args in yaw), 0)
                self.assertGreater(max(args[0] for args in pitch), 0)
                self.assertEqual((yaw[-1], pitch[-1]), ((0.0,), (0.0,)))
                self.assertEqual(set(samples), {
                    "/avatar/parameters/NeckYaw", "/avatar/parameters/NeckPitch",
                    "/tracking/eye/CenterPitchYaw",
                })
                self.assertEqual(dispatcher._pose_values["left"], held_pose)
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_coordinated_pose_runs_in_phases_and_can_be_replaced_from_its_current_pose(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
        avatar = Avatar(
            right_arm_axes=("Lift", "Bend", "Wrist", "Reach"),
            neck_horizontal_param="NeckYaw", neck_vertical_param="NeckPitch",
            torso_horizontal_param="TorsoYaw", torso_vertical_param="TorsoLean",
            capabilities={"torso": True},
        )
        dispatcher = Dispatcher(osc, avatar, Safety())

        def sample(now: float) -> None:
            dispatcher._advance_motion(now)
            dispatcher._advance_pose_paths(now)
            dispatcher._publish_motion()

        async def scenario() -> None:
            try:
                plan = parse_control_line(
                    "<<silence pose_path=500:right_arm:0.6:0.4:0:0.2/hold:400/"
                    "500:neck:0.5:-0.4+torso:0:0.4+right_arm:keep:keep:0.3/hold>>"
                )
                receipt = await dispatcher.apply(plan)
                self.assertEqual(receipt.dispatched, ("pose_path",))
                self.assertFalse(receipt.blocked)
                started = dispatcher._pose_paths["right"][0]
                self.assertEqual(dispatcher._pose_paths["neck"][0], started)
                self.assertEqual(dispatcher._pose_paths["torso"][0], started)

                sample(started + 0.49)
                self.assertGreater(dispatcher._pose_values["right"][0], 0.59)
                self.assertEqual(dispatcher._pose_values["neck"], (0, 0))
                self.assertEqual(dispatcher._pose_values["torso"], (0, 0))
                sample(started + 0.7)
                self.assertEqual(dispatcher._pose_values["right"], (0.6, 0.4, 0, 0.2))
                self.assertEqual(dispatcher._pose_values["neck"], (0, 0))
                sample(started + 1.15)
                self.assertEqual(dispatcher._pose_values["right"], (0.6, 0.4, 0.15, 0.2))
                self.assertEqual(dispatcher._pose_values["neck"], (0.25, -0.2))
                self.assertEqual(dispatcher._pose_values["torso"], (0, 0.2))
                await dispatcher.apply(ActionPlan(action_none=True, declared=True))
                self.assertEqual(dispatcher._pose_paths["right"][0], started)

                receipt = await dispatcher.apply(parse_control_line(
                    "<<pose_path=500:right_arm:keep:keep:-0.3+neck:keep:0/hold>>"
                ))
                replacement = dispatcher._pose_paths["right"]
                self.assertEqual(replacement[1], (0.6, 0.4, 0.15, 0.2))
                self.assertEqual(dispatcher._pose_paths["neck"][1], (0.25, -0.2))
                self.assertEqual(dispatcher._pose_paths["torso"][0], started)
                self.assertIn("right_arm:0.6:0.4:-0.3:0.2", receipt.details[0])
                sample(max(replacement[0], started) + 1.42)
                self.assertEqual(dispatcher._pose_values["right"], (0.6, 0.4, -0.3, 0.2))
                self.assertFalse(dispatcher._motion_active())

                neck = dispatcher._pose_start("neck")[0]
                receipt = await dispatcher.apply(Guard(Safety()).clamp(parse_control_line("<<neck=left:soft:500>>")))
                self.assertEqual(receipt.dispatched, ("neck",))
                self.assertEqual(dispatcher._pose_start("neck")[0], neck)
                self.assertNotIn("neck", dispatcher._held_poses)
                self.assertIn("right", dispatcher._held_poses)
                self.assertFalse(any(address.startswith("/input/") for _, address, _ in osc.sent))

                await dispatcher.apply(parse_control_line(
                    "<<pose_path=500:torso:0:0.3/500:right_arm:0.95:0.4:0:0.2/hold:700/release>>"
                ))
                await dispatcher.apply(ActionPlan(idle="still"))
                stopped_at = max(path[0] for path in dispatcher._pose_paths.values())
                for tick in range(1, 26):
                    sample(stopped_at + dispatcher._tick_s * tick)
                self.assertFalse(dispatcher._pose_paths or dispatcher._held_poses)
                self.assertTrue(all(not any(pose) for pose in dispatcher._pose_values.values()))
                self.assertFalse(dispatcher._motion_active())
                self.assertFalse(any(address.endswith("/Lift") and args[0] > 0.6 for _, address, args in osc.sent))
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_coordinated_pose_blocks_the_whole_sequence_when_an_axis_is_missing(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
        dispatcher = Dispatcher(osc, Avatar(right_arm_axes=("Lift", "Bend", "Wrist")), Safety())

        async def scenario() -> None:
            try:
                plan = parse_control_line("<<pose_path=500:right_arm:0.6:0.4:0/500:neck:0.4:0>>")
                receipt = await dispatcher.apply(plan)
                self.assertEqual(receipt.blocked, (("pose_path", "unavailable_pose_axes:neck"),))
                self.assertFalse(receipt.dispatched or osc.sent)
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_coordinated_hand_adjustment_and_five_second_hold(self) -> None:
        avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"), body_axes={
            "right_shoulder": ("Shoulder",), "right_fingers": ("Grip", "Index"),
        })
        dispatcher = Dispatcher(VRChatOSC(Osc(), Chatbox(), dry_run=True), avatar, Safety())

        async def scenario() -> None:
            try:
                receipt = await dispatcher.apply(parse_control_line(
                    "<<pose_path=400:right_arm:0.4:0.3:0+right_shoulder:0.2/"
                    "350:right_fingers:0.5:0.1/hold:5000/450:right_shoulder:0>>"
                ))
                self.assertEqual(receipt.dispatched, ("pose_path",))
                started = dispatcher._pose_paths["right"][0]
                dispatcher._advance_pose_paths(started + 4.5)
                self.assertEqual(dispatcher._pose_values["right_fingers"], (0.5, 0.1))
                self.assertEqual(dispatcher._pose_values["right_shoulder"], (0.2,))
                self.assertNotIn("临时动作：无", dispatcher.body_state_text())
                dispatcher._advance_pose_paths(started + 7.0)
                self.assertFalse(dispatcher._pose_paths or dispatcher._held_poses)
                self.assertTrue(all(not any(pose) for pose in dispatcher._pose_values.values()))
                direct = parse_control_line("<<right_fingers=200:0.5:0.1/hold:5000>>")
                self.assertEqual(direct.body_paths["right_fingers"][-1].duration_ms, 5000)
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_timed_body_pose_notifies_after_release_and_clears_old_failure(self) -> None:
        finished = []
        dispatcher = Dispatcher(
            VRChatOSC(Osc(), Chatbox(), dry_run=True), Avatar(body_axes={"waist": ("Side",)}), Safety(),
            on_motion_settled=finished.append,
        )

        async def scenario() -> None:
            try:
                await dispatcher.apply(parse_control_line("<<waist=invalid>>"))
                self.assertIn("waist=invalid_pose_path", dispatcher.body_state_text())
                await dispatcher.apply(parse_control_line("<<waist=100:0.2/hold:400 activity=调整站姿>>"))
                self.assertNotIn("waist=invalid_pose_path", dispatcher.body_state_text())
                await asyncio.wait_for(dispatcher._motion_task, 2)
                self.assertEqual(finished, ["调整站姿"])
                self.assertEqual(dispatcher._pose_values["waist"], (0.0,))
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_lower_body_uses_the_same_timeline_and_releases_for_locomotion(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
        avatar = Avatar(body_axes={
            "pelvis": ("HipSide", "HipForward", "HipDrop"),
            "right_leg": ("LegSwing", "Knee", "Ankle"),
            "waist": ("WaistSide",),
        })
        dispatcher = Dispatcher(osc, avatar, Safety(allow_move=True))

        async def scenario() -> None:
            try:
                plan = parse_control_line(
                    "<<pose_path=400:pelvis:-0.4:0:0.1+waist:0.2/500:right_leg:0.35:0.55:0.15/hold>>"
                )
                self.assertEqual((await dispatcher.apply(plan)).dispatched, ("pose_path",))
                started = dispatcher._pose_paths["pelvis"][0]
                dispatcher._advance_pose_paths(started + 0.4)
                self.assertEqual(dispatcher._pose_values["right_leg"], (0, 0, 0))
                dispatcher._advance_pose_paths(started + 1)
                self.assertEqual(dispatcher._pose_values["right_leg"], (0.35, 0.55, 0.15))
                self.assertEqual(dispatcher._pose_values["pelvis"], (-0.4, 0, 0.1))
                self.assertFalse(any(address.startswith("/input/") for _, address, _ in osc.sent))

                receipt = await dispatcher.apply(parse_control_line("<<move=forward:0.6:400 right_leg=400:0.3:0.4:0>>"))
                self.assertEqual(receipt.dispatched, ("move",))
                self.assertEqual(receipt.blocked, (("right_leg", "locomotion_controls_legs"),))
                self.assertNotIn("right_leg", dispatcher._held_poses)
                self.assertNotIn("pelvis", dispatcher._held_poses)
                self.assertIn("waist", dispatcher._held_poses)
                dispatcher._advance_pose_paths(max(path[0] for path in dispatcher._pose_paths.values()) + 1)
                self.assertEqual(dispatcher._pose_values["pelvis"], (0, 0, 0))
                self.assertEqual(dispatcher._pose_values["right_leg"], (0, 0, 0))
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_optional_foot_width_axes_hold_and_release_independently(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
        avatar = Avatar(body_axes={
            "left_leg": ("LeftSwing", "LeftKnee", "LeftAnkle", "LeftOut"),
            "right_leg": ("RightSwing", "RightKnee", "RightAnkle", "RightOut"),
        })
        dispatcher = Dispatcher(osc, avatar, Safety())

        async def scenario() -> None:
            try:
                spread = parse_control_line(
                    "<<pose_path=850:left_leg:keep:keep:keep:0.55+right_leg:keep:keep:keep:0.7/hold>>"
                )
                self.assertEqual((await dispatcher.apply(spread)).dispatched, ("pose_path",))
                started = dispatcher._pose_paths["left_leg"][0]
                dispatcher._advance_pose_paths(started + 1)
                self.assertEqual(dispatcher._pose_values["left_leg"][3], 0.55)
                self.assertEqual(dispatcher._pose_values["right_leg"][3], 0.7)

                adjust = parse_control_line("<<pose_path=600:right_leg:keep:0.3:keep/hold>>")
                self.assertEqual((await dispatcher.apply(adjust)).dispatched, ("pose_path",))
                started = dispatcher._pose_paths["right_leg"][0]
                dispatcher._advance_pose_paths(started + 1)
                self.assertEqual(dispatcher._pose_values["right_leg"], (0, 0.3, 0, 0.7))

                await dispatcher.apply(parse_control_line("<<left_leg=release>>"))
                started = dispatcher._pose_paths["left_leg"][0]
                dispatcher._advance_pose_paths(started + 1)
                self.assertEqual(dispatcher._pose_values["left_leg"], (0, 0, 0, 0))
                self.assertEqual(dispatcher._pose_values["right_leg"][3], 0.7)
                self.assertIn(("left_leg", "invalid_pose_path"), parse_control_line(
                    "<<left_leg=600:0:0:0:-0.3>>"
                ).blocked.items())
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_widening_stance_lifts_only_the_foot_that_is_moving(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
        avatar = Avatar(foot_lift_param="FootLift", body_axes={
            "pelvis": ("HipSide", "HipForward", "HipDrop"),
            "left_leg": ("LSwing", "LKnee", "LAnkle", "LOut"),
            "right_leg": ("RSwing", "RKnee", "RAnkle", "ROut"),
        })
        dispatcher = Dispatcher(osc, avatar, Safety())

        async def scenario() -> None:
            try:
                for width in (.55, 0.0):
                    plan = parse_control_line(
                        f"<<pose_path=600:left_leg:0:0:0:{width}+right_leg:0:0:0:{width}/hold>>"
                    )
                    self.assertEqual((await dispatcher.apply(plan)).dispatched, ("pose_path",))
                    start, _, lift_frames = dispatcher._pose_paths["foot_lift"]
                    now = start
                    last = (0.0, 0.0) if width else (.55, .55)
                    swung = set()
                    for frame in lift_frames:
                        if frame.duration_ms is None:
                            break
                        now += frame.duration_ms / 1000
                        dispatcher._advance_pose_paths(now + 0.00001)
                        current = tuple(dispatcher._pose_values[side][3] for side in ("left_leg", "right_leg"))
                        lift = dispatcher._pose_values["foot_lift"][0]
                        if current[0] != last[0]:
                            self.assertEqual(current[1], last[1])
                            self.assertLess(lift, -.4)
                            swung.add("left")
                        if current[1] != last[1]:
                            self.assertEqual(current[0], last[0])
                            self.assertGreater(lift, .4)
                            swung.add("right")
                        last = current
                    self.assertEqual(swung, {"left", "right"})
                    self.assertEqual(last, (width, width))
                    self.assertEqual(dispatcher._pose_values["foot_lift"], (0.0,))
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_upper_body_moves_during_the_foot_swing_in_one_pose_stage(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
            avatar = Avatar(foot_lift_param="FootLift", right_arm_axes=("Lift", "Bend", "Wrist"), body_axes={
                "pelvis": ("HipSide", "HipForward", "HipDrop"),
                "left_leg": ("LSwing", "LKnee", "LAnkle", "LOut"),
                "right_leg": ("RSwing", "RKnee", "RAnkle", "ROut"),
            })
            dispatcher = Dispatcher(osc, avatar, Safety())
            try:
                plan = parse_control_line(
                    "<<pose_path=650:left_leg:0:0:0:0.5+right_arm:0.6:0.4:0/hold>>"
                )
                self.assertEqual((await dispatcher.apply(plan)).dispatched, ("pose_path",))
                started, _, steps = dispatcher._pose_paths["foot_lift"]
                now = started
                for frame in steps:
                    now += (frame.duration_ms or 0) / 1000
                    if frame.pose[0] < -.3:
                        break
                dispatcher._advance_pose_paths(now + .001)
                self.assertLess(dispatcher._pose_start("foot_lift")[0], -.3)
                self.assertGreater(dispatcher._pose_start("right")[0], .1)
                self.assertLess(dispatcher._pose_start("right")[0], .6)
                dispatcher._advance_pose_paths(started + sum(frame.duration_ms or 0 for frame in steps) / 1000 + .001)
                self.assertEqual(dispatcher._pose_start("right"), (0.6, 0.4, 0.0))
                self.assertEqual(dispatcher._pose_start("foot_lift"), (0.0,))
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_standing_still_preserves_foot_placement_and_walking_first_takes_a_step(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            avatar = Avatar(foot_lift_param="FootLift", body_axes={
                "pelvis": ("HipSide", "HipForward", "HipDrop"),
                "left_leg": ("LSwing", "LKnee", "LAnkle", "LOut"),
                "right_leg": ("RSwing", "RKnee", "RAnkle", "ROut"),
            })
            dispatcher = Dispatcher(osc, avatar, Safety(allow_move=True))
            try:
                dispatcher.start_posture_control()
                await dispatcher.apply(parse_control_line(
                    "<<pose_path=600:left_leg:0:0:0:0.55+right_leg:0:0:0:0.55/hold>>"
                ))
                started = dispatcher._pose_paths["left_leg"][0]
                dispatcher._advance_pose_paths(started + 4)
                await dispatcher.apply(parse_control_line("<<left_leg=500:0.22:0.4:0/hold:400>>"))
                started = dispatcher._pose_paths["left_leg"][0]
                dispatcher._advance_pose_paths(started + .55)
                self.assertEqual(dispatcher._pose_start("left_leg"), (.22, .4, 0.0, .55))
                dispatcher._advance_pose_paths(started + 2)
                self.assertEqual(dispatcher._pose_start("left_leg"), (0.0, 0.0, 0.0, .55))

                await dispatcher.apply(parse_control_line("<<idle=still>>"))
                started = dispatcher._pose_paths["left_leg"][0]
                dispatcher._advance_pose_paths(started + 1)
                dispatcher._advance_balance(started + 1, .033)
                self.assertEqual(dispatcher._pose_start("left_leg"), (0.0, 0.0, 0.0, .55))
                self.assertEqual(dispatcher._pose_start("right_leg"), (0.0, 0.0, 0.0, .55))

                await dispatcher.apply(parse_control_line("<<idle=active move=forward:0.6:400>>"))
                started, _, frames = dispatcher._pose_paths["foot_lift"]
                lift_targets = [frame.pose[0] for frame in frames]
                self.assertLess(min(lift_targets), -.4)
                self.assertGreater(max(lift_targets), .4)
                ready = dispatcher._walk.starts_at
                dispatcher._advance_motion(ready - .001)
                self.assertEqual(dispatcher._walk.vertical, 0)
                dispatcher._advance_pose_paths(ready + .001)
                self.assertEqual(dispatcher._pose_start("left_leg")[3], 0)
                self.assertEqual(dispatcher._pose_start("right_leg")[3], 0)
                self.assertEqual(dispatcher._pose_start("foot_lift"), (0.0,))
                self.assertGreater(ready - started, 1)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_direct_stance_paths_plant_each_foot_and_release_only_the_requested_leg(self) -> None:
        async def scenario() -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
            avatar = Avatar(foot_lift_param="FootLift", body_axes={
                "pelvis": ("HipSide", "HipForward", "HipDrop"),
                "left_leg": ("LSwing", "LKnee", "LAnkle", "LOut"),
                "right_leg": ("RSwing", "RKnee", "RAnkle", "ROut"),
            })
            dispatcher = Dispatcher(osc, avatar, Safety())

            def play() -> tuple[set[int], tuple[float, float]]:
                at, _, frames = dispatcher._pose_paths["foot_lift"]
                widths = tuple(dispatcher._pose_start(side)[3] for side in ("left_leg", "right_leg"))
                swung: set[int] = set()
                for frame in frames:
                    if frame.duration_ms is None:
                        break
                    at += frame.duration_ms / 1000
                    dispatcher._advance_pose_paths(at + .00001)
                    current = tuple(dispatcher._pose_start(side)[3] for side in ("left_leg", "right_leg"))
                    lift = dispatcher._pose_start("foot_lift")[0]
                    for index, width in enumerate(current):
                        if width != widths[index]:
                            self.assertEqual(current[1 - index], widths[1 - index])
                            self.assertGreater(lift * (2 * index - 1), .4)
                            swung.add(index)
                    widths = current
                return swung, widths

            try:
                receipt = await dispatcher.apply(parse_control_line(
                    "<<left_leg=600:0:0:0:0.55/hold right_leg=750:0.15:0.2:0.1:0.45/hold>>"
                ))
                self.assertEqual(receipt.dispatched, ("left_leg", "right_leg"))
                self.assertEqual(play(), ({0, 1}, (.55, .45)))

                receipt = await dispatcher.apply(parse_control_line("<<left_leg=release>>"))
                self.assertEqual(receipt.dispatched, ("left_leg",))
                self.assertEqual(play(), ({0}, (0.0, .45)))
                self.assertEqual(dispatcher._pose_start("right_leg"), (.15, .2, .1, .45))
                self.assertIn("right_leg", dispatcher._held_poses)
            finally:
                await dispatcher.aclose()
                osc.close()

        asyncio.run(scenario())

    def test_torso_trajectory_the_model_puts_in_torso_uses_the_coordinated_path(self) -> None:
        for command, expected in (
            ("<<torso=850:0:0.7>>", (0.0, .7)),
            ("<<torso=lean_in:0.7:850/hold:1200>>", (0.0, .7)),
            ("<<torso=650:left:0.45/850:right:0.45>>", (-.45, 0.0)),
        ):
            with self.subTest(command=command):
                plan = parse_control_line(command)
                self.assertFalse(plan.blocked)
                self.assertEqual(plan.pose_path[0].targets["torso"], expected)
        self.assertEqual(parse_control_line("<<torso=forward:0.7:850>>").torso, "lean_in")

    def test_body_pose_groups_hold_adjust_and_release_independently(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
        avatar = Avatar(
            torso_horizontal_param="TorsoYaw",
            torso_vertical_param="TorsoLean",
            body_axes={"right_shoulder": ("Shoulder",), "right_fingers": ("Grip", "Index")},
            capabilities={"torso": True},
            motion_tick_ms=10,
        )
        dispatcher = Dispatcher(osc, avatar, Safety())
        guard = Guard(Safety())

        async def scenario() -> None:
            await dispatcher.apply(guard.clamp(parse_control_line(
                "<<silence torso=lean_in:soft:300 right_shoulder=200:0.2/250:0.35/hold"
                " right_fingers=200:0.5:0/hold>>"
            )))
            await asyncio.wait_for(dispatcher._motion_task, 2)
            self.assertEqual(dispatcher._pose_values["right_shoulder"], (0.35,))
            self.assertEqual(dispatcher._pose_values["right_fingers"], (0.5, 0.0))
            self.assertTrue(any(args[0] > 0 for _, addr, args in osc.sent if addr.endswith("/TorsoLean")))
            self.assertFalse(any(addr.startswith("/input/") for _, addr, _ in osc.sent))

            await dispatcher.apply(parse_control_line("<<right_fingers=200:keep:0.5/hold>>"))
            await dispatcher._motion_task
            self.assertEqual(dispatcher._pose_values["right_fingers"], (0.5, 0.5))
            await dispatcher.apply(parse_control_line("<<right_fingers=release>>"))
            await dispatcher._motion_task
            self.assertEqual(dispatcher._pose_values["right_fingers"], (0.0, 0.0))
            self.assertEqual(dispatcher._pose_values["right_shoulder"], (0.35,))
            await dispatcher.apply(ActionPlan(idle="still"))
            await dispatcher._motion_task
            self.assertEqual(dispatcher._pose_values["right_shoulder"], (0.0,))
            await dispatcher.aclose()

        asyncio.run(scenario())
        self.assertEqual(parse_control_line("<<left_fingers=400:0.3:-0.1>>").blocked,
                         {"left_fingers": "invalid_pose_path"})

    def test_old_ear_and_tail_targets_are_removed_from_mixed_pose_paths(self) -> None:
        plan = parse_control_line(
            "<<silence left_ear=500:0.5 pose_path=500:left_ear:0.4/650:waist:0.3+right_ear:0.2+tail:0.4:0>>"
        )
        self.assertFalse(plan.blocked or plan.body_paths)
        self.assertEqual(len(plan.pose_path), 1)
        self.assertEqual(plan.pose_path[0].targets, {"waist": (0.3,)})

    def test_continuous_arm_replacement_and_release(self) -> None:
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
        avatar = Avatar(
            left_arm_axes=("LeftLift", "LeftBend", "LeftWrist"),
            right_arm_axes=("RightLift", "RightBend", "RightWrist"),
            motion_tick_ms=10,
        )
        dispatcher = Dispatcher(osc, avatar, Safety())

        async def scenario() -> None:
            try:
                first = parse_control_line(
                    "<<silence left_arm=120:0.6:0.4:0.3/200:0.6:0.4:-0.3"
                    " right_arm=120:0.5:0.3:0.2>>"
                )
                self.assertIsNotNone(first)
                receipt = await dispatcher.apply(first)
                self.assertEqual(receipt.dispatched, ("left_arm", "right_arm"))
                await asyncio.sleep(0.08)
                dispatcher.note_avatar_parameter("LeftLift", 0.25)
                state = dispatcher.body_state_text()
                self.assertIn("left_arm 轨迹正在执行", state)
                self.assertIn("left_arm Avatar 参数回读：抬臂 0.25", state)
                self.assertIn("right_arm 已配置，暂无近期 Avatar 参数回读", state)
                second = parse_control_line("<<left_arm=150:0.7:0.4:-0.5>>")
                self.assertIsNotNone(second)
                await dispatcher.apply(second)
                self.assertGreater(dispatcher._pose_paths["left"][1][0], 0)
                self.assertIn("right", dispatcher._pose_paths)
                await asyncio.wait_for(dispatcher._motion_task, 2)
                left_wrist = [
                    args[0] for _, address, args in osc.sent
                    if address == "/avatar/parameters/LeftWrist"
                ]
                self.assertLess(min(left_wrist), 0)
                self.assertEqual(left_wrist[-1], 0.0)
                self.assertFalse(dispatcher._pose_paths)
                dispatcher.note_avatar_change()
                self.assertNotIn("Avatar 参数回读：抬臂 0.25", dispatcher.body_state_text())
            finally:
                await dispatcher.aclose()

        asyncio.run(scenario())

    def test_parse_head_direction_power_and_duration(self) -> None:
        plan = parse_control_line(
            "<<emotion=happy gesture=wave head=left-up:0.55:850>>"
        )

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.head, "left-up")
        self.assertAlmostEqual(plan.head_power, 0.55)
        self.assertEqual(plan.head_ms, 850)
        self.assertFalse(plan.is_empty())

    def test_head_is_clamped_without_enabling_movement(self) -> None:
        plan = ActionPlan(
            move="forward",
            power=0.9,
            ms=5000,
            head="right",
            head_power=1.5,
            head_ms=9000,
        )
        guarded = Guard(
            Safety(
                allow_move=False,
                head_max_power=0.5,
                head_max_ms=1000,
            )
        ).clamp(plan)

        self.assertEqual(guarded.move, "none")
        self.assertEqual(guarded.head, "right")
        self.assertEqual(guarded.head_power, 0.5)
        self.assertEqual(guarded.head_ms, 1000)

    def test_prompt_exposes_ai_owned_head_actions(self) -> None:
        system = build_system("persona", Avatar(), False)

        self.assertIn("head=left:normal", system)
        self.assertIn("head=center", system)
        self.assertIn("转向可以填写持续毫秒", system)
        self.assertIn("它不是角度", system)
        self.assertIn("左右转向表现为整个角色转身", system)
        self.assertIn("避免用左右来回转身模拟扫视或身体小动作", system)
        self.assertIn("left-up", system)
        self.assertIn("身体能力边界", system)
        self.assertIn("躯干", system)

    def test_prompt_limits_body_capabilities_for_avatar(self) -> None:
        system = build_system(
            "persona",
            Avatar(
                capabilities={
                    "head": True,
                    "torso": False,
                    "arms": False,
                    "fingers": False,
                    "face": False,
                }
            ),
            False,
        )

        self.assertIn("当前不可表达：躯干、手臂、手指、面部表情", system)

    def test_prompt_enables_movement_when_permitted(self) -> None:
        system = build_system("persona", Avatar(), True)

        self.assertIn("当前已开启走路权限", system)
        self.assertIn("move=forward:soft|normal|strong", system)
        self.assertIn("选择迈步时直接写 move 和方向", system)
        self.assertNotIn("move 一律写 none", system)

    def test_pose_prompt_shares_one_joint_syntax_and_keeps_unmapped_presets(self) -> None:
        avatar = Avatar(
            capabilities={"arms": True, "torso": True},
            left_arm_pose_param="LeftPreset", arm_pose_values={"raised": 1},
            right_arm_axes=("Lift", "Bend", "Wrist", "Reach"),
            neck_horizontal_param="Yaw", neck_vertical_param="Pitch",
            torso_horizontal_param="Twist", torso_vertical_param="Lean",
            body_axes={"waist": ("BendSideways",)},
        )
        for prompt in (build_system("persona", avatar, False), motion_control_instructions(avatar, False)):
            examples = [parse_control_line("<<" + text.split(">>", 1)[0] + ">>")
                        for text in prompt.split("<<") if text.startswith("silence pose_path=")]
            for plan in examples:
                self.assertFalse(plan.blocked)
            self.assertTrue(any(set(stage.targets) == {"neck", "right_arm"}
                                for plan in examples for stage in plan.pose_path))
            bend = next(plan for plan in examples if "waist" in plan.pose_path[0].targets)
            self.assertEqual(len(bend.pose_path[0].targets["waist"]), 1)
            self.assertEqual(len(bend.pose_path[0].targets["torso"]), 2)
            self.assertTrue(bend.pose_path[1].hold)
            self.assertIn("arm=left:姿势（raised）", prompt)
            self.assertNotIn("right_arm=", prompt)
            self.assertNotIn("torso=lean_in", prompt)

    def test_parse_torso_hand_and_arm_actions(self) -> None:
        plan = parse_control_line(
            "<<torso=lean_in:0.4:800 hand=left:point:600 "
            "arm=right:reach:700>>"
        )

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.torso, "lean_in")
        self.assertAlmostEqual(plan.torso_power, 0.4)
        self.assertEqual(plan.torso_ms, 800)
        self.assertEqual(plan.hand_side, "left")
        self.assertEqual(plan.hand_pose, "point")
        self.assertEqual(plan.hand_ms, 600)
        self.assertEqual(plan.arm_side, "right")
        self.assertEqual(plan.arm_pose, "reach")
        self.assertEqual(plan.arm_ms, 700)

    def test_parse_center_and_semantic_power(self) -> None:
        plan = parse_control_line("<<head=center:normal:300>>")

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.head, "center")
        self.assertAlmostEqual(plan.head_power, 0.6)
        self.assertEqual(plan.head_ms, 300)
        self.assertTrue(plan.declared)
        self.assertTrue(plan.has_body_action())

    def test_parse_action_none_declares_no_body_action(self) -> None:
        plan = parse_control_line("<<action=none emotion=neutral>>")

        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertTrue(plan.declared)
        self.assertTrue(plan.action_none)
        self.assertFalse(plan.has_body_action())

    def test_guard_blocks_movement_without_mutating_request(self) -> None:
        request = ActionPlan(move="forward", power=0.5, ms=500)
        guarded = Guard(Safety(allow_move=False)).clamp(request)

        self.assertEqual(request.move, "forward")
        self.assertEqual(guarded.move, "none")
        self.assertEqual(
            guarded.blocked["move"],
            "movement_disabled",
        )

    def test_dispatcher_moves_and_returns_to_idle(self) -> None:
        osc = VRChatOSC(
            Osc(),
            Chatbox(),
            dry_run=True,
            logger=lambda _message: None,
        )
        dispatcher = Dispatcher(
            osc,
            Avatar(
                head_horizontal_param="HeadTurnX",
                head_vertical_param="HeadTurnY",
                motion_tick_ms=5,
                motion_ramp_ms=10,
            ),
            Safety(allow_move=True),
        )

        async def scenario() -> None:
            await dispatcher.apply(
                ActionPlan(
                    move="forward",
                    power=0.4,
                    ms=20,
                    head="right",
                    head_power=0.6,
                    head_ms=20,
                )
            )
            await asyncio.sleep(0.08)
            await dispatcher.aclose()

        asyncio.run(scenario())

        look_values = [
            args[0]
            for _ts, address, args in osc.sent
            if address == "/input/LookHorizontal"
        ]
        head_values = [
            args[0]
            for _ts, address, args in osc.sent
            if address == "/avatar/parameters/HeadTurnX"
        ]
        move_values = [
            args[0]
            for _ts, address, args in osc.sent
            if address == "/input/Vertical"
        ]
        self.assertTrue(any(value > 0.3 for value in move_values))
        self.assertTrue(any(value > 0.5 for value in look_values))
        self.assertTrue(any(value > 0.5 for value in head_values))
        self.assertEqual(move_values[-1], 0.0)
        self.assertEqual(look_values[-1], 0.0)
        self.assertEqual(head_values[-1], 0.0)

    def test_dispatcher_executes_body_pose_channels(self) -> None:
        osc = VRChatOSC(
            Osc(),
            Chatbox(),
            dry_run=True,
            logger=lambda _message: None,
        )
        dispatcher = Dispatcher(
            osc,
            Avatar(
                torso_horizontal_param="TorsoYaw",
                torso_vertical_param="TorsoPitch",
                left_hand_pose_param="LeftHand",
                right_hand_pose_param="RightHand",
                left_arm_pose_param="LeftArm",
                right_arm_pose_param="RightArm",
                capabilities={
                    "head": False,
                    "torso": True,
                    "arms": True,
                    "fingers": True,
                    "face": False,
                },
                motion_tick_ms=5,
                motion_ramp_ms=10,
            ),
            Safety(),
        )

        async def scenario() -> None:
            await dispatcher.apply(
                ActionPlan(
                    torso="lean_in",
                    torso_power=0.5,
                    torso_ms=20,
                    hand_side="left",
                    hand_pose="point",
                    hand_ms=15,
                    arm_side="right",
                    arm_pose="reach",
                    arm_ms=15,
                )
            )
            await asyncio.sleep(0.08)
            await dispatcher.aclose()

        asyncio.run(scenario())

        sent = {
            address.rsplit("/", 1)[-1]: [
                args[0]
                for _ts, item_address, args in osc.sent
                if item_address == address
            ]
            for address in {
                item_address
                for _ts, item_address, _args in osc.sent
            }
        }
        self.assertIn("TorsoPitch", sent)
        self.assertTrue(any(value > 0.0 for value in sent["TorsoPitch"]))
        self.assertEqual(sent["LeftHand"][0], 3)
        self.assertEqual(sent["LeftHand"][-1], 0)
        self.assertEqual(sent["RightArm"][0], 1)
        self.assertEqual(sent["RightArm"][-1], 0)

    def test_body_state_reports_persistent_and_transient_actions(self) -> None:
        osc = VRChatOSC(
            Osc(),
            Chatbox(),
            dry_run=True,
            logger=lambda _message: None,
        )
        dispatcher = Dispatcher(
            osc,
            Avatar(
                thinking_param="Thinking",
                emotion_params={"happy": "EmoHappy"},
                gesture_params={"wave": "GestureWave"},
                left_hand_pose_param="LeftHand",
                capabilities={
                    "head": True,
                    "torso": False,
                    "arms": False,
                    "fingers": True,
                    "face": True,
                },
                motion_tick_ms=5,
                motion_ramp_ms=10,
            ),
            Safety(),
        )

        async def scenario() -> str:
            await dispatcher.apply(
                ActionPlan(
                    emotion="happy",
                    thinking="on",
                    gesture="wave",
                    head="right",
                    head_power=0.5,
                    head_ms=500,
                    hand_side="left",
                    hand_pose="point",
                    hand_ms=500,
                )
            )
            state = dispatcher.body_state_text()
            await dispatcher.aclose()
            return state

        state = asyncio.run(scenario())

        self.assertIn("Avatar 参数回读表示游戏收到了控制值", state)
        self.assertIn("情绪：happy", state)
        self.assertIn("思考标记：on", state)
        self.assertIn("手势：wave", state)
        self.assertIn("手型：left point", state)
        self.assertIn("朝向与镜头输入：right", state)
        self.assertIn("最近受理的控制指令：", state)

    def test_dispatch_receipt_separates_center_view_and_blocked_move(self) -> None:
        osc = VRChatOSC(
            Osc(),
            Chatbox(),
            dry_run=True,
            logger=lambda _message: None,
        )
        dispatcher = Dispatcher(
            osc,
            Avatar(motion_tick_ms=5, motion_ramp_ms=10),
            Safety(allow_move=False),
        )

        async def scenario():
            center = await dispatcher.apply(
                ActionPlan(
                    head="center",
                    head_power=0.6,
                    head_ms=20,
                )
            )
            blocked_plan = Guard(Safety(allow_move=False)).clamp(
                ActionPlan(move="forward", power=0.5, ms=200)
            )
            blocked = await dispatcher.apply(blocked_plan)
            state = dispatcher.body_state_text()
            await dispatcher.aclose()
            return center, blocked, state

        center, blocked, state = asyncio.run(scenario())

        self.assertEqual(center.requested, ("view",))
        self.assertEqual(center.dispatched, ("view",))
        self.assertEqual(center.confirmed, ())
        self.assertFalse(blocked.any_dispatched)
        self.assertIn(("move", "movement_disabled"), blocked.blocked)
        self.assertIn("head=center", state)
        self.assertIn("move=movement_disabled", state)

    def test_scene_change_immediately_releases_timed_move_and_head(self) -> None:
        async def scenario(change: str) -> None:
            osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
            dispatcher = Dispatcher(osc, Avatar(), Safety(allow_move=True))
            try:
                await dispatcher.apply(parse_control_line("<<move=forward:0.5:800 head=left:0.5:800>>"))
                await asyncio.sleep(0)
                inputs = {addr: args[0] for _, addr, args in osc.sent}
                self.assertNotEqual(inputs["/input/Vertical"], 0)
                self.assertNotEqual(inputs["/input/LookHorizontal"], 0)

                if change == "avatar":
                    dispatcher.note_avatar_change()
                else:
                    dispatcher.note_world_change()

                self.assertFalse(dispatcher.finite_motion_active)
                self.assertIn("临时动作：无", dispatcher.body_state_text())
                inputs = {addr: args[0] for _, addr, args in osc.sent}
                self.assertEqual(inputs["/input/Vertical"], 0)
                self.assertEqual(inputs["/input/LookHorizontal"], 0)
            finally:
                await dispatcher.aclose()
                osc.close()

        for change in ("world", "avatar"):
            with self.subTest(change=change):
                asyncio.run(scenario(change))

    def test_avatar_change_discards_previous_body_state(self) -> None:
        osc = VRChatOSC(
            Osc(),
            Chatbox(),
            dry_run=True,
            logger=lambda _message: None,
        )
        dispatcher = Dispatcher(
            osc,
            Avatar(
                thinking_param="Thinking",
                motion_tick_ms=5,
                motion_ramp_ms=10,
            ),
            Safety(),
        )

        async def scenario() -> str:
            await dispatcher.apply(
                ActionPlan(
                    emotion="happy",
                    thinking="on",
                    head="left",
                    head_power=0.5,
                    head_ms=500,
                )
            )
            dispatcher.note_avatar_change()
            state = dispatcher.body_state_text()
            await dispatcher.aclose()
            return state

        state = asyncio.run(scenario())

        self.assertIn("本次运行尚未由你改变", state)
        self.assertIn("思考标记：未记录", state)
        self.assertIn("临时动作：无", state)

    def test_shutdown_resets_persistent_avatar_state(self) -> None:
        osc = VRChatOSC(
            Osc(),
            Chatbox(),
            dry_run=True,
            logger=lambda _message: None,
        )
        dispatcher = Dispatcher(
            osc,
            Avatar(
                thinking_param="Thinking",
                emotion_params={"happy": "EmoHappy"},
            ),
            Safety(),
        )

        async def scenario() -> None:
            await dispatcher.apply(
                ActionPlan(emotion="happy", thinking="on")
            )
            await dispatcher.aclose()

        asyncio.run(scenario())

        values = {
            address: args[0]
            for _stamp, address, args in osc.sent
            if address
            in {
                "/avatar/parameters/EmoHappy",
                "/avatar/parameters/Thinking",
            }
        }
        self.assertFalse(values["/avatar/parameters/EmoHappy"])
        self.assertFalse(values["/avatar/parameters/Thinking"])

    def test_replacing_one_hand_preserves_new_pose_and_clears_old_gesture(self):
        osc = VRChatOSC(Osc(), Chatbox(), dry_run=True, logger=lambda _: None)
        avatar = Avatar(
            gesture_params={"wave": "Wave", "nod": "Nod"},
            capabilities={"fingers": True},
            left_hand_pose_param="Left", right_hand_pose_param="Right",
            hand_pose_values={"relaxed": 0, "open": 1, "point": 2},
        )
        dispatcher = Dispatcher(osc, avatar, Safety())

        async def scenario():
            await dispatcher.apply(ActionPlan(gesture="wave", hand_side="both", hand_pose="open", hand_ms=100))
            await asyncio.sleep(0)
            await dispatcher.apply(ActionPlan(gesture="nod", hand_side="left", hand_pose="point", hand_ms=700))
            await asyncio.sleep(0.15)
            values = {addr: args[0] for _, addr, args in osc.sent}
            await dispatcher.aclose()
            return values

        values = asyncio.run(scenario())
        self.assertFalse(values["/avatar/parameters/Wave"])
        self.assertTrue(values["/avatar/parameters/Nod"])
        self.assertEqual(values["/avatar/parameters/Left"], 2)
        self.assertEqual(values["/avatar/parameters/Right"], 0)


if __name__ == "__main__":
    unittest.main()
