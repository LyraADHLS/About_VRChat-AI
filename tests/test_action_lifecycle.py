"""Controller handoffs must depend on feedback and ownership, never on reading a prompt."""

import asyncio
import unittest
from contextlib import contextmanager
from unittest.mock import patch

from aiplayer.config import Avatar, Chatbox, Osc, Safety
from aiplayer.motion.controller import Dispatcher
from aiplayer.motion.plan import ActionPlan, Guard, PoseStage, parse_control_line
from aiplayer.osc import VRChatOSC


@contextmanager
def manual_clock(controller, start=100.):
    """Advance this controller explicitly, leaving the asyncio clock alone."""
    with patch.object(controller, "_start_motion"), patch("aiplayer.motion.controller.time") as wall:
        wall.monotonic.return_value = start
        yield wall.monotonic


class ActionLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def controller(self, avatar, **callbacks):
        self.osc = VRChatOSC(Osc(), Chatbox(), dry_run=True)
        self.addCleanup(self.osc.close)
        controller = Dispatcher(self.osc, avatar, Safety(allow_move=True), **callbacks)
        self.addAsyncCleanup(controller.aclose)
        return controller

    @staticmethod
    def tick(d, clock, gap=None):
        previous = clock.return_value
        clock.return_value += gap if gap is not None else d._tick_s
        d._motion_tick(clock.return_value, previous)

    @staticmethod
    def crouching_avatar():
        avatar = Avatar(body_axes={
            "pelvis": ("HipX", "HipZ", "Drop"), "left_leg": ("LL", "LK", "LA"), "right_leg": ("RL", "RK", "RA"),
        })
        crouch = ActionPlan(pose_path=(
            PoseStage(600, {"pelvis": (.08, .12, .65), "left_leg": (.24, .58, .12), "right_leg": (.24, .58, .12)}),
            PoseStage(None, {}, hold=True),
        ))
        return avatar, crouch

    async def test_arm_continuation_is_open_exactly_while_playing_the_hold(self):
        # These clocks round in opposite directions when subtracting the start.
        for origin in (100., 1000.):
            with self.subTest(origin=origin):
                offered = []

                def on_hold(side, started, activity):
                    offered.append((side, activity, d.can_continue_arm(side, started)))

                d = self.controller(Avatar(motion_tick_ms=20, right_arm_axes=("L", "B", "W")), on_arm_hold=on_hold)
                with manual_clock(d, origin) as clock:
                    await d.apply(parse_control_line("<<activity=wave right_arm=600:0.2:0.25:0/hold:300>>"))
                    for ms in range(0, 921, 20):
                        previous = clock.return_value
                        clock.return_value = origin + ms / 1000
                        d._motion_tick(clock.return_value, previous)
                        self.assertEqual(d.can_continue_arm("right", origin), 600 <= ms < 900, ms)
                    self.assertEqual(offered, [("right", "wave", True)])

    async def test_queued_handoff_starts_on_the_join_tick_without_an_extra_pause(self):
        offers = []
        d = self.controller(Avatar(motion_tick_ms=20, right_arm_axes=("Lift", "Bend", "Wrist")),
                            on_pose_continue=lambda started, _: offers.append(started))
        initial = parse_control_line("<<pose_path=600:right_arm:0.35:0.6:0/hold:2400>>")
        following = parse_control_line("<<pose_path=600:right_arm:0.8:0.7:0/hold>>")
        with manual_clock(d) as clock:
            await d.apply(initial, offer_pose_continuation=True)
            for _ in range(149):
                self.tick(d, clock)
            self.assertEqual(d.queue_pose_continuation(offers[0], following.pose_path), "")
            self.tick(d, clock)  # 150 x 20 ms completes the hold.
            self.osc.sent.clear()
            self.tick(d, clock)
            self.assertTrue(any(path.endswith("/Lift") and args[0] > .35 for _, path, args in self.osc.sent))

    async def test_queued_handoff_emits_one_final_value_per_axis_even_between_ticks(self):
        avatar = Avatar(motion_tick_ms=20, right_arm_axes=("Lift", "Bend", "Wrist"), body_axes={"waist": ("Waist",)})
        offers = []
        d = self.controller(avatar, on_pose_continue=lambda started, _: offers.append(started))
        initial = parse_control_line(
            "<<pose_path=1400:right_arm:0.8:0.7:0+waist:0.35/1030:right_arm:0.4:0.45:0+waist:0.24>>"
        )
        following = parse_control_line("<<pose_path=600:right_arm:0.7:0.55:0+waist:0.42/hold>>")
        with manual_clock(d) as clock:
            await d.apply(initial, offer_pose_continuation=True)
            for _ in range(121):
                self.tick(d, clock)
            self.assertEqual(offers, [100.])
            self.assertEqual(d.queue_pose_continuation(offers[0], following.pose_path), "")
            self.osc.sent.clear()
            self.tick(d, clock)  # 2440 ms, 10 ms past the join
            sent = [(address.split("/")[-1], args[0]) for _, address, args in self.osc.sent]
            self.assertCountEqual(sent, [("Lift", .3961), ("Bend", .4476), ("Waist", .2389)])
            for _ in range(32):
                self.tick(d, clock)
            self.assertIn("waist 正在跨回合保持", d.body_state_text())
            self.assertIn(("/avatar/parameters/Lift", (.7,)), [record[1:] for record in self.osc.sent])

    async def test_body_report_cannot_release_a_hand_before_its_reset(self):
        d = self.controller(Avatar(left_hand_pose_param="Hand", capabilities={"fingers": True}))
        await d.apply(ActionPlan(hand_side="left", hand_pose="point", hand_ms=500))
        await asyncio.sleep(0)
        self.assertEqual(self.osc.sent[-1][1:], ("/avatar/parameters/Hand", (3,)))
        # The deadline has passed, but the event loop hasn't run the reset yet.
        with manual_clock(d, d.motion_horizon() + .1):
            before = d.dialogue_motion_text()
            self.assertIn("left_fingers", before)
            state = d.body_state_text()
            self.assertTrue(d.finite_motion_active)
            self.assertEqual(d.dialogue_motion_text(), before)
            self.assertNotIn("临时动作：无", state)
        await d.apply(ActionPlan(idle="still"))
        self.assertFalse(d.finite_motion_active)
        self.assertIn(("/avatar/parameters/Hand", (0,)), [p[1:] for p in self.osc.sent])

    async def test_avatar_change_drops_pending_presets_without_resetting_the_new_avatar(self):
        d = self.controller(Avatar(
            right_arm_pose_param="Arm", gesture_params={"wave": "Wave"}, capabilities={"arms": True},
        ))
        await d.apply(ActionPlan(gesture="wave", arm_side="right", arm_pose="raise", arm_ms=500))
        await asyncio.sleep(0)
        self.assertTrue(d.finite_motion_active)
        self.osc.sent.clear()
        d.note_avatar_change()
        await asyncio.sleep(0)
        self.assertFalse(d.finite_motion_active)
        self.assertNotIn("right_arm。", d.dialogue_motion_text())
        self.assertFalse(any(path.endswith(("/Wave", "/Arm")) for _, path, _ in self.osc.sent))

    async def test_neck_echo_is_compared_with_the_calibrated_output(self):
        d = self.controller(Avatar(neck_horizontal_param="Yaw", neck_vertical_param="Pitch", neck_rest_pitch=.006))
        d._pose_values["neck"] = (0., 0.)
        d._publish_motion()
        for _, address, args in self.osc.sent:
            d.note_avatar_parameter(address.rsplit("/", 1)[-1], args[0])
        report = d.body_state_text()
        self.assertIn("neck Avatar 参数回读：左右 0.00，上下 0.01", report)
        self.assertNotIn("neck 最近发送值", report)
        d.note_avatar_parameter("Pitch", .2)
        self.assertIn("neck 最近发送值：上下 0.01", d.body_state_text())
        self.assertEqual(d._pose_start("neck"), (0., 0.))

    async def test_world_change_releases_both_gesture_and_hand(self):
        d = self.controller(Avatar(
            gesture_params={"wave": "Wave"}, gesture_values={"wave": 4},
            left_hand_pose_param="Hand", capabilities={"fingers": True},
        ))
        await d.apply(ActionPlan(gesture="wave", hand_side="left", hand_pose="point"))
        await asyncio.sleep(0)
        self.assertTrue(d.finite_motion_active)
        d.note_world_change()
        await asyncio.sleep(0)
        self.assertFalse(d.finite_motion_active)
        for param, original in (("Wave", 4), ("Hand", 3)):
            values = [args[0] for _, addr, args in self.osc.sent if addr == "/avatar/parameters/" + param]
            self.assertEqual(values, [original, 0])

    async def test_timed_walk_waits_for_the_rise_even_when_a_tick_is_very_late(self):
        avatar, crouch = self.crouching_avatar()
        d = self.controller(avatar)
        with manual_clock(d) as clock:
            await d.apply(crouch)
            for _ in range(22):
                self.tick(d, clock)
            await d.apply(parse_control_line("<<move=forward:0.6:400>>"))
            self.osc.sent.clear()
            # The wall clock passes the original end, but the legs still need to rise.
            self.tick(d, clock, gap=2.)
            self.assertTrue(d.finite_motion_active)
            self.assertFalse(any(args[0] for _, path, args in self.osc.sent if path == "/input/Vertical"))
            for _ in range(40):
                self.tick(d, clock)
            values = [a[0] for _, path, a in self.osc.sent if path == "/input/Vertical"]
            self.assertIn(.6, values)
            self.assertEqual(values[-1], 0.)
            self.assertFalse(d.finite_motion_active)

    async def test_stop_is_active_and_reported_until_the_input_has_ramped_down(self):
        d = self.controller(Avatar(motion_tick_ms=20))
        with manual_clock(d) as clock:
            await d.apply(parse_control_line("<<move=forward:0.6:400>>"))
            for _ in range(5):
                self.tick(d, clock)
            await d.apply(ActionPlan(idle="still"))
            self.assertTrue(d.finite_motion_active)
            self.assertGreaterEqual(d.motion_horizon(), clock())
            self.assertIn("移动：正在释放输入", d.body_state_text())
            for _ in range(6):
                self.tick(d, clock)
            self.assertFalse(d.finite_motion_active)
            self.assertIn("临时动作：无", d.body_state_text())

    async def test_delayed_first_step_rechecks_ground_and_speed_before_sending(self):
        avatar, crouch = self.crouching_avatar()
        for direction, issue in (("back", "stale"), ("left", "airborne"), ("right", "fresh")):
            with self.subTest(direction=direction, issue=issue):
                d = self.controller(avatar)
                move = Guard(Safety(allow_move=True)).clamp(parse_control_line(f"<<silence move={direction}:20cm>>"))
                sample = dict(Grounded=1., VelocityZ=0., VelocityX=0.)
                # Run the same controller ticks as the motion loop without real sleeps or a game.
                with manual_clock(d) as clock:
                    await d.apply(crouch)
                    for _ in range(22):
                        self.tick(d, clock)
                    d.note_avatar_sample(sample, observed_at=clock() - .25)
                    self.assertEqual((await d.apply(move)).dispatched, ("move",))
                    self.osc.sent.clear()
                    for _ in range(22):
                        if issue != "stale":
                            d.note_avatar_sample(dict(sample, Grounded=issue != "airborne"), observed_at=clock())
                        self.tick(d, clock)
                    inputs = [args[0] for _, address, args in self.osc.sent
                              if address in ("/input/Horizontal", "/input/Vertical")]
                    self.assertEqual(any(inputs), issue == "fresh")
                    if issue != "fresh":
                        self.assertIn("离地" if issue == "airborne" else "回读中断", d.body_state_text())
