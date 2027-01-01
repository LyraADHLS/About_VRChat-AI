"""派发动作，维持姿势连续性并读取 Avatar 状态。

首行指令的解析和校验见同目录下的 plan.py。
明确的动作可在首行到齐后开始，随话手势等到对应回复开口时再执行。
"""

from __future__ import annotations

import asyncio
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Callable, Container, cast

from .body_feedback import BodyFeedback
from .contact import DIGITS, ContactAction, ContactControl, PalmGoal
from .idle_gaze import IdleGaze
from .locomotion import LookInput, WalkingInput, approach
from .plan import (
    ARM_RETURN_MS, HEAD_AXES, MAX_POSE_HOLD_MS,
    MIN_POSE_MS, MOVE_AXES, STANCE_CHANNELS, SUPPORT_CHANNELS, TORSO_AXES,
    ActionPlan, PoseKeyframe, PoseStage, PoseTarget, PoseValues, ViewSegment,
    pose_path_problem,
)
from .pose_presets import AvatarPresets
from .posture import BALANCE_CHANNELS, BalanceGoal, PostureController
from .profile import FINGER_CHANNELS, LEG_CHANNELS, Avatar
from .trajectory import (
    STANDING_RETURN_MS, JointPath, PoseSample, PoseTimeline, ScheduledPath, finger_target, needs_free_leg,
    pose_cap, pose_delta_ms,
)
from .turning import AngleTurn

if TYPE_CHECKING:
    from ..config import Safety
    from ..osc import VRChatOSC

MAX_PATH_RENEWALS = 2
DESKTOP_TURN_RAMP_S = 0.12
PAIRED_JOINTS = ("neck", "torso")
NEUTRAL_ARM: PoseValues = (0.0, 0.0, 0.0)


@dataclass
class PoseHandoff:
    started: float
    end: float
    release_end: float
    channels: tuple[str, ...]
    activity: str
    return_pose: dict[str, PoseValues]
    offered: bool = False
    following: tuple[PoseStage, ...] = ()
    queued_at: float = 0.0
    release_after: bool = False


@dataclass
class _PalmHold:
    goal: PalmGoal
    started: float
    arrival: float
    end: float
    prediction: str
    channels: tuple[str, ...]
    measured: PoseValues = ()
    measured_goal: PalmGoal | None = None

    def estimate(self, model) -> str:
        if not self.measured:
            return self.prediction
        if self.measured_goal is None and any(t.tip_local for t in self.goal.targets):
            return "保持期间手指控制已归零，实际指尖位置未知。"
        return "保持期间按参数回读估计，" + model.result(self.measured_goal or self.goal, self.measured)


@dataclass(frozen=True)
class DispatchReceipt:
    """Separate requested/dispatched avatar actions from real feedback."""

    requested: tuple[str, ...] = ()
    dispatched: tuple[str, ...] = ()
    blocked: tuple[tuple[str, str], ...] = ()
    confirmed: tuple[str, ...] = ()
    details: tuple[str, ...] = ()

    @property
    def any_dispatched(self) -> bool:
        return bool(self.dispatched)

    @property
    def any_blocked(self) -> bool:
        return bool(self.blocked)


@dataclass
class _Dispatch:
    """Collect one plan's outcomes across all channels before publishing a receipt."""

    blocked: dict[str, str]
    requested: list[str] = field(default_factory=list)
    dispatched: list[str] = field(default_factory=list)
    details: list[str] = field(default_factory=list)
    # Live estimates have their own observation lifecycle. Keep them in the
    # receipt without replaying a stale prediction beside later feedback.
    predictions: list[str] = field(default_factory=list)

    def record(self, channel: str, outcome: tuple[bool, str], detail: str) -> None:
        self.requested.append(channel)
        ok, reason = outcome
        if ok:
            self.dispatched.append(channel)
            self.details.append(detail)
        else:
            self.blocked[channel] = reason


class Dispatcher:
    """把 ActionPlan 落到 OSC 上。所有动作都不阻塞主循环。"""

    def __init__(
        self,
        osc: VRChatOSC,
        avatar: Avatar,
        safety: Safety,
        logger: Callable[[str], None] | None = None,
        on_motion_settled: Callable[[str], None] | None = None,
        on_view_continue: Callable[[int], None] | None = None,
        on_arm_hold: Callable[[str, float, str], None] | None = None,
        on_pose_continue: Callable[[float, str], None] | None = None,
        on_turn_end: Callable[[AngleTurn, float], None] | None = None,
    ) -> None:
        self._osc = osc
        self._avatar = avatar
        self._safety = safety
        self._log = logger or (lambda _m: None)
        self._presets = AvatarPresets(avatar, osc, self._log)
        self._motion_task: asyncio.Task[None] | None = None
        self._motion_activity = ""
        self._pose_handoff: PoseHandoff | None = None
        self._on_pose_continue = on_pose_continue
        self._on_turn_end = on_turn_end
        self._view_path: tuple[ViewSegment, ...] = ()
        self._motion_path_active = False
        self._locomotion_ready_at = 0.0
        self._view_index = 0
        self._view_deadline = 0.0
        self._view_purpose = ""
        self._last_view_activity: tuple[str, float] | None = None
        self._view_generation = 0
        self._view_renewals = 0
        self._view_requested = False
        self._on_view_continue = on_view_continue
        self._gaze_release: asyncio.TimerHandle | None = None
        self._gaze_direction = ""
        self._gaze_from_path = False
        self._idle_gaze: IdleGaze | None = None
        self._pose_paths: dict[str, ScheduledPath] = {}
        self._last_pose_tick: float | None = None
        self._last_pose_gap = 0.0
        self._pose_time_offset = 0.0
        self._pose_velocity: dict[str, tuple[float, PoseValues]] = {}
        self._held_poses: dict[str, float] = {}
        self._contact: ContactAction | None = None
        self._contact_result = ""
        self._arm_hold_activities: dict[str, str] = {}
        self._on_arm_hold = on_arm_hold
        # Current logical sample. Multiple controllers can contribute before
        # the tick publishes its final values to the avatar.
        self._pose_values: dict[str, PoseValues] = {}
        self._sent_joints: dict[str, PoseValues] = {}
        self._standing_pose: dict[str, PoseValues] = {}
        self._balance = PostureController()
        self._standing_support = avatar.support_entry if avatar.capabilities.get("planted_stance") else ()
        self._listening = False
        self._heard_side = self._orient_side = 0
        self._preparing = False
        self._voice_level = 0.0
        self._default_balance = BalanceGoal()
        self._balance_mode = False
        self._arm_params = {"left": avatar.left_arm_axes, "right": avatar.right_arm_axes}
        self._arm_model = avatar.arm_model
        self._finger_model = avatar.finger_model
        self._travel_curves = {"pelvis": ((), (), avatar.pelvis_drop_cm)}
        if self._arm_model:
            for side in ("left", "right"):
                curves = getattr(self._arm_model, side).travel_curves
                self._travel_curves[side] = curves[:5]
                self._travel_curves[side + "_shoulder"] = curves[5:]
        if self._finger_model:
            self._travel_curves.update(zip(FINGER_CHANNELS, self._finger_model.travel_curves))
        self._pending_palms: object | None = None
        self._palm_hold: _PalmHold | None = None
        self._palm_result = ""
        self._pose_path_params = self._arm_params | avatar.body_axes
        if avatar.has_foot_placement:
            self._pose_path_params["foot_lift"] = (avatar.foot_lift_param,)
        self._neck_params = (avatar.neck_horizontal_param, avatar.neck_vertical_param) if avatar.has_neck_control else ()
        self._walk = WalkingInput()
        self._turn: AngleTurn | None = None
        self._turn_brake_trim = 0.
        self._turn_result = ""
        self._support_lost_since: float | None = None
        self._stance_result = ""
        self._idle_mode = "active"
        self._arm_idle_timer: asyncio.TimerHandle | None = None
        self._arm_focus: Callable[[], str] | None = None
        self._idle_arm_side = ""
        self._on_motion_settled = on_motion_settled
        self._look = LookInput(not avatar.head_horizontal_param,
                               min(avatar.look_horizontal_min_power, safety.head_max_power))
        self._coordinated_params = avatar.coordinated_pose_axes
        self._pose_path_params.update(
            (channel, self._coordinated_params[channel])
            for channel in PAIRED_JOINTS if channel in self._coordinated_params
        )
        self.feedback = BodyFeedback(avatar, self._pose_path_params)
        self.motion_feedback_parameters = self.feedback.parameters
        self._balance_channels = {channel for channel in BALANCE_CHANNELS if self._pose_path_params.get(channel)}
        if self._neck_params and "torso" in self._balance_channels:
            self._balance_channels.add("neck")
        self._last_motion = (0.0,) * 4
        self._tick_s = avatar.motion_tick_ms / 1000
        # Windows event-loop wakeups can be a frame late even at 20–50 ms.
        # Only the wait runs on this worker. All controller state stays on the event loop.
        self._motion_timer = (ThreadPoolExecutor(1, thread_name_prefix="motion-timer")
                              if sys.platform == "win32" else None)
        self._ramp_s = max(self._tick_s, avatar.motion_ramp_ms / 1000)
        self._current_emotion = ""
        self._current_thinking: bool | None = None
        self._last_action_summary = ""
        self._last_blocked_summary = ""

    def set_thinking(self, on: bool) -> tuple[bool, str]:
        name = self._avatar.thinking_param
        if not name:
            return False, "missing_thinking_parameter"
        self._osc.set_param(name, bool(on))
        self._current_thinking = bool(on)
        return True, ""

    async def apply(
        self, plan: ActionPlan, *, continue_view: int | None = None, offer_pose_continuation: bool = False,
    ) -> DispatchReceipt:
        """Resolve ownership before applying joint targets, then publish one receipt."""
        out = _Dispatch(blocked=dict(plan.blocked))
        if plan.takes_body_control():
            self._pending_palms = None
        if plan.body_paths.keys() & set(FINGER_CHANNELS):
            plan = self._resolve_finger_paths(plan, out)
        path = await self._prepare_palms(plan, out) if plan.palms else None
        if out.blocked.get("palms") == "superseded":
            return self._finish_dispatch(out)
        plan = self._apply_posture_mode(plan, out)
        if path and plan.palms:
            hold = self._start_palms(plan.body_paths, *path)
            out.dispatched.append("palms")
            combined = plan.body_paths.keys() & set(hold.channels)
            if combined:
                out.requested.extend(sorted(combined))
                out.dispatched.extend(sorted(combined))
                plan = replace(plan, body_paths={k: v for k, v in plan.body_paths.items() if k not in combined})
            out.predictions.append(f"{plan.palms.label}，保持{plan.palms.hold_ms}毫秒。{hold.prediction}")
        plan, walking = self._apply_navigation_path(plan, out, continue_view)
        plan = self._apply_coordinated_pose(plan, out, walking, offer_pose_continuation)
        self._apply_gaze_and_neck(plan, out)
        self._apply_expression(plan, out)
        self._apply_direction(plan, out)
        self._apply_preset_poses(plan, out)
        self._apply_joint_paths(plan, out, walking)
        return self._finish_dispatch(out)

    def _resolve_finger_paths(self, plan: ActionPlan, out: _Dispatch) -> ActionPlan:
        """Resolve distances before the motion loop. Keep the caller's plan reusable."""
        paths = plan.body_paths.copy()
        for channel in FINGER_CHANNELS:
            if channel not in paths:
                continue
            width = len(self._pose_path_params.get(channel, ()))
            resolved = []
            for frame in paths[channel]:
                pose = frame.pose
                if frame.pinch:
                    if width != 7:
                        out.blocked[channel] = "missing_independent_fingers"
                        break
                    digit, cm = frame.pinch
                    if not self._finger_model:
                        out.blocked[channel] = "missing_finger_calibration"
                        break
                    values = self._finger_model.pinch(channel.split("_")[0], digit, cm)
                    if not values:
                        out.blocked[channel] = "unreachable_fingertip_gap"
                        break
                    target = list(pose)
                    target[0], target[DIGITS.index(digit)], target[5], target[6] = values
                    pose = tuple(target)
                else:
                    pose = finger_target(pose, width)
                if len(pose) > width:
                    out.blocked[channel] = "missing_body_axes" if not width else "missing_independent_fingers"
                    break
                resolved.append(replace(frame, pose=pose, pinch=None))
            if channel in out.blocked:
                out.requested.append(channel)
                del paths[channel]
            else:
                paths[channel] = tuple(resolved)
        return replace(plan, body_paths=paths)

    def _palm_shapes(self, plan: ActionPlan, out: _Dispatch) -> dict[str, PoseValues]:
        """A single hand shape joins the reach. A timed finger path keeps its own clock."""
        goal = plan.palms
        assert goal is not None
        shapes = {}
        for side in goal.sides:
            channel = side + "_fingers"
            target = next((t for t in goal.targets if t.side == side and t.tips), None)
            frames = plan.body_paths.get(channel, ())
            if channel in out.blocked:
                out.blocked["palms"] = out.blocked[channel]
                return {}
            # A hold repeats the target. It doesn't change the fingertip offset.
            single_shape = len(frames) == 2 and frames[-1].hold
            separate = len(frames) > 1 and not (target and single_shape)
            if separate or any(channel in s.targets for s in plan.pose_path):
                if target:
                    out.blocked["palms"] = "moving_fingertip_target"
                continue
            if frames:
                shapes[channel] = tuple(old if x is None else x for old, x in
                                        zip(self._pose_start(channel), frames[0].pose))
            elif target and target.digit:
                shapes[channel] = self._pose_start(channel)
            elif (target or goal.gap_cm is not None) and channel in self._coordinated_params:
                shapes[channel] = (0.,) * len(self._coordinated_params[channel])
            if target and not self._finger_model and any(shapes.get(channel, ())):
                out.blocked["palms"] = "missing_finger_calibration"
            if target and self._finger_model:
                shapes[channel] = self._finger_model.synced(shapes[channel])
        return shapes

    async def _prepare_palms(self, plan: ActionPlan, out: _Dispatch):
        """Solve off the motion loop. A superseded request must not dispatch its other cues."""
        assert plan.palms is not None
        out.requested.append("palms")
        goal = plan.palms
        parts = ("arm", "shoulder", "fingers") if goal.frame_digit else ("arm", "shoulder")
        channels = {f"{s}_{part}" for s in goal.sides for part in parts}
        if (plan.idle or self._idle_mode) == "still":
            out.blocked["palms"] = "standing_still"
        elif not self._arm_model:
            out.blocked["palms"] = "missing_arm_calibration"
        elif self._arm_model.head is None and any(t.anchor in {"crown", "forehead", "cheek"} for t in goal.targets):
            out.blocked["palms"] = "missing_head_calibration"
        elif not self._finger_model and any(t.digit for t in goal.targets):
            out.blocked["palms"] = "missing_finger_calibration"
        elif goal.frame_digit and self._finger_model.width != 7:
            out.blocked["palms"] = "requires_independent_fingers"
        elif not self._finger_model and any(t.tips and not getattr(self._arm_model, t.side).tip_measured for t in goal.targets):
            out.blocked["palms"] = "missing_fingertip_calibration"
        elif (plan.arm_paths.keys() & set(goal.sides) or plan.body_paths.keys() & channels or plan.contact
              or {plan.arm_side, plan.hand_side} & {"both", *goal.sides}
              or any(stage.targets.keys() & channels for stage in plan.pose_path)):
            out.blocked["palms"] = "overlaps_arm_target"
        else:
            relative = tuple(t.side for t in goal.targets if t.anchor == "current")
            if relative:
                # Freeze the reference before solving. A bilateral distance
                # must come from one coherent pose, not two different clocks.
                axes, source = self.feedback.arm_estimate(self._sent_joints, time.monotonic(), relative)
                if not axes:
                    out.blocked["palms"] = "unknown_current_palm"
                    return None
                goal = self._arm_model.from_current(goal, relative, axes)
            shapes = {} if goal.frame_digit else self._palm_shapes(plan, out)
            if "palms" in out.blocked:
                return None
            if self._finger_model and not goal.frame_digit:
                goal = self._finger_model.bind(goal, shapes)
            ticket = self._pending_palms = object()
            try:
                start = self._arm_positions(goal.sides)
                if goal.frame_digit:
                    path, shapes = await asyncio.to_thread(self._arm_model.frame, self._finger_model, goal, start)
                    if path is not None:
                        goal = self._finger_model.bind(goal, shapes)
                elif (goal.gap_cm == 0 and self._finger_model and self._finger_model.width == 7
                        and len(shapes) == 2 and shapes.keys().isdisjoint(plan.body_paths)):
                    path, shapes = await asyncio.to_thread(self._finger_model.clasp, self._arm_model, start)
                else:
                    path = await asyncio.to_thread(self._arm_model.path, goal, start)
                if self._pending_palms is not ticket:
                    out.blocked["palms"] = "superseded"
                    return None
            finally:
                if self._pending_palms is ticket:
                    self._pending_palms = None
            if path is None:
                out.blocked["palms"] = "unreachable_palm_target"
                return None
            if relative:
                out.predictions.append(f"按{source}估计起点。")
            duration = max((plan.body_paths[key][0].duration_ms or 0 for key in shapes if key in plan.body_paths),
                           default=0)
            return goal, shapes, duration, *path
        return None

    def _palm_targets(self, sides: tuple[str, ...], axes: tuple[float, ...]) -> dict[str, PoseTarget]:
        targets: dict[str, PoseTarget] = {}
        for i, side in enumerate(sides):
            offset = i * 6
            targets[side + "_arm"] = axes[offset:offset+5]
            targets[side + "_shoulder"] = (axes[offset+5],)
        return targets

    def _start_palms(self, body_paths, goal: PalmGoal, shapes, duration, approach, axes, via) -> _PalmHold:
        stages = [PoseStage(740 // len(approach), self._palm_targets(goal.sides, v)) for v in approach]
        stages.append(PoseStage(300 if via or stages else 850, self._palm_targets(goal.sides, axes)))
        if shapes:
            first = stages[0]
            stages[0] = PoseStage(max(first.duration_ms, duration), first.targets | shapes)
        stages.append(PoseStage(goal.hold_ms, {}, hold=True))
        if via:
            stages.append(PoseStage(300, self._palm_targets(goal.sides, via)))
        self._start_coordinated_pose(tuple(stages), "")
        started, _, frames = self._pose_paths[goal.sides[0]]
        at_target = len(approach) + 1
        arrival = started + sum(f.duration_ms or 0 for f in frames[:at_target]) / 1000
        # A finger may stay posed after the arm leaves, never relax before it arrives.
        for key in shapes:
            if key not in body_paths or not body_paths[key][-1].hold:
                continue
            ms = body_paths[key][-1].duration_ms
            if ms is None or ms > goal.hold_ms:
                _, start, path = self._pose_paths[key]
                pause = replace(path[at_target], duration_ms=ms, hold=True)
                tail = path[at_target+1:] if ms is not None else ()
                self._pose_paths[key] = ScheduledPath(started, start, (*path[:at_target], pause, *tail))
        prediction = "标定预计" + self._arm_model.result(goal, axes)
        owned = tuple(key.removesuffix("_arm") for key in stages[0].targets)
        self._palm_hold = _PalmHold(goal, started, arrival, arrival + goal.hold_ms / 1000, prediction, owned)
        self._palm_result = ""
        return self._palm_hold

    def _observe_palms(self, now: float, pose_now: float) -> None:
        hold = self._palm_hold
        if not hold:
            return
        if any(self._held_poses.get(key) != hold.started
               and (not (path := self._pose_paths.get(key)) or path.started != hold.started)
               for key in hold.channels):
            self._palm_result = "上次掌面定位中途被接替。"
        elif pose_now < hold.end:
            if pose_now >= hold.arrival:
                channels = tuple(t.side + "_fingers" for t in hold.goal.targets if t.tip_local)
                sample = self.feedback.arm(now, now - (pose_now - hold.arrival), hold.goal.side, channels)
                if sample:
                    n = 6 * len(hold.goal.sides)
                    hold.measured = sample[:n]
                    if channels:
                        width = self._finger_model.width
                        shapes = {ch: sample[n+i*width:n+(i+1)*width] for i, ch in enumerate(channels)}
                        # A neutral hand can be back under native tracking.
                        # Cancel a previous estimate instead of measuring the
                        # calibrated rest pose as if it were live fingers.
                        hold.measured_goal = (self._finger_model.bind(hold.goal, shapes)
                                              if all(map(any, shapes.values())) else None)
            return
        else:
            self._palm_result = f"上次{hold.goal.label}。" + hold.estimate(self._arm_model)
            if not hold.measured:
                self._palm_result += "保持期间缺完整回读，结果未知。"
        self._palm_hold = None

    def _arm_positions(self, sides: tuple[str, ...] = ("left", "right")) -> tuple[float, ...]:
        return self.feedback.arm_positions(self._pose_values, sides)

    def fit_arm_sweep(self, plan: ActionPlan, side: str) -> ActionPlan | None:
        """Project only the specified arm, using the same keep rules as playback."""
        key = side + "_arm"
        coordinated = any(key in stage.targets for stage in plan.pose_path)
        frames = plan.pose_path if coordinated else plan.arm_paths.get(side, ())
        if not self._arm_model or not frames:
            return None
        current = list(self._arm_positions((side,)))
        poses, indices, locked = [], [], set()
        for i, frame in enumerate(frames):
            if frame.hold:
                continue
            if coordinated:
                shoulder = frame.targets.get(side + "_shoulder", (None,))[0]
                if shoulder is not None:
                    current[5] = shoulder
                if key not in frame.targets:
                    continue
                target = frame.targets[key]
            else:
                target = frame.pose + (0.,) * (5 - len(frame.pose))
            if len(target) < 2 or target[1] is None:
                # A kept bend also depends on its predecessor. Do not project
                # a stroke which would collapse once the keep is resolved.
                locked.update((len(poses) - 1, len(poses)))
            for axis, value in enumerate(target):
                if value is not None:
                    current[axis] = value
            poses.append(tuple(current))
            indices.append(i)

        bends = self._arm_model.lateral_sweep(side, poses, locked)
        if bends is None:
            return None
        if not bends:
            return plan
        adjusted = list(frames)
        for j, bend in bends.items():
            i = indices[j]
            frame = frames[i]
            pose = frame.targets[key] if coordinated else frame.pose
            pose = (pose[0], bend, *pose[2:])
            if coordinated:
                adjusted[i] = replace(frame, targets={**frame.targets, key: pose})
            else:
                adjusted[i] = replace(frame, pose=pose)
                if i + 1 < len(frames) and frames[i + 1].hold:
                    adjusted[i + 1] = replace(frames[i + 1], pose=pose)
        if coordinated:
            return replace(plan, pose_path=tuple(adjusted))
        return replace(plan, arm_paths={**plan.arm_paths, side: tuple(adjusted)})

    def _apply_posture_mode(self, plan: ActionPlan, out: _Dispatch) -> ActionPlan:
        was_planted = self._planting
        if plan.idle:
            out.requested.append("idle")
            previous_mode = self._idle_mode
            self._idle_mode = plan.idle
            if plan.idle == "still" or (plan.idle == "active" and not self._balance.goal.enabled):
                self._balance.goal = self._default_balance
            if previous_mode != plan.idle:
                self._schedule_idle_arm()
                if plan.idle == "free" and self._idle_arm_side:
                    self._set_pose_path(
                        self._idle_arm_side, (PoseKeyframe(ARM_RETURN_MS, NEUTRAL_ARM),),
                    )
                    self._start_motion()
                if self._idle_gaze and plan.idle != "active":
                    self._idle_gaze.pause()
                else:
                    self._resume_idle_gaze()
                label = {"active": "活跃", "free": "少动", "still": "站定"}
                self._log(f"[身体] 切换为{label[plan.idle]}模式")
            if plan.idle == "active" and self._balance_mode:
                # A settled pause lets the motion loop exit.
                self._start_motion()
            elif plan.idle == "still":
                self._motion_activity = ""
                self._walk.stop()
                self.cancel_view_path()
                self.release_gaze()
                self._look.stop()
                self._presets.clear(restore=True)
                self.release_pose_paths(plant_feet=True)
                self._start_motion()
            out.dispatched.append("idle")
            out.details.append(f"idle={plan.idle}")
        if plan.balance is not None:
            out.requested.append("balance")
            if not self._balance_channels:
                out.blocked["balance"] = "missing_balance_axes"
            elif self._idle_mode == "still" and plan.balance.enabled:
                out.blocked["balance"] = "standing_still"
            else:
                self._balance_mode = True
                self._balance.goal = plan.balance
                self._start_motion()
                out.dispatched.append("balance")
                value = f"{plan.balance.bias:g}:{plan.balance.sway:g}" if plan.balance.enabled else "off"
                out.details.append(f"balance={value}")
        if was_planted and not self._planting and self._idle_mode != "still":
            # Stop supporting the hips and knees on the same clock. Independent
            # rate limits straighten the shorter axes while a foot is still loaded.
            free = SUPPORT_CHANNELS - self._pose_paths.keys() - self._held_poses.keys()
            self.release_pose_paths(free, plant_feet=True, duration_ms=STANDING_RETURN_MS)
        if self._idle_mode == "still":
            for channel, direction in (
                ("move", plan.move), ("view", plan.head), ("torso", plan.torso),
                ("gesture", plan.gesture), ("hand", plan.hand_side), ("arm", plan.arm_side),
            ):
                if direction != "none":
                    out.blocked[channel] = "standing_still"
            plan = replace(
                plan, move="none", head="none", torso="none", gesture="none",
                hand_side="none", arm_side="none", arm_pose="",
            )
        return plan

    def _apply_navigation_path(
        self, plan: ActionPlan, out: _Dispatch, continue_view: int | None,
    ) -> tuple[ActionPlan, bool]:
        path = plan.motion_path or plan.view_path
        if path:
            mixed = bool(plan.motion_path)
            channel = "motion_path" if mixed else "view_path"
            out.requested.append(channel)
            if self._idle_mode == "still":
                out.blocked[channel] = "standing_still"
            elif any(step.channel == "move" for step in path) and not self._safety.allow_move:
                out.blocked[channel] = "movement_disabled"
            elif any(step.channel == "gaze" for step in path) and not self._avatar.capabilities.get("gaze"):
                out.blocked[channel] = "gaze_disabled"
            elif continue_view is not None and (
                not self.can_continue_view(continue_view) or mixed != self._motion_path_active
            ):
                out.blocked[channel] = "expired_or_incompatible_continuation"
            else:
                if continue_view is None:
                    self._begin_path(path, plan.activity, mixed=mixed)
                    self._log(f"[身体] 开始一段{'组合动作' if mixed else '转向活动'}（{len(path)} 段）")
                else:
                    if any(step.channel == "move" for step in path) and not any(
                        step.channel == "move" for step in self._view_path
                    ):
                        self._locomotion_ready_at = self._settle_stance_for_move()
                    self._view_path += path
                    self._view_requested = False
                out.dispatched.append(channel)
                out.details.append(channel + "=" + "/".join(
                    (step.channel + ":" if mixed else "") + f"{step.direction}:{step.power:g}:{step.duration_ms}"
                    for step in path
                ))
            plan = replace(plan, move="none" if mixed else plan.move, head="none")
        elif self._motion_path_active and (plan.move != "none" or plan.head != "none"):
            self.cancel_view_path()

        if plan.move_cm and plan.move in MOVE_AXES and self._safety.allow_move:
            now = time.monotonic()
            if self.feedback.ground_speed(now) is None or not self.feedback.value("Grounded", now):
                out.requested.append("move")
                out.blocked["move"] = ("player_airborne" if self.feedback.value("Grounded", now) == 0
                                   else "missing_live_ground_or_velocity")
                plan = replace(plan, move="none")
        starts_walking = (self._safety.allow_move and plan.move in MOVE_AXES) or (
            "motion_path" in out.dispatched and any(step.channel == "move" for step in path)
        )
        walking = starts_walking or self._locomotion_active()
        return plan, walking

    def _needs_free_leg(self, channels: Container[str]) -> bool:
        return needs_free_leg(self._avatar, channels, self._pose_paths, self._pose_values.get("pelvis"))

    def _apply_coordinated_pose(
        self, plan: ActionPlan, out: _Dispatch, walking: bool, offer_pose_continuation: bool,
    ) -> ActionPlan:
        if plan.body_paths and not walking and self._idle_mode != "still":
            stance_paths = {name: frames for name, frames in plan.body_paths.items() if name in STANCE_CHANNELS}
            changes_width = self._avatar.has_foot_placement and any(
                frame.release or (len(frame.pose) == 4 and frame.pose[3] is not None)
                for side in LEG_CHANNELS for frame in stance_paths.get(side, ())
            )
            # Synchronized joint requests describe the same targets as pose_path.
            # Keep independent clocks for staggered bends and incomplete rigs.
            shared_clock = bool(self._avatar.support_entry) and len({
                tuple((f.duration_ms, f.hold) for f in frames) for frames in stance_paths.values()
            }) == 1
            full_support = shared_clock and SUPPORT_CHANNELS <= stance_paths.keys() and all(
                len(frame.pose) <= len(self._coordinated_params.get(key, ()))
                for key, frames in stance_paths.items() for frame in frames
            )
            if changes_width or full_support or self._needs_free_leg(stance_paths):
                out.requested.extend(stance_paths)
                if any(stage.targets.keys() & STANCE_CHANNELS for stage in plan.pose_path):
                    out.blocked.update((name, "overlaps_pose_path") for name in stance_paths)
                else:
                    auto_return = shared_clock and not any(frames[-1].release for frames in stance_paths.values())
                    out.details.append(self._start_coordinated_pose(
                        self._direct_stance_stages(stance_paths, auto_return=auto_return),
                        plan.activity, auto_return=auto_return,
                        release=all(frames[-1].release for frames in stance_paths.values()),
                    ))
                    out.dispatched.extend(stance_paths)
                plan = replace(plan, body_paths={
                    name: frames for name, frames in plan.body_paths.items() if name not in stance_paths
                })
        if plan.pose_path:
            out.requested.append("pose_path")
            if self._idle_mode == "still":
                out.blocked["pose_path"] = "standing_still"
            else:
                channels = {channel for stage in plan.pose_path for channel in stage.targets}
                problem = self.pose_path_problem(plan.pose_path, walking)
                if problem:
                    out.blocked["pose_path"] = problem
                else:
                    out.details.append(self._start_coordinated_pose(
                        plan.pose_path, plan.activity, offer_pose_continuation, release=plan.pose_release,
                    ))
                    out.dispatched.append("pose_path")
                    direct = {f"{side}_arm" for side in plan.arm_paths} | plan.body_paths.keys()
                    if plan.neck is not None:
                        direct.add("neck")
                    if plan.torso != "none":
                        direct.add("torso")
                    out.blocked.update((channel, "overlaps_pose_path") for channel in channels & direct)
                    plan = replace(
                        plan, neck=None if "neck" in channels else plan.neck,
                        torso="none" if "torso" in channels else plan.torso,
                        arm_paths={side: frames for side, frames in plan.arm_paths.items() if f"{side}_arm" not in channels},
                        body_paths={name: frames for name, frames in plan.body_paths.items() if name not in channels},
                    )
        return plan

    def _apply_gaze_and_neck(self, plan: ActionPlan, out: _Dispatch) -> None:
        if plan.gaze is not None:
            out.requested.append("gaze")
            if self._idle_mode == "still":
                out.blocked["gaze"] = "standing_still"
            elif not self._avatar.capabilities.get("gaze"):
                out.blocked["gaze"] = "gaze_disabled"
            elif any(step.channel == "gaze" for step in (plan.motion_path or plan.view_path)):
                out.blocked["gaze"] = "gaze_in_motion_path"
            else:
                self._set_gaze(plan.gaze, from_path=False)
                out.dispatched.append("gaze")
                out.details.append(f"gaze={plan.gaze.direction}:{plan.gaze.power:g}:{plan.gaze.duration_ms}")

        if plan.neck is not None:
            out.requested.append("neck")
            if self._idle_mode == "still":
                out.blocked["neck"] = "standing_still"
            elif not self._neck_params:
                out.blocked["neck"] = "neck_unsupported"
            else:
                segment = plan.neck
                target = tuple(component * segment.power for component in HEAD_AXES[segment.direction])
                self._set_timed_joint("neck", target, segment.duration_ms)
                out.dispatched.append("neck")
                out.details.append(f"neck={segment.direction}:{segment.power:g}:{segment.duration_ms}")

    def _apply_expression(self, plan: ActionPlan, out: _Dispatch) -> None:
        if plan.emotion != "unchanged":
            out.record("emotion", self._set_emotion(plan.emotion), f"emotion={plan.emotion}")
        if plan.thinking != "unchanged":
            out.record("thinking", self.set_thinking(plan.thinking == "on"), f"thinking={plan.thinking}")
        if plan.gesture != "none":
            out.record("gesture", self._presets.gesture(plan.gesture), f"gesture={plan.gesture}")

    def _apply_direction(self, plan: ActionPlan, out: _Dispatch) -> None:
        if plan.move != "none" and self._safety.allow_move:
            out.requested.append("move")
            stance_end = self._settle_stance_for_move()
            now = time.monotonic()
            ready = max(now, self._pose_deadline_on_wall(stance_end, now))
            self._walk.start(plan.move, plan.power, ready + plan.ms / 1000,
                             starts_at=ready, after_pose=stance_end, cm=plan.move_cm)
            out.dispatched.append("move")
            out.details.append(f"move={plan.move}:{plan.move_cm}cm" if plan.move_cm else
                           f"move={plan.move}:{plan.power:g}:{plan.ms}")
        if plan.head != "none":
            out.requested.append("view")
            self.cancel_view_path()
            self._turn_result = ""
            now = time.monotonic()
            if plan.head_degrees:
                # An old timed pulse must not keep steering when the new aim
                # cannot start, e.g. after losing AngularY.
                self._look.stop()
                self._look.vertical = 0.
                if self._avatar.head_horizontal_param or not self._avatar.angular_y_scale:
                    out.blocked["view"] = "angle_turn_unavailable"
                elif self.feedback.value("AngularY", now) is None:
                    out.blocked["view"] = "missing_live_angular_velocity"
                elif (plan.head_power <= 0 or plan.head_ms <= 0
                      or (self._avatar.turn_max_dps and plan.head_power <= self._avatar.turn_deadzone)):
                    out.blocked["view"] = "turn_disabled"
                else:
                    self._look.until = now + plan.head_ms / 1000
                    self._turn = AngleTurn(
                        HEAD_AXES[plan.head][0] * plan.head_degrees, now, self._look.until,
                        plan.head_power, self._avatar.look_horizontal_min_power,
                        brake_trim=self._turn_brake_trim,
                        deadzone=self._avatar.turn_deadzone, max_dps=self._avatar.turn_max_dps,
                    )
                    out.dispatched.append("view")
                    out.details.append(f"head={plan.head}:{plan.head_degrees}deg")
            else:
                horizontal_power = self._look.start(
                    ViewSegment(plan.head, plan.head_power, plan.head_ms), now + plan.head_ms / 1000,
                )
                out.dispatched.append("view")
                out.details.append(f"head={plan.head}:{plan.head_power:g}:{plan.head_ms}")
                if horizontal_power != HEAD_AXES[plan.head][0] * plan.head_power:
                    out.details.append(f"view_axis={horizontal_power:g}")
        if plan.torso != "none":
            out.requested.append("torso")
            if not self._avatar.capabilities.get("torso"):
                out.blocked["torso"] = "torso_unsupported"
            elif "torso" not in self._coordinated_params:
                out.blocked["torso"] = "missing_torso_parameter"
            else:
                target = tuple(value * plan.torso_power for value in TORSO_AXES[plan.torso])
                self._set_timed_joint("torso", target, plan.torso_ms)
                out.dispatched.append("torso")
                out.details.append(f"torso={plan.torso}:{plan.torso_power:g}:{plan.torso_ms}")

    def _apply_preset_poses(self, plan: ActionPlan, out: _Dispatch) -> None:
        for channel, side, pose, duration, capability in (
            ("hand", plan.hand_side, plan.hand_pose, plan.hand_ms, "fingers"),
            ("arm", plan.arm_side, plan.arm_pose, plan.arm_ms, "arms"),
        ):
            if not pose:
                continue
            sides = ("left", "right") if side == "both" else (side,)
            continuous = (
                any(f"{s}_fingers" in self._avatar.body_axes for s in sides)
                if channel == "hand" else any(self._arm_params.get(s) for s in sides)
            )
            if continuous:
                outcome = False, f"{channel}_uses_continuous_axes"
            elif side == "none":
                continue
            elif not self._avatar.capabilities.get(capability, False):
                outcome = False, f"{capability}_unsupported"
            else:
                outcome = self._presets.pose(channel, side, pose, duration)
            out.record(channel, outcome, f"{channel}={side}:{pose}")

    def _apply_joint_paths(self, plan: ActionPlan, out: _Dispatch, walking: bool) -> None:
        sample = None
        direct: dict[str, JointPath] = {}
        notify_after_release = False
        for side, frames in (plan.arm_paths | plan.body_paths).items():
            if self._idle_mode == "still" and all(all(value == 0 for value in frame.pose) for frame in frames):
                continue
            is_arm = side in self._arm_params
            channel = f"{side}_arm" if is_arm else side
            params = self._pose_path_params.get(side, ())
            out.requested.append(channel)
            if self._idle_mode == "still":
                out.blocked[channel] = "standing_still"
            elif walking and channel in STANCE_CHANNELS:
                out.blocked[channel] = "locomotion_controls_legs"
            elif not params:
                out.blocked[channel] = "missing_arm_axes" if is_arm else "missing_body_axes"
            elif any(len(frame.pose) > len(params) for frame in frames):
                out.blocked[channel] = "missing_arm_reach_axis" if is_arm else "invalid_pose_path"
            else:
                if side == self._idle_arm_side:
                    self._idle_arm_side = ""
                self._arm_hold_activities.pop(side, None)
                if sample is None:
                    sample = self._pose_sample()
                notify_during_hold = is_arm and plan.activity and frames[-1].hold
                if notify_during_hold:
                    self._arm_hold_activities[side] = plan.activity
                elif frames[-1].duration_ms is not None and not frames[-1].release:
                    notify_after_release = True
                frames, direct[side] = sample.joint_path(side, frames, return_to_neutral=True)
                out.dispatched.append(channel)
                targets = "/".join(
                    ("hold" if frame.duration_ms is None else f"hold:{frame.duration_ms}") if frame.hold else
                    ":".join([str(frame.duration_ms), *(f"{value:g}" for value in frame.pose)])
                    for frame in frames
                )
                out.details.append(f"{channel}={targets}")
        if direct:
            started = self._pose_time(time.monotonic())
            for side, path in direct.items():
                self._install_pose_path(side, started, path)

        if plan.contact:
            out.requested.append("contact")
            occupied = {side for side in self._arm_params if f"{side}_arm" in out.dispatched}
            if "pose_path" in out.dispatched:
                occupied.update(side for side in self._arm_params
                                if any(f"{side}_arm" in stage.targets for stage in plan.pose_path))
            if "arm" in out.dispatched:
                occupied.update(self._arm_params if plan.arm_side == "both" else (plan.arm_side,))
            failure = self._set_contact(plan.contact, occupied)
            if failure:
                out.blocked["contact"] = failure
            else:
                out.dispatched.append("contact")
                out.details.append(f"contact={plan.contact}")

        directed_motion = any(channel in out.dispatched for channel in ("move", "view", "neck", "torso"))
        if directed_motion or direct:
            if directed_motion or notify_after_release:
                self._motion_activity = plan.activity
            elif "pose_path" not in out.dispatched:
                self._motion_activity = ""
            if not self._motion_activity and (
                ("move" in out.dispatched and plan.move != "none")
                or ("view" in out.dispatched and plan.head != "center")
                or ("torso" in out.dispatched and plan.torso != "neutral")
            ):
                self._motion_activity = "刚执行的输入：" + "；".join(out.details)
            self._start_motion()

    def _finish_dispatch(self, out: _Dispatch) -> DispatchReceipt:
        out.requested.extend(
            name for name in out.blocked if name not in out.requested
        )
        receipt = DispatchReceipt(
            requested=tuple(out.requested),
            dispatched=tuple(out.dispatched),
            blocked=tuple(sorted(out.blocked.items())),
            confirmed=(),
            details=tuple(out.predictions + out.details),
        )
        if receipt.details or out.blocked:
            handled = "；".join(receipt.details) or "无"
            blocked_text = (
                "；".join(f"{key}={reason}" for key, reason in sorted(out.blocked.items()))
                or "无"
            )
            if receipt.details:
                self._last_action_summary = "；".join(out.details)
            self._last_blocked_summary = blocked_text if out.blocked else ""
            self._log(
                f"[action] requested={','.join(out.requested) or 'none'} "
                f"dispatched={','.join(out.dispatched) or 'none'} "
                f"details={handled} blocked={blocked_text} confirmed=none"
            )
        return receipt

    def note_avatar_sample(self, readings: dict[str, float], *, observed_at: float) -> None:
        self.feedback.record_sample(readings, observed_at, self._turn)

    def note_avatar_parameter(self, name: str, value: object, *, observed_at: float | None = None) -> float | None:
        now = time.monotonic() if observed_at is None else observed_at
        return self.feedback.record(name, value, now, self._turn)

    def clear_avatar_readback(self) -> None:
        self._pending_palms = None
        self._palm_hold = None
        self._palm_result = ""
        self._end_turn(time.monotonic(), "清空游戏回读")
        self._turn_brake_trim = 0.
        self._turn_result = ""
        self.feedback.clear()
        self._support_lost_since = None
        self._stance_result = self._walk.result = ""

    @property
    def tracking_turn(self) -> bool:
        return self._turn is not None

    @property
    def tracking_motion(self) -> bool:
        return bool(self._palm_hold or self._contact or self._locomotion_active() or "foot_lift" in self._pose_paths)

    def _set_contact(self, request: str, occupied: set[str]) -> str:
        if request == "off":
            self._release_contact()
            return ""
        if self._idle_mode == "still":
            return "standing_still"
        raw_names, separator, raw_ms = request.partition(":")
        names = raw_names.split("+")
        targets = self._avatar.contact_targets
        if any(name not in targets for name in names):
            return "unknown_contact_target"
        sides = {targets[name].side for name in names}
        if len(sides) != len(names):
            return "overlapping_contact_targets"
        if sides & occupied:
            return "overlaps_arm_path"
        hold_s = None
        if separator:
            if not re.fullmatch(r"[0-9]{1,5}", raw_ms) or not 100 <= int(raw_ms) <= MAX_POSE_HOLD_MS:
                return "invalid_contact_duration"
            hold_s = int(raw_ms) / 1000
        previous = self._contact.hands if self._contact else {}
        if (self._contact and self._contact.hold_s == hold_s
                and set(names) == {name for name, _ in previous.values()}):
            return ""
        self._contact = None
        self._contact_result = ""
        self.release_pose_paths(previous.keys() - sides)
        now = time.monotonic()
        pose_now = self._pose_time(now)
        hands = {}
        for name in names:
            target = targets[name]
            side = target.side
            control = previous.get(side)
            if control and control[0] == name:
                hands[side] = control
                continue
            sampled = self._incoming_pose_speed(side, pose_now)
            self._pose_velocity.pop(side, None)
            velocity = ()
            if sampled:
                # Trajectories use milliseconds while the contact spring uses seconds.
                velocity = tuple(value * 1000 for value in sampled[1])
            hands[side] = name, ContactControl(target, self._pose_start(side), now, velocity)
            self._pose_paths.pop(side, None)
            self._held_poses.pop(side, None)
            self._arm_hold_activities.pop(side, None)
            if self._idle_arm_side == side:
                self._idle_arm_side = ""
        self._contact = ContactAction(hands, hold_s, now + 8 + (hold_s or 0))
        self._start_motion()
        return ""

    def _release_contact(self, *, except_side: str = "") -> None:
        contact, self._contact = self._contact, None
        if contact:
            self.release_pose_paths(contact.hands.keys() - {except_side})

    def _drop_contact(self, side: str) -> None:
        if self._contact and side in self._contact.hands:
            self._release_contact(except_side=side)

    def body_sense_text(self, now: float | None = None, *, detailed: bool = False) -> str:
        now = time.monotonic() if now is None else now
        return self.feedback.sense_text(
            self._sent_joints, now, walking=self._locomotion_active(now), detailed=detailed,
        )

    def body_state_text(self, *, include_history: bool = True) -> str:
        """Report commands and any fresh parameter readback."""
        now = time.monotonic()
        pose_now = self._pose_time(now)
        lines = [
            "【当前身体状态】",
            "发送值来自本地控制器。Avatar 参数回读表示游戏收到了控制值。"
            "实际姿势或脚底贴地需要画面、玩家观察或对应区域的传感器证据。",
        ]
        if sense := self.body_sense_text(now, detailed=True):
            lines.append(sense)
        if self._arm_model:
            if hold := self._palm_hold:
                phase = "接近中" if pose_now < hold.arrival else "保持中"
                estimate = hold.estimate(self._arm_model)
                lines.append(f"{hold.goal.label}，控制器{phase}。{estimate}")
            elif include_history and self._palm_result:
                lines.append(self._palm_result)
        lines.extend(self.feedback.finger_state(self._sent_joints, now))
        lines.extend(self._stance_state(now, include_history=include_history))
        lines.append(self.motion_mode_text())
        contact_sensors = set()
        if self._contact:
            for name, control in self._contact.hands.values():
                label = self._avatar.body_sensors[control.target.sensor]
                lines.append(f"手部接触目标 {name}（{label}）：{control.describe()}。")
                contact_sensors.add(control.target.sensor)
            if self._contact.hold_s is not None:
                since = self._contact.reached_at
                if since is None:
                    lines.append("等待所有指定手部到位，尚未开始保持计时。")
                else:
                    remaining = max(0.0, self._contact.hold_s - (now - since))
                    lines.append(f"所有指定手部均已进入目标范围，保持还剩约 {remaining:.1f} 秒。")
        elif include_history and self._contact_result:
            lines.append(self._contact_result)
        if self._balance_mode:
            balance = self._balance.goal
            if not self.autonomous_motion_enabled:
                lines.append("本地站姿协同暂停。")
            elif balance.enabled:
                lines.append(f"本地站姿协同：重心偏好 {balance.bias:.2f}，活动幅度 {balance.sway:.2f}。")
            else:
                lines.append("本地站姿协同：关闭。")
        if self._idle_gaze and self._idle_mode == "active":
            lines.append("自然眼动已启用，明确的眼球指令优先。")
        if self._motion_activity:
            lines.append(f"当前身体活动：{self._motion_activity}。")
        if self._pose_handoff and self._owns_pose_handoff(self._pose_handoff):
            remaining = max(0, round(pose_delta_ms(self._pose_handoff.end, pose_now)))
            next_step = "下一段已排好" if self._pose_handoff.following else (
                "正在执行本段" if remaining else "正在收势"
            )
            label = self._pose_handoff.activity or "自主动作"
            lines.append(f"当前身体活动：{label}，{next_step}，约 {remaining}ms 到衔接点。")
        lines.extend(self._view_state(now, include_history=include_history))
        lines.extend(self._joint_state(now, pose_now))
        lines.extend(self.feedback.sensor_state(now, contact_sensors))
        if include_history and self._last_action_summary:
            lines.append(f"最近受理的控制指令：{self._last_action_summary}")
        if include_history and self._last_blocked_summary:
            lines.append(f"最近被拦截：{self._last_blocked_summary}")
        lines.append(
            f"情绪：{self._current_emotion or '本次运行尚未由你改变'}"
        )
        if self._avatar.thinking_param:
            thinking = (
                "未记录"
                if self._current_thinking is None
                else ("on" if self._current_thinking else "off")
            )
            lines.append(f"思考标记：{thinking}")

        lines.extend(self._temporary_control_state(now))
        return "\n".join(lines)

    def _stance_state(self, now: float, *, include_history: bool) -> list[str]:
        lines = self.feedback.ground_state(now)
        if goal := self._walk.goal:
            lines.append(f"移动目标 {goal.metres * 100:g} 厘米，按速度估计已移 {goal.distance * 100:.0f} 厘米。")
        elif include_history and self._walk.result:
            lines.append(self._walk.result)
        if include_history and self._stance_result:
            lines.append(self._stance_result)
        lines.extend(self.feedback.stance_state(now))
        return lines

    def _view_state(self, now: float, *, include_history: bool) -> list[str]:
        lines: list[str] = []
        if self._gaze_direction:
            lines.append(f"眼球输入：{self._gaze_direction}。")
        if self._turn:
            lines.append(self._turn.describe())
        elif include_history and self._turn_result:
            lines.append("上次按角度转向。" + self._turn_result)
        if not self._avatar.head_horizontal_param and self._avatar.angular_y_scale:
            if self.feedback.value("AngularY", now) is not None:
                lines.append("转速回读可用，可按度数请求相对转身，无法测量绝对朝向。")
            else:
                lines.append("当前没有游戏朝向回读，转速也不可用，无法按度数控制转身。")
        if not self._avatar.head_horizontal_param and self._avatar.look_horizontal_min_power > 0:
            minimum = min(self._avatar.look_horizontal_min_power, self._safety.head_max_power)
            lines.append(
                "桌面水平转向会带动整个角色转身。当前配置设有实测用的校准下限，过小的输入可能不动。"
                f"本地会将非零水平目标的幅度至少抬到 {minimum:g}。"
            )
        if self._view_path and self._view_index:
            segment = self._view_path[self._view_index - 1]
            remaining = max(0, round((self._view_deadline - now) * 1000))
            activity = "动作序列" if self._motion_path_active else "转向计划"
            if self._view_purpose:
                activity += f"「{self._view_purpose}」"
            lines.append(
                f"{activity}，"
                f"第 {self._view_index}/{len(self._view_path)} 段 "
                f"{segment.channel}:{segment.direction}，本段还剩约 {remaining}ms，"
                f"水平轴目标 {self._look.target_yaw:g}。"
            )
            pending = self._view_path[self._view_index:]
            if pending:
                steps = " → ".join(f"{step.channel}:{step.direction}" for step in pending)
                lines.append(f"尚待执行：{steps}。回答动作进度时，这些步骤只能作为接下来的打算。")
            tail = self._view_path[-1]
            total_remaining = max(0, round((self._view_ends_at() - now) * 1000))
            lines.append(
                f"当前计划以 {tail.channel}:{tail.direction} 收尾，距结束约 {total_remaining}ms。"
                f"续接字段为 {'motion_path' if self._motion_path_active else 'view_path'}。"
            )
        elif self._view_path:
            lines.append("起步前正在把腿和骨盆平滑交还给走路控制。")
        elif include_history and self._last_view_activity is not None:
            purpose, finished_at = self._last_view_activity
            elapsed = max(0, round(now - finished_at))
            lines.append(f"上段活动「{purpose}」已收尾，距今约 {elapsed} 秒。")
        return lines

    def _joint_state(self, now: float, pose_now: float) -> list[str]:
        lines: list[str] = []
        for side in self._pose_path_params:
            channel = f"{side}_arm" if side in self._arm_params else side
            path = self._pose_paths.get(side)
            held_since = self._held_poses.get(side)
            # The neck trim and OSC rounding only apply at publication.
            pose = self._pose_values.get(side, ())
            sent = self._sent_joints.get(side, ())
            lines.extend(self.feedback.joint_state(
                side, sent, now, active=path is not None or held_since is not None or any(pose),
            ))
            if held_since is not None:
                elapsed = max(0, round(pose_now - held_since))
                lines.append(f"{channel} 正在跨回合保持目标，约 {elapsed} 秒前下达，可继续调整或主动释放。")
            elif path is not None:
                remaining = max(0, round(pose_delta_ms(path.end, pose_now)))
                end = "到达并保持目标" if path.frames[-1].duration_ms is None else "结束"
                lines.append(f"{channel} 轨迹正在执行，约 {remaining}ms 后{end}。")
                if self.can_continue_arm(side, path.started, now=now):
                    lines.append(f"{channel} 正在保持姿势，可以从当前发送值续接，也可以释放。")
        return lines

    def _temporary_control_state(self, now: float) -> list[str]:
        lines = self._presets.describe(now)
        transient = bool(lines or self._turn or self._view_path or self._pose_paths or self._held_poses or self._gaze_direction)
        walk = self._walk
        if walk.active(now):
            deadline = walk.deadline(now - self._pose_time(now))
            if now < deadline and not (walk.goal and walk.goal.stopping is not None):
                remaining = int((deadline - now) * 1000)
                lines.append(f"移动：{walk.direction}，约 {remaining}ms 后释放输入")
            else:
                lines.append("移动：正在释放输入")
            transient = True
        if self._turn is None and self._look.active(now):
            if now < self._look.until:
                remaining = max(0, int((self._look.until - now) * 1000))
                lines.append(f"朝向与镜头输入：{self._look.direction}，约 {remaining}ms 后释放输入")
            else:
                lines.append("朝向与镜头输入：正在释放输入")
            transient = True
        if not transient:
            lines.append("临时动作：无")
        return lines

    def _leave_scene(self) -> None:
        self.clear_avatar_readback()
        self.cancel_view_path()
        self.release_gaze()
        self.clear_motion_activity()
        self._contact_result = ""
        self._last_action_summary = ""
        self._last_blocked_summary = ""

    def note_world_change(self) -> None:
        """Stop old inputs, keeping the current avatar's pose for a smooth return."""
        self._leave_scene()
        self.release_local_poses()

    def _discard_avatar(self) -> None:
        """Drop joint ownership, clocks and in-flight work without starting a return."""
        self._leave_scene()
        self._pose_handoff = None
        if self._motion_task and not self._motion_task.done():
            self._motion_task.cancel()
        self._motion_task = None
        self._contact = None
        self._walk.stop(immediate=True)
        self._pose_paths.clear()
        self._last_pose_tick = None
        self._last_pose_gap = 0.0
        self._pose_time_offset = 0.0
        self._pose_velocity.clear()
        self._held_poses.clear()
        self._arm_hold_activities.clear()
        self._pose_values.clear()
        self._standing_pose.clear()
        self._idle_arm_side = ""
        self._current_emotion = ""
        self._current_thinking = None
        self._look.stop(immediate=True)
        self._sent_joints.clear()

    def note_avatar_change(self) -> None:
        """The previous avatar's defaults must not be sent to the new one."""
        self._discard_avatar()
        self._presets.clear(restore=False)
        self._balance = PostureController()
        self._balance.goal = self._default_balance
        self._publish_motion(force=True)
        if self._balance_mode:
            self._start_motion()

    # ------------------------------------------------------------------ 内部
    def _set_emotion(self, emotion: str) -> tuple[bool, str]:
        params = self._avatar.emotion_params
        if not params:
            return False, "missing_emotion_parameters"
        if emotion not in params:
            return False, "unknown_emotion"
        for key, param in params.items():
            self._osc.set_param(param, key == emotion)
        self._current_emotion = emotion
        return True, ""

    def start_idle_gaze(self, focus: Callable[[], str]) -> None:
        if self._avatar.capabilities.get("gaze") and self._idle_gaze is None:
            self._idle_gaze = IdleGaze(self._send_gaze, focus)
            self._resume_idle_gaze()

    def start_posture_control(self) -> None:
        if self._balance_channels:
            self._balance_mode = True
            self._default_balance = BalanceGoal(sway=0.55)
            self._balance.goal = self._default_balance
            self._start_motion()

    def start_idle_arms(self, focus: Callable[[], str]) -> None:
        if any(self._arm_params.values()):
            self._arm_focus = focus
            self._schedule_idle_arm()

    def _schedule_idle_arm(self, delay: float | None = None) -> None:
        if self._arm_idle_timer:
            self._arm_idle_timer.cancel()
            self._arm_idle_timer = None
        if self._arm_focus and self._idle_mode == "active":
            if delay is None:
                delay = random.uniform(3.5, 7.5) if self._arm_focus() == "listen" else random.uniform(2.4, 5.5)
            self._arm_idle_timer = asyncio.get_running_loop().call_later(delay, self._idle_arm)

    def _idle_arm(self) -> None:
        if not self._arm_focus or self._idle_mode != "active":
            return
        if self._pose_paths or self._view_path or self._motion_active():
            self._schedule_idle_arm()
            return
        contact_hands = self._contact.hands.keys() if self._contact else ()
        available = [side for side, params in self._arm_params.items()
                     if params and side not in self._held_poses and side not in contact_hands]
        if not available:
            self._schedule_idle_arm()
            return
        side = self._idle_arm_side if self._idle_arm_side in available else random.choice(available)
        start = self._pose_values.get(side, NEUTRAL_ARM)
        listening = self._arm_focus() == "listen"
        choice = random.random()
        scale = 0.55 if listening else 1.0
        duration = random.randint(1500, 2600) if listening else random.randint(1300, 2400)
        if any(start) and choice < 0.35:
            frames = (PoseKeyframe(duration, NEUTRAL_ARM),)
        elif choice < 0.63:
            pose = (
                max(start[0], 0.035 * scale), max(start[1], 0.13 * scale),
                random.choice((-1, 1)) * random.uniform(0.10, 0.28) * scale,
            ) + start[3:]
            frames = (PoseKeyframe(duration, pose),)
        elif listening or choice < 0.90:
            pose = (random.uniform(0.05, 0.11) * scale, random.uniform(0.22, 0.36) * scale, start[2] * 0.5)
            frames = (PoseKeyframe(duration, pose),)
        else:
            pose = (random.uniform(0.14, 0.25), random.uniform(0.30, 0.46), random.uniform(-0.22, 0.22))
            if len(self._arm_params[side]) >= 4:
                pose += (random.uniform(0.08, 0.22),)
            rest = (0.05, 0.16, pose[2] * 0.4)
            frames = (PoseKeyframe(duration, pose), PoseKeyframe(random.randint(650, 1350), rest))
        self._idle_arm_side = side
        self._set_pose_path(side, frames)
        self._start_motion()
        pause = random.uniform(0.8, 2.2) if listening else random.uniform(0.3, 1.25)
        self._schedule_idle_arm(sum(frame.duration_ms or 0 for frame in frames) / 1000 + pause)

    def _resume_idle_gaze(self) -> None:
        if self._idle_gaze and self._idle_mode == "active" and not self._gaze_direction:
            self._idle_gaze.resume()

    def _send_gaze(self, pitch: float, yaw: float) -> None:
        self._osc.send("/tracking/eye/CenterPitchYaw", pitch, yaw)

    def _set_gaze(self, segment: ViewSegment, *, from_path: bool) -> None:
        if self._idle_gaze:
            self._idle_gaze.pause(center=False)
        if self._gaze_release:
            self._gaze_release.cancel()
            self._gaze_release = None
        horizontal, vertical = HEAD_AXES[segment.direction]
        # VRChat expects degrees, positive down (pitch) and right (yaw).
        pitch = -15.0 * vertical * segment.power
        yaw = 20.0 * horizontal * segment.power
        self._send_gaze(pitch, yaw)
        self._gaze_direction = segment.direction
        self._gaze_from_path = from_path
        if not from_path:
            self._gaze_release = asyncio.get_running_loop().call_later(
                segment.duration_ms / 1000, self.release_gaze,
            )

    def release_gaze(self) -> None:
        if self._gaze_release:
            self._gaze_release.cancel()
            self._gaze_release = None
        if self._idle_gaze:
            self._idle_gaze.pause()
        if self._gaze_direction and self._gaze_direction != "center":
            self._send_gaze(0.0, 0.0)
        self._gaze_direction = ""
        self._gaze_from_path = False
        self._resume_idle_gaze()

    def release_local_poses(self) -> None:
        # Timed movement and look inputs can outlive a world without a path.
        self._walk.stop(immediate=True)
        self._look.stop(immediate=True)
        self._publish_motion()
        self._pose_handoff = None
        self._balance.goal = self._default_balance
        self._presets.clear(restore=True)
        self.release_pose_paths()

    def cancel_view_path(self) -> None:
        self._end_turn(time.monotonic(), "收到新指令或停止")
        if self._gaze_from_path:
            self.release_gaze()
        self._last_view_activity = None
        if self._view_path:
            self._view_path = ()
            self._look.start(ViewSegment("center", 0, 0), time.monotonic())
        if self._motion_path_active:
            self._motion_path_active = False
            self._walk.stop()

    def _begin_path(self, path: tuple[ViewSegment, ...], purpose: str, *, mixed: bool) -> None:
        if self._walk.goal is not None:
            self._walk.stop()
        self.cancel_view_path()
        self._motion_activity = ""
        self._view_generation += 1
        self._view_requested = False
        self._view_renewals = 0
        self._view_path = path
        self._motion_path_active = mixed
        self._view_index = 0
        self._view_deadline = time.monotonic()
        self._view_purpose = purpose
        self._locomotion_ready_at = self._settle_stance_for_move() if any(step.channel == "move" for step in path) else 0.0
        self._advance_view_path(self._view_deadline)
        self._start_motion()

    def _view_ends_at(self) -> float:
        return self._view_deadline + sum(
            segment.duration_ms for segment in self._view_path[self._view_index:]
        ) / 1000

    def _occupied_joints(self) -> set[str]:
        occupied = self._pose_paths.keys() | self._held_poses.keys()
        if self._contact:
            occupied.update(self._contact.hands)
        occupied.update(self._presets.occupied())
        return {key + "_arm" if key in self._arm_params else key for key in occupied}

    def speech_gesture_conflicts(self, targets: set[str]) -> bool:
        """A delayed gesture may use free joints, but must not take over a live pose."""
        if not targets - {"gaze"}:
            return False
        # Taking body control cancels these handoffs even on unrelated joints.
        if self._pending_palms or self._pose_handoff:
            return True
        return bool(targets & self._occupied_joints() or ("gesture" in targets and self._presets.gesturing))

    def free_gesture_joints(self) -> set[str]:
        """An optional gesture must leave stance, holds and movement handoffs intact."""
        if (not self.autonomous_motion_enabled or self._pending_palms or self._pose_handoff
                or self._palm_hold or self._presets.gesturing):
            return set()
        return self._coordinated_params.keys() - STANCE_CHANNELS - self._occupied_joints()

    def can_accompany_speech(self, stages: tuple[PoseStage, ...]) -> bool:
        free = self.free_gesture_joints()
        return (bool(stages) and not self.pose_path_problem(stages)
                and all(stage.duration_ms is not None and stage.targets.keys() <= free for stage in stages))

    def dialogue_motion_text(self) -> str:
        """Give a short reply enough context to leave occupied joints alone."""
        lines = [self.motion_mode_text(), self.body_sense_text()]
        if occupied := self._occupied_joints():
            lines.append("正在运动或保持姿势的关节：" + "、".join(sorted(occupied)) + "。")
        if self.finite_motion_active:
            lines.append("身体还在执行动作，可以同时说话。")
        return "".join(lines)

    def motion_mode_text(self) -> str:
        if self._idle_mode == "still":
            status = "站定开关：开启。恢复自主活动用 idle=active。继续暂停自主活动但要做指定动作时用 idle=free 加动作。"
        else:
            status = "站定开关：关闭，方向输入由你选择。"
            if self._idle_mode == "free":
                status += "自主活动暂停，仍接受指定动作。恢复自主活动用 idle=active。"
        return f"活动模式：{self._idle_mode}。{status}"

    @property
    def autonomous_motion_enabled(self) -> bool:
        return self._idle_mode == "active"

    @property
    def _planting(self) -> bool:
        return bool(self._standing_support and self._balance_mode and self.autonomous_motion_enabled
                    and self._balance.goal.enabled)

    def has_balance_goal(self, goal: BalanceGoal) -> bool:
        return self._balance_mode and self._balance.goal == goal

    def set_listening(
        self, listening: bool, *, preparing: bool = False, voice_level: float = 0.,
        voice_side: int = 0, busy: bool = False,
    ) -> None:
        self._listening = listening
        side = voice_side if listening else 0
        if side != self._heard_side:
            self._heard_side = self._orient_side = side
        if busy or not self.autonomous_motion_enabled or not self._balance.goal.enabled:
            self._orient_side = 0
        self._preparing = preparing
        self._voice_level = voice_level

    def _pose_time(self, wall: float) -> float:
        if self._pose_paths and self._last_pose_tick is not None:
            # A prediction must not run past the pose that a late tick can still reach.
            wall = min(wall, self._last_pose_tick + self._tick_s)
        return wall - self._pose_time_offset

    def _sample_pose_time(self, wall: float) -> float:
        now = wall - self._pose_time_offset
        last = self._last_pose_tick
        gap = wall - last if last is not None else 0.0
        if self._pose_paths and gap > 2 * self._tick_s:
            # Taper from two ticks to one over the third missed interval.
            # A slower recent cadence still allows up to two ticks of progress.
            window = max(3 * self._tick_s, min(3 * self._last_pose_gap, MIN_POSE_MS / 1000))
            extra = min(self._tick_s, max(0., window - gap))
            now = self._pose_time(wall) + extra
        self._pose_time_offset = wall - now
        self._last_pose_tick = wall
        self._last_pose_gap = gap
        return now

    def _pose_deadline_on_wall(self, deadline: float, wall: float) -> float:
        return deadline + (wall - self._pose_time(wall)) if deadline else 0.0

    def motion_horizon(self) -> float:
        """End of the last scheduled movement, including time-limited pose holds."""
        now = time.monotonic()
        ends = [self._pose_deadline_on_wall(path.end, now) for path in self._pose_paths.values()]
        if self._view_path:
            view_delay = max(0.0, self._pose_deadline_on_wall(self._locomotion_ready_at, now) - self._view_deadline)
            ends.append(self._view_ends_at() + view_delay)
        if self._gaze_release is not None:
            ends.append(self._gaze_release.when())
        if self._contact and self._contact.hold_s is not None:
            ends.append(self._contact.until)
        # A cancelled input may still be ramping down after its nominal end.
        return max(self._presets.horizon, self._walk.deadline(now - self._pose_time(now)),
                   self._look.until, now if self._motion_active(now) else 0., *ends)

    @property
    def finite_motion_active(self) -> bool:
        """Include the release ramp, without waiting on standing balance or held poses."""
        return bool(self._view_path or self._pose_paths or self._presets.active or self._gaze_release
                    or (self._contact and self._contact.hold_s is not None)
                    or self._motion_active())

    def can_continue_view(self, generation: int) -> bool:
        return (
            self._idle_mode == "active"
            and bool(self._view_path)
            and self._view_requested
            and generation == self._view_generation
            and time.monotonic() < self._view_ends_at()
        )

    def pending_continuation(self) -> int | None:
        return self._view_generation if self.can_continue_view(self._view_generation) else None

    def finish_continuation(self, generation: int) -> None:
        if self.can_continue_view(generation):
            self._view_requested = False
            self._view_renewals = MAX_PATH_RENEWALS

    def _owns_pose_handoff(self, handoff: PoseHandoff) -> bool:
        return self.autonomous_motion_enabled and all(
            channel in self._pose_paths and self._pose_paths[channel].started == handoff.started
            for channel in handoff.channels
        )

    def cancel_pose_continuation(self) -> None:
        self._pending_palms = None
        self._pose_handoff = None

    def can_continue_pose(self, started: float) -> bool:
        handoff = self._pose_handoff
        return bool(handoff and handoff.started == started and handoff.offered and not handoff.following
                    and pose_delta_ms(handoff.release_end, self._pose_time(time.monotonic())) > 0
                    and self._owns_pose_handoff(handoff))

    def queue_pose_continuation(self, started: float, stages: tuple[PoseStage, ...], *, release: bool = False) -> str:
        if not self.can_continue_pose(started):
            return "pose_continuation_expired"
        problem = self.pose_path_problem(stages, self._locomotion_active())
        if not problem:
            assert self._pose_handoff is not None
            self._pose_handoff.following = stages
            self._pose_handoff.queued_at = self._pose_time(time.monotonic())
            self._pose_handoff.release_after = release
        return problem

    def _advance_pose_handoff(self, now: float) -> None:
        handoff = self._pose_handoff
        if handoff is None:
            return
        if not self._owns_pose_handoff(handoff):
            self._pose_handoff = None
            return
        remaining = pose_delta_ms(handoff.end, now)
        expired = pose_delta_ms(handoff.release_end, now) <= 0
        if remaining <= 0 and handoff.following:
            self._pose_handoff = None
            late = pose_delta_ms(handoff.queued_at, handoff.end) >= 0
            if ((not late or not expired)
                    and not self.pose_path_problem(handoff.following, self._locomotion_active())):
                # Early decisions inherit the endpoint. Late ones join the return in progress.
                at = now if late else min(now, handoff.end)
                self._advance_pose_paths(at, channels=handoff.channels)
                self._start_coordinated_pose(
                    handoff.following, handoff.activity, True, release=handoff.release_after,
                    previous_return=handoff.return_pose,
                )
        elif expired:
            self._pose_handoff = None
        elif (self._on_pose_continue and not handoff.offered
              and 0 < remaining <= min(3000, pose_delta_ms(handoff.end, handoff.started) * .65)):
            handoff.offered = True
            self._on_pose_continue(handoff.started, handoff.activity)

    def _advance_view_path(self, now: float) -> None:
        if not self._view_path or now < self._view_deadline:
            return
        while self._view_index < len(self._view_path):
            segment = self._view_path[self._view_index]
            if segment.channel == "move":
                ready = self._pose_deadline_on_wall(self._locomotion_ready_at, now)
                self._view_deadline = max(self._view_deadline, ready)
                if now < ready:
                    return
                self._locomotion_ready_at = 0.0
            self._view_index += 1
            self._view_deadline += segment.duration_ms / 1000
            if now < self._view_deadline:
                if self._motion_path_active:
                    self._apply_motion_segment(segment)
                    return
                horizontal = self._look.start(segment, self._view_deadline)
                self._log(
                    f"[action] view_path segment={self._view_index}/{len(self._view_path)} "
                    f"direction={segment.direction} horizontal={horizontal:g} duration_ms={segment.duration_ms}"
                )
                return
        label = "动作序列" if self._motion_path_active else "转向计划"
        self.cancel_view_path()
        self._last_view_activity = (self._view_purpose or label, now)
        self._last_action_summary = f"{label}结束，已开始释放输入，实际位移和朝向未确认"
        self._log("[action] view_path finished")

    def _apply_motion_segment(self, segment: ViewSegment) -> None:
        if self._gaze_from_path and segment.channel != "gaze":
            self.release_gaze()
        if segment.channel != "head":
            self._look.stop()
        if segment.channel == "move":
            self._walk.start(segment.direction, segment.power, self._view_deadline)
        else:
            self._walk.stop()
            if segment.channel == "gaze":
                self._set_gaze(segment, from_path=True)
            else:
                self._look.start(segment, self._view_deadline)

    def _advance_motion(self, now: float, *, elapsed: float | None = None) -> None:
        step = self._tick_s / self._ramp_s
        turn_elapsed = self._tick_s if elapsed is None else min(elapsed, 1.5 * self._tick_s)
        ramp = min(self._ramp_s, max(self._tick_s, DESKTOP_TURN_RAMP_S))
        turn_step = turn_elapsed / ramp
        if self._turn:
            self._look.target_yaw = self._turn.drive(now, self._look.horizontal, ramp, self._tick_s)
            if self._turn.result:
                self._turn_brake_trim = self._turn.brake_trim
                self._end_turn(now)
        if self._walk.active(now):
            result = self._walk.advance(now, now - self._pose_time(now), step, self.feedback.value)
            if result:
                self._log(f"[身体] {result}")
        self._look.advance(now, step, turn_step)

    def _end_turn(self, now: float, reason: str = "") -> None:
        turn, self._turn = self._turn, None
        if turn is None:
            return
        self._look.stop(immediate=True)
        turn.result = turn.result or reason
        self._turn_result = turn.describe()
        self._log("[身体] " + self._turn_result)
        if self._on_turn_end:
            self._on_turn_end(turn, now)

    def _check_step_support(self, now: float) -> None:
        if not self._avatar.foot_ground or "foot_lift" not in self._pose_paths or self._stance_result:
            self._support_lost_since = None
            return
        lift = self._pose_start("foot_lift")[0]
        support = "right_leg" if lift < 0 else "left_leg"
        gap = self.feedback.foot_clearance(support, now)
        if abs(lift) <= 0.17 or (self.feedback.value("Grounded", now) != 0 and (gap is None or gap <= 0.045)):
            self._support_lost_since = None
            return
        if self._support_lost_since is None:
            self._support_lost_since = now
        if now - self._support_lost_since >= 0.10:
            self.cancel_pose_continuation()
            self.release_pose_paths(STANCE_CHANNELS, plant_feet=True)
            self._support_lost_since = None
            self._stance_result = "抬脚时失去可靠支撑，已开始收脚并恢复站姿。"
            self._log(f"[身体] {self._stance_result}")

    def _publish_joints(self, force: bool) -> None:
        # A handoff may sample both sides of a join in the same tick. Only the
        # final pose is an OSC command, even if the endpoint fell between ticks.
        for channel, pose in self._pose_values.items():
            if channel in PAIRED_JOINTS:
                continue
            previous = self._sent_joints.get(channel)
            if previous == pose:
                continue
            for i, (param, value) in enumerate(zip(self._pose_path_params[channel], pose)):
                if previous is None or previous[i] != value:
                    self._osc.set_param(param, value)
            self._sent_joints[channel] = pose

        # Apply trim and OSC precision once at the output boundary. Keep logical
        # pose values unmodified for the next trajectory and balance sample.
        for channel in PAIRED_JOINTS:
            params = self._pose_path_params.get(channel)
            if not params:
                continue
            yaw, pitch = self._pose_values.get(channel, (0., 0.))
            if channel == "neck":
                pitch += self._avatar.neck_rest_pitch * (1 - abs(pitch))
            sent = (round(yaw, 3), round(pitch, 3))
            if force or sent != self._sent_joints.get(channel, (0., 0.)):
                for param, value in zip(params, sent):
                    self._osc.set_param(param, value)
                self._sent_joints[channel] = sent

    def _publish_motion(self, *, force: bool = False) -> bool:
        self._publish_joints(force)
        values = tuple(round(value, 3) for value in (
            self._walk.vertical, self._walk.horizontal, self._look.horizontal, self._look.vertical,
        ))
        if not force and values == self._last_motion:
            return False
        self._last_motion = values
        vertical, horizontal, head_h, head_v = values
        self._osc.move(vertical=vertical, horizontal=horizontal, look_horizontal=head_h, look_vertical=head_v)
        if self._avatar.head_horizontal_param:
            self._osc.set_param(self._avatar.head_horizontal_param, head_h)
        if self._avatar.head_vertical_param:
            self._osc.set_param(self._avatar.head_vertical_param, head_v)
        return True

    def _motion_active(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        return self._walk.active(now) or self._look.active(now)

    def _motion_tick(self, now: float, previous_tick: float) -> tuple[bool, bool]:
        """Advance one sample. Return whether posture is active and input axes were sent."""
        previous_pose_time = previous_tick - self._pose_time_offset
        pose_now = self._sample_pose_time(now)
        self._advance_view_path(now)
        if (
            self._view_path and self._view_index and (not self._motion_path_active or self._view_purpose)
            and self._idle_mode == "active"
            and not self._view_requested and self._view_renewals < MAX_PATH_RENEWALS
            and self._on_view_continue is not None
            and 0 < self._view_ends_at() - now <= 2.2
        ):
            self._view_requested = True
            self._view_renewals += 1
            self._view_generation += 1
            self._on_view_continue(self._view_generation)
        self._advance_motion(now, elapsed=now - previous_tick)
        self._advance_pose_handoff(pose_now)
        posture_dt = min(0.1, 2 * self._tick_s, pose_now - previous_pose_time)
        posture_active = self._advance_posture(now, pose_now, posture_dt)
        return posture_active, self._publish_motion()

    async def _motion_loop(self) -> None:
        legacy_motion_sent = False
        next_tick = time.monotonic()
        previous_tick = next_tick - self._tick_s
        while True:
            now = time.monotonic()
            posture_active, sent = self._motion_tick(now, previous_tick)
            previous_tick = now
            legacy_motion_sent |= sent
            if not self._view_path and not self._motion_active() and not self._pose_paths:
                activity, self._motion_activity = self._motion_activity, ""
                if activity and self._on_motion_settled:
                    self._on_motion_settled(activity)
                if legacy_motion_sent:
                    self._publish_motion(force=True)
                    legacy_motion_sent = False
                if not posture_active and not self._contact:
                    return
            # Keep a steady cadence despite small wake-up delays. After a stall
            # discard missed ticks instead of emitting a burst of stale poses.
            next_tick = max(next_tick, now - self._tick_s / 4) + self._tick_s
            delay = max(0., next_tick - time.monotonic())
            await self._wait_motion_tick(delay)

    async def _wait_motion_tick(self, delay: float) -> None:
        if self._motion_timer is not None and delay:
            await asyncio.get_running_loop().run_in_executor(self._motion_timer, time.sleep, delay)
        else:
            await asyncio.sleep(delay)

    def _advance_posture(self, now: float, pose_now: float, dt: float) -> bool:
        # Update the moving return target before sampling a path. The
        # path owns its final tick, then standing takes the next sample.
        active = self._advance_balance(now, dt, pose_now=pose_now)
        self._observe_palms(now, pose_now)
        self._advance_pose_paths(pose_now, notify_holds=True)
        self._check_step_support(now)
        self._advance_contact(now, dt)
        return active

    def _advance_contact(self, now: float, dt: float) -> None:
        contact = self._contact
        if contact is None:
            return
        for side, (_, control) in contact.hands.items():
            arm_readback = self.feedback.observed_arm(side, now) if control.target.palm_axes else ()
            pose = control.step(now, dt, self.feedback.latest(control.target.sensor), arm_readback or None)
            self._pose_velocity[side] = (self._pose_time(now), tuple(value / 1000 for value in control.velocity))
            self._pose_values[side] = tuple(round(value, 4) for value in pose)
        outcome = contact.update(now)
        if outcome:
            names = "、".join(self._avatar.body_sensors[control.target.sensor] for _, control in contact.hands.values())
            result = (f"{names}均达到目标并保持 {contact.hold_s:g} 秒，已开始收手。" if outcome == "held"
                      else f"{names}未能确认持续保持到目标时长，已开始收手。")
            self._release_contact()
            self._contact_result = result
            self._log(f"[身体] {result}")

    def _advance_balance(
        self, now: float, dt: float, *, pose_now: float | None = None,
    ) -> bool:
        if not self._balance_mode:
            return False
        self._balance.enabled = self._idle_mode == "active"
        walking = self._locomotion_active(now)
        contact_hands = self._contact.hands if self._contact else {}

        def arm_effort(side: str) -> float:
            if side not in self._pose_paths and side not in self._held_poses and side not in contact_hands:
                return 0.0
            values = self.feedback.observed_arm(side, now) or self._pose_values.get(side, NEUTRAL_ARM)
            reach = abs(values[3]) if len(values) > 3 else 0.0
            return max(0.0, min(1.0, 0.50 * values[0] + 0.15 * values[1] + 0.35 * reach))

        # A resting hand can be next to a hip. Only a contact that we're
        # actively maintaining needs the trunk to steady itself.
        contact = max((self.feedback.value(control.target.sensor, now) or 0.
                       for _, control in contact_hands.values()), default=0.)
        authored = self._pose_paths.keys() | self._held_poses.keys()
        pose_now = now if pose_now is None else pose_now

        def driven(channel: str) -> bool:
            return channel in authored and not self._returning_to_standing(channel, pose_now)

        # When both knees follow the same path as the pelvis, their return
        # target must be the free stance, not compensation for the current bend.
        pelvis = self._pose_values.get("pelvis")
        hip_path = self._pose_paths.get("pelvis")
        if pelvis and hip_path and all(
            leg in self._pose_paths and self._pose_paths[leg].started == hip_path.started for leg in LEG_CHANNELS
        ):
            pelvis = (pelvis[0], pelvis[1], 0.0)
        yaw, pitch = self._pose_values.get("torso", (0., 0.))
        # Yield for the rest of this utterance. A turn can invalidate the old bearing.
        if self._orient_side and (authored or self._contact or self._pending_palms or self.finite_motion_active):
            self._orient_side = 0
        targets = self._balance.step(dt, left_effort=arm_effort("left"), right_effort=arm_effort("right"),
                                     contact=contact, walking=walking, listening=self._listening,
                                     preparing=self._preparing, voice_level=self._voice_level, voice_side=self._orient_side,
                                     torso_yaw=yaw if driven("torso") else 0.0,
                                     torso_pitch=pitch if driven("torso") else 0.0,
                                     waist_side=self._pose_start("waist")[0] if driven("waist") else 0.0,
                                     pelvis=pelvis, pelvis_driven=driven("pelvis"),
                                     hip_scale=self._avatar.standing_hip_scale,
                                     standing_support=self._standing_support)
        # An independent leg hold can outlive its path's neutral support axes.
        # Leave the soles free until the raised foot has come back down.
        free_leg = self._standing_support and self._needs_free_leg(authored)
        if "neck" in self._balance_channels:
            targets["neck"] = self._balance.follow_chest(
                yaw, pitch, dt,
            )
        changing = False
        for channel in self._balance_channels:
            target = targets[channel][:len(self._pose_path_params[channel])]
            if channel in {"torso", "waist", "neck"}:
                cap = pose_cap(channel, self._safety)
                target = tuple(max(-cap, min(cap, value)) for value in target)
            current = self._pose_values.get(channel, (0.0,) * len(target))
            # A returning trajectory blends toward this pose while it still owns the joint.
            standing = self._standing_pose.get(channel, current)
            if self._standing_support and channel in STANCE_CHANNELS and not self._planting:
                # A step can still own its trajectory. Its moving destination
                # must be neutral once the standing controller has let go.
                standing = target = (0.0,) * len(target)
            elif walking or not self._balance.enabled or (free_leg and channel in STANCE_CHANNELS):
                target = (0.0,) * len(target)
                # A path already blends its output toward standing. Feeding that
                # output back as its destination reverses a return mid-stride.
                # Only a free joint should unload from its actual position.
                if channel not in authored and channel not in contact_hands:
                    standing = current
            step = 0.65 * dt
            target = tuple(round(approach(old, new, step), 4) for old, new in zip(standing, target))
            planted = channel in LEG_CHANNELS and self._avatar.has_foot_placement and not walking
            if planted:
                target = (*target[:3], current[3])
            self._standing_pose[channel] = target
            if channel in authored or channel in contact_hands:
                changing |= channel in self._pose_paths
                continue
            pose = tuple(round(approach(old, new, step), 4) for old, new in zip(current, target))
            self._pose_velocity.pop(channel, None)
            if pose != current:
                if dt > 0:
                    self._pose_velocity[channel] = (pose_now, tuple(
                        (value - old) / (dt * 1000) for value, old in zip(pose, current)
                    ))
                self._pose_values[channel] = pose
            changing |= any(pose[:3] if planted else pose)
        return (self._balance.enabled and self._balance.goal.enabled) or changing

    def _returning_to_standing(self, channel: str, now: float) -> bool:
        path = self._pose_paths.get(channel)
        if path is None or not path.frames[-1].settle_into_standing:
            return False
        # During the final blend the standing controller supplies the destination.
        index, _ = path.locate(now)
        return index >= len(path.frames) - 1

    def can_continue_arm(self, side: str, started: float, *, now: float | None = None) -> bool:
        if self._idle_mode == "still":
            return False
        if self._held_poses.get(side) == started:
            return True
        path = self._pose_paths.get(side)
        if path is None or path.started != started:
            return False
        wall = time.monotonic() if now is None else now
        frame = path.timed_frame(self._pose_time(wall))
        return frame is not None and frame.hold

    def release_pose_paths(
        self, channels: set[str] | frozenset[str] | None = None, *, plant_feet: bool = False,
        duration_ms: int = ARM_RETURN_MS,
    ) -> None:
        if channels is None:
            self._idle_arm_side = ""
            self._arm_hold_activities.clear()
        active = self._pose_paths.keys() | self._held_poses.keys()
        active.update(side for side, pose in self._pose_values.items() if any(pose))
        if self._contact:
            active.update(self._contact.hands)
        if channels is not None:
            active &= channels
        if self._contact and active & self._contact.hands.keys():
            active.update(self._contact.hands)
            self._contact = None
        if not active:
            return
        paths = self._pose_sample().release_paths(
            active, duration_ms, plant_feet=plant_feet,
            follow_support=self._balance_channels if self._standing_support else (),
        )
        started = self._pose_time(time.monotonic())
        for side, path in paths.items():
            self._install_pose_path(side, started, path)
        self._start_motion()

    def _settle_stance_for_move(self) -> float:
        if self._avatar.has_foot_placement and (
            any(self._pose_start(side)[3] for side in LEG_CHANNELS) or any(self._pose_start("foot_lift"))
        ):
            self._start_coordinated_pose((
                PoseStage(450, {"pelvis": (0.0, 0.0, 0.0),
                                **{side: (0.0, 0.0, 0.0, 0.0) for side in LEG_CHANNELS}}),
            ), "", auto_return=False)
        else:
            self.release_pose_paths(STANCE_CHANNELS)
        ready = max(
            (path.end for channel, path in self._pose_paths.items() if channel in STANCE_CHANNELS),
            default=0.0,
        )
        if ready and self._planting:
            # Walking is queued while we rise. Keep the free upper body on
            # that same clock instead of releasing hand tracking mid-squat.
            free = self._balance_channels - STANCE_CHANNELS - self._pose_paths.keys() - self._held_poses.keys()
            if self._contact:
                free -= self._contact.hands.keys()
            remaining = ready - self._pose_time(time.monotonic())
            if remaining > 0:
                self.release_pose_paths(free, duration_ms=round(1000 * remaining))
        return ready

    def _locomotion_active(self, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        return (
            self._walk.active(now)
            or any(step.channel == "move" for step in self._view_path[max(0, self._view_index - 1):])
        )

    def _pose_start(self, channel: str) -> PoseValues:
        return self._pose_values.get(channel, (0.0,) * len(self._pose_path_params[channel]))

    def _set_timed_joint(self, channel: str, target: PoseValues, duration_ms: int) -> None:
        sample = self._pose_sample()
        arrival = min(duration_ms, sample.duration_ms(100, sample.positions[channel], target, channel=channel))
        frames = [PoseKeyframe(arrival, target)]
        if arrival < duration_ms:
            frames.append(PoseKeyframe(duration_ms - arrival, target, hold=True))
        self._set_pose_path(channel, tuple(frames), return_to_neutral=True, sample=sample)

    def _incoming_pose_speed(self, side: str, now: float) -> tuple[float, PoseValues] | None:
        """Sample age (ms) and axis speeds, extrapolating at most one tick."""
        sample = self._pose_velocity.get(side)
        if sample and 0 <= now - sample[0] <= 2 * self._tick_s:
            return min(self._tick_s, now - sample[0]) * 1000, sample[1]
        return None

    def _pose_sample(self, *, continuing: bool = False) -> PoseSample:
        """Freeze one set of positions and velocities for both planning and handoff."""
        now = self._pose_time(time.monotonic())
        positions = {key: self._pose_start(key) for key in self._pose_path_params}
        incoming = {key: sample for key in self._pose_velocity
                    if (sample := self._incoming_pose_speed(key, now)) is not None}
        held = set(self._held_poses)
        if continuing:
            held.update(key for key, path in self._pose_paths.items() if path.frames[-1].duration_ms is None)
        landing = None
        lift = positions.get("foot_lift", (0.,))[0]
        if lift:
            swing = "left_leg" if lift < 0 else "right_leg"
            landing = self._landing_width(swing, positions[swing][3])
        balance = self._balance_mode and self.autonomous_motion_enabled
        return PoseSample(
            self._avatar, self._safety, positions, incoming,
            active=frozenset(self._pose_paths), held=frozenset(held),
            balance=frozenset(self._balance_channels) if balance else None,
            planted=self._planting, landing_width=landing, standing=self._standing_pose.copy(),
        )

    def pose_path_problem(self, stages: tuple[PoseStage, ...], walking: bool = False) -> str:
        return pose_path_problem(stages, self._coordinated_params, walking=walking)

    def _direct_stance_stages(
        self, paths: dict[str, tuple[PoseKeyframe, ...]], *, auto_return: bool,
    ) -> tuple[PoseStage, ...]:
        """Put parallel leg requests on one clock so the stance has one owner."""
        events: dict[int, dict[str, PoseTarget]] = {}
        holding = False
        for side, frames in paths.items():
            start = current = self._pose_start(side)
            elapsed = 0
            for frame in frames:
                if frame.duration_ms is None:
                    holding = True
                    break
                elapsed += frame.duration_ms
                at_time = events.setdefault(elapsed, {})
                if frame.hold:
                    continue
                target = frame.pose + (None,) * (len(start) - len(frame.pose))
                if frame.release:
                    target = (0.0,) * len(start)
                at_time[side] = target
                current = tuple(old if value is None else value for old, value in zip(current, target))
            if not auto_return and frames[-1].duration_ms is not None and not frames[-1].release:
                neutral = (0.0, 0.0, 0.0, *start[3:]) if side in LEG_CHANNELS else (0.0,) * len(start)
                if current != neutral:
                    events.setdefault(elapsed + ARM_RETURN_MS, {})[side] = neutral

        stages = []
        previous = 0
        for elapsed, targets in sorted(events.items()):
            stages.append(PoseStage(elapsed - previous, targets, hold=not targets))
            previous = elapsed
        if holding:
            stages.append(PoseStage(None, {}, hold=True))
        return tuple(stages)

    def _landing_width(self, side: str, width: float) -> float:
        """Inherit the current swing's landing point, never a later step."""
        path = self._pose_paths.get(side)
        sample = self._pose_velocity.get(side)
        if path and sample and sample[0] >= path.started and sample[1][3]:
            frame = path.timed_frame(sample[0])
            if frame:
                return cast(PoseValues, frame.pose)[3]
        return width

    def _start_coordinated_pose(
        self, stages: tuple[PoseStage, ...], activity: str, offer_continuation: bool = False, *, release: bool = False,
        auto_return: bool = True, previous_return: dict[str, PoseValues] | None = None,
    ) -> str:
        sample = self._pose_sample(continuing=bool(previous_return))
        timeline = PoseTimeline(
            sample, stages, expressive=offer_continuation and self._balance.goal.enabled,
            release=release, auto_return=auto_return, previous_return=previous_return,
        )
        if timeline.coordinated_feet:
            self._stance_result = ""
        started = self._pose_time(time.monotonic())
        hold_arm = ""
        for channel, path in timeline.paths.items():
            key = channel.removesuffix("_arm")
            if key == self._idle_arm_side:
                self._idle_arm_side = ""
            self._arm_hold_activities.pop(key, None)
            self._install_pose_path(key, started, path)
            if not hold_arm and key in self._arm_params and stages[-1].hold and any(timeline.current[channel]):
                hold_arm = key
        handoff_channels = tuple(channel.removesuffix("_arm") for channel in timeline.paths)
        self._pose_handoff = (
            PoseHandoff(started, started + timeline.authored_duration, started + timeline.release_duration,
                        handoff_channels, activity, timeline.return_pose)
            if not release and offer_continuation and self._on_pose_continue and self.autonomous_motion_enabled
            and stages[-1].duration_ms is not None and timeline.authored_duration >= 2.4 else None
        )
        if not release and activity and hold_arm and self._pose_handoff is None:
            self._arm_hold_activities[hold_arm] = activity
        self._motion_activity = (
            activity if not release and stages[-1].duration_ms is not None and not hold_arm and not self._pose_handoff else ""
        )
        self._start_motion()
        return timeline.description

    def _set_pose_path(
        self, side: str, frames: tuple[PoseKeyframe, ...], *, return_to_neutral: bool = False,
        sample: PoseSample | None = None,
    ) -> None:
        sample = sample or self._pose_sample()
        _, path = sample.joint_path(side, frames, return_to_neutral=return_to_neutral)
        self._install_pose_path(side, self._pose_time(time.monotonic()), path)

    def _install_pose_path(self, side: str, started: float, path: JointPath) -> None:
        self._drop_contact(side)
        self._held_poses.pop(side, None)
        if not self._pose_paths:
            self._last_pose_tick = time.monotonic()
            self._last_pose_gap = 0.0
        self._pose_velocity.pop(side, None)
        self._pose_paths[side] = ScheduledPath(started, path.start, path.frames)

    def _advance_pose_paths(
        self, now: float, *, notify_holds: bool = False, channels: tuple[str, ...] | None = None,
    ) -> None:
        for side, path in list(self._pose_paths.items()):
            if channels is not None and side not in channels:
                continue
            point = path.sample(
                now, side, self._standing_pose.get(side), self._safety, self._travel_curves.get(side, ()),
            )
            if point.finished:
                del self._pose_paths[side]
                if point.holding:
                    self._held_poses[side] = path.started
                else:
                    self._arm_hold_activities.pop(side, None)
                    if self._idle_arm_side == side and not any(point.pose):
                        self._idle_arm_side = ""

            last = self._pose_velocity.pop(side, None)
            # The fixed-endpoint derivative misses the motion of a live standing target.
            if point.moving_target and last and 0 < now - last[0] <= 2 * self._tick_s:
                dt_ms = (now - last[0]) * 1000
                self._pose_velocity[side] = (now, tuple(
                    (value - old) / dt_ms for value, old in zip(point.pose, self._pose_start(side))
                ))
            elif point.velocity and not point.holding:
                self._pose_velocity[side] = (now, point.velocity)
            self._pose_values[side] = point.pose
            if point.holding and notify_holds:
                activity = self._arm_hold_activities.pop(side, "")
                if activity and self._on_arm_hold:
                    self._on_arm_hold(side, path.started, activity)

    def _start_motion(self) -> None:
        if self._motion_task and not self._motion_task.done():
            return
        self._motion_task = asyncio.create_task(self._motion_loop())

    def clear_motion_activity(self) -> None:
        self._motion_activity = ""

    async def aclose(self) -> None:
        self._arm_focus = None
        self._schedule_idle_arm()
        if self._idle_gaze:
            self._idle_gaze.pause()
            self._idle_gaze = None
        reset = self._sent_joints.keys() - PAIRED_JOINTS
        self._discard_avatar()
        if self._motion_timer is not None:
            self._motion_timer.shutdown(wait=False, cancel_futures=True)
            self._motion_timer = None
        for side in reset:
            for param in self._pose_path_params[side]:
                self._osc.set_param(param, 0.0)
        self._osc.move()
        for name in self._neck_params:
            self._osc.set_param(name, 0.0)
        if self._avatar.head_horizontal_param:
            self._osc.set_param(self._avatar.head_horizontal_param, 0.0)
        if self._avatar.head_vertical_param:
            self._osc.set_param(self._avatar.head_vertical_param, 0.0)
        if self._avatar.torso_horizontal_param:
            self._osc.set_param(self._avatar.torso_horizontal_param, 0.0)
        if self._avatar.torso_vertical_param:
            self._osc.set_param(self._avatar.torso_vertical_param, 0.0)
        self._presets.clear(restore=True)
        for param in self._avatar.emotion_params.values():
            self._osc.set_param(param, False)
        if self._avatar.thinking_param:
            self._osc.set_param(self._avatar.thinking_param, False)
