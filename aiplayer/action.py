"""从模型输出里解析动作意图，然后翻译成 OSC。

控制行协议（和 brain/prompt.py 的 CONTRACT 必须保持一致）：
    <<emotion=happy gesture=wave move=forward:normal>>
    <<emotion=neutral voice=off>>
    <<emotion=neutral memory=forget memory_key=old_belief>>
    <<emotion=unchanged look=scene>>
明确的动作可以在首行到齐后开始。随话手势等到对应回复开口时再执行。
"""

from __future__ import annotations

import asyncio
import math
import random
import re
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Callable, Container, cast

from .config import (
    ARM_AXIS_LABELS, BODY_AXIS_COUNTS, BODY_PATH_AXES, FINGER_CHANNELS, LEG_CHANNELS, RETIRED_BODY_AXES,
    Avatar, Safety,
)
from .contact import DIGITS, ContactAction, ContactControl, PalmGoal
from .posture import (
    BALANCE_CHANNELS, FOOT_PLACEMENT_CHANNELS, BalanceGoal, PostureController, foot_placement_steps,
    support_transfer, support_waypoint,
)
from .idle_gaze import IdleGaze
from .osc import VRChatOSC
from .turning import AngleTurn

__all__ = [
    "ActionPlan",
    "DispatchReceipt",
    "parse_control_line",
    "Guard",
    "Dispatcher",
]

CONTROL_RE = re.compile(r"^<<\s*(?P<body>[^<>]*?)\s*>>\s*$")
_CONTROL_FIELDS = {
    "action", "focus", "idle", "balance", "contact", "palms", "emotion", "thinking", "gesture",
    "move", "head", "gaze", "neck", "view_path", "motion_path", "pose_path", "torso", "hand",
    "arm", "left_arm", "right_arm", *BODY_PATH_AXES, "voice", "speaker", "say", "sync", "look",
    "memory", "lookup", "query", "activity", "memory_id", "memory_key", "memory_value",
    "memory_basis", "memory_replace_id", "memory_confidence",
}
_CONTROL_SPAN = re.compile(r"(?m)(^[ \t]*)?<<([^<>]*)(>{0,2})([ \t]*\r?\n?)")
_CONTROL_KEY = re.compile(r"(?:^|\s)(\w+)\s*=")
# Reuse the command vocabulary for malformed, unwrapped tool output. A
# mention of a field in prose does not make the sentence a command.
_RAW_FIELD = re.compile(r"""(?<![A-Za-z0-9_])(?:["']([A-Za-z_]+)["']\s*:|([A-Za-z_]+)\s*=(?!=))""")
_TOOL_TAG_PREFIX = r"(?:[|｜]DSML[|｜])?"
_TOOL_PARAMETER_RE = re.compile(
    rf"<{_TOOL_TAG_PREFIX}parameter(?=[\s>]|\Z)[^<>]*(?:>|\Z).*?"
    rf"(?:</{_TOOL_TAG_PREFIX}parameter\s*>|(?=^[ \t]*<<\s*(?:speech|display)\b|\Z))",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)
_TOOL_PARAMETER_STARTS = ("<parameter", "<|dsml|parameter", "<｜dsml｜parameter")

MOVE_AXES = {
    "forward": (1.0, 0.0),
    "back": (-1.0, 0.0),
    "left": (0.0, -1.0),
    "right": (0.0, 1.0),
}

HEAD_AXES = {
    "center": (0.0, 0.0),
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
    "up": (0.0, 1.0),
    "down": (0.0, -1.0),
    "left-up": (-0.7071, 0.7071),
    "right-up": (0.7071, 0.7071),
    "left-down": (-0.7071, -0.7071),
    "right-down": (0.7071, -0.7071),
}

TORSO_AXES = {
    "neutral": (0.0, 0.0),
    "lean_in": (0.0, 1.0),
    "lean_back": (0.0, -1.0),
    "left": (-1.0, 0.0),
    "right": (1.0, 0.0),
    "left_in": (-0.7071, 0.7071),
    "right_in": (0.7071, 0.7071),
}
TORSO_DIRECTION_ALIASES = {"forward": "lean_in", "back": "lean_back", "backward": "lean_back"}

POWER_WORDS = {
    "soft": 0.35,
    "normal": 0.6,
    "strong": 0.8,
}

DEFAULT_MOVE_MS = 600
DEFAULT_HEAD_MS = 700
DEFAULT_TORSO_MS = 900
DEFAULT_GESTURE_MS = 700
DEFAULT_POSE_MS = 700
MIN_POSE_MS = 100
MAX_PATH_RENEWALS = 2
WORLD_MOTION_PARAMETERS = ("Grounded", "VelocityX", "VelocityZ")
FEEDBACK_MAX_AGE = 0.5
DESKTOP_TURN_RAMP_S = 0.12
MEASURED_MOVE_MIN_POWER = 0.16
ARM_RETURN_MS = 450
STANDING_RETURN_MS = 650
ARM_TRAVEL_MS_PER_UNIT = 450
TORSO_TRAVEL_MS_PER_UNIT = 750
PELVIS_ACCEL_CM_S2 = 200
POSE_BRAKE_MS = 300
MAX_POSE_HOLD_MS = 30_000
MAX_POSE_STAGES = 4
MAX_COORDINATED_POSE_STAGES = 8
MAX_POSE_PAUSES = 4
BODY_SENSOR_HIT_THRESHOLD = 0.05
BODY_SENSOR_HISTORY_S = 30

PoseValues = tuple[float, ...]
PoseTarget = tuple[float | None, ...]
NEUTRAL_ARM: PoseValues = (0.0, 0.0, 0.0)
ARM_POSE_MINIMUMS = (0, 0, -1, -1, -1)
ARM_POSE_COUNTS = {3, 4, 5}
COORDINATED_POSE_MINIMUMS = {
    "left_arm": ARM_POSE_MINIMUMS,
    "right_arm": ARM_POSE_MINIMUMS,
    "neck": (-1, -1),
    "torso": (-1, -1),
    **{channel: tuple(minimum for _, minimum in axes) for channel, axes in BODY_PATH_AXES.items()},
}
STANCE_CHANNELS = set(FOOT_PLACEMENT_CHANNELS)
SUPPORT_CHANNELS = frozenset(("pelvis", *LEG_CHANNELS))


@dataclass(frozen=True)
class PoseKeyframe:
    duration_ms: int | None
    pose: PoseTarget
    hold: bool = False
    end_velocity: PoseValues = ()
    settle_into_standing: bool = False
    release: bool = False
    start_velocity: PoseValues = ()
    expressive: tuple[bool, ...] = ()
    pinch: tuple[str, float] | None = None


@dataclass(frozen=True)
class PoseStage:
    duration_ms: int | None
    targets: dict[str, PoseTarget]
    hold: bool = False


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


@dataclass(frozen=True)
class ViewSegment:
    direction: str
    power: float
    duration_ms: int
    channel: str = "head"

    def level(self) -> ViewSegment:
        """Keep the horizontal component and timing of a desktop camera step."""
        if self.channel != "head":
            return self
        horizontal, vertical = HEAD_AXES[self.direction]
        if not vertical:
            return self
        direction = self.direction.split("-", 1)[0] if horizontal else "center"
        return replace(self, direction=direction, power=abs(horizontal) * self.power)


def _shape_pose_frames(start: PoseValues, frames: list[PoseKeyframe]) -> tuple[PoseKeyframe, ...]:
    """Carry motion through a waypoint when both adjacent segments travel the same way."""
    shaped: list[PoseKeyframe] = []
    for frame, following in zip(frames, frames[1:]):
        target = cast(PoseValues, frame.pose)
        if frame.duration_ms and following.duration_ms and not (frame.hold or following.settle_into_standing):
            destination = cast(PoseValues, following.pose)
            velocity = []
            for begin, knot, end in zip(start, target, destination):
                incoming = (knot - begin) / frame.duration_ms
                outgoing = (end - knot) / following.duration_ms
                velocity.append(math.copysign(min(abs(incoming), abs(outgoing)), incoming)
                                if incoming * outgoing > 0 else 0.0)
            if any(velocity):
                frame = replace(frame, end_velocity=tuple(velocity))
        shaped.append(frame)
        start = target
    return (*shaped, frames[-1])


def _retarget_pose(
    start: PoseValues, frame: PoseKeyframe, velocity: PoseValues, age_ms: float,
    minimums: tuple[int, ...], cap: float,
) -> tuple[PoseValues, PoseKeyframe]:
    """Carry a recent sample up to the command time without moving a kept axis."""
    duration = frame.duration_ms
    assert duration
    positions, speeds = [], []
    for pos, goal, speed, low in zip(start, cast(PoseValues, frame.pose), velocity, minimums):
        if goal == pos:
            speed = 0.0
        elif speed * (goal - pos) < 0:
            # The braking tangent t*(1-t/T)^2 peaks at 4T/27. Reserve room for
            # both that displacement and the time since the last published pose.
            room = cap - pos if speed > 0 else pos - max(-cap, low)
            peak_ms = age_ms + min(duration, POSE_BRAKE_MS) * 4 / 27
            speed = math.copysign(min(abs(speed), max(0.0, room) / peak_ms), speed)
        elif abs(speed) * age_ms >= abs(goal - pos):
            # The last sample already carries us to the goal by command time.
            positions.append(goal)
            speeds.append(0.0)
            continue
        positions.append(pos + speed * age_ms)
        speeds.append(speed)
    return tuple(positions), replace(frame, start_velocity=tuple(speeds))


def _map_travel(
    curve: tuple[tuple[float, float], ...], value: float, speed: float = 0., *, inverse: bool = False,
) -> tuple[float, float]:
    """Convert both position and tangent across an avatar's linear blend intervals."""
    x, y = curve[0]
    if inverse:
        x, y = y, x
    for a, b in curve[1:]:
        if inverse:
            a, b = b, a
        if value <= a:
            slope = (b - y) / (a - x)
            return y + (value - x) * slope, speed * slope
        x, y = a, b
    return y, 0.


def _sample_pose_frame(
    start: PoseValues, target: PoseValues, initial: PoseValues, final: PoseValues,
    elapsed_ms: float, duration_ms: int, *, travel_curves: tuple[tuple[tuple[float, float], ...], ...] = (),
) -> tuple[PoseValues, PoseValues]:
    """Hermite position and its derivative in normalized units per millisecond."""
    t = max(0.0, elapsed_ms)
    u = t / duration_ms
    blend = u * u * (3 - 2 * u)
    rate = 6 * u * (1 - u) / duration_ms
    end_tangent = -t * u * (1 - u)
    end_rate = u * (3 * u - 2)
    positions, speeds = [], []
    for i, (a, b, v0, v1) in enumerate(zip(start, target, initial, final)):
        # Interpolate measured travel, then map back to the original OSC axis.
        curve = travel_curves[i] if travel_curves else ()
        if curve:
            a, v0 = _map_travel(curve, a, v0)
            b, v1 = _map_travel(curve, b, v1)
        # A fast approach to a nearby goal can overshoot with a cubic. Reserve
        # the last tangent's distance and ease out over the rest. At power 3
        # this is the original cubic, with both endpoint velocities intact.
        tail = v1 * duration_ms / 3
        remaining = b - a - tail
        if v0 * remaining > 0 and abs(v0) * duration_ms > 3 * abs(remaining):
            power = v0 * duration_ms / remaining
            decay = (1 - u) ** (power - 1)
            value = a + remaining * (1 - (1 - u) * decay) + tail * u ** 3
            speed = v0 * decay + v1 * u * u
        else:
            # A standing target can drift across the start mid-gesture. Shrink
            # the braking tangent to the same remaining distance as the approach
            # above, so crossing zero cannot restore a full cubic's worth of speed.
            r = u
            if v0 and v0 * remaining <= 0 and t > 0:
                brake_ms = min(duration_ms, POSE_BRAKE_MS, 3 * abs(remaining / v0))
                r = t / brake_ms if t < brake_ms else 1.0
            value = a + (b - a) * blend + v0 * t * (1 - r) ** 2 + v1 * end_tangent
            speed = (b - a) * rate + v0 * (1 - r) * (1 - 3 * r) + v1 * end_rate
        if curve:
            value, speed = _map_travel(curve, value, speed, inverse=True)
        positions.append(round(value, 4))
        speeds.append(speed)
    return tuple(positions), tuple(speeds)


@dataclass
class ActionPlan:
    declared: bool = False
    action_none: bool = False
    continue_activity: bool = False
    idle: str = ""
    balance: BalanceGoal | None = None
    contact: str = ""
    palms: PalmGoal | None = None
    emotion: str = "unchanged"
    thinking: str = "unchanged"
    gesture: str = "none"
    move: str = "none"
    activity: str = ""
    focus: str = ""
    head: str = "none"
    gaze: ViewSegment | None = None
    neck: ViewSegment | None = None
    view_path: tuple[ViewSegment, ...] = ()
    motion_path: tuple[ViewSegment, ...] = ()
    torso: str = "none"
    hand_side: str = "none"
    hand_pose: str = ""
    arm_side: str = "none"
    arm_pose: str = ""
    arm_paths: dict[str, tuple[PoseKeyframe, ...]] = field(default_factory=dict)
    body_paths: dict[str, tuple[PoseKeyframe, ...]] = field(default_factory=dict)
    pose_path: tuple[PoseStage, ...] = ()
    pose_release: bool = False
    sync_speech: bool = False
    voice: str = "unchanged"
    speaker: str = ""
    say: bool = False
    revise: bool = False
    look: str = ""
    memory: str = ""
    memory_id: str = ""
    memory_key: str = ""
    memory_value: str = ""
    memory_basis: str = ""
    memory_replace_id: str = ""
    memory_confidence: float | None = None
    silence: bool = False
    lookup: str = ""
    query: str = ""
    power: float = 0.0
    ms: int = 0
    move_cm: int = 0
    head_power: float = 0.0
    head_ms: int = 0
    head_degrees: int = 0
    torso_power: float = 0.0
    torso_ms: int = 0
    hand_ms: int = 0
    arm_ms: int = 0
    blocked: dict[str, str] = field(default_factory=dict)

    def level_camera(self, avatar: Avatar) -> ActionPlan:
        """The body planner can turn around but has no feedback for camera pitch."""
        plan = replace(self, view_path=tuple(step.level() for step in self.view_path),
                       motion_path=tuple(step.level() for step in self.motion_path))
        if self.head not in HEAD_AXES or not HEAD_AXES[self.head][1]:
            return plan
        step = ViewSegment(self.head, self.head_power, self.head_ms)
        yaw = step.level()
        if yaw.direction != "center":
            return replace(plan, head=yaw.direction, head_power=yaw.power)
        # A nod is a bounded joint target. A vertical stick pulse permanently
        # changes the camera, including during all subsequent horizontal turns.
        plan.head = "none"
        if avatar.has_neck_control:
            if not self.neck and not any("neck" in stage.targets for stage in self.pose_path):
                plan.neck = replace(step, channel="neck")
        elif avatar.capabilities.get("gaze") and not self.gaze:
            plan.gaze = replace(step, channel="gaze")
        else:
            plan.blocked = {**plan.blocked, "view": "camera_pitch_requires_dialogue"}
        return plan

    def split_for_speech(self) -> tuple[ActionPlan | None, ActionPlan]:
        """Start continuous motion now and keep speech-timed cues for later."""
        # A timed glance can accompany a line. Steering during a step must
        # start with the step, just like a turn with a measured angle.
        steer = self.move != "none" or bool(self.head_degrees)
        if not (self.idle or self.balance is not None or self.contact or self.palms or self.gaze or self.neck
                or self.torso != "none" or self.arm_paths or self.body_paths
                or self.view_path or self.motion_path or self.pose_path or steer):
            return None, self
        motion = ActionPlan(
            idle=self.idle, balance=self.balance, contact=self.contact, palms=self.palms,
            continue_activity=self.continue_activity, focus=self.focus, activity=self.activity,
            gaze=self.gaze, neck=self.neck, torso=self.torso,
            head=self.head if steer else "none", head_degrees=self.head_degrees,
            head_power=self.head_power, head_ms=self.head_ms,
            move=self.move, power=self.power, ms=self.ms, move_cm=self.move_cm,
            torso_power=self.torso_power, torso_ms=self.torso_ms,
            arm_paths=self.arm_paths, body_paths=self.body_paths, pose_path=self.pose_path,
            view_path=self.view_path, motion_path=self.motion_path, pose_release=self.pose_release,
        )
        remaining = replace(
            self, idle="", balance=None, contact="", palms=None, gaze=None, neck=None, torso="none",
            arm_paths={}, body_paths={}, view_path=(), motion_path=(), pose_path=(),
            head="none" if self.view_path or self.motion_path or steer else self.head,
            head_degrees=0, move="none", move_cm=0,
        )
        return motion, remaining

    def can_wait_for_speech(self) -> bool:
        """Locomotion, mode changes and continuations keep their own timing."""
        return not (self.idle or self.continue_activity
                    or self.motion_targets().intersection({"view", "move", "contact", "palms"}))

    def is_empty(self) -> bool:
        return (
            not self.has_body_action()
            and self.emotion == "unchanged"
            and self.thinking == "unchanged"
            and self.voice == "unchanged"
            and not self.look
            and not self.memory
            and not self.lookup
            and not self.silence
        )

    def has_body_action(self) -> bool:
        return bool(self.idle or self.blocked or self.motion_targets())

    def takes_body_control(self, dispatched: tuple[str, ...] | None = None) -> bool:
        """An eye movement can coexist with a pose handoff or a pending reach."""
        mode = self.idle if dispatched is None else "idle" in dispatched
        return bool(mode or self.motion_targets(dispatched) - {"gaze"})

    def motion_targets(self, dispatched: tuple[str, ...] | None = None) -> set[str]:
        """Resolve joint targets for a proposed plan or just its accepted channels."""
        if dispatched is None:
            targets = set(self.body_paths) | {f"{side}_arm" for side in self.arm_paths}
            targets.update(name for name, value in (
                ("gesture", self.gesture), ("move", self.move), ("view", self.head),
                ("hand", self.hand_side), ("arm", self.arm_side), ("torso", self.torso),
                ("gaze", self.gaze), ("neck", self.neck), ("balance", self.balance),
                ("contact", self.contact), ("palms", self.palms),
                ("pose_path", self.pose_path), ("view_path", self.view_path), ("motion_path", self.motion_path),
            ) if value and value != "none")
        else:
            targets = set(dispatched) - {"idle", "emotion", "thinking"}
        if "pose_path" in targets:
            targets.update(name for stage in self.pose_path for name in stage.targets)
        if "view_path" in targets:
            targets.add("view")
        if "motion_path" in targets:
            targets.update("view" if step.channel == "head" else step.channel for step in self.motion_path)
        return targets


def _parse_power(value: str, *, default: float = 0.0) -> float:
    normalized = value.strip().lower()
    if normalized in POWER_WORDS:
        return POWER_WORDS[normalized]
    try:
        power = float(normalized)
        return power if math.isfinite(power) else default
    except ValueError:
        return default


def _optional_ms(parts: list[str]) -> int:
    """Legacy direction and preset commands use an optional third field."""
    try:
        return int(float(parts[2])) if len(parts) > 2 else 0
    except (ValueError, OverflowError):
        return 0


def _pose_segments(value: str, *, limit: int = MAX_POSE_STAGES) -> tuple[list[str], bool, int | None]:
    segments = value.lower().split("/")
    hold_tag = segments.pop() if segments[-1] == "hold" or segments[-1].startswith("hold:") else ""
    hold_ms = int(hold_tag.removeprefix("hold:")) if hold_tag.startswith("hold:") else None
    if hold_ms is not None and not 100 <= hold_ms <= MAX_POSE_HOLD_MS:
        raise ValueError("Invalid final hold duration")
    if not 1 <= len(segments) <= limit:
        raise ValueError("Too many pose keyframes")
    return segments, bool(hold_tag), hold_ms


def _pose_duration(value: str, *, maximum: int = 2000) -> int:
    duration = int(value)
    if not MIN_POSE_MS <= duration <= maximum:
        raise ValueError("Invalid pose duration")
    return duration


def _pose_target(values: list[str], minimums: tuple[int, ...], counts: Container[int]) -> PoseTarget:
    if len(values) not in counts:
        raise ValueError("Invalid pose axis count")
    pose = tuple(None if value == "keep" else float(value) for value in values)
    for value, minimum in zip(pose, minimums):
        if value is not None and not minimum <= value <= 1:
            raise ValueError("Pose outside normalized ranges")
    return pose


def _finger_target(pose: PoseTarget, width: int) -> PoseTarget:
    """The two-value shorthand is always grip + index, including in a pose_path."""
    if width == 7 and len(pose) == 2:
        grip, index = pose
        return grip, index, grip, grip, grip, 0., 0.
    return pose


def _parse_pose_path(
    value: str, minimums: tuple[int, ...] = ARM_POSE_MINIMUMS, counts: set[int] | None = None,
    *, fingers: bool = False,
) -> tuple[PoseKeyframe, ...]:
    counts = ARM_POSE_COUNTS if counts is None else counts
    if value.lower() == "release":
        return (PoseKeyframe(ARM_RETURN_MS, (0.0,) * min(counts), release=True),)
    segments, hold, hold_ms = _pose_segments(value)
    frames = []
    for segment in segments:
        duration, *values = segment.split(":")
        pinch = None
        if fingers and values and values[0] == "pinch":
            if len(values) not in (3, 4) or values[1] not in DIGITS[1:] or not 0 <= float(values[2]) <= 15:
                raise ValueError("Invalid pinch target")
            pinch = values[1], float(values[2])
            other = _pose_target(values[3:] or ["keep"], (-1,), {1})
            pose = other * 5 + (None, None)
        else:
            limits = (0, 0) if fingers and len(values) == 2 else minimums
            pose = _pose_target(values, limits, counts)
        frames.append(PoseKeyframe(_pose_duration(duration), pose, pinch=pinch))
    if hold:
        if all(value == 0 for value in frames[-1].pose):
            raise ValueError("Hold requires a non-neutral pose")
        frames.append(replace(frames[-1], duration_ms=hold_ms, hold=True))
    return tuple(frames)


def _parse_coordinated_pose(value: str) -> tuple[PoseStage, ...]:
    value = value.lower()
    segments, hold, hold_ms = _pose_segments(
        value.removesuffix("/release"), limit=MAX_COORDINATED_POSE_STAGES + MAX_POSE_PAUSES,
    )
    if value.endswith("/release") and hold and hold_ms is None:
        raise ValueError("Release after a hold requires a hold duration")
    stages = []
    for segment in segments:
        duration, groups = segment.split(":", 1)
        if duration == "hold":
            duration_ms = int(groups)
            if not 100 <= duration_ms <= MAX_POSE_HOLD_MS:
                raise ValueError("Invalid hold duration")
            stages.append(PoseStage(duration_ms, {}, hold=True))
            continue
        targets = {}
        # A plus immediately after ':' is the sign of an axis, not a new joint.
        for group in re.split(r"(?<!:)\+", groups):
            channel, *values = group.split(":")
            if channel in RETIRED_BODY_AXES:
                continue
            if channel not in COORDINATED_POSE_MINIMUMS:
                raise ValueError(f"Unknown pose channel: {channel[:36]}")
            if channel in targets:
                raise ValueError(f"Duplicate pose channel: {channel}")
            minimums = COORDINATED_POSE_MINIMUMS[channel]
            if channel in FINGER_CHANNELS and len(values) == 2:
                minimums = (0, 0)
            try:
                targets[channel] = _pose_target(values, minimums, range(1, len(minimums) + 1))
            except ValueError as exc:
                raise ValueError(f"{channel}: {exc} (got {len(values)} axes; maximum {len(minimums)})") from exc
        duration_ms = _pose_duration(duration, maximum=6000)
        if targets:
            stages.append(PoseStage(duration_ms, targets))
    if hold:
        stages.append(PoseStage(hold_ms, {}, hold=True))
    transitions = sum(bool(stage.targets) for stage in stages)
    if not transitions:
        raise ValueError("A pose path requires at least one target")
    if transitions > MAX_COORDINATED_POSE_STAGES:
        raise ValueError(f"Too many pose targets (maximum {MAX_COORDINATED_POSE_STAGES})")
    if len(stages) - transitions > MAX_POSE_PAUSES:
        raise ValueError("Too many pose pauses (maximum four)")
    return tuple(stages)


def _parse_torso_trajectory(value: str) -> tuple[PoseStage, ...]:
    segments = []
    for segment in value.split("/"):
        if segment == "release" or segment == "hold" or segment.startswith("hold:"):
            segments.append(segment)
            continue
        first, second, third = segment.split(":")
        first = TORSO_DIRECTION_ALIASES.get(first, first)
        second = TORSO_DIRECTION_ALIASES.get(second, second)
        if first.isdecimal() and second not in TORSO_AXES:
            segments.append(f"{first}:torso:{second}:{third}")
            continue
        duration, direction, power = (first, second, third) if first.isdecimal() else (third, first, second)
        x, y = TORSO_AXES[direction]
        strength = _parse_power(power)
        segments.append(f"{duration}:torso:{x * strength:g}:{y * strength:g}")
    return _parse_coordinated_pose("/".join(segments))


def _parse_view_path(value: str, *, mixed: bool = False) -> tuple[ViewSegment, ...]:
    segments = value.lower().split("/")
    if len(segments) > 6:
        raise ValueError("Too many view segments")
    path = []
    for segment in segments:
        channel = "head"
        if mixed:
            channel, segment = segment.split(":", 1)
            if channel not in {"move", "head", "gaze"}:
                raise ValueError("Unknown motion channel")
        direction, raw_power, raw_ms = segment.split(":")
        power = _parse_power(raw_power, default=math.nan)
        duration_ms = int(raw_ms)
        directions = MOVE_AXES if channel == "move" else HEAD_AXES
        if direction not in directions or not 100 <= duration_ms <= 3000:
            raise ValueError("Invalid direction or duration")
        if not 0 <= power <= 1 or (direction != "center" and power == 0):
            raise ValueError("Invalid view power")
        path.append(ViewSegment(direction, power, duration_ms, channel))
    if sum(segment.duration_ms for segment in path) > 8000:
        raise ValueError("View path exceeds 8 seconds")
    return tuple(path)


def parse_control_line(line: str) -> ActionPlan | None:
    """解析控制行；不是控制行就返回 None（调用方应当把它当正文）。"""
    hit = CONTROL_RE.match(line.strip())
    if not hit:
        return None
    body = hit.group("body")
    fields: dict[str, str] = {}
    value_match = re.search(
        r"(?:^|\s)memory_value=(.*)$",
        body,
        re.IGNORECASE,
    )
    field_body = body[: value_match.start()] if value_match else body
    for token in field_body.split():
        if "=" in token:
            key, value = token.split("=", 1)
            fields[key.strip().lower()] = value.strip()
    if value_match:
        fields["memory_value"] = value_match.group(1).strip()
    plan = ActionPlan()
    plan.silence = body.casefold().split()[:1] == ["silence"]
    plan.declared = plan.silence or not _CONTROL_FIELDS.isdisjoint(fields)
    plan.action_none = (fields.get("action") or "").strip().lower() == "none"
    plan.say = fields.get("say", "").casefold() == "on"
    plan.revise = fields.get("say", "").casefold() == "revise"
    plan.sync_speech = fields.get("sync", "").casefold() == "speech"
    plan.speaker = fields.get("speaker", "")
    if plan.speaker.startswith("ask:"):
        # Preserve spaces in a nickname up to the next control field.
        ask = re.search(r"(?:^|\s)speaker=(ask:[^=]+?)(?=\s+\w+=|$)", field_body)
        plan.speaker = ask.group(1).strip() if ask else ""
    focus = fields.get("focus", "")
    kind, _, subject = focus.partition(":")
    if focus == "clear" or (kind in {"listen", "consider", "act"} and 0 < len(subject) <= 64):
        plan.focus = focus
    plan.continue_activity = fields.get("action", "").casefold() == "continue"
    for channel in ("gaze", "neck"):
        if channel not in fields:
            continue
        try:
            steps = _parse_view_path(fields[channel])
            if len(steps) != 1:
                raise ValueError("Expected one direction")
            setattr(plan, channel, replace(steps[0], channel=channel))
        except ValueError:
            plan.blocked[channel] = f"invalid_{channel}"
    if "view_path" in fields:
        try:
            plan.view_path = _parse_view_path(fields["view_path"])
        except ValueError:
            plan.blocked["view_path"] = "invalid_view_path"
    if "motion_path" in fields:
        try:
            plan.motion_path = _parse_view_path(fields["motion_path"], mixed=True)
        except ValueError:
            plan.blocked["motion_path"] = "invalid_motion_path"
    if "pose_path" in fields:
        try:
            plan.pose_path = _parse_coordinated_pose(fields["pose_path"])
            plan.pose_release = fields["pose_path"].casefold().endswith("/release")
        except ValueError as exc:
            plan.blocked["pose_path"] = f"invalid_pose_path: {str(exc)[:120]}"
    for side in ("left", "right"):
        channel = f"{side}_arm"
        if channel in fields:
            try:
                plan.arm_paths[side] = _parse_pose_path(fields[channel])
            except ValueError:
                plan.blocked[channel] = "invalid_arm_path"
    for channel, axes in BODY_PATH_AXES.items():
        if channel not in fields:
            continue
        try:
            plan.body_paths[channel] = _parse_pose_path(
                fields[channel], tuple(minimum for _, minimum in axes), BODY_AXIS_COUNTS[channel],
                fingers=channel in FINGER_CHANNELS,
            )
        except ValueError:
            plan.blocked[channel] = "invalid_pose_path"
    idle = fields.get("idle", "").lower()
    if idle in {"free", "relaxed", "active", "still"}:
        plan.idle = "free" if idle == "relaxed" else idle
    if "balance" in fields:
        try:
            value = fields["balance"].casefold()
            bias, sway = (0.0, 0.0) if value == "off" else map(float, value.split(":"))
            if not (-1 <= bias <= 1 and 0 <= sway <= 1):
                raise ValueError("Balance outside normalized range")
            plan.balance = BalanceGoal(bias, sway, enabled=value != "off")
        except ValueError:
            plan.blocked["balance"] = "invalid_balance"
    plan.contact = fields.get("contact", "").casefold()
    if "palms" in fields:
        try:
            plan.palms = PalmGoal.parse(fields["palms"], MAX_POSE_HOLD_MS)
        except ValueError:
            plan.blocked["palms"] = "invalid_palm_target"
    plan.emotion = (fields.get("emotion") or "unchanged").lower()
    plan.thinking = (fields.get("thinking") or "unchanged").lower()
    if plan.thinking not in {"on", "off", "unchanged"}:
        plan.thinking = "unchanged"
    plan.gesture = (fields.get("gesture") or "none").lower()
    plan.voice = (fields.get("voice") or "unchanged").lower()
    if plan.voice not in {"on", "off", "unchanged"}:
        plan.voice = "unchanged"
    plan.look = (fields.get("look") or "").strip().lower()
    if body.strip().casefold() == "look":
        plan.look = "scene"
    if plan.look not in {"scene", "avatar", "photo"}:
        plan.look = ""
    plan.memory = (fields.get("memory") or "").strip().lower()
    if plan.memory not in {"remember", "correct", "downgrade", "forget", "pin", "unpin"}:
        plan.memory = ""
    plan.memory_key = fields.get("memory_key", "").strip()
    plan.memory_id = fields.get("memory_id", "").strip()
    plan.memory_value = fields.get("memory_value", "").strip()
    plan.memory_basis = fields.get("memory_basis", "").strip()
    plan.memory_replace_id = fields.get("memory_replace_id", "").strip()
    raw_confidence = fields.get("memory_confidence", "").strip()
    if raw_confidence:
        try:
            plan.memory_confidence = float(raw_confidence)
        except ValueError:
            plan.memory_confidence = None
    plan.lookup = (fields.get("lookup") or "").strip().lower()
    plan.query = fields.get("query", "").strip()
    raw_move = (fields.get("move") or "none").lower()
    plan.activity = fields.get("activity", "")[:80]
    parts = [p for p in raw_move.split(":") if p != ""]
    plan.move = parts[0] if parts else "none"
    if len(parts) > 1 and parts[1].endswith("cm"):
        distance = re.fullmatch(r"([0-9]{1,3})cm", parts[1])
        if len(parts) == 2 and distance and 5 <= int(distance[1]) <= 60:
            plan.move_cm = int(distance[1])
            plan.power = 0.32
        else:
            plan.blocked["move"] = "invalid_move_distance"
            plan.move = "none"
    elif len(parts) > 1:
        plan.power = _parse_power(parts[1])
    plan.ms = _optional_ms(parts)
    raw_head = (fields.get("head") or "none").lower()
    head_parts = [p for p in raw_head.split(":") if p != ""]
    plan.head = head_parts[0] if head_parts else "none"
    if plan.head not in HEAD_AXES:
        plan.head = "none"
    if len(head_parts) > 1 and head_parts[1].endswith(("deg", "°", "度")):
        degrees = re.fullmatch(r"([0-9]{1,3})(?:deg|°|度)", head_parts[1])
        if (len(head_parts) != 2 or plan.head not in {"left", "right"}
                or not degrees or not 1 <= int(degrees[1]) <= 360):
            plan.head = "none"
            plan.blocked["view"] = "invalid_turn_angle"
        else:
            plan.head_degrees = int(degrees[1])
    elif len(head_parts) > 1:
        plan.head_power = _parse_power(head_parts[1], default=math.nan)
        if not 0 <= plan.head_power <= 1:
            # A bare degree count must not be clamped into a timed full-power pulse.
            plan.head = "none"
            plan.head_power = 0.0
            plan.blocked["view"] = "invalid_turn_power_or_missing_deg"
    plan.head_ms = _optional_ms(head_parts)
    raw_torso = (fields.get("torso") or "none").lower()
    torso_parts = [p for p in raw_torso.split(":") if p != ""]
    torso_parts = [TORSO_DIRECTION_ALIASES.get(part, part) for part in torso_parts]
    numeric_torso = len(torso_parts) == 3 and torso_parts[0].isdecimal() and torso_parts[1] not in TORSO_AXES
    if "/" in raw_torso or numeric_torso:
        try:
            if "pose_path" in fields:
                raise ValueError("Multiple pose paths")
            plan.pose_path = _parse_torso_trajectory(raw_torso)
            plan.pose_release = raw_torso.endswith("/release")
        except (KeyError, ValueError):
            plan.blocked["torso"] = "invalid_torso_path"
        torso_parts = []
    if len(torso_parts) == 3 and torso_parts[0].isdecimal():
        duration, direction, power = torso_parts
        torso_parts = [direction, power, duration]
    plan.torso = torso_parts[0] if torso_parts else "none"
    if len(torso_parts) > 3:
        plan.blocked["torso"] = "invalid_torso_path"
        plan.torso = "none"
    elif plan.torso != "none" and plan.torso not in TORSO_AXES:
        plan.blocked["torso"] = "invalid_torso_direction"
        plan.torso = "none"
    if len(torso_parts) > 1:
        plan.torso_power = _parse_power(torso_parts[1])
    plan.torso_ms = _optional_ms(torso_parts)

    raw_hand = (fields.get("hand") or "none").lower()
    hand_parts = [p for p in raw_hand.split(":") if p != ""]
    if len(hand_parts) >= 2 and hand_parts[0] in {"left", "right", "both"}:
        plan.hand_side = hand_parts[0]
        plan.hand_pose = hand_parts[1]
        plan.hand_ms = _optional_ms(hand_parts)

    raw_arm = (fields.get("arm") or "none").lower()
    arm_parts = [p for p in raw_arm.split(":") if p != ""]
    if len(arm_parts) >= 2 and arm_parts[0] in {"left", "right", "both"}:
        plan.arm_side = arm_parts[0]
        plan.arm_pose = arm_parts[1]
        plan.arm_ms = _optional_ms(arm_parts)
    return plan


def parse_body_decision(line: str) -> ActionPlan | None:
    plan = parse_control_line(line)
    if plan is not None:
        return plan
    prefix, closing, trailing = line.strip().partition(">>")
    if closing and parse_control_line(prefix + closing) is not None and re.fullmatch(
        r"[a-z_]+=[^\s<>]+(?:\s+[a-z_]+=[^\s<>]+)*", trailing.strip(), re.IGNORECASE
    ):
        return parse_control_line(prefix + " " + trailing.strip() + closing)
    return None


class Guard:
    """说话频率、长度、脏词、移动权限的兜底。一个真人玩家也会被房间规则约束。"""

    def __init__(self, cfg: Safety, logger: Callable[[str], None] | None = None) -> None:
        self._cfg = cfg
        self._log = logger or (lambda _m: None)
        self._stamps: deque[float] = deque(maxlen=256)

    def allow_speech(self) -> bool:
        now = time.monotonic()
        while self._stamps and now - self._stamps[0] > 60:
            self._stamps.popleft()
        if len(self._stamps) >= self._cfg.rate_per_min:
            self._log(f"[guard] 触发频率上限（{self._cfg.rate_per_min}/分钟），这一句不说了")
            return False
        self._stamps.append(now)
        return True

    @staticmethod
    def strip_tool_parameters(text: str, *, streaming: bool = False) -> str:
        if "<" not in text:
            return text
        text = _TOOL_PARAMETER_RE.sub("", text)
        tail = text.rfind("<")
        if tail >= 0 and (streaming or len(text) - tail >= len("<par")):
            if any(tag.startswith(text[tail:].lower()) for tag in _TOOL_PARAMETER_STARTS):
                return text[:tail]
        return text

    @staticmethod
    def strip_control_lines(text: str, *, streaming: bool = False) -> str:
        """Remove internal controls wherever they appear. Never execute embedded commands."""
        text = Guard.strip_tool_parameters(text, streaming=streaming)
        if streaming:
            text = text.rstrip("<")
        if "<<" not in text:
            return text

        def visible(match: re.Match[str]) -> str:
            indent, body, closing, suffix = match.groups()
            body = body.strip().casefold()
            if closing != ">>" and (streaming or body in _CONTROL_FIELDS):
                return ""
            control = (body.split(maxsplit=1)[:1] == ["silence"] or body == "look"
                       or not _CONTROL_FIELDS.isdisjoint(_CONTROL_KEY.findall(body)))
            if not control:
                return match[0]  # Includes speech/display section markers.
            if indent is not None:
                return ""
            return suffix.lstrip(" \t") if text[match.start() - 1].isspace() else suffix

        cleaned = _CONTROL_SPAN.sub(visible, text)
        return cleaned.strip() if cleaned != text else text

    @staticmethod
    def has_control_payload(text: str) -> bool:
        return any((quoted or bare).casefold() in _CONTROL_FIELDS
                   for quoted, bare in _RAW_FIELD.findall(text))

    def clean_speech(self, text: str) -> str:
        """Filter the complete utterance before applying any caption length limit."""
        cleaned = self.strip_control_lines(text)
        if self.has_control_payload(cleaned):
            return ""
        for word in self._cfg.banned_words:
            if word and word in cleaned:
                cleaned = cleaned.replace(word, "……")
        return cleaned

    def clean_text(self, text: str) -> str:
        cleaned = self.clean_speech(text)
        limit = max(8, self._cfg.max_line_chars)
        if len(cleaned) > limit:
            cleaned = cleaned[:limit].rstrip() + "…"
        return cleaned

    def clamp(self, plan: ActionPlan) -> ActionPlan:
        guarded = replace(plan, blocked=dict(plan.blocked))
        if not self._cfg.allow_move:
            if guarded.move != "none":
                guarded.blocked["move"] = "movement_disabled"
            guarded.move = "none"
        elif guarded.move not in MOVE_AXES:
            if guarded.move != "none":
                guarded.blocked["move"] = "unknown_move"
            guarded.move = "none"
        else:
            guarded.power = max(
                0.05,
                min(self._cfg.move_max_power, guarded.power or 0.5),
            )
            guarded.ms = max(
                150,
                self._cfg.move_max_ms if guarded.move_cm else min(self._cfg.move_max_ms, guarded.ms or DEFAULT_MOVE_MS),
            )
        if guarded.head not in HEAD_AXES:
            guarded.head = "none"
            guarded.head_degrees = 0
        elif guarded.head_degrees:
            if guarded.head not in {"left", "right"} or not 1 <= guarded.head_degrees <= 360:
                guarded.blocked["view"] = "invalid_turn_angle"
                guarded.head, guarded.head_degrees = "none", 0
            guarded.head_power = min(.8, self._cfg.head_max_power)
            guarded.head_ms = self._cfg.head_max_ms
        else:
            guarded.head_power = max(
                0.0,
                min(
                    self._cfg.head_max_power,
                    guarded.head_power or 0.6,
                ),
            )
            guarded.head_ms = max(
                100,
                min(self._cfg.head_max_ms, guarded.head_ms or DEFAULT_HEAD_MS),
            )
        guarded.view_path = tuple(
            replace(
                segment,
                power=min(segment.power, self._cfg.head_max_power),
                duration_ms=min(segment.duration_ms, self._cfg.head_max_ms),
            )
            if segment.direction != "center" else segment
            for segment in guarded.view_path
        )
        guarded.motion_path = tuple(
            replace(
                segment,
                power=min(segment.power, self._cfg.move_max_power if segment.channel == "move" else self._cfg.head_max_power),
                duration_ms=min(segment.duration_ms, self._cfg.move_max_ms if segment.channel == "move" else self._cfg.head_max_ms),
            )
            if segment.direction != "center" and segment.channel != "gaze" else segment
            for segment in guarded.motion_path
        )
        if guarded.neck is not None:
            guarded.neck = replace(
                guarded.neck,
                power=min(guarded.neck.power, self._cfg.head_max_power),
                duration_ms=min(guarded.neck.duration_ms, self._cfg.head_max_ms),
            )
        if guarded.torso not in TORSO_AXES:
            guarded.torso = "none"
        else:
            guarded.torso_power = max(
                0.0,
                min(
                    self._cfg.torso_max_power,
                    guarded.torso_power or 0.5,
                ),
            )
            guarded.torso_ms = max(
                100,
                min(
                    self._cfg.torso_max_ms,
                    guarded.torso_ms or DEFAULT_TORSO_MS,
                ),
            )
        if guarded.hand_ms:
            guarded.hand_ms = max(
                100,
                min(self._cfg.pose_max_ms, guarded.hand_ms),
            )
        if guarded.arm_ms:
            guarded.arm_ms = max(
                100,
                min(self._cfg.pose_max_ms, guarded.arm_ms),
            )
        if guarded.hand_side not in {"left", "right", "both", "none"}:
            guarded.hand_side = "none"
            guarded.hand_pose = ""
        if guarded.arm_side not in {"left", "right", "both", "none"}:
            guarded.arm_side = "none"
            guarded.arm_pose = ""
        return guarded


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


@dataclass
class _Travel:
    direction: str
    metres: float
    power: float
    distance: float = 0.0
    last_tick: float | None = None
    started: float | None = None
    stopping: float | None = None
    result: str = ""


@dataclass
class _MotionAxis:
    current: float = 0.0
    target: float = 0.0
    until: float = 0.0
    starts_at: float = 0.0
    starts_after_pose: float = 0.0

    def reset(self) -> None:
        self.current = self.target = self.until = 0.0
        self.starts_at = self.starts_after_pose = 0.0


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
        self._gesture_task: asyncio.Task[None] | None = None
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
        self._pose_paths: dict[str, tuple[float, PoseValues, tuple[PoseKeyframe, ...]]] = {}
        self._last_pose_tick: float | None = None
        self._last_pose_gap = 0.0
        self._pose_time_offset = 0.0
        self._pose_velocity: dict[str, tuple[float, PoseValues]] = {}
        self._held_poses: dict[str, float] = {}
        self._contact: ContactAction | None = None
        self._contact_result = ""
        self._arm_hold_activities: dict[str, str] = {}
        self._on_arm_hold = on_arm_hold
        self._pose_values: dict[str, PoseValues] = {}
        self._standing_pose: dict[str, PoseValues] = {}
        self._balance = PostureController()
        self._standing_support = avatar.support_entry if avatar.capabilities.get("planted_stance") else ()
        self._listening = False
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
        self._avatar_readback: dict[str, tuple[float, float]] = {}
        self._avatar_sample: tuple[float, dict[str, float]] = (0., {})
        # OSC emits changes. The periodic query already returns the full
        # tree, so refresh held joints from the same sample as moving ones.
        tracked = (
            *WORLD_MOTION_PARAMETERS, "AngularY", *(name for name, _ in avatar.foot_ground.values()),
            *(name for group in self._pose_path_params.values() for name in group),
            *self._neck_params, avatar.torso_horizontal_param, avatar.torso_vertical_param,
            *avatar.body_sensors,
        )
        self.motion_feedback_parameters = tuple(dict.fromkeys(name for name in tracked if name))
        self._readback_params = frozenset(self.motion_feedback_parameters)
        self._travel: _Travel | None = None
        self._turn: AngleTurn | None = None
        self._turn_brake_trim = 0.
        self._turn_result = ""
        self._travel_result = ""
        self._support_lost_since: float | None = None
        self._stance_result = ""
        self._last_body_sensor_hit: dict[str, float] = {}
        self._idle_mode = "active"
        self._arm_idle_timer: asyncio.TimerHandle | None = None
        self._arm_focus: Callable[[], str] | None = None
        self._idle_arm_side = ""
        self._on_motion_settled = on_motion_settled
        self._pose_tasks: dict[str, asyncio.Task[None]] = {}
        self._move_vertical = _MotionAxis()
        self._move_horizontal = _MotionAxis()
        self._head_horizontal = _MotionAxis()
        self._head_vertical = _MotionAxis()
        self._torso_horizontal = _MotionAxis()
        self._torso_vertical = _MotionAxis()
        self._neck_axes = (_MotionAxis(), _MotionAxis())
        self._input_axes = (
            self._move_vertical, self._move_horizontal, self._head_horizontal,
            self._head_vertical,
        )
        self._torso_axes = (self._torso_horizontal, self._torso_vertical)
        self._joint_axes = {"neck": self._neck_axes, "torso": self._torso_axes}
        self._coordinated_params = avatar.coordinated_pose_axes
        self._pose_path_params.update(
            (channel, self._coordinated_params[channel])
            for channel in self._joint_axes if channel in self._coordinated_params
        )
        self._balance_channels = {channel for channel in BALANCE_CHANNELS if self._pose_path_params.get(channel)}
        if self._neck_params and "torso" in self._balance_channels:
            self._balance_channels.add("neck")
        self._motion_axes = (*self._input_axes, *self._torso_axes, *self._neck_axes)
        self._last_motion = (0.0,) * len(self._input_axes)
        self._last_torso = (0.0, 0.0)
        self._last_neck = (0.0, 0.0)
        self._tick_s = avatar.motion_tick_ms / 1000
        # On Windows an event-loop timeout can miss a whole video frame.
        # Keep short waits independent of model, audio and disk workers.
        self._motion_timer = (ThreadPoolExecutor(1, thread_name_prefix="motion-timer")
                              if sys.platform == "win32" and self._tick_s < 1 / 60 else None)
        self._ramp_s = max(self._tick_s, avatar.motion_ramp_ms / 1000)
        self._current_emotion = ""
        self._current_thinking: bool | None = None
        self._gesture_param = ""
        self._gesture_reset: int | bool = False
        self._gesture_name = ""
        self._gesture_until = 0.0
        self._pose_state: dict[str, tuple[str, str, float]] = {}
        self._motion_request: dict[str, tuple[str, float]] = {}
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
                    pose = _finger_target(pose, width)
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
                axes, source = self._arm_estimate(time.monotonic(), relative)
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
                self._pose_paths[key] = started, start, (*path[:at_target], pause, *tail)
        prediction = "标定预计" + self._arm_model.result(goal, axes)
        owned = tuple(key.removesuffix("_arm") for key in stages[0].targets)
        self._palm_hold = _PalmHold(goal, started, arrival, arrival + goal.hold_ms / 1000, prediction, owned)
        self._palm_result = ""
        return self._palm_hold

    def _arm_readback(
        self, now: float, since: float = 0., side: str = "", fingers: tuple[str, ...] = (),
    ) -> PoseValues:
        params = self._arm_model.parameters if self._arm_model else ()
        if side:
            params = params[:6] if side == "left" else params[6:]
        arm_count = len(params)
        params = (*params, *(p for key in fingers for p in self._pose_path_params[key]))
        if not params:
            return ()
        if axes := self._joint_sample(params, now, since):
            # Do not mistake a saturated calibration boundary for a measured pose.
            low = 0. if self._finger_model and self._finger_model.width == 2 else -1.
            if (all((0. if i % 6 < 2 else -1.) <= v <= 1. for i, v in enumerate(axes[:arm_count]))
                    and all(low <= v <= 1. for v in axes[arm_count:])):
                return axes
        return ()

    def _joint_sample(self, params, now: float, since: float = 0.) -> PoseValues:
        # A single changed OSC axis can put the latest readings too far
        # apart. Fall back to one intact query, never fill its holes with
        # commanded joints or with samples from before a hold.
        if not params:
            return ()
        earliest = max(since, now - FEEDBACK_MAX_AGE)
        if all(name in self._avatar_readback for name in params):
            readings = [self._avatar_readback[name] for name in params]
            stamps = [stamp for _, stamp in readings]
            if min(stamps) >= earliest and max(stamps) <= now and max(stamps) - min(stamps) <= .08:
                return tuple(value for value, _ in readings)
        stamp, sample = self._avatar_sample
        if earliest <= stamp <= now and all(name in sample for name in params):
            return tuple(sample[name] for name in params)
        return ()

    def _observed_arm(self, side: str, now: float) -> PoseValues:
        # Balance and contacts also run on avatars without a shoulder calibration.
        axes = self._joint_sample(self._arm_params[side], now)
        return axes if all((0. if i < 2 else -1.) <= v <= 1. for i, v in enumerate(axes)) else ()

    def _observe_palms(self, now: float, pose_now: float) -> None:
        hold = self._palm_hold
        if not hold:
            return
        if any(self._held_poses.get(key) != hold.started
               and (not (path := self._pose_paths.get(key)) or path[0] != hold.started)
               for key in hold.channels):
            self._palm_result = "上次掌面定位中途被接替。"
        elif pose_now < hold.end:
            if pose_now >= hold.arrival:
                channels = tuple(t.side + "_fingers" for t in hold.goal.targets if t.tip_local)
                sample = self._arm_readback(now, now - (pose_now - hold.arrival), hold.goal.side, channels)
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
        return tuple(x for side in sides
                     for x in (*self._pose_start(side), *self._pose_start(side + "_shoulder")))

    def _arm_estimate(self, now: float, sides: tuple[str, ...] = ("left", "right")) -> tuple[PoseValues, str]:
        if axes := self._arm_readback(now, side=sides[0] if len(sides) == 1 else ""):
            return axes, "参数回读"
        if all(side in self._pose_values for side in sides):
            return self._arm_positions(sides), "控制器发出值"
        return (), ""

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

    def _finger_state(self, now: float):
        for key in FINGER_CHANNELS:
            side = key.removesuffix("_fingers")
            # Never splice old finger echoes into a new arm pose, or vice versa.
            sample = self._arm_readback(now, side=side, fingers=(key,))
            pose = sample[-self._finger_model.width:] if sample else self._pose_values.get(key, ())
            if not pose:
                continue
            hand = None
            if self._arm_model and (sample or side in self._pose_values):
                axes = sample[:6] if sample else self._arm_positions((side,))
                hand = getattr(self._arm_model, side).forward(axes)
            yield self._finger_model.describe(side, pose, hand, "参数回读" if sample else "控制器发出值")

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
                self._travel = None
                self.cancel_view_path()
                self.release_gaze()
                for axis in self._motion_axes:
                    self._set_motion(axis, 0.0, 0)
                self._motion_request.clear()
                if self._gesture_param:
                    if self._gesture_task:
                        self._gesture_task.cancel()
                    self._osc.set_param(self._gesture_param, self._gesture_reset)
                    self._gesture_param = ""
                    self._gesture_name = ""
                    self._gesture_until = 0.0
                self._reset_poses()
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
            if not self._ground_speed_ready(now) or not self._feedback("Grounded", now):
                out.requested.append("move")
                out.blocked["move"] = ("player_airborne" if self._feedback("Grounded", now) == 0
                                   else "missing_live_ground_or_velocity")
                plan = replace(plan, move="none")
        starts_walking = (self._safety.allow_move and plan.move in MOVE_AXES) or (
            "motion_path" in out.dispatched and any(step.channel == "move" for step in path)
        )
        walking = starts_walking or self._locomotion_active()
        return plan, walking

    def _needs_free_leg(self, channels: Container[str]) -> bool:
        """A leg-only request must first unload a planted pair of feet."""
        entry = self._avatar.support_entry
        if not entry or "pelvis" in channels or not any(leg in channels for leg in LEG_CHANNELS):
            return False
        if not all(leg in self._pose_path_params for leg in LEG_CHANNELS):
            return False
        pelvis = self._pose_values.get("pelvis")
        # A squat may have been queued but not yet crossed the plant depth.
        return bool(self._standing_support or "pelvis" in self._pose_paths or (pelvis and pelvis[2] >= entry[0]))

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
            out.record("gesture", self._pulse_gesture(plan.gesture), f"gesture={plan.gesture}")

    def _apply_direction(self, plan: ActionPlan, out: _Dispatch) -> None:
        if plan.move != "none" and self._safety.allow_move:
            out.requested.append("move")
            vertical, horizontal = MOVE_AXES[plan.move]
            stance_end = self._settle_stance_for_move()
            now = time.monotonic()
            ready = max(now, self._pose_deadline_on_wall(stance_end, now))
            self._travel = _Travel(plan.move, plan.move_cm / 100, plan.power) if plan.move_cm else None
            self._travel_result = ""
            self._motion_request["move"] = (
                plan.move,
                ready + plan.ms / 1000,
            )
            self._set_motion(
                self._move_vertical,
                vertical * plan.power,
                plan.ms,
                starts_at=ready,
                starts_after_pose=stance_end,
            )
            self._set_motion(
                self._move_horizontal,
                horizontal * plan.power,
                plan.ms,
                starts_at=ready,
                starts_after_pose=stance_end,
            )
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
                self._motion_request.pop("head", None)
                for axis in (self._head_horizontal, self._head_vertical):
                    self._set_motion(axis, 0, 0)
                self._head_vertical.current = 0.
                if self._avatar.head_horizontal_param or not self._avatar.angular_y_scale:
                    out.blocked["view"] = "angle_turn_unavailable"
                elif self._feedback("AngularY", now) is None:
                    out.blocked["view"] = "missing_live_angular_velocity"
                elif (plan.head_power <= 0 or plan.head_ms <= 0
                      or (self._avatar.turn_max_dps and plan.head_power <= self._avatar.turn_deadzone)):
                    out.blocked["view"] = "turn_disabled"
                else:
                    self._head_horizontal.until = now + plan.head_ms / 1000
                    self._turn = AngleTurn(
                        HEAD_AXES[plan.head][0] * plan.head_degrees, now, self._head_horizontal.until,
                        plan.head_power, self._avatar.look_horizontal_min_power,
                        brake_trim=self._turn_brake_trim,
                        deadzone=self._avatar.turn_deadzone, max_dps=self._avatar.turn_max_dps,
                    )
                    out.dispatched.append("view")
                    out.details.append(f"head={plan.head}:{plan.head_degrees}deg")
            else:
                horizontal_power = self._set_view(
                    ViewSegment(plan.head, plan.head_power, plan.head_ms), now + plan.head_ms / 1000,
                )
                out.dispatched.append("view")
                out.details.append(f"head={plan.head}:{plan.head_power:g}:{plan.head_ms}")
                if horizontal_power != HEAD_AXES[plan.head][0] * plan.head_power:
                    out.details.append(f"view_axis={horizontal_power:g}")
        if (
            plan.torso != "none"
            and self._avatar.capabilities.get("torso", False)
            and self._avatar.torso_horizontal_param
            and self._avatar.torso_vertical_param
        ):
            out.requested.append("torso")
            horizontal, vertical = TORSO_AXES[plan.torso]
            target = (horizontal * plan.torso_power, vertical * plan.torso_power)
            self._set_timed_joint("torso", target, plan.torso_ms)
            out.dispatched.append("torso")
            out.details.append(
                f"torso={plan.torso}:{plan.torso_power:g}:{plan.torso_ms}"
            )
        elif plan.torso != "none" and not self._avatar.capabilities.get(
            "torso",
            False,
        ):
            out.requested.append("torso")
            out.blocked["torso"] = "torso_unsupported"
        elif plan.torso != "none":
            out.requested.append("torso")
            out.blocked["torso"] = "missing_torso_parameter"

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
                outcome = self._start_pose(channel, side, pose, duration or DEFAULT_POSE_MS)
            out.record(channel, outcome, f"{channel}={side}:{pose}")

    def _apply_joint_paths(self, plan: ActionPlan, out: _Dispatch, walking: bool) -> None:
        started_direct_pose = False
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
                started_direct_pose = True
                notify_during_hold = is_arm and plan.activity and frames[-1].hold
                if notify_during_hold:
                    self._arm_hold_activities[side] = plan.activity
                elif frames[-1].duration_ms is not None and not frames[-1].release:
                    notify_after_release = True
                frames = self._set_pose_path(side, frames, return_to_neutral=True)
                out.dispatched.append(channel)
                targets = "/".join(
                    ("hold" if frame.duration_ms is None else f"hold:{frame.duration_ms}") if frame.hold else
                    ":".join([str(frame.duration_ms), *(f"{value:g}" for value in frame.pose)])
                    for frame in frames
                )
                out.details.append(f"{channel}={targets}")
                self._start_motion()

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
        if directed_motion or started_direct_pose:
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
        """Retain one coherent query alongside the stream of per-axis changes."""
        sample = {}
        for name, value in readings.items():
            valid = self.note_avatar_parameter(name, value, observed_at=observed_at)
            if valid is not None:
                sample[name] = valid
        if observed_at >= self._avatar_sample[0] and sample.keys() - {"AngularY"}:
            self._avatar_sample = observed_at, sample

    def note_avatar_parameter(self, name: str, value: object, *, observed_at: float | None = None) -> float | None:
        if (
            name in self._readback_params
            and isinstance(value, (int, float))
            and (not isinstance(value, bool) or name == "Grounded" or name in self._avatar.body_sensors)
            and math.isfinite(value)
            and (name not in self._avatar.body_sensors or 0 <= value <= 1)
        ):
            now = time.monotonic() if observed_at is None else observed_at
            previous = self._avatar_readback.get(name)
            if not previous or previous[1] <= now:
                self._avatar_readback[name] = (float(value), now)
                if name == "AngularY" and self._turn:
                    self._turn.observe(float(value) * self._avatar.angular_y_scale, now)
                if name in self._avatar.body_sensors and value > BODY_SENSOR_HIT_THRESHOLD:
                    self._last_body_sensor_hit[name] = now
            return float(value)
        return None

    def clear_avatar_readback(self) -> None:
        self._pending_palms = None
        self._palm_hold = None
        self._palm_result = ""
        self._end_turn(time.monotonic(), "清空游戏回读")
        self._turn_brake_trim = 0.
        self._turn_result = ""
        self._avatar_readback.clear()
        self._avatar_sample = (0., {})
        self._last_body_sensor_hit.clear()
        self._support_lost_since = None
        self._stance_result = self._travel_result = ""

    @property
    def tracking_turn(self) -> bool:
        return self._turn is not None

    @property
    def tracking_motion(self) -> bool:
        return bool(self._palm_hold or self._contact or self._locomotion_active() or "foot_lift" in self._pose_paths)

    def _feedback(self, name: str, now: float) -> float | None:
        reading = self._avatar_readback.get(name)
        return reading[0] if reading and 0 <= now - reading[1] <= FEEDBACK_MAX_AGE else None

    def _ground_speed_ready(self, now: float) -> bool:
        return all(self._feedback(name, now) is not None for name in WORLD_MOTION_PARAMETERS)

    def _foot_clearance(self, side: str, now: float) -> float | None:
        sensor = self._avatar.foot_ground.get(side)
        if sensor is None:
            return None
        name, rest = sensor
        value = self._feedback(name, now)
        return max(0.0, value - rest) if value is not None and 0.01 <= value <= 1.0 else None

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
        """Current body-relative cues. No action history, intention or inferred contact."""
        now = time.monotonic() if now is None else now
        lines = []
        model = self._arm_model
        if model:
            axes, source = self._arm_estimate(now)
            if axes:
                lines.append(model.describe(axes, source, show_tips=not self._finger_model, brief=not detailed))
            else:
                for side, label in (("left", "左手"), ("right", "右手")):
                    sample, origin = self._arm_estimate(now, (side,))
                    if not sample:
                        continue
                    hand = getattr(model, side).forward(sample)
                    lines.append(f"按{origin}估计，{label}{model.placement(side, hand)}。")

        def measured(channel):
            params = self._pose_path_params.get(channel, ())
            values = self._joint_sample(params, now)
            return values if all(-1. <= value <= 1. for value in values) else ()

        cues = []
        if torso := measured("torso"):
            yaw, tilt = torso
            if abs(yaw) >= .18:
                cues.append("上身右转" if yaw > 0 else "上身左转")
            if abs(tilt) >= .15:
                cues.append("上身前俯" if tilt > 0 else "上身后仰")
        if (waist := measured("waist")) and abs(waist[0]) >= .18:
            cues.append("腰向右弯" if waist[0] > 0 else "腰向左弯")
        if self._ground_speed_ready(now) and math.hypot(
                self._feedback("VelocityX", now), self._feedback("VelocityZ", now)) > .05:
            cues.append("正在移动")
        elif self._feedback("Grounded", now) == 0:
            cues.append("整体离地")
        elif not self._locomotion_active():
            if pelvis := measured("pelvis"):
                if abs(pelvis[0]) >= .2:
                    cues.append("骨盆偏右" if pelvis[0] > 0 else "骨盆偏左")
                if pelvis[2] >= .15 and self._avatar.pelvis_drop_cm and not detailed:
                    depth, _ = _map_travel(self._avatar.pelvis_drop_cm, pelvis[2])
                    cues.append(f"骨盆下沉约{depth:.1f}厘米")
            knees = [label for channel, label in (("left_leg", "左"), ("right_leg", "右"))
                     if (leg := measured(channel)) and leg[1] >= .25]
            if knees:
                cues.append(("双" if len(knees) == 2 else knees[0]) + "膝弯曲")
            if not detailed:
                for side, label in (("left_leg", "左脚"), ("right_leg", "右脚")):
                    gap = self._foot_clearance(side, now)
                    if gap is not None and gap >= .02:
                        cues.append(f"{label}下方约{gap * 100:.0f}厘米")
        if cues:
            lines.append("按游戏回读估计，" + "，".join(cues) + "。")
        return "".join(lines)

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
        if self._finger_model:
            lines.extend(self._finger_state(now))
        ground = self._feedback("Grounded", now)
        if ground is not None:
            lines.append("游戏回读：角色整体着地。" if ground else "游戏回读：角色整体离地。")
        if self._ground_speed_ready(now):
            speed = math.hypot(self._feedback("VelocityX", now), self._feedback("VelocityZ", now))
            unit = "，可按厘米设定短距离移动" if ground else ""
            lines.append(f"游戏回读：平面速度 {speed:.2f} 米/秒{unit}。")
        feet = [(label, self._foot_clearance(side, now))
                for label, side in (("左脚", "left_leg"), ("右脚", "right_leg"))]
        clearance = [f"{label}下方约 {gap * 100:.0f} 厘米" for label, gap in feet if gap is not None]
        if clearance:
            lines.append("脚下地面：" + "，".join(clearance) + "。")
        if self._travel:
            lines.append(f"移动目标 {self._travel.metres * 100:g} 厘米，按速度估计已移 {self._travel.distance * 100:.0f} 厘米。")
        elif include_history and self._travel_result:
            lines.append(self._travel_result)
        if include_history and self._stance_result:
            lines.append(self._stance_result)
        pose_axes = self._avatar.coordinated_pose_axes
        pelvis_axes = pose_axes.get("pelvis", ())
        if self._avatar.pelvis_drop_cm and len(pelvis_axes) >= 3:
            drop = self._feedback(pelvis_axes[2], now)
            if drop is not None and 0 <= drop <= 1:
                depth, _ = _map_travel(self._avatar.pelvis_drop_cm, drop)
                lines.append(f"按骨盆回读和站姿标定，预计比直立时下沉{depth:.1f}厘米。")
        if {"left_leg", "right_leg", "pelvis"} <= pose_axes.keys():
            lines.append("两侧均已接入屈膝和骨盆下沉，可以用 pose_path 组合出下蹲、起身。")
        if all(len(pose_axes.get(channel, ())) == 4 for channel in LEG_CHANNELS):
            lines.append("两腿第四轴可分别向外打开，0 为原站距。")
        if self._avatar.has_foot_placement:
            lines.append("通过 pose_path 改站距时，控制器会换重心、逐只抬脚移动并落地。")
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
            remaining = max(0, round((self._pose_handoff.end - pose_now) * 1000))
            next_step = "下一段已排好" if self._pose_handoff.following else (
                "正在执行本段" if remaining else "正在收势"
            )
            label = self._pose_handoff.activity or "自主动作"
            lines.append(f"当前身体活动：{label}，{next_step}，约 {remaining}ms 到衔接点。")
        if self._gaze_direction:
            lines.append(f"眼球输入：{self._gaze_direction}。")
        if self._turn:
            lines.append(self._turn.describe())
        elif include_history and self._turn_result:
            lines.append("上次按角度转向。" + self._turn_result)
        if not self._avatar.head_horizontal_param and self._avatar.angular_y_scale:
            if self._feedback("AngularY", now) is not None:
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
                f"水平轴目标 {self._head_horizontal.target:g}。"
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
        for side, params in self._pose_path_params.items():
            is_arm = side in self._arm_params
            channel = f"{side}_arm" if is_arm else side
            if is_arm:
                labels = ARM_AXIS_LABELS
            elif side in self._joint_axes:
                labels = ("左右", "上下" if side == "neck" else "前后")
            elif side == "foot_lift":
                labels = ("抬脚，负值左脚，正值右脚",)
            else:
                labels = tuple(label for label, _ in self._avatar.body_layout(side))
            if not params:
                lines.append(f"{channel}：当前配置未接入连续控制。")
                continue
            pose = self._pose_values.get(side)
            path = self._pose_paths.get(side)
            held_since = self._held_poses.get(side)
            measured = [self._feedback(name, now) for name in params]
            if is_arm or path or held_since is not None or any(measured) or (pose and any(pose)):
                # Prefer observed axes. Repeat a command only if the game
                # hasn't echoed it, or the displayed values disagree.
                readings = [f"{label} {v:.2f}" for label, v in zip(labels, measured) if v is not None]
                if readings:
                    lines.append(f"{channel} Avatar 参数回读：{'，'.join(readings)}。")
                else:
                    lines.append(f"{channel} 已配置，暂无近期 Avatar 参数回读。")
                sent = [f"{label} {v:.2f}" for label, v, actual in zip(labels, pose or (), measured)
                        if actual is None or round(actual, 2) != round(v, 2)]
                if sent:
                    lines.append(f"{channel} 最近发送值：{'，'.join(sent)}。")
            if held_since is not None:
                elapsed = max(0, round(pose_now - held_since))
                lines.append(f"{channel} 正在跨回合保持目标，约 {elapsed} 秒前下达，可继续调整或主动释放。")
            elif path is not None:
                started, _, frames = path
                remaining = max(0, round(sum(frame.duration_ms or 0 for frame in frames) - (pose_now - started) * 1000))
                end = "到达并保持目标" if frames[-1].duration_ms is None else "结束"
                lines.append(f"{channel} 轨迹正在执行，约 {remaining}ms 后{end}。")
                if self.can_continue_arm(side, started, now=now):
                    lines.append(f"{channel} 正在保持姿势，可以从当前发送值续接，也可以释放。")
        if self._avatar.body_sensors:
            for name, label in self._avatar.body_sensors.items():
                if name in contact_sensors:
                    continue
                reading = self._avatar_readback.get(name)
                if reading is None:
                    lines.append(f"身体感知区域「{label}」尚无游戏回读。")
                else:
                    value, received = reading
                    state = "有命中" if value > BODY_SENSOR_HIT_THRESHOLD else "无命中"
                    age = max(0, round(now - received))
                    last_hit = self._last_body_sensor_hit.get(name, -math.inf)
                    history = ""
                    if state == "无命中" and now - last_hit <= BODY_SENSOR_HISTORY_S:
                        history = f"此前约 {max(0, round(now - last_hit))} 秒前命中过。"
                    freshness = "，当前接触未知" if now - received > 2.0 else ""
                    lines.append(f"身体感知区域「{label}」最近回读{state}（{age} 秒前{freshness}）。{history}")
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

        transient = bool(self._turn or self._view_path or self._pose_paths or self._held_poses or self._gaze_direction)
        if (
            self._gesture_name
            and self._gesture_task is not None
            and not self._gesture_task.done()
            and now < self._gesture_until
        ):
            remaining = max(0, int((self._gesture_until - now) * 1000))
            lines.append(
                f"手势：{self._gesture_name}，约 {remaining}ms 后结束"
            )
            transient = True

        for key in sorted(self._pose_state):
            pose, side, until = self._pose_state[key]
            remaining = max(0, int((until - now) * 1000))
            if remaining <= 0:
                self._pose_state.pop(key, None)
                continue
            kind = "手型" if key.startswith("hand:") else "手臂"
            lines.append(
                f"{kind}：{side} {pose}，约 {remaining}ms 后恢复默认"
            )
            transient = True

        motion_axes = {
            "move": (self._move_vertical, self._move_horizontal),
            "head": (self._head_horizontal, self._head_vertical),
        }
        motion_labels = {
            "move": "移动",
            "head": "朝向与镜头输入",
        }
        for channel in motion_axes:
            request = self._motion_request.get(channel)
            if request is None:
                continue
            label, until = request
            axes = motion_axes[channel]
            if channel == "move":
                until = max(self._axis_deadline(axis, now) for axis in axes)
            moving = any(abs(axis.current) > 0.0001 for axis in axes)
            if now < until:
                remaining = max(0, int((until - now) * 1000))
                lines.append(
                    f"{motion_labels[channel]}：{label}，"
                    f"约 {remaining}ms 后释放输入"
                )
                transient = True
            elif moving:
                lines.append(f"{motion_labels[channel]}：正在释放输入")
                transient = True
            else:
                self._motion_request.pop(channel, None)

        if not transient:
            lines.append("临时动作：无")
        return "\n".join(lines)

    def note_avatar_change(self) -> None:
        """Discard state that belonged to the previous Avatar."""
        self._cancel_action_tasks()
        self._contact = None
        self._travel = None
        self._contact_result = ""
        self._pose_paths.clear()
        self._last_pose_tick = None
        self._last_pose_gap = 0.0
        self._pose_time_offset = 0.0
        self._pose_velocity.clear()
        self._held_poses.clear()
        self._arm_hold_activities.clear()
        self._pose_values.clear()
        self._standing_pose.clear()
        self._balance = PostureController()
        self._balance.goal = self._default_balance
        self._idle_arm_side = ""
        self.clear_avatar_readback()
        self._current_emotion = ""
        self._current_thinking = None
        self._gesture_param = ""
        self._gesture_name = ""
        self._gesture_until = 0.0
        self._pose_state.clear()
        self._motion_request.clear()
        self._last_action_summary = ""
        self._last_blocked_summary = ""
        for axis in self._motion_axes:
            axis.reset()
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

    def _pulse_gesture(self, gesture: str) -> tuple[bool, str]:
        param = self._avatar.gesture_params.get(gesture)
        if not param:
            return False, "missing_gesture_parameter"
        if self._gesture_task and not self._gesture_task.done():
            self._gesture_task.cancel()
            if self._gesture_param and self._gesture_param != param:
                self._osc.set_param(self._gesture_param, self._gesture_reset)
        self._gesture_param = param
        self._gesture_name = gesture
        self._gesture_until = time.monotonic() + DEFAULT_GESTURE_MS / 1000
        value = self._avatar.gesture_values.get(gesture, True)
        self._gesture_reset = False if isinstance(value, bool) else 0
        self._gesture_task = asyncio.create_task(self._pulse(param, value))
        return True, ""

    async def _pulse(
        self,
        param: str,
        value: int | bool,
        ms: int = DEFAULT_GESTURE_MS,
    ) -> None:
        task = asyncio.current_task()
        try:
            self._osc.set_param(param, value)
            await asyncio.sleep(ms / 1000)
            if self._gesture_task is task:
                self._osc.set_param(param, self._gesture_reset)
        finally:
            if self._gesture_task is task:
                self._gesture_param = ""
                self._gesture_name = ""
                self._gesture_until = 0.0

    def _set_motion(
        self,
        axis: _MotionAxis,
        target: float,
        duration_ms: int,
        *,
        starts_at: float = 0.0,
        starts_after_pose: float = 0.0,
    ) -> None:
        axis.target = target
        axis.starts_at = starts_at
        axis.starts_after_pose = starts_after_pose
        axis.until = max(time.monotonic(), starts_at) + max(0.0, duration_ms / 1000)

    def _set_view(self, segment: ViewSegment, deadline: float) -> float:
        horizontal, vertical = HEAD_AXES[segment.direction]
        horizontal_power = horizontal * segment.power
        if horizontal and not vertical:
            self._head_vertical.current = 0.
        if horizontal_power and not self._avatar.head_horizontal_param:
            minimum = min(self._avatar.look_horizontal_min_power, self._safety.head_max_power)
            horizontal_power = math.copysign(max(abs(horizontal_power), minimum), horizontal_power)
        self._head_horizontal.target = horizontal_power
        self._head_vertical.target = vertical * segment.power
        self._head_horizontal.until = self._head_vertical.until = deadline
        self._motion_request["head"] = (segment.direction, deadline)
        return horizontal_power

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
        self._travel = None
        self._motion_request.clear()
        for axis in self._input_axes:
            axis.reset()
        self._publish_motion()
        self._pose_handoff = None
        self._balance.goal = self._default_balance
        axes = self._neck_axes + self._torso_axes
        if any(axis.current or axis.target for axis in axes):
            for axis in axes:
                self._set_motion(axis, 0.0, 0)
            self._start_motion()
        self._reset_poses()
        self.release_pose_paths()

    def cancel_view_path(self) -> None:
        self._end_turn(time.monotonic(), "收到新指令或停止")
        if self._gaze_from_path:
            self.release_gaze()
        self._last_view_activity = None
        if self._view_path:
            self._view_path = ()
            self._set_view(ViewSegment("center", 0, 0), time.monotonic())
        if self._motion_path_active:
            self._motion_path_active = False
            for axis in (self._move_vertical, self._move_horizontal):
                self._set_motion(axis, 0.0, 0)

    def _begin_path(self, path: tuple[ViewSegment, ...], purpose: str, *, mixed: bool) -> None:
        if self._travel is not None:
            self._travel = None
            for axis in (self._move_vertical, self._move_horizontal):
                self._set_motion(axis, 0.0, 0)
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
        for key, (_, side, _) in self._pose_state.items():
            occupied.add(side if key.startswith("arm:") else side + "_fingers")
        return {key + "_arm" if key in self._arm_params else key for key in occupied}

    def free_gesture_joints(self) -> set[str]:
        """An optional gesture must leave stance, holds and movement handoffs intact."""
        if (not self.autonomous_motion_enabled or self._pending_palms or self._pose_handoff
                or self._palm_hold or self._gesture_param):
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

    def set_listening(self, listening: bool, *, preparing: bool = False, voice_level: float = 0.) -> None:
        self._listening = listening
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
        ends = [
            self._pose_deadline_on_wall(started + sum(frame.duration_ms or 0 for frame in frames) / 1000, now)
            for started, _, frames in self._pose_paths.values()
        ]
        if self._view_path:
            view_delay = max(0.0, self._pose_deadline_on_wall(self._locomotion_ready_at, now) - self._view_deadline)
            ends.append(self._view_ends_at() + view_delay)
        if self._gaze_release is not None:
            ends.append(self._gaze_release.when())
        if self._contact and self._contact.hold_s is not None:
            ends.append(self._contact.until)
        if self._travel and self._travel.stopping is not None:
            ends.append(self._travel.stopping + 0.4)
        ends.extend(until for _, _, until in self._pose_state.values())
        return max(self._gesture_until, *ends, *(self._axis_deadline(axis, now) for axis in self._motion_axes))

    @property
    def finite_motion_active(self) -> bool:
        """Include the release ramp, without waiting on standing balance or held poses."""
        return bool(self._view_path or self._pose_paths or self._pose_state or self._gaze_release
                    or (self._contact and self._contact.hold_s is not None)
                    or self._travel or self._gesture_param or self._motion_active())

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
            channel in self._pose_paths and self._pose_paths[channel][0] == handoff.started
            for channel in handoff.channels
        )

    def cancel_pose_continuation(self) -> None:
        self._pending_palms = None
        self._pose_handoff = None

    def can_continue_pose(self, started: float) -> bool:
        handoff = self._pose_handoff
        return bool(handoff and handoff.started == started and handoff.offered and not handoff.following
                    and self._pose_time(time.monotonic()) < handoff.release_end and self._owns_pose_handoff(handoff))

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
        elif now >= handoff.end and handoff.following:
            self._pose_handoff = None
            late = handoff.queued_at >= handoff.end
            if ((not late or now < handoff.release_end)
                    and not self.pose_path_problem(handoff.following, self._locomotion_active())):
                # A late decision can join the underway return path without replaying the old end pose.
                self._advance_pose_paths(now if late else handoff.end, channels=handoff.channels)
                self._start_coordinated_pose(
                    handoff.following, handoff.activity, True, release=handoff.release_after,
                    previous_return=handoff.return_pose,
                )
        elif now >= handoff.release_end:
            self._pose_handoff = None
        elif (self._on_pose_continue and not handoff.offered
              and 0 < handoff.end - now <= min(3.0, (handoff.end - handoff.started) * .65)):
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
                horizontal = self._set_view(segment, self._view_deadline)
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
        self._motion_request.pop("head", None)
        self._motion_request.pop("move", None)
        if segment.channel == "move":
            for axis in (self._head_horizontal, self._head_vertical):
                self._set_motion(axis, 0.0, 0)
            vertical, horizontal = MOVE_AXES[segment.direction]
            for axis, direction in ((self._move_vertical, vertical), (self._move_horizontal, horizontal)):
                axis.target = direction * segment.power
                axis.starts_at = 0.0
                axis.starts_after_pose = 0.0
                axis.until = self._view_deadline
            self._motion_request["move"] = (segment.direction, self._view_deadline)
        else:
            for axis in (self._move_vertical, self._move_horizontal):
                self._set_motion(axis, 0.0, 0)
            if segment.channel == "gaze":
                for axis in (self._head_horizontal, self._head_vertical):
                    self._set_motion(axis, 0.0, 0)
                self._set_gaze(segment, from_path=True)
            else:
                self._set_view(segment, self._view_deadline)

    @staticmethod
    def _approach(current: float, target: float, step: float) -> float:
        if current < target:
            return min(target, current + step)
        if current > target:
            return max(target, current - step)
        return target

    def _advance_motion(self, now: float, *, elapsed: float | None = None) -> None:
        step = self._tick_s / self._ramp_s
        turn_elapsed = self._tick_s if elapsed is None else min(elapsed, 1.5 * self._tick_s)
        ramp = min(self._ramp_s, max(self._tick_s, DESKTOP_TURN_RAMP_S))
        turn_step = turn_elapsed / ramp
        if self._turn:
            self._head_horizontal.target = self._turn.drive(now, self._head_horizontal.current, ramp, self._tick_s)
            if self._turn.result:
                self._turn_brake_trim = self._turn.brake_trim
                self._end_turn(now)
        for axis in self._input_axes:
            if axis.starts_after_pose:
                ready = self._pose_deadline_on_wall(axis.starts_after_pose, now)
                axis.until = self._axis_deadline(axis, now)
                axis.starts_at = ready
                if now >= ready:
                    axis.starts_after_pose = 0.0
            desired = axis.target if axis.starts_at <= now < axis.until else 0.0
            axis_step = step
            if axis is self._head_horizontal and not self._avatar.head_horizontal_param:
                axis_step = turn_step
            axis.current = self._approach(axis.current, desired, axis_step)

    def _end_turn(self, now: float, reason: str = "") -> None:
        turn, self._turn = self._turn, None
        if turn is None:
            return
        self._head_horizontal.current = self._head_horizontal.target = self._head_horizontal.until = 0.
        turn.result = turn.result or reason
        self._turn_result = turn.describe()
        self._log("[身体] " + self._turn_result)
        if self._on_turn_end:
            self._on_turn_end(turn, now)

    def _axis_deadline(self, axis: _MotionAxis, now: float) -> float:
        if not axis.starts_after_pose:
            return axis.until
        return axis.until + self._pose_deadline_on_wall(axis.starts_after_pose, now) - axis.starts_at

    def _advance_travel(self, now: float) -> None:
        travel = self._travel
        if travel is None:
            return
        vertical, horizontal = MOVE_AXES[travel.direction]
        axis = self._move_vertical if vertical else self._move_horizontal
        if axis.starts_after_pose or now < axis.starts_at:
            return
        if travel.started is None:
            travel.started = now
        ground = self._feedback("Grounded", now)
        velocity = self._feedback("VelocityZ" if vertical else "VelocityX", now)
        speed = velocity * (vertical or horizontal) if velocity is not None else None
        if travel.last_tick is not None and speed is not None:
            travel.distance = max(0.0, travel.distance + speed * min(now - travel.last_tick, 0.10))
        travel.last_tick = now
        if travel.stopping is None:
            remaining = travel.metres - travel.distance
            if ground == 0:
                travel.result = "游戏回读显示离地，已结束移动输入"
            elif ground is None or speed is None:
                travel.result = "移动回读中断，已结束移动输入"
            elif remaining <= max(0.008, speed * 0.06):
                travel.result = "已开始收步"
            elif now >= axis.until:
                travel.result = "移动到时限，目标可能未达到"
            elif now - travel.started >= 0.55 and travel.distance < 0.015:
                travel.result = "没有检测到预期方向的位移，已停止继续推"
            else:
                # Keep moving above the desktop input dead zone until the brake condition is met.
                axis.target = (vertical or horizontal) * min(travel.power, max(MEASURED_MOVE_MIN_POWER, remaining * 2.0))
                return
            travel.stopping = now
            for motion_axis in (self._move_vertical, self._move_horizontal):
                self._set_motion(motion_axis, 0.0, 0)
        if now - travel.stopping >= 0.40 or (abs(axis.current) <= 0.001 and speed is not None and abs(speed) < 0.04):
            self._travel_result = f"{travel.result}。按游戏速度估计共移 {travel.distance * 100:.0f} 厘米。"
            self._travel = None
            self._log(f"[身体] {self._travel_result}")

    def _check_step_support(self, now: float) -> None:
        if not self._avatar.foot_ground or "foot_lift" not in self._pose_paths or self._stance_result:
            self._support_lost_since = None
            return
        lift = self._pose_start("foot_lift")[0]
        support = "right_leg" if lift < 0 else "left_leg"
        gap = self._foot_clearance(support, now)
        if abs(lift) <= 0.17 or (self._feedback("Grounded", now) != 0 and (gap is None or gap <= 0.045)):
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

    def _publish_motion(self, *, force: bool = False) -> bool:
        if self._neck_params:
            yaw, pitch = (axis.current for axis in self._neck_axes)
            # Calibrate the resting angle without moving either endpoint.
            # Keep the logical trajectory independent of the avatar's trim.
            pitch += self._avatar.neck_rest_pitch * (1 - abs(pitch))
            neck = (round(yaw, 3), round(pitch, 3))
            if force or neck != self._last_neck:
                for param, value in zip(self._neck_params, neck):
                    self._osc.set_param(param, value)
                self._last_neck = neck
        torso = tuple(round(axis.current, 3) for axis in self._torso_axes)
        if force or torso != self._last_torso:
            for name, value in zip((self._avatar.torso_horizontal_param, self._avatar.torso_vertical_param), torso):
                if name:
                    self._osc.set_param(name, value)
            self._last_torso = torso
        values = tuple(round(axis.current, 3) for axis in self._input_axes)
        if not force and values == self._last_motion:
            return False
        self._last_motion = values
        (
            vertical,
            horizontal,
            head_h,
            head_v,
        ) = values
        self._osc.move(
            vertical=vertical,
            horizontal=horizontal,
            look_horizontal=head_h,
            look_vertical=head_v,
        )
        if self._avatar.head_horizontal_param:
            self._osc.set_param(
                self._avatar.head_horizontal_param,
                head_h,
            )
        if self._avatar.head_vertical_param:
            self._osc.set_param(
                self._avatar.head_vertical_param,
                head_v,
            )
        return True

    def _motion_active(self) -> bool:
        now = time.monotonic()
        return any(abs(axis.current) > 0.0001 or now < axis.until for axis in self._input_axes)

    async def _motion_loop(self) -> None:
        legacy_motion_sent = False
        next_tick = time.monotonic()
        previous_tick = next_tick - self._tick_s
        while True:
            now = time.monotonic()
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
            self._advance_travel(now)
            self._advance_pose_handoff(pose_now)
            posture_dt = min(0.1, 2 * self._tick_s, pose_now - previous_pose_time)
            posture_active = self._advance_posture(now, pose_now, posture_dt)
            previous_tick = now
            legacy_motion_sent |= self._publish_motion()
            if not self._view_path and not self._motion_active() and not self._pose_paths and self._travel is None:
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
            arm_readback = self._observed_arm(side, now) if control.target.palm_axes else ()
            pose = control.step(now, dt, self._avatar_readback.get(control.target.sensor), arm_readback or None)
            self._pose_velocity[side] = (self._pose_time(now), tuple(value / 1000 for value in control.velocity))
            self._publish_pose(side, tuple(round(value, 4) for value in pose))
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
        walking = self._locomotion_active()
        contact_hands = self._contact.hands if self._contact else {}

        def arm_effort(side: str) -> float:
            if side not in self._pose_paths and side not in self._held_poses and side not in contact_hands:
                return 0.0
            values = self._observed_arm(side, now) or self._pose_values.get(side, NEUTRAL_ARM)
            reach = abs(values[3]) if len(values) > 3 else 0.0
            return max(0.0, min(1.0, 0.50 * values[0] + 0.15 * values[1] + 0.35 * reach))

        # A resting hand can be next to a hip. Only a contact that we're
        # actively maintaining needs the trunk to steady itself.
        contact = max((self._feedback(control.target.sensor, now) or 0.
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
            leg in self._pose_paths and self._pose_paths[leg][0] == hip_path[0] for leg in LEG_CHANNELS
        ):
            pelvis = (pelvis[0], pelvis[1], 0.0)
        targets = self._balance.step(dt, left_effort=arm_effort("left"), right_effort=arm_effort("right"),
                                     contact=contact, walking=walking, listening=self._listening,
                                     preparing=self._preparing, voice_level=self._voice_level,
                                     torso_yaw=self._torso_horizontal.current if driven("torso") else 0.0,
                                     torso_pitch=self._torso_vertical.current if driven("torso") else 0.0,
                                     waist_side=self._pose_start("waist")[0] if driven("waist") else 0.0,
                                     pelvis=pelvis, pelvis_driven=driven("pelvis"),
                                     hip_scale=self._avatar.standing_hip_scale,
                                     standing_support=self._standing_support)
        # An independent leg hold can outlive its path's neutral support axes.
        # Leave the soles free until the raised foot has come back down.
        free_leg = self._standing_support and self._needs_free_leg(authored)
        if "neck" in self._balance_channels:
            targets["neck"] = self._balance.follow_chest(
                self._torso_horizontal.current, self._torso_vertical.current, dt,
            )
        changing = False
        for channel in self._balance_channels:
            target = targets[channel][:len(self._pose_path_params[channel])]
            if channel in {"torso", "waist", "neck"}:
                cap = self._pose_cap(channel)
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
            target = tuple(round(self._approach(old, new, step), 4) for old, new in zip(standing, target))
            planted = channel in LEG_CHANNELS and self._avatar.has_foot_placement and not walking
            if planted:
                target = (*target[:3], current[3])
            self._standing_pose[channel] = target
            if channel in authored or channel in contact_hands:
                changing |= channel in self._pose_paths
                continue
            pose = tuple(round(self._approach(old, new, step), 4) for old, new in zip(current, target))
            self._pose_velocity.pop(channel, None)
            if pose != current:
                if dt > 0:
                    self._pose_velocity[channel] = (pose_now, tuple(
                        (value - old) / (dt * 1000) for value, old in zip(pose, current)
                    ))
                self._publish_pose(channel, pose)
            changing |= any(pose[:3] if planted else pose)
        return (self._balance.enabled and self._balance.goal.enabled) or changing

    def _returning_to_standing(self, channel: str, now: float) -> bool:
        path = self._pose_paths.get(channel)
        if path is None or not path[2][-1].settle_into_standing:
            return False
        started, _, frames = path
        # During the final blend the standing controller supplies the destination.
        return (now - started) * 1000 >= sum(frame.duration_ms or 0 for frame in frames[:-1])

    def can_continue_arm(self, side: str, started: float, *, now: float | None = None) -> bool:
        if self._idle_mode == "still":
            return False
        if self._held_poses.get(side) == started:
            return True
        path = self._pose_paths.get(side)
        if path is None or path[0] != started:
            return False
        wall = time.monotonic() if now is None else now
        elapsed = (self._pose_time(wall) - started) * 1000
        for frame in path[2]:
            if frame.duration_ms is None:
                break
            if elapsed < frame.duration_ms:
                return frame.hold
            elapsed -= frame.duration_ms
        return False

    def release_pose_paths(
        self, channels: set[str] | frozenset[str] | None = None, *, plant_feet: bool = False,
        duration_ms: int = ARM_RETURN_MS,
    ) -> None:
        if channels is None:
            self._idle_arm_side = ""
            self._arm_hold_activities.clear()
        authored = self._pose_paths.keys() | self._held_poses.keys()
        active = authored | {side for side, pose in self._pose_values.items() if any(pose)}
        if self._contact:
            active.update(self._contact.hands)
        if channels is not None:
            active &= channels
        if self._contact and active & self._contact.hands.keys():
            active.update(self._contact.hands)
            self._contact = None
        neutral = {side: (0.0,) * len(self._pose_path_params[side]) for side in active}
        if plant_feet and self._avatar.has_foot_placement:
            for side in active.intersection(LEG_CHANNELS):
                neutral[side] = (*neutral[side][:3], self._pose_start(side)[3])
        balance_ms = duration_ms
        if SUPPORT_CHANNELS <= active:
            # The hips can need longer to rise than the knees to extend.
            # Keep the whole support chain loaded until both soles can let go.
            support = active & STANCE_CHANNELS
            start = {ch: self._pose_start(ch) for ch in support}
            span = max(self._pose_transition_ms(duration_ms, pose, neutral[ch], channel=ch, entering=True)
                       for ch, pose in start.items())
            # Standing balance is already carrying the weight. Replanting
            # these feet would flex the unloaded ankle just before walking.
            via = {}
            if "pelvis" in authored and not any(start.get("foot_lift", ())):
                via = support_waypoint(start, neutral, self._avatar.support_entry, self._avatar.support_bend)
            paths: dict[str, list[PoseKeyframe]] = {ch: [] for ch in support}
            elapsed, span = self._add_support_waypoint(paths, start, via, neutral, span)
            started = self._pose_time(time.monotonic())
            for ch, frames in paths.items():
                frames.append(PoseKeyframe(span - elapsed, neutral[ch]))
                self._held_poses.pop(ch, None)
                self._install_pose_path(ch, started, start[ch], frames)
            active -= support
            if self._standing_support:
                balance_ms = span
        for side in active:
            ms = balance_ms if side in self._balance_channels else duration_ms
            self._set_pose_path(side, (PoseKeyframe(ms, neutral[side], release=side in self._arm_params),))
        if neutral:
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
            (started + sum(frame.duration_ms or 0 for frame in frames) / 1000
             for channel, (started, _, frames) in self._pose_paths.items() if channel in STANCE_CHANNELS),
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

    def _locomotion_active(self) -> bool:
        now = time.monotonic()
        return (
            self._travel is not None
            or any(axis.current or now < axis.until for axis in (self._move_vertical, self._move_horizontal))
            or any(step.channel == "move" for step in self._view_path[max(0, self._view_index - 1):])
        )

    def _pose_start(self, channel: str) -> PoseValues:
        if channel in self._joint_axes:
            return tuple(axis.current for axis in self._joint_axes[channel])
        return self._pose_values.get(channel, (0.0,) * len(self._pose_path_params[channel]))

    def _set_timed_joint(self, channel: str, target: PoseValues, duration_ms: int) -> None:
        current = self._pose_start(channel)
        arrival = min(duration_ms, self._pose_transition_ms(100, current, target, channel=channel))
        frames = [PoseKeyframe(arrival, target)]
        if arrival < duration_ms:
            frames.append(PoseKeyframe(duration_ms - arrival, target, hold=True))
        self._set_pose_path(channel, tuple(frames), return_to_neutral=True)

    def _pose_cap(self, channel: str) -> float:
        if channel in {"torso", "waist"}:
            return max(0.0, min(1.0, self._safety.torso_max_power))
        if channel == "neck":
            return max(0.0, min(1.0, self._safety.head_max_power))
        return 1.0

    def _incoming_pose_speed(self, side: str, now: float) -> tuple[float, PoseValues] | None:
        """Sample age (ms) and axis speeds, extrapolating at most one tick."""
        sample = self._pose_velocity.get(side)
        if sample and 0 <= now - sample[0] <= 2 * self._tick_s:
            return min(self._tick_s, now - sample[0]) * 1000, sample[1]
        return None

    def _pose_transition_ms(
        self, duration: int, start: PoseValues, target: PoseValues, *, channel: str = "", entering: bool = False,
        through: bool = False,
    ) -> int:
        if target == start:
            return duration
        change = max(abs(end - begin) for begin, end in zip(start, target))
        travel = change * (TORSO_TRAVEL_MS_PER_UNIT if channel in {"torso", "waist"} else ARM_TRAVEL_MS_PER_UNIT)
        if self._arm_model and channel in self._arm_params:
            shoulder = self._pose_start(channel + "_shoulder")
            travel = max(travel, self._arm_model.travel_ms(channel, start + shoulder, target + shoulder))
        if channel == "pelvis":
            travel = max(travel, TORSO_TRAVEL_MS_PER_UNIT * abs(target[0] - start[0]))
            curve = self._avatar.pelvis_drop_cm
            if curve and len(target) >= 3:
                distance = abs(_map_travel(curve, target[2])[0] - _map_travel(curve, start[2])[0])
                travel = max(travel, TORSO_TRAVEL_MS_PER_UNIT * distance / curve[-1][1])
                # A rest-to-rest cubic peaks at 6 * distance / duration². The
                # whole segment already includes that time at a through point.
                if not through:
                    travel = max(travel, 1000 * math.sqrt(6 * distance / PELVIS_ACCEL_CM_S2))
        if entering:
            sampled = self._incoming_pose_speed(channel.removesuffix("_arm"), self._pose_time(time.monotonic()))
            if sampled and any(v * (b - a) < 0 for a, b, v in zip(start, target, sampled[1])):
                # Cubic ease starts at 6 * distance / duration². Limit that
                # acceleration to twice the nominal speed per braking window.
                travel = max(travel, POSE_BRAKE_MS, math.sqrt(3 * travel * POSE_BRAKE_MS))
        return max(duration, round(4 * self._tick_s * 1000), math.ceil(travel))

    def pose_path_problem(self, stages: tuple[PoseStage, ...], walking: bool = False) -> str:
        unavailable = {
            channel for stage in stages for channel, target in stage.targets.items()
            if len(target) > len(self._coordinated_params.get(channel, ()))
        }
        if unavailable:
            return "unavailable_pose_axes:" + ",".join(sorted(unavailable))
        for stage in stages:
            for key in stage.targets.keys() & set(FINGER_CHANNELS):
                if len(self._coordinated_params[key]) == 2 and any(
                    v is not None and v < 0 for v in stage.targets[key]
                ):
                    return "invalid_pose_path"
        if walking and any(stage.targets.keys() & STANCE_CHANNELS for stage in stages):
            return "locomotion_controls_legs"
        return ""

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

    def _align_support(self, targets: dict[str, PoseTarget], pose: dict[str, PoseValues]) -> None:
        """An optional avatar calibration ties bilateral flexion to one depth."""
        ratios = self._avatar.support_per_drop
        hip = targets.get("pelvis", ())
        left, right = (targets.get(side, ()) for side in LEG_CHANNELS)
        if (not ratios or len(hip) < 3 or not hip[2] or min(len(left), len(right)) < 3
                or None in left[:3] or None in right[:3]):
            return
        side, current_forward, drop = pose["pelvis"]
        # Blend the calibrated support in proportion to the shared bend.
        # Near-identical knees must not switch the whole pelvis in and out
        # of support. An independently raised leg remains fully authored.
        bend = min(pose[leg][1] for leg in LEG_CHANNELS)
        if not bend:
            return
        difference = max(abs(a - b) for a, b in zip(pose["left_leg"][:3], pose["right_leg"][:3]))
        shared = max(0.0, 1.0 - difference / bend)
        weight = min(shared, drop / 0.1, bend / 0.1)
        weight *= weight * (3 - 2 * weight)
        if not weight:
            return

        def align(value: float, calibrated: float) -> float:
            return value * (1 - weight) + calibrated * weight

        forward, thigh, knee, ankle = (v * drop for v in ratios)
        pose["pelvis"] = (side, current_forward if hip[1] is None else align(current_forward, forward), drop)
        for leg in LEG_CHANNELS:
            a, b, c, *other = pose[leg]
            pose[leg] = (align(a, thigh), align(b, knee), align(c, ankle), *other)

    def _add_support_waypoint(
        self, paths: dict[str, list[PoseKeyframe]], start: dict[str, PoseValues],
        via: dict[str, PoseValues], end: dict[str, PoseValues], span: int,
    ) -> tuple[int, int]:
        """Keep all support joints on one clock across the foot IK switch."""
        if not via:
            return 0, span
        a, b = start["pelvis"][2], end["pelvis"][2]
        # The waypoint retains lateral weight in proportion to drop. Near
        # standing, most of that shift is still ahead at the contact pose.
        share = (via["pelvis"][2] - min(a, b)) / abs(b - a)
        reserve = max(min(250, round(span * .25)), round(span * share))
        approach = reserve if a < b else span - reserve
        # On interruption braking has to fit before the waypoint.
        elapsed = max(self._pose_transition_ms(approach, start[ch], pose, channel=ch,
                                               entering=not paths[ch], through=True)
                      for ch, pose in via.items())
        remaining = max(self._pose_transition_ms(max(0, span - elapsed), pose, end[ch], channel=ch, through=True)
                        for ch, pose in via.items())
        for ch, pose in via.items():
            paths[ch].append(PoseKeyframe(elapsed, pose))
        return elapsed, elapsed + remaining

    def _landing_width(self, side: str, width: float) -> float:
        """Inherit the current swing's landing point, never a later step."""
        path = self._pose_paths.get(side)
        sample = self._pose_velocity.get(side)
        if path and sample and sample[0] >= path[0] and sample[1][3]:
            elapsed = round((sample[0] - path[0]) * 1000, 3)
            for frame in path[2]:
                if frame.duration_ms is None:
                    break
                if elapsed < frame.duration_ms:
                    return cast(PoseValues, frame.pose)[3]
                elapsed -= frame.duration_ms
        return width

    def _start_coordinated_pose(
        self, stages: tuple[PoseStage, ...], activity: str, offer_continuation: bool = False, *, release: bool = False,
        auto_return: bool = True, previous_return: dict[str, PoseValues] | None = None,
    ) -> str:
        requested = dict.fromkeys(channel for stage in stages for channel in stage.targets)
        channels = dict.fromkeys(previous_return or ()) | requested
        # Stepping and unloading the soles need a common support clock.
        # A hip lean leaves the leg joints available for balance.
        coordinated_feet = self._avatar.has_foot_placement and bool(channels.keys() & STANCE_CHANNELS) and (
            "foot_lift" in channels or "foot_lift" in self._pose_paths or any(self._pose_start("foot_lift"))
            or any(
                side in LEG_CHANNELS and len(target) == 4 and target[3] is not None
                and target[3] != self._pose_start(side)[3]
                for stage in stages for side, target in stage.targets.items()
            )
        )
        first_stance = next((s for s in stages if not STANCE_CHANNELS.isdisjoint(s.targets)), None)
        # A later leg motion may need both ankles released during an earlier
        # rise. Borrow the other leg only on a rig with measured support.
        first_hip = first_stance.targets.get("pelvis", ()) if first_stance else ()
        rising = (len(first_hip) >= 3 and first_hip[2] == 0 and bool(requested.keys() & LEG_CHANNELS))
        if self._needs_free_leg(requested) or (
                rising and self._avatar.support_entry and SUPPORT_CHANNELS <= self._pose_path_params.keys()):
            channels.update(dict.fromkeys(("pelvis", *LEG_CHANNELS)))
        if coordinated_feet:
            self._stance_result = ""
            channels.update(dict.fromkeys(FOOT_PLACEMENT_CHANNELS))
        initial = {channel: self._pose_start(channel.removesuffix("_arm")) for channel in channels}
        # Support joints can join a step temporarily without giving up their held target.
        preserved = set()
        for channel in channels.keys() - requested.keys():
            key = channel.removesuffix("_arm")
            path = self._pose_paths.get(key)
            if key in self._held_poses or (previous_return and path and path[2][-1].duration_ms is None):
                preserved.add(channel)
        previous = initial
        current = initial.copy()
        return_to_balance = self._balance_mode and self.autonomous_motion_enabled
        paired = SUPPORT_CHANNELS <= channels.keys() and STANCE_CHANNELS.isdisjoint(preserved)
        entry = self._avatar.support_entry if paired else ()
        planted = self._planting
        neutral = {ch: (0.0,) * len(pose) if ch in requested else pose for ch, pose in initial.items()}
        if coordinated_feet:
            neutral["foot_lift"] = (0.0,)
            lift = initial["foot_lift"][0]
            if lift:
                swing = "left_leg" if lift < 0 else "right_leg"
                leg = initial[swing]
                current[swing] = (*leg[:3], self._landing_width(swing, leg[3]))
        if self._avatar.has_foot_placement:
            for side in neutral.keys() & LEG_CHANNELS:
                neutral[side] = (*neutral[side][:3], current[side][3])
        if previous_return:
            neutral.update(previous_return)
        returning = auto_return and stages[-1].duration_ms is not None
        # A final neutral pose lets the standing controller take over. A
        # timed step that must restore a previous width still owns the feet.
        standing_end = None
        if planted and paired and (stages[-1].duration_ms is None or
                                   (returning and not any(any(neutral[ch]) for ch in SUPPORT_CHANNELS))):
            standing_end = next((i for i in reversed(range(len(stages))) if not stages[i].hold), None)
        borrowed = STANCE_CHANNELS - requested.keys() - self._pose_paths.keys() if coordinated_feet and entry else set()
        last_step = -1
        if "pelvis" in borrowed:
            # A temporary closure may precede another step, including the automatic return.
            for i, stage in enumerate(stages):
                if any(len(pose) == 4 and pose[3] for ch, pose in stage.targets.items() if ch in LEG_CHANNELS):
                    last_step = i
            if returning and any(neutral[leg][3] for leg in LEG_CHANNELS):
                last_step = len(stages)
        paths: dict[str, list[PoseKeyframe]] = {channel: [] for channel in channels}
        details = []
        # Only freely chosen, finite upper-body motions share the standing
        # rhythm. A 'keep' inherited from a previous motion is already posed.
        expressive: dict[str, tuple[bool, ...]] = {}
        if (offer_continuation and self._balance_mode and self._balance.goal.enabled
                and self.autonomous_motion_enabled and stages[-1].duration_ms is not None
                and not requested.keys() & STANCE_CHANNELS):
            for ch in requested.keys() & {"torso", "waist", "left_shoulder", "right_shoulder"}:
                expressive[ch] = (False,) * len(current[ch])

        def transition(duration: int, target: dict[str, PoseValues], *, settle: Container[str] = ()) -> None:
            nonlocal previous
            stepping = coordinated_feet and (any(previous["foot_lift"]) or any(
                previous[leg][3] != target[leg][3] for leg in LEG_CHANNELS
            ))
            landing, via, lift_off = support_transfer(
                previous, target, entry, stepping=stepping, settling=bool(settle), bend=self._avatar.support_bend,
            )
            align_ms = resume_ms = 0
            if landing:
                align_ms = max(self._pose_transition_ms(min(duration // 5, POSE_BRAKE_MS), previous[ch], value,
                                                        channel=ch, entering=not paths[ch]) for ch, value in landing.items())
                for ch, value in landing.items():
                    paths[ch].append(PoseKeyframe(align_ms, value))
                previous = previous | landing
                duration = max(0, duration - align_ms)
            if settle and entry and not any(any(target[leg][3:]) for leg in LEG_CHANNELS):
                # Land a free leg before loading the soles. At rest the full
                # return interval is available to blend into standing.
                # Width changes already include their own two-foot landing.
                landing_needed = (not stepping and previous["pelvis"][2] < entry[0]
                                  and any(any(previous[ch]) for ch in SUPPORT_CHANNELS))
                if (planted and landing_needed) or (not planted and (coordinated_feet or via)):
                    resume_ms = POSE_BRAKE_MS
                    target = {ch: (0.,) * len(pose) if ch in STANCE_CHANNELS else pose for ch, pose in target.items()}
            destination = target
            if lift_off:
                resume_ms = max(self._pose_transition_ms(duration // 2, value, target[ch], channel=ch)
                                for ch, value in lift_off.items())
                target = target | lift_off
                duration = max(0, duration - resume_ms)
            span = max(self._pose_transition_ms(duration, previous[ch], target[ch], channel=ch) for ch in channels)
            if self._arm_model:
                for side in self._arm_params:
                    arm, shoulder = side + "_arm", side + "_shoulder"
                    if arm in channels and (previous[arm] != target[arm] or previous.get(shoulder) != target.get(shoulder)):
                        a = (*previous[arm], *previous.get(shoulder, self._pose_start(shoulder)))
                        b = (*target[arm], *target.get(shoulder, self._pose_start(shoulder)))
                        span = max(span, self._arm_model.travel_ms(side, a, b))
            foot_ms = 0
            if stepping:
                before_feet = {ch: previous[ch] for ch in FOOT_PLACEMENT_CHANNELS}
                after_feet = {ch: target[ch] for ch in FOOT_PLACEMENT_CHANNELS}
                bend = self._avatar.support_bend if entry and not settle else ()
                for ms, feet in foot_placement_steps(before_feet, after_feet, duration, entry, bend):
                    ms = max(self._pose_transition_ms(ms, previous[ch], pose, channel=ch, entering=not paths[ch])
                             for ch, pose in feet.items())
                    for ch, pose in feet.items():
                        paths[ch].append(PoseKeyframe(ms, pose))
                    foot_ms += ms
                    previous = previous | feet
                if foot_ms:
                    # After the last landing a rise can still cross the foot IK switch.
                    span = max(self._pose_transition_ms(max(0, span - foot_ms), previous[ch], pose, channel=ch)
                               for ch, pose in after_feet.items())
                    via = support_waypoint(previous, target, entry, self._avatar.support_bend)
            if settle and planted:
                # Standing balance keeps both soles loaded through the rise.
                via = {}
            elapsed, span = self._add_support_waypoint(paths, previous, via, target, span)
            elapsed += foot_ms
            span += foot_ms
            # Only support joints follow the intermediate footfalls. Give the
            # upper body the full interval to blend into its moving standing pose.
            for channel, frames in paths.items():
                remaining = span - elapsed if channel in STANCE_CHANNELS else span + align_ms + resume_ms
                if resume_ms and channel in STANCE_CHANNELS:
                    if remaining:
                        frames.append(PoseKeyframe(remaining, target[channel]))
                    remaining = resume_ms
                if remaining:
                    standing = (channel in settle and channel not in preserved
                                and channel.removesuffix("_arm") in self._balance_channels)
                    frames.append(PoseKeyframe(remaining, destination[channel], settle_into_standing=standing,
                                               expressive=expressive.get(channel, ())))
            previous = destination.copy()

        for index, stage in enumerate(stages):
            if (stage is first_stance and entry
                    and not any(current.get("foot_lift", ())) and not any(any(current[leg][3:]) for leg in LEG_CHANNELS)
                    and not any(any(t[3:]) for leg, t in stage.targets.items() if leg in LEG_CHANNELS)):
                if "pelvis" not in stage.targets and any(current["pelvis"]):
                    # Keep support during an upper-body prelude. Unload at the lift.
                    for ch in channels.keys() & STANCE_CHANNELS:
                        current[ch] = (0.,) * len(current[ch])
                    transition(POSE_BRAKE_MS, current)
                elif rising:
                    # A side lean followed by a lift can inherit loaded ankles.
                    for leg in LEG_CHANNELS - stage.targets.keys():
                        current[leg] = (0.,) * len(current[leg])
            for channel, target in stage.targets.items():
                cap = self._pose_cap(channel)
                if channel in FINGER_CHANNELS:
                    target = _finger_target(target, len(current[channel]))
                target = target + (None,) * (len(current[channel]) - len(target))
                if channel in expressive:
                    expressive[channel] = tuple(active or value is not None
                                                for active, value in zip(expressive[channel], target))
                current[channel] = tuple(
                    previous if value is None else max(-cap, min(cap, value))
                    for previous, value in zip(current[channel], target)
                )
            self._align_support(stage.targets, current)
            duration = stage.duration_ms
            if coordinated_feet:
                current["foot_lift"] = (0.0,)
                # Keep the weight on both soles between steps instead of briefly
                # releasing foot IK or restoring a stale sample of free sway.
                if (borrowed and any(previous[leg][3] for leg in LEG_CHANNELS)
                        and not any(current[leg][3] for leg in LEG_CHANNELS)):
                    for ch in borrowed:
                        current[ch] = (0.0,) * len(current[ch])
                    if index < last_step:
                        current["pelvis"] = (0.0, entry[1], entry[0])
            if stage.hold:
                details.append("hold" if duration is None else f"hold:{duration}")
                for channel, frames in paths.items():
                    # A step borrows the free support joints. Don't turn an
                    # incidental sample of their sway into an indefinite hold.
                    standing = channel in STANCE_CHANNELS and bool(frames) and frames[-1].settle_into_standing
                    if duration is None and channel in STANCE_CHANNELS and (
                        standing or (channel not in requested and channel not in preserved)
                    ):
                        continue
                    frames.append(PoseKeyframe(duration, current[channel], index == len(stages) - 1,
                                               settle_into_standing=standing, expressive=expressive.get(channel, ())))
            else:
                assert duration is not None
                duration = max(
                    self._pose_transition_ms(duration, previous[channel], current[channel], channel=channel,
                                             entering=index == 0)
                    for channel in stage.targets
                )
                fields = "+".join(
                    channel + ":" + ":".join(f"{value:g}" for value in current[channel]) for channel in stage.targets
                )
                details.append(f"{duration}:{fields}")
                # A direct release already is the return stage. Let it leave foot
                # support via the same rest marks as a timed return.
                settle: Container[str] = ()
                if release and not auto_return and index == len(stages) - 1 and return_to_balance and self._avatar.support_entry:
                    settle = channels
                elif index == standing_end and not any(any(current[ch]) for ch in SUPPORT_CHANNELS):
                    settle = STANCE_CHANNELS
                transition(duration, current, settle=settle)

        authored_duration = sum(frame.duration_ms or 0 for frame in next(iter(paths.values()))) / 1000
        expressive.clear()
        if returning:
            # The standing pose can differ from neutral and keeps evolving during the path.
            has_standing_target = return_to_balance and any(
                channel.removesuffix("_arm") in self._balance_channels for channel in channels
            )
            if neutral != current or has_standing_target:
                transition(STANDING_RETURN_MS if return_to_balance else ARM_RETURN_MS, neutral,
                           settle=channels if return_to_balance else ())

        release_duration = sum(frame.duration_ms or 0 for frame in next(iter(paths.values()))) / 1000
        started = self._pose_time(time.monotonic())
        hold_arm = ""
        for channel, frames in paths.items():
            key = channel.removesuffix("_arm")
            self._drop_contact(key)
            if key == self._idle_arm_side:
                self._idle_arm_side = ""
            if channel in preserved and frames[-1].duration_ms is not None:
                frames.append(PoseKeyframe(None, frames[-1].pose, hold=True))
            self._held_poses.pop(key, None)
            self._arm_hold_activities.pop(key, None)
            self._motion_request.pop(key, None)
            if key in self._joint_axes:
                for axis in self._joint_axes[key]:
                    self._set_motion(axis, 0.0, 0)
            self._install_pose_path(key, started, initial[channel], frames)
            if not hold_arm and key in self._arm_params and stages[-1].hold and any(current[channel]):
                hold_arm = key
        handoff_channels = tuple(channel.removesuffix("_arm") for channel in channels)
        self._pose_handoff = (
            PoseHandoff(started, started + authored_duration, started + release_duration, handoff_channels, activity, neutral)
            if not release and offer_continuation and self._on_pose_continue and self.autonomous_motion_enabled
            and stages[-1].duration_ms is not None and authored_duration >= 2.4 else None
        )
        if not release and activity and hold_arm and self._pose_handoff is None:
            self._arm_hold_activities[hold_arm] = activity
        self._motion_activity = (
            activity if not release and stages[-1].duration_ms is not None and not hold_arm and not self._pose_handoff else ""
        )
        self._start_motion()
        return "pose_path=" + "/".join(details)

    def _set_pose_path(
        self, side: str, frames: tuple[PoseKeyframe, ...], *, return_to_neutral: bool = False,
    ) -> tuple[PoseKeyframe, ...]:
        self._drop_contact(side)
        self._held_poses.pop(side, None)
        count = len(self._pose_path_params[side])
        start = previous = self._pose_start(side)
        sample_window_ms = round(4 * self._tick_s * 1000)
        timed = []
        cap = self._pose_cap(side)
        keep_width = side in LEG_CHANNELS and count == 4 and not frames[-1].release
        for frame in frames:
            omitted = None if keep_width else 0.0
            target = frame.pose + (omitted,) * (count - len(frame.pose))
            pose = tuple(current if value is None else max(-cap, min(cap, value))
                         for current, value in zip(previous, target))
            duration = frame.duration_ms
            if duration is not None and not frame.hold:
                duration = self._pose_transition_ms(duration, previous, pose, channel=side, entering=not timed)
            timed.append(PoseKeyframe(duration, pose, frame.hold))
            previous = pose
        command = path = tuple(timed)
        neutral = (0.0, 0.0, 0.0, start[3]) if keep_width else (0.0,) * count
        settle = self._balance_mode and self.autonomous_motion_enabled and side in self._balance_channels
        relax_arm = settle and side in self._arm_params
        if relax_arm and frames[-1].release:
            path = (*path[:-1], replace(path[-1], settle_into_standing=True))
        elif return_to_neutral and path[-1].duration_ms is not None and (previous != neutral or relax_arm):
            duration = STANDING_RETURN_MS if settle else ARM_RETURN_MS
            if self._arm_model and side in self._arm_params:
                destination = self._standing_pose.get(side, neutral) if settle else neutral
                duration = self._pose_transition_ms(duration, previous, destination, channel=side)
            path += (PoseKeyframe(max(duration, sample_window_ms), neutral, settle_into_standing=settle),)
        self._install_pose_path(side, self._pose_time(time.monotonic()), start, list(path))
        return command

    def _install_pose_path(
        self, side: str, started: float, start: PoseValues, frames: list[PoseKeyframe],
    ) -> None:
        if not self._pose_paths:
            self._last_pose_tick = time.monotonic()
            self._last_pose_gap = 0.0
        sampled = self._incoming_pose_speed(side, started)
        self._pose_velocity.pop(side, None)
        first = frames[0]
        if sampled and first.duration_ms and not first.hold:
            if first.settle_into_standing:
                first = replace(first, pose=self._standing_pose.get(side, first.pose))
            channel = f"{side}_arm" if side in self._arm_params else side
            minimums = COORDINATED_POSE_MINIMUMS.get(channel, (-1,) * len(start))
            if channel in FINGER_CHANNELS and len(start) == 2:
                minimums = (0, 0)
            age_ms, velocity = sampled
            start, frames[0] = _retarget_pose(start, first, velocity, age_ms, minimums, self._pose_cap(side))
        self._pose_paths[side] = (started, start, _shape_pose_frames(start, frames))

    def _advance_pose_paths(
        self, now: float, *, notify_holds: bool = False, channels: tuple[str, ...] | None = None,
    ) -> None:
        for side, (started, start, frames) in list(self._pose_paths.items()):
            if channels is not None and side not in channels:
                continue
            # A queued handoff samples the exact end of a hold. Float subtraction
            # must not advance it into the return. Keep microsecond precision.
            elapsed_ms = round((now - started) * 1000, 3)
            holding = False
            velocity: PoseValues = (0.0,) * len(start)
            last = self._pose_velocity.pop(side, None)
            moving_target = False
            for frame in frames:
                target = cast(PoseValues, frame.pose)  # _set_pose_path resolves keep before scheduling.
                if frame.expressive and side in self._standing_pose:
                    target = self._balance.expressive_target(
                        target, self._standing_pose[side], self._pose_cap(side), frame.expressive,
                    )
                    moving_target = True
                if frame.settle_into_standing:
                    target = self._standing_pose.get(side, target)
                    if side in LEG_CHANNELS and len(target) == 4:
                        target = (*target[:3], cast(PoseValues, frame.pose)[3])
                if frame.duration_ms is None:
                    pose = target
                    del self._pose_paths[side]
                    if any(pose):
                        self._held_poses[side] = started
                        holding = True
                    else:
                        self._arm_hold_activities.pop(side, None)
                    break
                if elapsed_ms < frame.duration_ms:
                    pose, speed = _sample_pose_frame(
                        start, target, frame.start_velocity or velocity, frame.end_velocity or (0.0,) * len(target),
                        elapsed_ms, frame.duration_ms,
                        travel_curves=self._travel_curves.get(side, ()),
                    )
                    holding = frame.hold
                    if not holding:
                        self._pose_velocity[side] = (now, speed)
                    break
                elapsed_ms -= frame.duration_ms
                start = target
                velocity = frame.end_velocity or (0.0,) * len(target)
            else:
                pose = start
                del self._pose_paths[side]
                self._arm_hold_activities.pop(side, None)
                if self._idle_arm_side == side and not any(pose):
                    self._idle_arm_side = ""
            # A return follows a moving destination. Its fixed-endpoint
            # derivative misses that motion, including at the release tick.
            if (frame.settle_into_standing or moving_target) and last and 0 < now - last[0] <= 2 * self._tick_s:
                dt_ms = (now - last[0]) * 1000
                self._pose_velocity[side] = (now, tuple(
                    (value - old) / dt_ms for value, old in zip(pose, self._pose_start(side))
                ))
            self._publish_pose(side, pose)
            if holding and notify_holds:
                activity = self._arm_hold_activities.pop(side, "")
                if activity and self._on_arm_hold:
                    self._on_arm_hold(side, started, activity)

    def _publish_pose(self, channel: str, pose: PoseValues) -> None:
        if channel in self._joint_axes:
            for axis, value in zip(self._joint_axes[channel], pose):
                axis.current = value
        else:
            # Initialize every axis, then send only the axes that changed.
            previous = self._pose_values.get(channel)
            for i, (param, value) in enumerate(zip(self._pose_path_params[channel], pose)):
                if previous is None or previous[i] != value:
                    self._osc.set_param(param, value)
        self._pose_values[channel] = pose

    def _start_motion(self) -> None:
        if self._motion_task and not self._motion_task.done():
            return
        self._motion_task = asyncio.create_task(self._motion_loop())

    def clear_motion_activity(self) -> None:
        self._motion_activity = ""

    def _start_pose(
        self,
        kind: str,
        side: str,
        pose: str,
        ms: int,
    ) -> tuple[bool, str]:
        values = (
            self._avatar.hand_pose_values
            if kind == "hand"
            else self._avatar.arm_pose_values
        )
        if pose not in values:
            self._log(f"[action] unknown {kind} pose: {pose}")
            return False, f"unknown_{kind}_pose"
        default_name = (
            self._avatar.default_hand_pose
            if kind == "hand"
            else self._avatar.default_arm_pose
        )
        default_value = values.get(default_name, 0)
        if kind == "hand":
            left = self._avatar.left_hand_pose_param
            right = self._avatar.right_hand_pose_param
        else:
            left = self._avatar.left_arm_pose_param
            right = self._avatar.right_arm_pose_param
        params = []
        missing: list[str] = []
        if side in {"left", "both"}:
            if left:
                params.append(("left", left))
            else:
                missing.append("left")
        if side in {"right", "both"}:
            if right:
                params.append(("right", right))
            else:
                missing.append("right")
        if missing:
            self._log(
                f"[action] {kind} profile has no parameter for "
                + ",".join(missing)
            )
            return False, f"missing_{kind}_parameter"
        until = time.monotonic() + ms / 1000
        for limb, param in params:
            if kind == "arm" and self._contact and limb in self._contact.hands:
                self.release_pose_paths({limb})
            key = f"{kind}:{limb}"
            self._pose_state[key] = (pose, limb, until)
            old = self._pose_tasks.get(key)
            if old and not old.done():
                old.cancel()
            self._pose_tasks[key] = asyncio.create_task(
                self._pulse_pose(key, param, values[pose], default_value, ms)
            )
        return True, ""

    async def _pulse_pose(
        self,
        key: str,
        param: str,
        value: int,
        default: int,
        ms: int,
    ) -> None:
        task = asyncio.current_task()
        try:
            self._osc.set_param(param, value)
            await asyncio.sleep(max(0.1, ms / 1000))
            if self._pose_tasks.get(key) is task:
                self._osc.set_param(param, default)
        finally:
            if self._pose_tasks.get(key) is task:
                self._pose_state.pop(key, None)

    def _cancel_action_tasks(self) -> None:
        self._pose_handoff = None
        self.cancel_view_path()
        self.release_gaze()
        self._motion_activity = ""
        for task in (self._gesture_task, self._motion_task):
            if task and not task.done():
                task.cancel()
        for task in self._pose_tasks.values():
            if not task.done():
                task.cancel()
        self._gesture_task = None
        self._motion_task = None
        self._pose_tasks.clear()

    async def aclose(self) -> None:
        self._pending_palms = None
        self._arm_focus = None
        self._schedule_idle_arm()
        if self._idle_gaze:
            self._idle_gaze.pause()
            self._idle_gaze = None
        self._cancel_action_tasks()
        if self._motion_timer is not None:
            self._motion_timer.shutdown(wait=False, cancel_futures=True)
            self._motion_timer = None
        for side in self._pose_values.keys() - self._joint_axes.keys():
            for param in self._pose_path_params[side]:
                self._osc.set_param(param, 0.0)
        self._contact = None
        self._contact_result = ""
        self._pose_paths.clear()
        self._pose_velocity.clear()
        self._held_poses.clear()
        self._arm_hold_activities.clear()
        self._pose_values.clear()
        if self._gesture_param:
            self._osc.set_param(self._gesture_param, self._gesture_reset)
        for axis in self._motion_axes:
            axis.current = 0.0
            axis.target = 0.0
            axis.until = 0.0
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
        self._reset_poses()
        for param in self._avatar.emotion_params.values():
            self._osc.set_param(param, False)
        if self._avatar.thinking_param:
            self._osc.set_param(self._avatar.thinking_param, False)
        self._current_emotion = ""
        self._current_thinking = None
        self._gesture_param = ""
        self._gesture_name = ""
        self._gesture_until = 0.0
        self._motion_request.clear()
        self._last_action_summary = ""
        self._last_blocked_summary = ""

    def _reset_poses(self) -> None:
        for task in self._pose_tasks.values():
            task.cancel()
        self._pose_tasks.clear()
        self._pose_state.clear()
        hand_default = self._avatar.hand_pose_values.get(
            self._avatar.default_hand_pose,
            0,
        )
        arm_default = self._avatar.arm_pose_values.get(
            self._avatar.default_arm_pose,
            0,
        )
        for param in (
            self._avatar.left_hand_pose_param,
            self._avatar.right_hand_pose_param,
        ):
            if param:
                self._osc.set_param(param, hand_default)
        for param in (
            self._avatar.left_arm_pose_param,
            self._avatar.right_arm_pose_param,
        ):
            if param:
                self._osc.set_param(param, arm_default)
