"""解析模型首行指令并校验动作计划。这里不启动 OSC，也不执行动画。

控制行与 brain/prompt.py 的 CONTRACT 保持一致，例如
    <<emotion=happy gesture=wave move=forward:normal>>
    <<emotion=neutral voice=off>>
    <<emotion=unchanged look=scene>>
"""

from __future__ import annotations

import math
import re
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Callable, Container

from .contact import DIGITS, PalmGoal
from .posture import FOOT_PLACEMENT_CHANNELS, BalanceGoal
from .profile import BODY_AXIS_COUNTS, BODY_PATH_AXES, FINGER_CHANNELS, LEG_CHANNELS, RETIRED_BODY_AXES, Avatar

if TYPE_CHECKING:
    from ..config import Safety

MAX_CONTROL_LINE_CHARS = 4096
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
MIN_POSE_MS = 100
ARM_RETURN_MS = 450
MAX_POSE_HOLD_MS = 30_000
MAX_POSE_STAGES = 4
MAX_COORDINATED_POSE_STAGES = 8
MAX_POSE_PAUSES = 4

PoseValues = tuple[float, ...]
PoseTarget = tuple[float | None, ...]
ARM_POSE_MINIMUMS = (0, 0, -1, -1, -1)
ARM_POSE_COUNTS = {3, 4, 5}
COORDINATED_POSE_MINIMUMS = {
    "left_arm": ARM_POSE_MINIMUMS,
    "right_arm": ARM_POSE_MINIMUMS,
    "neck": (-1, -1),
    "torso": (-1, -1),
    **{channel: tuple(minimum for _, minimum in axes) for channel, axes in BODY_PATH_AXES.items()},
}
STANCE_CHANNELS = frozenset(FOOT_PLACEMENT_CHANNELS)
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

    def for_view_continuation(self) -> ActionPlan:
        """A continuation can append to a path or stop, never start an independent turn."""
        return ActionPlan(
            view_path=self.view_path, motion_path=self.motion_path,
            idle=self.idle if self.idle == "still" else "", blocked=self.blocked.copy(),
        )

    def for_arm_continuation(self, side: str) -> ActionPlan:
        """Keep the held arm and its supporting joints. Never split a coordinated pose."""
        allowed = {f"{side}_arm", f"{side}_shoulder", f"{side}_fingers", "neck", "torso", "waist"}
        blocked = self.blocked.copy()
        for channel in self.body_paths.keys() - allowed:
            blocked[channel] = "outside_arm_continuation"
        pose_path = self.pose_path
        if any(stage.targets.keys() - allowed for stage in pose_path):
            blocked["pose_path"] = "outside_arm_continuation"
            pose_path = ()
        frames = self.arm_paths.get(side)
        return ActionPlan(
            arm_paths={side: frames} if frames else {},
            body_paths={name: path for name, path in self.body_paths.items() if name in allowed},
            pose_path=pose_path, gaze=self.gaze, neck=self.neck,
            torso=self.torso, torso_power=self.torso_power, torso_ms=self.torso_ms,
            idle=self.idle if self.idle == "still" else "", activity=self.activity, blocked=blocked,
        )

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


def pose_path_problem(
    stages: tuple[PoseStage, ...], axes: dict[str, tuple[str, ...]], *, walking: bool = False,
) -> str:
    """Check the complete path against the same axes at planning and dispatch."""
    unavailable = {
        channel for stage in stages for channel, target in stage.targets.items()
        if len(target) > len(axes.get(channel, ()))
    }
    if unavailable:
        return "unavailable_pose_axes:" + ",".join(sorted(unavailable))
    for stage in stages:
        for key in stage.targets.keys() & set(FINGER_CHANNELS):
            if len(axes[key]) == 2 and any(
                v is not None and v < 0 for v in stage.targets[key]
            ):
                return "invalid_pose_path"
    if walking and any(not STANCE_CHANNELS.isdisjoint(stage.targets) for stage in stages):
        return "locomotion_controls_legs"
    return ""

def incompatible_body_fields(plan: ActionPlan, avatar: Avatar) -> str:
    """Dialogue also rejects legacy arm presets on a calibrated arm."""
    rejected = [channel for channel, reason in plan.blocked.items() if reason.startswith("invalid_")]
    if "pose_path" not in rejected and pose_path_problem(plan.pose_path, avatar.coordinated_pose_axes):
        rejected.append("pose_path")
    legacy_sides = ("left", "right") if plan.arm_side == "both" else (plan.arm_side,)
    for side, axes in (("left", avatar.left_arm_axes), ("right", avatar.right_arm_axes)):
        if not axes:
            continue
        channel = f"{side}_arm"
        if channel not in rejected and any(
            len(frame.pose) > len(axes) for frame in plan.arm_paths.get(side, ())
        ):
            rejected.append(channel)
        if plan.arm_pose and side in legacy_sides and side not in plan.arm_paths:
            legacy = f"arm={plan.arm_side}:{plan.arm_pose}"
            if legacy not in rejected:
                rejected.append(legacy)
    return "、".join(rejected)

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
