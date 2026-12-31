"""Compile a pose from one snapshot, then sample its joint trajectories.

The controller owns the clock, live targets and OSC. This module only works with
normalized joint values, milliseconds, and the avatar's measured travel curves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Container, NamedTuple, Sequence, cast

from .plan import (
    ARM_RETURN_MS, COORDINATED_POSE_MINIMUMS, STANCE_CHANNELS, SUPPORT_CHANNELS,
    PoseKeyframe, PoseStage, PoseTarget, PoseValues,
)
from .posture import (
    FOOT_PLACEMENT_CHANNELS, PostureController, foot_placement_steps, support_transfer, support_waypoint,
)
from .profile import FINGER_CHANNELS, LEG_CHANNELS, Avatar

if TYPE_CHECKING:
    from ..config import Safety

STANDING_RETURN_MS = 650
ARM_TRAVEL_MS_PER_UNIT = 450
TORSO_TRAVEL_MS_PER_UNIT = 750
PELVIS_ACCEL_CM_S2 = 200
POSE_BRAKE_MS = 300

Pose = dict[str, PoseValues]
Paths = dict[str, list[PoseKeyframe]]
TravelCurves = tuple[tuple[tuple[float, float], ...], ...]


@dataclass(frozen=True)
class JointPath:
    """A complete joint path in controller coordinates, ready for a start time."""

    start: PoseValues
    frames: tuple[PoseKeyframe, ...]


class PathPoint(NamedTuple):
    pose: PoseValues
    velocity: PoseValues
    holding: bool
    finished: bool
    moving_target: bool


def _target(frame: PoseKeyframe, channel: str, standing: PoseValues | None, safety: Safety) -> PoseValues:
    pose = cast(PoseValues, frame.pose)  # All keep values are resolved before scheduling.
    if standing is not None:
        if frame.settle_into_standing:
            # Standing may adjust the joint angles, but the landing still owns foot width.
            if channel in LEG_CHANNELS and len(standing) == 4:
                return (*standing[:3], pose[3])
            return standing
        if frame.expressive:
            return PostureController.expressive_target(pose, standing, pose_cap(channel, safety), frame.expressive)
    return pose


def pose_delta_ms(at: float, reference: float) -> float:
    """Compare pose clock instants at microsecond precision, ignoring subtraction noise."""
    return round((at - reference) * 1000, 3)


class ScheduledPath(NamedTuple):
    """A joint path on the shared pose clock. Segments include their start but not their end."""

    started: float
    start: PoseValues
    frames: tuple[PoseKeyframe, ...]

    @property
    def end(self) -> float:
        """Time of the last target, including any timed holds before completion."""
        return self.started + sum(frame.duration_ms or 0 for frame in self.frames) / 1000

    def locate(self, now: float) -> tuple[int, float]:
        """Return the segment and time within it. Past the end, the index is len(frames)."""
        elapsed = pose_delta_ms(now, self.started)
        for i, frame in enumerate(self.frames):
            if frame.duration_ms is None or elapsed < frame.duration_ms:
                return i, elapsed
            elapsed -= frame.duration_ms
        return len(self.frames), elapsed

    def timed_frame(self, now: float) -> PoseKeyframe | None:
        index, _ = self.locate(now)
        if index < len(self.frames) and self.frames[index].duration_ms is not None:
            return self.frames[index]
        return None

    def sample(
        self, now: float, channel: str, standing: PoseValues | None, safety: Safety, curves: TravelCurves = (),
    ) -> PathPoint:
        index, elapsed = self.locate(now)
        finished = index == len(self.frames)
        frame = self.frames[-1] if finished else self.frames[index]
        target = _target(frame, channel, standing, safety)
        moving = frame.settle_into_standing or bool(standing is not None and frame.expressive)
        if finished or frame.duration_ms is None:
            return PathPoint(target, (), not finished and any(target), True, moving)

        # Only the two endpoints of this segment follow the current stance.
        # Resolving older targets again would repeat the whole gesture each tick.
        previous = self.frames[index - 1] if index else None
        start = _target(previous, channel, standing, safety) if previous else self.start
        zero = (0.,) * len(start)
        incoming = frame.start_velocity or (previous.end_velocity if previous else ()) or zero
        pose, speed = sample_pose_frame(
            start, target, incoming, frame.end_velocity or zero, elapsed, frame.duration_ms, travel_curves=curves,
        )
        return PathPoint(pose, speed, frame.hold, False, moving)


def finger_target(pose: PoseTarget, width: int) -> PoseTarget:
    """The two-value shorthand is always grip + index, including in a pose_path."""
    if width == 7 and len(pose) == 2:
        grip, index = pose
        return grip, index, grip, grip, grip, 0., 0.
    return pose


def shape_pose_frames(start: PoseValues, frames: Sequence[PoseKeyframe]) -> tuple[PoseKeyframe, ...]:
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


def retarget_pose(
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


def map_travel(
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


def sample_pose_frame(
    start: PoseValues, target: PoseValues, initial: PoseValues, final: PoseValues,
    elapsed_ms: float, duration_ms: int, *, travel_curves: TravelCurves = (),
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
            a, v0 = map_travel(curve, a, v0)
            b, v1 = map_travel(curve, b, v1)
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
            value, speed = map_travel(curve, value, speed, inverse=True)
        positions.append(round(value, 4))
        speeds.append(speed)
    return tuple(positions), tuple(speeds)


def pose_cap(channel: str, safety: Safety) -> float:
    if channel in {"torso", "waist"}:
        return max(0.0, min(1.0, safety.torso_max_power))
    if channel == "neck":
        return max(0.0, min(1.0, safety.head_max_power))
    return 1.0


def align_support(avatar: Avatar, targets: dict[str, PoseTarget], pose: Pose) -> None:
    """An optional avatar calibration ties bilateral flexion to one depth."""
    ratios = avatar.support_per_drop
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


@dataclass(frozen=True)
class PoseSample:
    """Read the joints once, at a common time. Keys match the controller's channel names."""

    avatar: Avatar
    safety: Safety
    positions: Pose
    incoming: dict[str, tuple[float, PoseValues]] = field(default_factory=dict)
    active: frozenset[str] = frozenset()
    held: frozenset[str] = frozenset()
    balance: frozenset[str] | None = None
    planted: bool = False
    landing_width: float | None = None
    standing: Pose = field(default_factory=dict)

    def position(self, channel: str) -> PoseValues:
        return self.positions[channel.removesuffix("_arm")]

    def duration_ms(
        self, duration: int, start: PoseValues, target: PoseValues, *, channel: str = "", entering: bool = False,
        through: bool = False,
    ) -> int:
        if target == start:
            return duration
        change = max(abs(end - begin) for begin, end in zip(start, target))
        travel = change * (TORSO_TRAVEL_MS_PER_UNIT if channel in {"torso", "waist"} else ARM_TRAVEL_MS_PER_UNIT)
        if self.avatar.arm_model and channel in {"left", "right"}:
            shoulder = self.position(channel + "_shoulder")
            travel = max(travel, self.avatar.arm_model.travel_ms(channel, start + shoulder, target + shoulder))
        if channel == "pelvis":
            travel = max(travel, TORSO_TRAVEL_MS_PER_UNIT * abs(target[0] - start[0]))
            curve = self.avatar.pelvis_drop_cm
            if curve and len(target) >= 3:
                distance = abs(map_travel(curve, target[2])[0] - map_travel(curve, start[2])[0])
                travel = max(travel, TORSO_TRAVEL_MS_PER_UNIT * distance / curve[-1][1])
                # A rest-to-rest cubic peaks at 6 * distance / duration². The
                # whole segment already includes that time at a through point.
                if not through:
                    travel = max(travel, 1000 * math.sqrt(6 * distance / PELVIS_ACCEL_CM_S2))
        if entering:
            sampled = self.incoming.get(channel.removesuffix("_arm"))
            if sampled and any(v * (b - a) < 0 for a, b, v in zip(start, target, sampled[1])):
                # Cubic ease starts at 6 * distance / duration². Limit that
                # acceleration to twice the nominal speed per braking window.
                travel = max(travel, POSE_BRAKE_MS, math.sqrt(3 * travel * POSE_BRAKE_MS))
        return max(duration, round(4 * self.avatar.motion_tick_ms), math.ceil(travel))

    def joint_path(
        self, side: str, frames: tuple[PoseKeyframe, ...], *, return_to_neutral: bool = False,
    ) -> tuple[tuple[PoseKeyframe, ...], JointPath]:
        """Keep the reported command separate from the controller's automatic return."""
        start = previous = self.positions[side]
        count = len(start)
        timed: list[PoseKeyframe] = []
        cap = pose_cap(side, self.safety)
        keep_width = side in LEG_CHANNELS and count == 4 and not frames[-1].release
        for frame in frames:
            omitted = None if keep_width else 0.0
            target = frame.pose + (omitted,) * (count - len(frame.pose))
            pose = tuple(current if value is None else max(-cap, min(cap, value))
                         for current, value in zip(previous, target))
            duration = frame.duration_ms
            if duration is not None and not frame.hold:
                duration = self.duration_ms(duration, previous, pose, channel=side, entering=not timed)
            timed.append(PoseKeyframe(duration, pose, frame.hold))
            previous = pose
        command = path = tuple(timed)
        neutral = (0.0, 0.0, 0.0, start[3]) if keep_width else (0.0,) * count
        settle = self.balance is not None and side in self.balance
        relax_arm = settle and side in {"left", "right"}
        if relax_arm and frames[-1].release:
            path = (*path[:-1], replace(path[-1], settle_into_standing=True))
        elif return_to_neutral and path[-1].duration_ms is not None and (previous != neutral or relax_arm):
            duration = STANDING_RETURN_MS if settle else ARM_RETURN_MS
            if self.avatar.arm_model and side in {"left", "right"}:
                destination = self.standing.get(side, neutral) if settle else neutral
                duration = self.duration_ms(duration, previous, destination, channel=side)
            duration = max(duration, round(4 * self.avatar.motion_tick_ms))
            path += (PoseKeyframe(duration, neutral, settle_into_standing=settle),)
        return command, self.shape_path(side, path)

    def shape_path(self, side: str, frames: Sequence[PoseKeyframe]) -> JointPath:
        """Blend the last observed velocity into the first frame, then through waypoints."""
        start = self.positions[side]
        sampled = self.incoming.get(side)
        first = frames[0]
        if sampled and first.duration_ms and not first.hold:
            if first.settle_into_standing:
                first = replace(first, pose=self.standing.get(side, first.pose))
            channel = f"{side}_arm" if side in {"left", "right"} else side
            minimums = COORDINATED_POSE_MINIMUMS.get(channel, (-1,) * len(start))
            if channel in FINGER_CHANNELS and len(start) == 2:
                minimums = (0, 0)
            age_ms, velocity = sampled
            start, first = retarget_pose(start, first, velocity, age_ms, minimums, pose_cap(side, self.safety))
            frames = (first, *frames[1:])
        return JointPath(start, shape_pose_frames(start, frames))

    def release_paths(
        self, active: set[str], duration_ms: int, *, plant_feet: bool, follow_support: Container[str],
    ) -> dict[str, JointPath]:
        """Unload the hips and knees together. Other joints can follow the same rise."""
        neutral = {side: (0.0,) * len(self.positions[side]) for side in active}
        if plant_feet and self.avatar.has_foot_placement:
            for side in active.intersection(LEG_CHANNELS):
                neutral[side] = (*neutral[side][:3], self.positions[side][3])
        span = duration_ms
        result: dict[str, JointPath] = {}
        if SUPPORT_CHANNELS <= active:
            support = active & STANCE_CHANNELS
            start = {ch: self.positions[ch] for ch in support}
            span = max(self.duration_ms(duration_ms, pose, neutral[ch], channel=ch, entering=True)
                       for ch, pose in start.items())
            # Standing balance is already carrying the weight. Replanting
            # these feet would flex the unloaded ankle just before walking.
            via = {}
            if ("pelvis" in self.active or "pelvis" in self.held) and not any(start.get("foot_lift", ())):
                via = support_waypoint(start, neutral, self.avatar.support_entry, self.avatar.support_bend)
            paths: Paths = {ch: [] for ch in support}
            elapsed, span = self.add_support_waypoint(paths, start, via, neutral, span)
            for ch, frames in paths.items():
                frames.append(PoseKeyframe(span - elapsed, neutral[ch]))
                result[ch] = self.shape_path(ch, frames)
        for side in active - result.keys():
            ms = span if side in follow_support else duration_ms
            release = PoseKeyframe(ms, neutral[side], release=side in {"left", "right"})
            _, result[side] = self.joint_path(side, (release,))
        return result

    def add_support_waypoint(
        self, paths: Paths, start: Pose,
        via: Pose, end: Pose, span: int,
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
        elapsed = max(
            self.duration_ms(approach, start[ch], pose, channel=ch, entering=not paths[ch], through=True)
            for ch, pose in via.items()
        )
        remaining = max(self.duration_ms(max(0, span - elapsed), pose, end[ch], channel=ch, through=True)
                        for ch, pose in via.items())
        for ch, pose in via.items():
            paths[ch].append(PoseKeyframe(elapsed, pose))
        return elapsed, elapsed + remaining


def needs_free_leg(
    avatar: Avatar, channels: Container[str], active: Container[str], pelvis: PoseValues | None,
) -> bool:
    """A leg-only request must first unload a planted pair of feet."""
    entry = avatar.support_entry
    if not entry or "pelvis" in channels or not any(leg in channels for leg in LEG_CHANNELS):
        return False
    if not all(leg in avatar.body_axes for leg in LEG_CHANNELS):
        return False
    # A squat may already be queued before we see the first change in depth.
    return bool(avatar.capabilities.get("planted_stance") or "pelvis" in active or (pelvis and pelvis[2] >= entry[0]))


class PoseTimeline:
    """Compile a whole action locally, before the controller replaces any live path."""

    def __init__(
        self, sample: PoseSample, stages: tuple[PoseStage, ...], *, expressive: bool = False,
        release: bool = False, auto_return: bool = True, previous_return: Pose | None = None,
    ) -> None:
        self.sample = sample
        avatar = sample.avatar
        requested = dict.fromkeys(channel for stage in stages for channel in stage.targets)
        channels = dict.fromkeys(previous_return or ()) | requested
        # Stepping and unloading the soles need a common support clock.
        # A hip lean leaves the leg joints available for balance.
        coordinated_feet = avatar.has_foot_placement and bool(channels.keys() & STANCE_CHANNELS) and (
            "foot_lift" in channels or "foot_lift" in sample.active or any(sample.position("foot_lift"))
            or any(
                side in LEG_CHANNELS and len(target) == 4 and target[3] is not None
                and target[3] != sample.position(side)[3]
                for stage in stages for side, target in stage.targets.items()
            )
        )
        first_stance = next((s for s in stages if not STANCE_CHANNELS.isdisjoint(s.targets)), None)
        # A later leg motion may need both ankles released during an earlier
        # rise. Borrow the other leg only on a rig with measured support.
        first_hip = first_stance.targets.get("pelvis", ()) if first_stance else ()
        rising = (len(first_hip) >= 3 and first_hip[2] == 0 and bool(requested.keys() & LEG_CHANNELS))
        if needs_free_leg(avatar, requested, sample.active, sample.positions.get("pelvis")) or (
                rising and avatar.support_entry and SUPPORT_CHANNELS <= sample.positions.keys()):
            channels.update(dict.fromkeys(("pelvis", *LEG_CHANNELS)))
        if coordinated_feet:
            channels.update(dict.fromkeys(FOOT_PLACEMENT_CHANNELS))
        initial = {channel: sample.position(channel) for channel in channels}
        self.coordinated_feet = coordinated_feet
        self.initial = self._previous = initial
        self.current = initial.copy()
        self._frames: Paths = {channel: [] for channel in channels}
        self._expressive: dict[str, tuple[bool, ...]] = {}
        self._details: list[str] = []
        # Joints lent to a step keep their original target.
        self._preserved = {ch for ch in channels.keys() - requested.keys() if ch.removesuffix("_arm") in sample.held}
        paired = SUPPORT_CHANNELS <= channels.keys() and STANCE_CHANNELS.isdisjoint(self._preserved)
        self._entry = avatar.support_entry if paired else ()
        self.return_pose = self._return_pose(requested, previous_return)
        returning = auto_return and stages[-1].duration_ms is not None
        standing_end = None
        if sample.planted and paired and (stages[-1].duration_ms is None or
                (returning and not any(any(self.return_pose[ch]) for ch in SUPPORT_CHANNELS))):
            standing_end = next((i for i in reversed(range(len(stages))) if not stages[i].hold), None)

        if (expressive and sample.balance is not None and stages[-1].duration_ms is not None
                and STANCE_CHANNELS.isdisjoint(requested)):
            for ch in requested.keys() & {"torso", "waist", "left_shoulder", "right_shoulder"}:
                self._expressive[ch] = (False,) * len(initial[ch])
        direct_release = release and not auto_return and sample.balance is not None and bool(avatar.support_entry)
        self._append_stages(stages, requested, first_stance, rising=rising, standing_end=standing_end,
                            direct_release=direct_release, returning=returning)
        self.authored_duration = self._duration()
        if returning:
            self._return_to_rest()
        self.release_duration = self._duration()
        self.description = "pose_path=" + "/".join(self._details)
        self.paths: dict[str, JointPath] = {}
        for channel, frames in self._frames.items():
            if channel in self._preserved and frames[-1].duration_ms is not None:
                frames.append(PoseKeyframe(None, frames[-1].pose, hold=True))
            self.paths[channel] = sample.shape_path(channel.removesuffix("_arm"), frames)

    def _duration(self) -> float:
        return sum(frame.duration_ms or 0 for frame in next(iter(self._frames.values()))) / 1000

    def _return_pose(self, requested: Container[str], previous_return: Pose | None) -> Pose:
        neutral = {ch: (0.0,) * len(pose) if ch in requested else pose for ch, pose in self.initial.items()}
        if self.coordinated_feet:
            neutral["foot_lift"] = (0.0,)
            lift = self.initial["foot_lift"][0]
            if lift and self.sample.landing_width is not None:
                swing = "left_leg" if lift < 0 else "right_leg"
                self.current[swing] = (*self.initial[swing][:3], self.sample.landing_width)
        if self.sample.avatar.has_foot_placement:
            for side in neutral.keys() & LEG_CHANNELS:
                neutral[side] = (*neutral[side][:3], self.current[side][3])
        if previous_return:
            neutral.update(previous_return)
        return neutral

    def _return_to_rest(self) -> None:
        self._expressive.clear()
        balance = self.sample.balance
        has_standing_target = balance is not None and any(
            ch.removesuffix("_arm") in balance for ch in self._frames
        )
        if self.return_pose != self.current or has_standing_target:
            self._transition(STANDING_RETURN_MS if balance is not None else ARM_RETURN_MS, self.return_pose,
                             settle=self._frames if balance is not None else ())

    def _transition(self, duration: int, target: Pose, *, settle: Container[str] = ()) -> None:
        previous, paths = self._previous, self._frames
        sample, entry = self.sample, self._entry
        avatar = sample.avatar
        stepping = self.coordinated_feet and (any(previous["foot_lift"]) or any(
            previous[leg][3] != target[leg][3] for leg in LEG_CHANNELS
        ))
        landing, via, lift_off = support_transfer(
            previous, target, entry, stepping=stepping, settling=bool(settle), bend=avatar.support_bend,
        )
        align_ms = resume_ms = 0
        if landing:
            align_ms = max(
                sample.duration_ms(min(duration // 5, POSE_BRAKE_MS), previous[ch], value,
                                   channel=ch, entering=not paths[ch])
                for ch, value in landing.items()
            )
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
            if (sample.planted and landing_needed) or (not sample.planted and (self.coordinated_feet or via)):
                resume_ms = POSE_BRAKE_MS
                target = {ch: (0.,) * len(pose) if ch in STANCE_CHANNELS else pose for ch, pose in target.items()}
        destination = target
        if lift_off:
            resume_ms = max(sample.duration_ms(duration // 2, value, target[ch], channel=ch)
                            for ch, value in lift_off.items())
            target = target | lift_off
            duration = max(0, duration - resume_ms)
        span = max(sample.duration_ms(duration, previous[ch], target[ch], channel=ch) for ch in paths)
        if avatar.arm_model:
            for side in ("left", "right"):
                arm, shoulder = side + "_arm", side + "_shoulder"
                if arm in paths and (previous[arm] != target[arm] or previous.get(shoulder) != target.get(shoulder)):
                    a = (*previous[arm], *previous.get(shoulder, sample.position(shoulder)))
                    b = (*target[arm], *target.get(shoulder, sample.position(shoulder)))
                    span = max(span, avatar.arm_model.travel_ms(side, a, b))
        foot_ms = 0
        if stepping:
            before_feet = {ch: previous[ch] for ch in FOOT_PLACEMENT_CHANNELS}
            after_feet = {ch: target[ch] for ch in FOOT_PLACEMENT_CHANNELS}
            bend = avatar.support_bend if entry and not settle else ()
            for ms, feet in foot_placement_steps(before_feet, after_feet, duration, entry, bend):
                ms = max(sample.duration_ms(ms, previous[ch], pose, channel=ch, entering=not paths[ch])
                         for ch, pose in feet.items())
                for ch, pose in feet.items():
                    paths[ch].append(PoseKeyframe(ms, pose))
                foot_ms += ms
                previous = previous | feet
            if foot_ms:
                # After the last landing a rise can still cross the foot IK switch.
                span = max(sample.duration_ms(max(0, span - foot_ms), previous[ch], pose, channel=ch)
                           for ch, pose in after_feet.items())
                via = support_waypoint(previous, target, entry, avatar.support_bend)
        if settle and sample.planted:
            # Standing balance keeps both soles loaded through the rise.
            via = {}
        elapsed, span = sample.add_support_waypoint(paths, previous, via, target, span)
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
                standing = (sample.balance is not None and channel in settle and channel not in self._preserved
                            and channel.removesuffix("_arm") in sample.balance)
                frames.append(PoseKeyframe(
                    remaining, destination[channel], settle_into_standing=standing,
                    expressive=self._expressive.get(channel, ()),
                ))
        self._previous = destination.copy()

    def _apply_targets(self, targets: dict[str, PoseTarget]) -> None:
        """Resolve omitted axes from the previous authored state, including finger shorthand."""
        current, expressive = self.current, self._expressive
        for channel, target in targets.items():
            cap = pose_cap(channel, self.sample.safety)
            if channel in FINGER_CHANNELS:
                target = finger_target(target, len(current[channel]))
            target = target + (None,) * (len(current[channel]) - len(target))
            if channel in expressive:
                expressive[channel] = tuple(
                    active or value is not None for active, value in zip(expressive[channel], target)
                )
            current[channel] = tuple(
                previous if value is None else max(-cap, min(cap, value))
                for previous, value in zip(current[channel], target)
            )
        align_support(self.sample.avatar, targets, current)

    def _append_stages(
        self, stages: tuple[PoseStage, ...], requested: dict[str, None], first_stance: PoseStage | None,
        *, rising: bool, standing_end: int | None, direct_release: bool, returning: bool,
    ) -> None:
        current, paths, entry = self.current, self._frames, self._entry
        borrowed = STANCE_CHANNELS - requested.keys() - self.sample.active if self.coordinated_feet and entry else set()
        last_step = -1
        if "pelvis" in borrowed:
            # A temporary closure may precede another step, including the automatic return.
            for i, stage in enumerate(stages):
                if any(len(pose) == 4 and pose[3] for ch, pose in stage.targets.items() if ch in LEG_CHANNELS):
                    last_step = i
            if returning and any(self.return_pose[leg][3] for leg in LEG_CHANNELS):
                last_step = len(stages)

        for index, stage in enumerate(stages):
            if (stage is first_stance and entry
                    and not any(current.get("foot_lift", ())) and not any(any(current[leg][3:]) for leg in LEG_CHANNELS)
                    and not any(any(t[3:]) for leg, t in stage.targets.items() if leg in LEG_CHANNELS)):
                if "pelvis" not in stage.targets and any(current["pelvis"]):
                    # Keep support during an upper-body prelude. Unload at the lift.
                    for ch in paths.keys() & STANCE_CHANNELS:
                        current[ch] = (0.,) * len(current[ch])
                    self._transition(POSE_BRAKE_MS, current)
                elif rising:
                    # A side lean followed by a lift can inherit loaded ankles.
                    for leg in LEG_CHANNELS - stage.targets.keys():
                        current[leg] = (0.,) * len(current[leg])
            self._apply_targets(stage.targets)
            duration = stage.duration_ms
            if self.coordinated_feet:
                current["foot_lift"] = (0.0,)
                # Keep the weight on both soles between steps instead of briefly
                # releasing foot IK or restoring a stale sample of free sway.
                if (borrowed and any(self._previous[leg][3] for leg in LEG_CHANNELS)
                        and not any(current[leg][3] for leg in LEG_CHANNELS)):
                    for ch in borrowed:
                        current[ch] = (0.0,) * len(current[ch])
                    if index < last_step:
                        current["pelvis"] = (0.0, entry[1], entry[0])
            if stage.hold:
                self._details.append("hold" if duration is None else f"hold:{duration}")
                for channel, frames in paths.items():
                    # A step borrows the free support joints. Don't turn an
                    # incidental sample of their sway into an indefinite hold.
                    standing = channel in STANCE_CHANNELS and bool(frames) and frames[-1].settle_into_standing
                    if duration is None and channel in STANCE_CHANNELS and (
                        standing or (channel not in requested and channel not in self._preserved)
                    ):
                        continue
                    frames.append(PoseKeyframe(
                        duration, current[channel], hold=index == len(stages) - 1, settle_into_standing=standing,
                        expressive=self._expressive.get(channel, ()),
                    ))
            else:
                assert duration is not None
                duration = max(
                    self.sample.duration_ms(duration, self._previous[channel], current[channel],
                                            channel=channel, entering=index == 0)
                    for channel in stage.targets
                )
                fields = "+".join(
                    channel + ":" + ":".join(f"{value:g}" for value in current[channel]) for channel in stage.targets
                )
                self._details.append(f"{duration}:{fields}")
                # A direct release already is the return stage. Let it leave foot
                # support via the same rest marks as a timed return.
                settle: Container[str] = ()
                if direct_release and index == len(stages) - 1:
                    settle = paths
                elif index == standing_end and not any(any(current[ch]) for ch in SUPPORT_CHANNELS):
                    settle = STANCE_CHANNELS
                self._transition(duration, current, settle=settle)
