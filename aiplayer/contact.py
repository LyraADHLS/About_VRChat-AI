"""Approach and hold avatar hand contacts using proximity feedback."""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import hypot

from .posture import PostureController

DIGITS = ("thumb", "index", "middle", "ring", "little")
DIGIT_LABELS = ("拇指", "食指", "中指", "无名指", "小指")
REACH_DIRECTIONS = {"up": "向上", "forward": "向前", "side": "向外"}


@dataclass(frozen=True)
class PalmTarget:
    """One hand in chest space. A direction requests a straight reach, not a point."""

    side: str
    anchor: str
    offset_cm: tuple[float, ...] = ()
    elbow: str = "free"
    facing: str = "free"
    tips: bool = False
    digit: str = ""
    tip_local: tuple[float, ...] = ()
    tip_axis: tuple[float, ...] = ()
    thumb_local: tuple[float, ...] = ()

    @property
    def label(self) -> str:
        side = "左" if self.side == "left" else "右"
        if self.anchor == "frame":
            return side + "拇指和" + DIGIT_LABELS[DIGITS.index(self.digit)]
        if not self.offset_cm:
            return side + "臂" + REACH_DIRECTIONS[self.anchor] + "伸直"
        origin = {"chest": "胸部", "shoulder": "肩", "crown": "头顶", "forehead": "额头",
                  "cheek": "脸颊", "current": "当前位置"}
        point = ",".join(f"{v:g}" for v in self.offset_cm)
        label = DIGIT_LABELS[DIGITS.index(self.digit)] + "尖" if self.digit else ("手指尖" if self.tips else "掌")
        return f"{side}{label}相对{origin[self.anchor]}({point})厘米"


@dataclass(frozen=True)
class PalmGoal:
    """One synchronized request, either paired surfaces or one target per hand."""

    targets: tuple[PalmTarget, ...]
    hold_ms: int
    gap_cm: float | None = None
    mirrored: bool = False

    @classmethod
    def parse(cls, text: str, max_hold_ms: int) -> PalmGoal:
        text = text.lower()
        gap = re.fullmatch(r"(\d{1,2}(?:\.\d{1,2})?)(?:cm)?(?::(\d{1,5}))?", text)
        frame = re.fullmatch(r"frame:(index|middle|ring|little)(?::(\d{1,5}))?", text)
        duration = "2000"
        targets = {}
        if gap:
            duration = gap[2] or duration
        elif frame:
            duration = frame[2] or duration
            for side in ("left", "right"):
                targets[side] = PalmTarget(side, "frame", tips=True, digit=frame[1])
        else:
            members = text.split("+")
            for index, member in enumerate(members):
                side, *parts = member.split(":")
                if side not in {"left", "right", "both"} or not parts:
                    raise ValueError("Expected hand and target")
                digit = parts[0] if parts[0] in DIGITS else ""
                tips = parts[0] == "tips" or bool(digit)
                if tips:
                    parts.pop(0)
                    if not parts:
                        raise ValueError("Missing fingertip target")
                if not tips and parts[0] in REACH_DIRECTIONS:
                    anchor, offset, elbow = parts.pop(0), (), "straight"
                else:
                    anchor = parts.pop(0) if parts[0] in {"shoulder", "crown", "forehead", "cheek", "current"} else "chest"
                    if anchor == "current" and tips:
                        raise ValueError("Relative shifts use the palm centre")
                    if len(parts) < 3 or not all(re.fullmatch(r"-?\d{1,3}(?:\.\d{1,2})?", p) for p in parts[:3]):
                        raise ValueError("Expected three coordinates in centimetres")
                    offset = tuple(map(float, parts[:3]))
                    if side == "both" and anchor != "current" and offset[0] < 0:
                        raise ValueError("Mirrored offsets use a nonnegative half-width")
                    parts = parts[3:]
                    elbow = parts.pop(0) if parts and parts[0] in {"out", "straight", "free"} else "free"
                facing = parts.pop(0) if parts and parts[0] in {
                    "up", "down", "in", "forward", "free", "tipin", "tipdown", "tipin-down"
                } else "free"
                if parts:
                    if index != len(members) - 1 or len(parts) != 1:
                        raise ValueError("Use one shared hold after the final hand")
                    duration = parts[0]
                for name in (("left", "right") if side == "both" else (side,)):
                    if name in targets:
                        raise ValueError("Duplicate hand")
                    point = (-offset[0], *offset[1:]) if offset and side == "both" and name == "left" else offset
                    targets[name] = PalmTarget(name, anchor, point, elbow, facing, tips, digit)
        if not re.fullmatch(r"\d{1,5}", duration) or not 100 <= int(duration) <= max_hold_ms:
            raise ValueError("Invalid hold")
        return cls(tuple(targets[k] for k in sorted(targets)), int(duration),
                   float(gap[1]) if gap else None, text.startswith("both:"))

    @property
    def side(self) -> str:
        return self.targets[0].side if len(self.targets) == 1 else ""

    @property
    def sides(self) -> tuple[str, ...]:
        return (self.side,) if self.side else ("left", "right")

    @property
    def frame_digit(self) -> str:
        return self.targets[0].digit if self.targets and self.targets[0].anchor == "frame" else ""

    @property
    def label(self) -> str:
        if self.gap_cm is not None:
            return f"双掌间距目标{self.gap_cm:g}厘米"
        if self.frame_digit:
            digit = DIGIT_LABELS[DIGITS.index(self.frame_digit)]
            return f"胸前双手围合，拇指尖相对在下、{digit}尖相对在上"
        return "、".join(t.label for t in self.targets)


@dataclass(frozen=True)
class ContactTarget:
    sensor: str
    side: str
    pose: tuple[float, ...]
    axis: int
    palm_axes: tuple[tuple[float, float, float], ...] = ()

    def palm_offset(self, pose: tuple[float, ...]) -> tuple[float, ...] | None:
        """Estimate the palm's offset in metres near the calibrated target."""
        if not self.palm_axes:
            return None
        delta = tuple(value - base for value, base in zip(pose, self.pose))
        if max(map(abs, delta)) > 0.20:
            return None
        return tuple(sum(change * slope for change, slope in zip(delta, component))
                     for component in zip(*self.palm_axes))


class ContactControl:
    """Smoothly approach a calibrated pose and search locally if proximity drops."""

    _THRESHOLD = 0.5
    _STEP = 0.09
    _PROBE_WAIT = 0.32
    _READING_MAX_AGE = 0.5

    def __init__(
        self, target: ContactTarget, pose: tuple[float, ...], now: float,
        velocity: tuple[float, ...] = (),
    ) -> None:
        self.target = target
        self.pose = pose
        self.velocity = velocity or (0.0,) * len(pose)
        self._desired = target.pose
        self._best = (0.0, self._desired)
        self._probe_values = iter(())
        self._probing = False
        self._accept_reading_at = now
        self._settled_at: float | None = None
        self._retry_after = float("-inf")
        self.reading: tuple[float, float] | None = None
        self.palm_offset = target.palm_offset(pose)

    def step(
        self, now: float, dt: float, reading: tuple[float, float] | None,
        arm_readback: tuple[float, ...] | None = None,
    ) -> tuple[float, ...]:
        goal = self._desired
        values = []
        for axis, (old, speed, new) in enumerate(zip(self.pose, self.velocity, goal)):
            value, speed = PostureController._follow(old, speed, new, dt)
            bounded = max(0.0 if axis < 2 else -1.0, min(1.0, value))
            values.append((bounded, speed if value == bounded else 0.0))
        self.pose, self.velocity = tuple(value[0] for value in values), tuple(value[1] for value in values)
        self.palm_offset = self.target.palm_offset(arm_readback if arm_readback is not None else self.pose)
        if reading and (reading[1] < self._accept_reading_at or now - reading[1] > self._READING_MAX_AGE):
            reading = None
        self.reading = reading
        if max(abs(current - desired) for current, desired in zip(self.pose, goal)) > 0.012:
            self._settled_at = None
            return self.pose
        if self._settled_at is None:
            self._settled_at = now
        if self.confirmed:
            self._probing = False
            return self.pose
        if now - self._settled_at < self._PROBE_WAIT:
            return self.pose

        if reading is None:
            return self.pose
        strength, received = reading
        if self._probing:
            if strength > self._best[0] + 0.015:
                self._best = strength, self._desired
            # A sensor can stay at zero through several tries. Each settled pose
            # still gets a chance to change that reading.
            next_target = next(self._probe_values, None)
            if next_target is None:
                self._probing = False
                self._retry_after = now + 1.5
                if self._best[1] != self._desired:
                    self._aim(self._best[1], now)
            else:
                self._aim(next_target, now)
        elif strength < self._THRESHOLD and received >= self._retry_after:
            self._best = strength, self._desired
            self._probe_values = iter(self._recovery_targets())
            first = next(self._probe_values, None)
            if first is not None:
                self._probing = True
                self._aim(first, now)
        return self.pose

    def _recovery_targets(self) -> list[tuple[float, ...]]:
        start = self._desired
        primary = self.target.axis
        offset = self.palm_offset
        guided = offset is not None and hypot(*offset) >= 0.006
        candidates: dict[tuple[float, ...], tuple[bool, float]] = {}

        def add(axis: int, step: float, derivative: tuple[float, ...] = ()) -> None:
            base = self.target.pose[axis]
            limit = 0.20 if self.target.palm_axes else 0.24
            low, high = max(0.0 if axis < 2 else -1.0, base - limit), min(1.0, base + limit)
            value = round(min(high, max(low, start[axis] + step)), 4)
            if abs(value - start[axis]) >= 0.015:
                pose = (*start[:axis], value, *start[axis + 1:])
                if guided:
                    delta = value - start[axis]
                    score = hypot(*(error + slope * delta for error, slope in zip(offset, derivative)))
                    candidates[pose] = False, score
                else:
                    candidates[pose] = axis != primary, -hypot(*derivative)

        if not self.target.palm_axes:
            for direction in (1, -1, 2, -2, 3, -3):
                add(primary, direction * self._STEP)
            return list(candidates)

        for axis, derivative in enumerate(self.target.palm_axes):
            reach = hypot(*derivative)
            if reach >= 0.02:
                step = min(0.18, max(0.04, 0.012 / reach))
                add(axis, step, derivative)
                add(axis, -step, derivative)

        return sorted(candidates, key=candidates.__getitem__)[:6]

    def _aim(self, target: tuple[float, ...], now: float) -> None:
        self._desired = target
        self._accept_reading_at = now
        self._settled_at = None

    def describe(self) -> str:
        if self.confirmed:
            return f"传感器确认在目标范围内（接近强度 {self.reading[0]:.2f}）"
        estimate = ""
        if self.palm_offset is not None:
            estimate = f"，手掌估计距目标 {100 * hypot(*self.palm_offset):.1f} 厘米"
        if self.reading is None:
            return f"接触待回读{estimate}"
        status = "正在微调" if self._probing else "接触尚未确认"
        return f"{status}（接近强度 {self.reading[0]:.2f}）{estimate}"

    @property
    def confirmed(self) -> bool:
        return bool(self._settled_at is not None and self.reading and self.reading[0] >= self._THRESHOLD)


@dataclass
class ContactAction:
    hands: dict[str, tuple[str, ContactControl]]
    hold_s: float | None
    until: float
    reached_at: float | None = None

    def update(self, now: float) -> str:
        if all(control.confirmed for _, control in self.hands.values()):
            if self.reached_at is None:
                self.reached_at = now
            confirmed_through = min(control.reading[1] for _, control in self.hands.values() if control.reading)
            if self.hold_s is not None and confirmed_through - self.reached_at >= self.hold_s:
                return "held"
        else:
            self.reached_at = None
        return "unconfirmed" if self.hold_s is not None and now >= self.until else ""
