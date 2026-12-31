"""Timed view and walking inputs. Movement axes share one stance handoff and brake together."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from .action_plan import HEAD_AXES, MOVE_AXES, ViewSegment

MEASURED_MOVE_MIN_POWER = 0.16
STOP_SETTLE_S = 0.40


def approach(current: float, target: float, step: float) -> float:
    if current < target:
        return min(target, current + step)
    if current > target:
        return max(target, current - step)
    return target


@dataclass
class _DistanceGoal:
    metres: float
    distance: float = 0.0
    last_tick: float | None = None
    started: float | None = None
    stopping: float | None = None
    result: str = ""

    def drive(
        self, now: float, ground: float | None, speed: float | None, until: float, power: float,
    ) -> float:
        if self.started is None:
            self.started = now
        if self.last_tick is not None and speed is not None:
            # Use the previous interval's distance for this ramp, as in the
            # calibrated controller. Continue integrating during braking.
            power = min(power, max(MEASURED_MOVE_MIN_POWER, (self.metres - self.distance) * 2))
            self.distance = max(0.0, self.distance + speed * min(now - self.last_tick, .10))
        self.last_tick = now
        if self.stopping is not None:
            return 0.
        if ground == 0:
            self.result = "游戏回读显示离地，已结束移动输入"
            power = 0.
        elif ground is None or speed is None:
            self.result = "移动回读中断，已结束移动输入"
            power = 0.
        elif self.metres - self.distance <= max(.008, speed * .06):
            self.result = "已开始收步"
        elif now >= until:
            self.result = "移动到时限，目标可能未达到"
        elif now - self.started >= .55 and self.distance < .015:
            self.result = "没有检测到预期方向的位移，已停止继续推"
        else:
            return power
        self.stopping = now
        return power


@dataclass
class WalkingInput:
    """One timed or distance-limited request, with an optional pose-clock start."""

    vertical: float = 0.
    horizontal: float = 0.
    direction: str = ""
    power: float = 0.
    until: float = 0.
    starts_at: float = 0.
    after_pose: float = 0.
    goal: _DistanceGoal | None = None
    result: str = ""

    def start(
        self, direction: str, power: float, until: float, *,
        starts_at: float = 0., after_pose: float = 0., cm: int = 0,
    ) -> None:
        self.direction, self.power, self.until = direction, power, until
        self.starts_at, self.after_pose = starts_at, after_pose
        self.goal = _DistanceGoal(cm / 100) if cm else None
        self.result = ""

    def stop(self, *, immediate: bool = False) -> None:
        self.goal = None
        self.direction = ""
        self.power = self.until = self.starts_at = self.after_pose = 0.
        if immediate:
            self.vertical = self.horizontal = 0.

    def active(self, now: float) -> bool:
        # A late pose tick can shift a queued walk beyond its original deadline.
        return bool(self.after_pose or self.goal or self.vertical or self.horizontal or now < self.until)

    def deadline(self, pose_delay: float) -> float:
        if self.goal and self.goal.stopping is not None:
            return self.goal.stopping + STOP_SETTLE_S
        if self.after_pose:
            return self.until + (self.after_pose + pose_delay) - self.starts_at
        return self.until

    def advance(
        self, now: float, pose_delay: float, step: float, read: Callable[[str, float], float | None],
    ) -> str:
        if self.after_pose:
            self.until = self.deadline(pose_delay)
            self.starts_at = self.after_pose + pose_delay
            if now >= self.starts_at:
                self.after_pose = 0.

        vertical, horizontal = MOVE_AXES.get(self.direction, (0., 0.))
        power = self.power if self.starts_at <= now < self.until else 0.
        goal = self.goal
        speed = None
        if goal and now >= self.starts_at:
            velocity = read("VelocityZ" if vertical else "VelocityX", now)
            if velocity is not None:
                speed = velocity * (vertical or horizontal)
            # Ground and velocity can expire while the legs are returning to
            # neutral. Check them before committing even the first input.
            power = goal.drive(now, read("Grounded", now), speed, self.until, power)
            if goal.stopping is not None:
                self.until = goal.stopping

        self.vertical = approach(self.vertical, vertical * power if power else 0., step)
        self.horizontal = approach(self.horizontal, horizontal * power if power else 0., step)
        if goal and goal.stopping is not None:
            current = self.vertical if vertical else self.horizontal
            stopped = abs(current) <= .001 and speed is not None and abs(speed) < .04
            if stopped or now - goal.stopping >= STOP_SETTLE_S:
                self.result = f"{goal.result}。按游戏速度估计共移 {goal.distance * 100:.0f} 厘米。"
                self.goal = None
                return self.result
        return ""


@dataclass
class LookInput:
    """View stick, separate from the avatar's neck and torso pose."""

    desktop: bool
    minimum: float
    horizontal: float = 0.
    vertical: float = 0.
    target_yaw: float = 0.
    target_pitch: float = 0.
    direction: str = ""
    until: float = 0.

    def start(self, segment: ViewSegment, deadline: float) -> float:
        yaw, pitch = HEAD_AXES[segment.direction]
        if yaw and not pitch:
            self.vertical = 0.
        power = yaw * segment.power
        if power and self.desktop:
            power = math.copysign(max(abs(power), self.minimum), power)
        self.target_yaw, self.target_pitch = power, pitch * segment.power
        self.direction, self.until = segment.direction, deadline
        return power

    def stop(self, *, immediate: bool = False) -> None:
        self.direction = ""
        self.target_yaw = self.target_pitch = self.until = 0.
        if immediate:
            self.horizontal = self.vertical = 0.

    def active(self, now: float) -> bool:
        return now < self.until or abs(self.horizontal) > .0001 or abs(self.vertical) > .0001

    def advance(self, now: float, step: float, turn_step: float) -> None:
        yaw = self.target_yaw if now < self.until else 0.
        pitch = self.target_pitch if now < self.until else 0.
        self.horizontal = approach(self.horizontal, yaw, turn_step if self.desktop else step)
        self.vertical = approach(self.vertical, pitch, step)
