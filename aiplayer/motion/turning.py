"""Relative desktop yaw from time-stamped AngularY observations."""

from dataclasses import dataclass
from math import copysign


@dataclass
class AngleTurn:
    target: float  # signed degrees, right positive
    requested: float
    deadline: float
    power: float
    minimum: float
    started: float | None = None
    last: float | None = None
    rate: float = 0.
    angle: float = 0.
    braking: float | None = None
    result: str = ""
    # Start with one feedback interval. Measured response replaces this
    # estimate as soon as a turn is long enough to reach cruise speed.
    delay: float = .030
    # A session-local correction for the desktop stick's dead zone and
    # input delay. The target and integrated observation stay independent.
    brake_trim: float = 0.
    brake_speed: float = 0.
    samples: int = 0
    max_gap: float = 0.
    # Optional response measured against stationary landmarks on this desktop.
    deadzone: float = 0.
    max_dps: float = 0.
    driven: float = 0.
    last_drive: float | None = None

    @property
    def estimate(self) -> float | None:
        if not self.samples:
            return None
        if self.max_dps:
            return self.driven if self.angle * self.target > 0 else None
        return self.angle

    @property
    def response_ratio(self) -> float | None:
        """Compare settled responses only. AngularY can have a different scale."""
        if (not self.max_dps or self.result != "已收住输入" or not self.samples
                or self.angle * self.driven <= 0):
            return None
        return self.angle / self.driven

    @property
    def estimates_disagree(self) -> bool:
        # Diagnostic tolerance only. A ratio alone cannot calibrate the camera.
        return self.response_ratio is not None and abs(self.angle - self.driven) > max(2., .1 * abs(self.driven))

    def observe(self, rate: float, at: float) -> None:
        if self.result or at < self.requested or (self.last is not None and at <= self.last):
            return
        if self.started is not None and self.last is not None:
            interval = at - self.last
            self.max_gap = max(self.max_gap, interval)
            if interval > .16:
                self.result = "转速回读中断"
                return
            self.angle += (self.rate + rate) * .5 * interval
            self.samples += 1
        self.rate, self.last = rate, at

    def drive(self, now: float, current: float, ramp: float, tick: float) -> float:
        """Advance the input estimate separately from the observed turn rate."""
        if self.result:
            return 0.
        if self.started is None:
            # Do not integrate a previous turn, or start on a cached idle sample.
            if now >= self.deadline or now - self.requested >= .5:
                self.result = "没有稳定的初始转速回读"
                return 0.
            if self.last is None or now - self.last > .08 or abs(self.rate) > 2 or abs(current) > .001:
                return 0.
            self.started = self.last = now
        if self.last is None or now - self.last > .16:
            self.result = "转速回读中断"
            return 0.
        if now >= self.deadline:
            self.result = "已达转向时限"
            return 0.
        sign = copysign(1., self.target)
        if self.max_dps:
            # The previous OSC value was held for the actual elapsed time.
            # AngularY remains the independent check for motion, sign and gaps.
            above = max(0., abs(round(current, 3)) - self.deadzone)
            rate = self.max_dps * above / (1 - self.deadzone)
            if self.last_drive is not None:
                self.driven += copysign(rate, current) * (now - self.last_drive)
            self.last_drive = now
        remaining = abs(self.target) - sign * (self.driven if self.max_dps else self.angle)
        speed = sign * self.rate
        if sign * self.angle < -1.5:
            self.result = "实际转向与目标相反"
            return 0.
        if self.braking is not None:
            if (self.last - self.braking >= .05 and abs(self.rate) < 2 and abs(current) < .001):
                # Learn only after a settled turn with enough run-up. A
                # positive residual means we let go too early. Never send
                # an extra movement to adjust a turn the player has seen.
                if self.max_dps and sign * self.angle < min(2., abs(self.target) * .5):
                    self.result = "未检测到有效转速"
                    return 0.
                if not self.max_dps and self.braking - self.started > .20 and self.brake_speed > 20:
                    residual_s = max(-.06, min(.06, remaining / self.brake_speed))
                    self.brake_trim = max(-.06, min(.06, self.brake_trim - .35 * residual_s))
                self.result = "已收住输入"
            elif now - self.braking > .35:
                self.result = "停止后仍有转速，最终角度未确认"
            return 0.
        if now - self.started > .45 and sign * self.angle < 2.0:
            self.result = "未检测到有效转速，请检查输入和转速单位"
            return 0.
        # At cruise, elapsed time minus angle / speed measures the area lost
        # during startup. Subtract the input ramp to estimate response delay.
        if not self.max_dps and abs(current) >= self.power - .001 and speed > 15:
            launch = max(self.minimum * .9, self.power * .5) * ramp - tick * .5
            lag = self.last - self.started - sign * self.angle / speed - launch
            self.delay = max(.005, min(.13, lag))
        # Include the expected coast and the age of the last sample. Never
        # reverse repeatedly around the target.
        if self.max_dps:
            coast = rate * max(tick, above * ramp) * .5
        else:
            ramp_down = .5 * max(0., abs(current) - self.minimum) * ramp
            coast = speed * (ramp_down + now - self.last + tick * .5 + max(0., self.delay + self.brake_trim))
        if remaining <= max(.35, coast):
            self.brake_speed = speed
            self.braking = now
            return 0.
        floor = min(self.power, max(.16, self.minimum, self.deadzone if self.max_dps else 0.))
        return sign * (floor + (self.power - floor) * min(1., remaining / 35))

    def describe(self) -> str:
        direction = "右" if self.target > 0 else "左"
        status = self.result or ("收势中" if self.braking is not None else "转动中")
        if self.started is None:
            return f"向{direction}转{abs(self.target):g}°，{self.result or '等待初始转速回读'}。"
        angle = self.estimate
        if angle is None:
            return f"向{direction}转{abs(self.target):g}°，{status}，尚无可靠的转角估算。"
        if self.estimates_disagree:
            return (f"向{direction}转{abs(self.target):g}°，{status}。标定输入折算{abs(self.driven):.1f}°，"
                    f"游戏转速累计{abs(self.angle):.1f}°，两者偏差较大，实际转角待确认，未测绝对朝向。")
        actual = "右" if angle >= 0 else "左"
        difference = abs(self.target) - angle * copysign(1., self.target)
        residual = ""
        if abs(difference) >= 1.:
            residual = f"（{'还差' if difference > 0 else '超过'}约{abs(difference):.1f}°）"
        source = "按本机标定输入" if self.max_dps else "按游戏转速累计"
        return (f"向{direction}转{abs(self.target):g}°，{status}。"
                f"{source}估计向{actual}转了{abs(angle):.1f}°{residual}，未测绝对朝向。")
