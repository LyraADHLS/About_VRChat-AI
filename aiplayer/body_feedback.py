"""OSC readback and body-relative estimates, independent of the motion clock.

Only observations enter the sample cache. A sent pose can be described as a
fallback, but cannot complete an incomplete set of observed joints.
"""

from __future__ import annotations

import math
from typing import Container, Iterator, Mapping

from .action_plan import PoseValues
from .config import ARM_AXIS_LABELS, FINGER_CHANNELS, LEG_CHANNELS, Avatar
from .trajectory import map_travel
from .turning import AngleTurn

WORLD_MOTION_PARAMETERS = ("Grounded", "VelocityX", "VelocityZ")
FEEDBACK_MAX_AGE = .5
JOINT_SAMPLE_SPAN = .08
BODY_SENSOR_HIT_THRESHOLD = .05
BODY_SENSOR_HISTORY_S = 30

SentPose = Mapping[str, PoseValues]


class BodyFeedback:
    def __init__(self, avatar: Avatar, channels: Mapping[str, tuple[str, ...]]) -> None:
        self._avatar = avatar
        self._channels = channels
        tracked = (
            *WORLD_MOTION_PARAMETERS, "AngularY", *(name for name, _ in avatar.foot_ground.values()),
            *(name for group in channels.values() for name in group),
            avatar.torso_horizontal_param, avatar.torso_vertical_param, *avatar.body_sensors,
        )
        self.parameters = tuple(dict.fromkeys(name for name in tracked if name))
        self._known = frozenset(self.parameters)
        self._latest: dict[str, tuple[float, float]] = {}
        self._query: tuple[float, dict[str, float]] = (0., {})
        self._last_hit: dict[str, float] = {}

    def clear(self) -> None:
        self._latest.clear()
        self._query = (0., {})
        self._last_hit.clear()

    def record(
        self, name: str, value: object, at: float, turn: AngleTurn | None = None,
    ) -> float | None:
        sensor = name in self._avatar.body_sensors
        if (name not in self._known or not isinstance(value, (int, float))
                or (isinstance(value, bool) and name != "Grounded" and not sensor)
                or not math.isfinite(value) or not math.isfinite(at)
                or (sensor and not 0 <= value <= 1)):
            return None
        previous = self._latest.get(name)
        if previous is None or previous[1] <= at:
            self._latest[name] = (float(value), at)
            if name == "AngularY" and turn:
                turn.observe(float(value) * self._avatar.angular_y_scale, at)
            if sensor and value > BODY_SENSOR_HIT_THRESHOLD:
                self._last_hit[name] = at
        return float(value)

    def record_sample(
        self, readings: Mapping[str, float], at: float, turn: AngleTurn | None = None,
    ) -> None:
        # A query may arrive after a newer single-axis change. Keep the coherent
        # query as a fallback, without rolling back newer readings on that axis.
        sample = {}
        for name, value in readings.items():
            valid = self.record(name, value, at, turn)
            if valid is not None:
                sample[name] = valid
        if at >= self._query[0] and sample.keys() - {"AngularY"}:
            self._query = at, sample

    def latest(self, name: str) -> tuple[float, float] | None:
        """Raw value and timestamp, for contact control with its own freshness window."""
        return self._latest.get(name)

    def value(self, name: str, now: float) -> float | None:
        reading = self._latest.get(name)
        return reading[0] if reading and 0 <= now - reading[1] <= FEEDBACK_MAX_AGE else None

    def ground_speed(self, now: float) -> float | None:
        if self.value("Grounded", now) is None:
            return None
        x, z = self.value("VelocityX", now), self.value("VelocityZ", now)
        return math.hypot(x, z) if x is not None and z is not None else None

    def foot_clearance(self, side: str, now: float) -> float | None:
        sensor = self._avatar.foot_ground.get(side)
        if sensor is None:
            return None
        name, rest = sensor
        value = self.value(name, now)
        return max(0.0, value - rest) if value is not None and 0.01 <= value <= 1.0 else None

    def joint_sample(self, params: tuple[str, ...], now: float, since: float = 0.) -> PoseValues:
        if not params:
            return ()
        earliest = max(since, now - FEEDBACK_MAX_AGE)
        if all(name in self._latest for name in params):
            readings = [self._latest[name] for name in params]
            stamps = [stamp for _, stamp in readings]
            if min(stamps) >= earliest and max(stamps) <= now and max(stamps) - min(stamps) <= JOINT_SAMPLE_SPAN:
                return tuple(value for value, _ in readings)
        stamp, sample = self._query
        if earliest <= stamp <= now and all(name in sample for name in params):
            return tuple(sample[name] for name in params)
        return ()

    def observed_arm(self, side: str, now: float) -> PoseValues:
        """Balance and contacts can also use rigs without shoulder calibration."""
        axes = self.joint_sample(self._channels[side], now)
        return axes if all((0. if i < 2 else -1.) <= v <= 1. for i, v in enumerate(axes)) else ()

    def arm(
        self, now: float, since: float = 0., side: str = "", fingers: tuple[str, ...] = (),
    ) -> PoseValues:
        model = self._avatar.arm_model
        params = model.parameters if model else ()
        if side:
            params = params[:6] if side == "left" else params[6:]
        n = len(params)
        params = (*params, *(p for key in fingers for p in self._channels[key]))
        if axes := self.joint_sample(params, now, since):
            # Do not mistake a saturated calibration boundary for a measured pose.
            finger_model = self._avatar.finger_model
            low = 0. if finger_model and finger_model.width == 2 else -1.
            if (all((0. if i % 6 < 2 else -1.) <= v <= 1. for i, v in enumerate(axes[:n]))
                    and all(low <= v <= 1. for v in axes[n:])):
                return axes
        return ()

    def arm_positions(self, sent: SentPose, sides: tuple[str, ...]) -> PoseValues:
        return tuple(value for side in sides for channel in (side, side + "_shoulder")
                     for value in sent.get(channel, (0.,) * len(self._channels.get(channel, ()))))

    def arm_estimate(
        self, sent: SentPose, now: float, sides: tuple[str, ...] = ("left", "right"),
    ) -> tuple[PoseValues, str]:
        if axes := self.arm(now, side=sides[0] if len(sides) == 1 else ""):
            return axes, "参数回读"
        if all(side in sent for side in sides):
            return self.arm_positions(sent, sides), "控制器发出值"
        return (), ""

    def finger_state(self, sent: SentPose, now: float) -> Iterator[str]:
        fingers, arms = self._avatar.finger_model, self._avatar.arm_model
        if not fingers:
            return
        for key in FINGER_CHANNELS:
            side = key.removesuffix("_fingers")
            # Never splice old finger echoes into a new arm pose, or vice versa.
            sample = self.arm(now, side=side, fingers=(key,))
            pose = sample[-fingers.width:] if sample else sent.get(key, ())
            if not pose:
                continue
            hand = None
            if arms and (sample or side in sent):
                axes = sample[:6] if sample else self.arm_positions(sent, (side,))
                hand = getattr(arms, side).forward(axes)
            yield fingers.describe(side, pose, hand, "参数回读" if sample else "控制器发出值")

    def sense_text(self, sent: SentPose, now: float, *, walking: bool, detailed: bool) -> str:
        """Current cues without history, intent or inferred contact."""
        lines = []
        model = self._avatar.arm_model
        if model:
            axes, source = self.arm_estimate(sent, now)
            if axes:
                lines.append(model.describe(axes, source, show_tips=not self._avatar.finger_model, brief=not detailed))
            else:
                for side, label in (("left", "左手"), ("right", "右手")):
                    sample, origin = self.arm_estimate(sent, now, (side,))
                    if not sample:
                        continue
                    hand = getattr(model, side).forward(sample)
                    lines.append(f"按{origin}估计，{label}{model.placement(side, hand)}。")

        def measured(channel):
            params = self._channels.get(channel, ())
            values = self.joint_sample(params, now)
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
        if (speed := self.ground_speed(now)) is not None and speed > .05:
            cues.append("正在移动")
        elif self.value("Grounded", now) == 0:
            cues.append("整体离地")
        elif not walking:
            if pelvis := measured("pelvis"):
                if abs(pelvis[0]) >= .2:
                    cues.append("骨盆偏右" if pelvis[0] > 0 else "骨盆偏左")
                if pelvis[2] >= .15 and self._avatar.pelvis_drop_cm and not detailed:
                    depth, _ = map_travel(self._avatar.pelvis_drop_cm, pelvis[2])
                    cues.append(f"骨盆下沉约{depth:.1f}厘米")
            knees = [label for channel, label in (("left_leg", "左"), ("right_leg", "右"))
                     if (leg := measured(channel)) and leg[1] >= .25]
            if knees:
                cues.append(("双" if len(knees) == 2 else knees[0]) + "膝弯曲")
            if not detailed:
                for side, label in (("left_leg", "左脚"), ("right_leg", "右脚")):
                    gap = self.foot_clearance(side, now)
                    if gap is not None and gap >= .02:
                        cues.append(f"{label}下方约{gap * 100:.0f}厘米")
        if cues:
            lines.append("按游戏回读估计，" + "，".join(cues) + "。")
        return "".join(lines)

    def sensor_state(self, now: float, excluded: Container[str]) -> Iterator[str]:
        for name, label in self._avatar.body_sensors.items():
            if name in excluded:
                continue
            reading = self._latest.get(name)
            if reading is None:
                yield f"身体感知区域「{label}」尚无游戏回读。"
                continue
            value, received = reading
            hit = value > BODY_SENSOR_HIT_THRESHOLD
            state = "有命中" if hit else "无命中"
            age = max(0, round(now - received))
            last_hit = self._last_hit.get(name, -math.inf)
            history = ""
            if not hit and now - last_hit <= BODY_SENSOR_HISTORY_S:
                history = f"此前约 {max(0, round(now - last_hit))} 秒前命中过。"
            freshness = "，当前接触未知" if now - received > 2.0 else ""
            yield f"身体感知区域「{label}」最近回读{state}（{age} 秒前{freshness}）。{history}"

    def ground_state(self, now: float) -> list[str]:
        lines: list[str] = []
        ground = self.value("Grounded", now)
        if ground is not None:
            lines.append("游戏回读：角色整体着地。" if ground else "游戏回读：角色整体离地。")
        if (speed := self.ground_speed(now)) is not None:
            unit = "，可按厘米设定短距离移动" if ground else ""
            lines.append(f"游戏回读：平面速度 {speed:.2f} 米/秒{unit}。")
        feet = [(label, self.foot_clearance(side, now))
                for label, side in (("左脚", "left_leg"), ("右脚", "right_leg"))]
        clearance = [f"{label}下方约 {gap * 100:.0f} 厘米" for label, gap in feet if gap is not None]
        if clearance:
            lines.append("脚下地面：" + "，".join(clearance) + "。")
        return lines

    def stance_state(self, now: float) -> list[str]:
        lines: list[str] = []
        pose_axes = self._avatar.coordinated_pose_axes
        pelvis_axes = pose_axes.get("pelvis", ())
        if self._avatar.pelvis_drop_cm and len(pelvis_axes) >= 3:
            drop = self.value(pelvis_axes[2], now)
            if drop is not None and 0 <= drop <= 1:
                depth, _ = map_travel(self._avatar.pelvis_drop_cm, drop)
                lines.append(f"按骨盆回读和站姿标定，预计比直立时下沉{depth:.1f}厘米。")
        if {"left_leg", "right_leg", "pelvis"} <= pose_axes.keys():
            lines.append("两侧均已接入屈膝和骨盆下沉，可以用 pose_path 组合出下蹲、起身。")
        if all(len(pose_axes.get(channel, ())) == 4 for channel in LEG_CHANNELS):
            lines.append("两腿第四轴可分别向外打开，0 为原站距。")
        if self._avatar.has_foot_placement:
            lines.append("通过 pose_path 改站距时，控制器会换重心、逐只抬脚移动并落地。")
        return lines

    def joint_state(self, key: str, pose: PoseValues, now: float, *, active: bool) -> list[str]:
        """Compare recent readings to the values sent on the wire."""
        arm = key in ("left", "right")
        channel = key + "_arm" if arm else key
        params = self._channels[key]
        if not params:
            return [f"{channel}：当前配置未接入连续控制。"]
        measured = [self.value(name, now) for name in params]
        if not (arm or active or any(measured)):
            return []
        if arm:
            labels = ARM_AXIS_LABELS
        elif key in {"neck", "torso"}:
            labels = ("左右", "上下" if key == "neck" else "前后")
        elif key == "foot_lift":
            labels = ("抬脚，负值左脚，正值右脚",)
        else:
            labels = tuple(label for label, _ in self._avatar.body_layout(key))
        # Report a command only for missing or visibly different readings.
        readings = [f"{label} {v:.2f}" for label, v in zip(labels, measured) if v is not None]
        lines = [f"{channel} Avatar 参数回读：{'，'.join(readings)}。" if readings
                 else f"{channel} 已配置，暂无近期 Avatar 参数回读。"]
        sent = [f"{label} {v:.2f}" for label, v, actual in zip(labels, pose, measured)
                if actual is None or round(actual, 2) != round(v, 2)]
        if sent:
            lines.append(f"{channel} 最近发送值：{'，'.join(sent)}。")
        return lines
