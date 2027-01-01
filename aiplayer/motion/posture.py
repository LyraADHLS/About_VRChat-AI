"""Continuous standing balance in the avatar profile's normalized joint axes."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

BALANCE_CHANNELS = frozenset({
    "pelvis", "waist", "torso", "left_leg", "right_leg", "left_shoulder", "right_shoulder", "left", "right",
})
FOOT_PLACEMENT_CHANNELS = ("pelvis", "left_leg", "right_leg", "foot_lift")
PELVIS_SHIFT_LIMIT = 0.72
FootPlacement = dict[str, tuple[float, ...]]


def balance_origin(before: FootPlacement, after: FootPlacement) -> FootPlacement:
    """Align free feet to their rest marks, retaining held joint components."""
    legs = ("left_leg", "right_leg")
    if any(before.get("foot_lift", ())) or any(any(before[leg][3:]) for leg in legs):
        return {}
    stepping = any(after[leg][3:] != before[leg][3:] for leg in legs)
    if not stepping and after["pelvis"][2] <= before["pelvis"][2]:
        return {}
    # A width change borrows the entire support chain. For a squat, preserve
    # unchanged axes (including explicit 'keep' values) throughout the approach.
    origin = {key: tuple(0.0 if stepping or a != b else a for a, b in zip(before[key], after[key]))
              for key in before if key in FOOT_PLACEMENT_CHANNELS}
    return origin if any(before[key] != value for key, value in origin.items()) else {}


def support_waypoint(
    before: FootPlacement, after: FootPlacement, entry: tuple[float, ...], bend: tuple[float, ...] = (),
) -> FootPlacement:
    """Cross the avatar's foot IK switch with the free soles already at their planted positions."""
    legs = ("left_leg", "right_leg")
    if not entry or not all(len(pose.get(key, ())) >= 3 for pose in (before, after) for key in ("pelvis", *legs)):
        return {}
    drop, forward, thigh, knee, ankle = entry
    shallow, deep = sorted((before, after), key=lambda pose: pose["pelvis"][2])
    if not shallow["pelvis"][2] < drop < deep["pelvis"][2]:
        return {}
    if any(deep[leg][1] <= knee or any(deep[leg][3:] + shallow[leg][3:]) for leg in legs):
        return {}
    # A separately raised leg must not be pulled back to centre.
    if min(shallow[leg][1] for leg in legs) >= knee or max(shallow[leg][1] for leg in legs) > 3 * knee:
        return {}
    if bend:
        # A deep rise crosses the loaded pose before releasing foot IK.
        # Fade it out as either knee or the pelvis approaches standing.
        flex = min(deep[leg][1] for leg in legs)
        load = min(1., (deep["pelvis"][2] - drop) / bend[0], (flex - knee) / bend[3])
        drop, forward, thigh, knee, ankle = (a + load * (b - a) for a, b in zip(entry, bend))
    # Foot IK constrains the sagittal pose, not the lateral weight transfer.
    start, end = shallow["pelvis"], deep["pelvis"]
    fraction = (drop - start[2]) / (end[2] - start[2])
    lateral = start[0] + fraction * (end[0] - start[0])
    targets = {"pelvis": (lateral, forward, drop),
               **{leg: (thigh, knee, ankle, *before[leg][3:]) for leg in legs}}
    # Keep unchanged components, including axes explicitly held by the caller.
    via = {key: tuple(a if a == b else v for a, b, v in zip(before[key], after[key], values))
           for key, values in targets.items()}
    if "foot_lift" in before:
        via["foot_lift"] = before["foot_lift"]
    return via


def support_transfer(
    before: FootPlacement, after: FootPlacement, entry: tuple[float, ...], *, stepping: bool, settling: bool,
    bend: tuple[float, ...] = (),
) -> tuple[FootPlacement, FootPlacement, FootPlacement]:
    """Plan landing, IK crossing and lift-off for this segment alone."""
    if not entry or not {"pelvis", "left_leg", "right_leg"} <= before.keys() & after.keys():
        return {}, {}, {}
    start, end = before["pelvis"][2], after["pelvis"][2]
    if stepping:
        # The step sequence supplies its own ground contact.
        return (balance_origin(before, after) if start < entry[0] else {}), {}, {}

    landing, release = {}, {}
    if start < entry[0] <= end:
        # Test the approach with both soles down. A lifted knee would
        # otherwise prevent the calibrated waypoint from being selected.
        aligned = balance_origin(before, after)
        if aligned and support_waypoint(before | aligned, after, entry):
            landing = aligned
    elif not settling and end < entry[0] <= start:
        # The reverse crossing must finish before a thigh, ankle or hip
        # can leave the rest marks. A straight leg can also be airborne.
        release = balance_origin(after, before)
    via = support_waypoint(before | landing, after | release, entry, bend)
    return landing, via, release


def foot_placement_steps(
    before: FootPlacement, after: FootPlacement, duration_ms: int,
    support_entry: tuple[float, ...] = (), support_bend: tuple[float, ...] = (),
) -> list[tuple[int, FootPlacement]]:
    """Generate support and swing targets from a requested change of stance width."""
    swing_order = ("left_leg", "right_leg") if before["pelvis"][0] >= 0 else ("right_leg", "left_leg")
    moving = [side for side in swing_order if abs(after[side][3] - before[side][3]) >= .005]
    if not moving and before["foot_lift"] == (0.0,):
        return []

    pose = before.copy()
    steps: list[tuple[int, FootPlacement]] = []

    def add(ms: int, **targets: tuple[float, ...]) -> None:
        pose.update(targets)
        steps.append((ms, pose.copy()))

    airborne = pose["foot_lift"][0]
    active_foot = "left_leg" if airborne < 0 else "right_leg"
    if airborne and active_foot not in moving:
        add(180, foot_lift=(0.0,))
    if airborne and active_foot in moving:
        moving.remove(active_foot)
        moving.insert(0, active_foot)
    beat = max(170, round(duration_ms / max(1, len(moving)) / 5))
    pelvis = pose["pelvis"]
    for side in moving:
        direction = -1 if side == "left_leg" else 1
        support = "right_leg" if direction < 0 else "left_leg"
        leg = pose[side]
        width = after[side][3]
        travel = abs(width - leg[3])
        planted = pose[support]
        shift = min(PELVIS_SHIFT_LIMIT, .44 + .22 * travel + .20 * planted[3])
        lift = min(.8, .36 + .60 * travel)
        current_lift = pose["foot_lift"][0]
        if current_lift * direction <= 0:
            transfer_ms = beat
            if support_entry and (leg[3] or planted[3] or pelvis[2] >= support_entry[0]):
                # The feet are already planted. Use the full preparation time to transfer weight.
                transfer_ms += beat
            elif support_entry and all(abs(v) <= abs(limit) for limb in (leg, planted)
                                       for v, limit in zip(limb, support_entry[2:])):
                # Load both legs at the measured ground contact before lifting either sole.
                depth, forward, thigh, knee, ankle = support_entry
                loaded = (thigh, knee, ankle, 0.0)
                add(beat, pelvis=(pelvis[0], forward, depth), left_leg=loaded, right_leg=loaded)
            else:
                # Without a usable contact pose, engage foot IK with the original toe lift.
                add(beat, foot_lift=(direction * .09,))
            drop = min(1.0, pelvis[2] + .045 + .05 * travel)
            add(transfer_ms, pelvis=(-direction * shift, pelvis[1], drop), **{side: leg, support: planted})
        apex = max(lift, abs(current_lift))
        swing = (leg[0], max(leg[1], .10 + .20 * apex), leg[2])
        # A foot already swinging at clearance keeps its lateral velocity.
        # Repeating the lift would freeze it in place for an entire beat.
        if current_lift * direction < .80 * apex or leg[1] < swing[1]:
            add(beat, foot_lift=(direction * apex,), **{side: (*swing, leg[3])})
        # Start lowering the foot during its sideways travel, with clearance until placement.
        clearance = max(.80 * apex, abs(current_lift))
        add(beat, foot_lift=(direction * clearance,), **{side: (*swing, width)})
        add(beat, foot_lift=(0.0,), **{side: (*leg[:3], width)})

    # Width alone can keep foot IK engaged with zero leg inputs. At the last
    # landing give the free legs the bend that the grounded soles still need.
    if steps and support_bend and not any(any(v) for v in after.values()):
        landed = steps[-1][1]
        if not any(landed["left_leg"] + landed["right_leg"]):
            load = min(1.0, landed["pelvis"][2] / support_bend[0])
            leg = tuple(v * load for v in support_bend[2:]) + (0.0,)
            landed["left_leg"] = landed["right_leg"] = leg
    return steps


def follow_axis(value: float, speed: float, target: float, dt: float, *, rate: float = 3.7) -> tuple[float, float]:
    """Use the same critically damped spring for balance, gaze and hand contact."""
    error = value - target
    decay = math.exp(-rate * dt)
    travel = (speed + rate * error) * dt
    value = target + (error + travel) * decay
    speed = (speed - rate * travel) * decay
    if abs(value - target) < 0.0006 and abs(speed) < 0.001:
        return target, 0.0
    return value, speed

@dataclass(frozen=True)
class BalanceGoal:
    bias: float = 0.0
    sway: float = 0.0
    enabled: bool = True


class PostureController:
    """Coordinate support joints from one goal and the carried body pose."""

    def __init__(self) -> None:
        self.goal = BalanceGoal()
        self.enabled = False
        self._time = 0.0
        self._shift = self._shift_speed = 0.0
        self._load = self._load_speed = 0.0
        self._depth = self._depth_speed = 0.0
        self._plant = 0.0
        self._chest_shift = self._chest_shift_speed = 0.0
        self._chest_pitch = self._chest_pitch_speed = 0.0
        self._left_load = self._right_load = self._arm_sway = (0.0, 0.0)
        self._listening = 0.0
        self._orientation = (0., 0.)
        self._preparation = self._voice = self._expression = self._lead = (0., 0.)
        self._neck_yaw = self._neck_pitch = (0., 0.)
        self._openness = .35
        self._leading_side = -.6
        self._random = random.Random()
        self._next_transfer = 2.1
        self._transfer = 0.48
        self._transfer_depth = -0.11

    @staticmethod
    def expressive_target(
        target: tuple[float, ...], standing: tuple[float, ...], cap: float, active: tuple[bool, ...],
    ) -> tuple[float, ...]:
        """Add standing motion in the joint's remaining range, even during a short pause."""
        if not cap:
            return target
        return tuple(round(v + (1 - abs(v) / cap) * (.65 * v + .35 * s), 4) if enabled else v
                     for v, s, enabled in zip(target, standing, active))

    def follow_chest(self, yaw: float, pitch: float, dt: float) -> tuple[float, float]:
        """Keep part of the head's orientation as the chest moves underneath it.

        Positive chest pitch leans forward, positive neck pitch looks up.
        Only the free neck uses this resting target. Camera input is independent.
        """
        attention = .43 + .2 * self._listening if self.enabled and self.goal.enabled else 0.
        self._neck_yaw = follow_axis(*self._neck_yaw, -attention * yaw, dt, rate=9.)
        self._neck_pitch = follow_axis(*self._neck_pitch, 1.65 * attention * pitch, dt, rate=9.)
        return self._neck_yaw[0] + .34 * self._orientation[0], self._neck_pitch[0]

    def step(
        self, dt: float, *, left_effort: float, right_effort: float,
        contact: float, walking: bool, listening: bool = False, preparing: bool = False, voice_level: float = 0.,
        voice_side: int = 0,
        torso_pitch: float = 0.0, torso_yaw: float = 0.0, waist_side: float = 0.0,
        pelvis: tuple[float, ...] | None = None, pelvis_driven: bool = False, hip_scale: float = 1.0,
        standing_support: tuple[float, ...] = (),
    ) -> dict[str, tuple[float, ...]]:
        self._time += dt
        self._listening += (float(listening) - self._listening) * -math.expm1(-3.0 * dt)
        self._voice = follow_axis(*self._voice, voice_level, dt, rate=8.)
        bias, sway = self.goal.bias, self.goal.sway
        breath = math.sin(self._time * 1.52)
        active = self.enabled and self.goal.enabled and not walking
        # Share one smooth turn between neck and chest, independent of weight transfer.
        self._orientation = follow_axis(*self._orientation, voice_side if active and listening else 0., dt, rate=5.)
        if active:
            sway *= (1 - 0.65 * min(1.0, contact)) * (1 - 0.48 * self._listening)
            if self._time >= self._next_transfer:
                self._transfer = self._random.uniform(-0.95, 0.95)
                self._transfer_depth = self._random.uniform(-0.16, 0.12)
                self._openness = self._random.random() ** 1.6
                self._leading_side = self._random.uniform(-1., 1.)
                self._next_transfer = self._time + self._random.uniform(2.2, 4.9)
            effort = (left_effort + right_effort) / 2
            # Give moderate activity more lateral travel without increasing
            # fore/aft thrust. Only commanded torso/waist axes feed support.
            activity = sway * (1.75 - 0.75 * sway)
            shift = (bias + activity * self._transfer + 0.52 * (left_effort - right_effort)
                     + 0.38 * torso_yaw - 0.80 * waist_side)
            if pelvis_driven and pelvis is not None:
                shift = pelvis[0] / PELVIS_SHIFT_LIMIT
            shift = max(-1.0, min(1.0, shift))
            # Standing transfers weight laterally. Keep the knees soft without
            # driving both legs and the hips into a supported squat.
            load = min(0.045, 0.028 * effort + sway * (0.018 + 0.003 * breath)
                       + 0.012 * abs(shift) + 0.042 * abs(torso_pitch))
            if standing_support:
                # With the soles anchored the knees can yield during a transfer.
                # The extra flex fades as the hips catch up, even at full bias.
                load += .5 * min(1., abs(shift - self._shift))
            # Fade the free sway through the same spring as the arm counterweight.
            depth = -0.12 * effort + sway * self._transfer_depth * (1 - abs(torso_pitch))
        else:
            shift = load = depth = activity = sway = 0.0
            left_effort = right_effort = 0.0
        # Voice envelopes, not syllables, carry through the torso into the
        # free shoulders and elbows. The hips never follow audio amplitude.
        free = activity * (1 - min(1., contact))
        # A ready reply opens the chest slightly, then releases into actual
        # speech. No new gesture, weight transfer or timer for a slow synthesis.
        self._preparation = follow_axis(*self._preparation, free if preparing and not listening else 0., dt, rate=5.)
        ready = self._preparation[0]
        energy = free * (.8 * self._openness + 1.15 * self._voice[0])
        self._expression = follow_axis(*self._expression, min(1., energy), dt, rate=5.)
        self._lead = follow_axis(*self._lead, self._leading_side, dt, rate=3.5)
        expression, lead = self._expression[0], self._lead[0]
        self._shift, self._shift_speed = follow_axis(self._shift, self._shift_speed, shift, dt)
        self._load, self._load_speed = follow_axis(self._load, self._load_speed, load, dt)
        self._depth, self._depth_speed = follow_axis(self._depth, self._depth_speed, depth, dt)
        # An authored hip trajectory is already interpolated. The legs need
        # the support side of this sample, not a second spring's delayed copy.
        support = self._shift if pelvis is None else max(-1.0, min(1.0, pelvis[0] / PELVIS_SHIFT_LIMIT))
        # The waist follows the same continuous weight transfer even when
        # the pelvis changes owner. Only the knees need instantaneous support.
        weight = self._shift
        flex = max(0.0, self._load) * hip_scale
        # The upper body follows the support change through the waist and shoulders.
        self._chest_shift, self._chest_shift_speed = follow_axis(
            self._chest_shift, self._chest_shift_speed, weight, dt, rate=6.0,
        )
        pitch = (-1.4 * self._depth + 0.30 * flex + 0.035 * sway * breath
                 + .28 * expression + .22 * sway * self._listening - .10 * ready)
        self._chest_pitch, self._chest_pitch_speed = follow_axis(
            self._chest_pitch, self._chest_pitch_speed, pitch, dt, rate=6.0,
        )
        waist_shift = 0.55 * weight + 0.45 * self._chest_shift
        waist_bend = -0.62 * math.tanh(1.45 * waist_shift) - .15 * expression * lead

        # On a calibrated rig the support pose holds both soles in place while
        # the pelvis shifts. Ease all five axes together across the IK switch.
        hips = (PELVIS_SHIFT_LIMIT * self._shift * hip_scale, self._depth * hip_scale, .40 * flex)
        leg_rest = ()
        if standing_support:
            drop, forward, *leg_rest = standing_support
            self._plant = max(0., min(1., self._plant + (dt if active else -dt) / .4))
            planted = self._plant ** 2 * (3 - 2 * self._plant)
            # Establish both soles before adding weight transfer. A residual
            # load after walking must not bend a knee ahead of the ankle.
            weight_gain = planted ** 2
            hips = (hips[0] * weight_gain, hips[1] * weight_gain + forward * planted * (1 - abs(hips[1])),
                    hips[2] * weight_gain + drop * planted * (1 - hips[2]))

        # The free stance already includes its own hip drop and knee bend.
        # Only the extra lowering needs support, including on a pelvis-only return.
        base = max(flex, 0.9 * (pelvis[2] ** 2 - hips[2] ** 2)) if pelvis else flex

        def supporting_leg(side: int) -> tuple[float, ...]:
            # The unloaded knee yields more. Deep hip lowering needs both
            # knees, while a small lateral transfer leaves the stance intact.
            unloaded = max(0.0, -side * support)
            # Even a small hip travel can unload a knee. Taper the response
            # near full support so a deep squat never drives an axis past 1.
            bend = base + (1 - base) * unloaded * (0.34 - 0.14 * unloaded)
            leg = (0.48 * bend, bend, 0.20 * bend)
            if leg_rest:
                leg = tuple(v * weight_gain + rest * planted * (1 - v) for v, rest in zip(leg, leg_rest))
            return (*leg, 0.0)

        # An arm can start or finish a path in one tick. Its contribution to
        # the shoulders and free hand must ease in and out independently.
        self._left_load = follow_axis(*self._left_load, left_effort, dt, rate=12.0)
        self._right_load = follow_axis(*self._right_load, right_effort, dt, rate=12.0)
        self._arm_sway = follow_axis(*self._arm_sway, sway, dt, rate=12.0)
        left_effort, right_effort, sway = self._left_load[0], self._right_load[0], self._arm_sway[0]

        def relaxed_arm(side: int, other_effort: float) -> tuple[float, ...]:
            counterweight = side * 0.35 * math.tanh(self._chest_shift / 0.35)
            fold = max(0.0, counterweight)
            opening = expression * (.72 + .55 * side * lead)
            return (
                min(1., .04 * sway + .11 * other_effort + .18 * fold + .44 * opening),
                min(1., max(0., .10 * sway + .19 * other_effort + .48 * counterweight + .48 * opening)),
                .14 * counterweight + side * .045 * sway * breath - .25 * opening,
                .07 * counterweight - .10 * other_effort + .24 * opening,
                .18 * opening * (side * lead - .5),
            )

        def shoulder(side: int, effort: float) -> tuple[float]:
            lift = .055 * effort + .18 * expression * (1 + side * lead) + .08 * ready
            return (lift - side * .23 * self._chest_shift,)

        return {
            "pelvis": hips,
            "waist": (waist_bend,),
            "torso": (-0.58 * self._chest_shift + .4 * lead * expression + .16 * self._orientation[0], self._chest_pitch),
            "left_leg": supporting_leg(-1),
            "right_leg": supporting_leg(1),
            "left_shoulder": shoulder(-1, left_effort),
            "right_shoulder": shoulder(1, right_effort),
            "left": relaxed_arm(-1, right_effort),
            "right": relaxed_arm(1, left_effort),
        }
