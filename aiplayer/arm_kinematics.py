"""Chest-relative arm geometry. Only loaded for profiles with a calibration file."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import cached_property, lru_cache
from itertools import combinations, groupby
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .contact import DIGITS, DIGIT_LABELS, REACH_DIRECTIONS, PalmGoal, PalmTarget

_LOW = np.array([0., 0., -1., -1., -1., -1.])
_DIRECTIONS = {"up": (0, 1, 0), "down": (0, -1, 0), "forward": (0, 0, 1)}


def _direction(side: str, name: str):
    sign = -1 if side == "left" else 1
    if name == "side":
        return np.array([sign, 0., 0.])
    if name == "in":
        return np.array([-sign, 0., 0.])
    if name == "in-down":
        return np.array([-sign, -1., 0.]) / np.sqrt(2)
    return np.array(_DIRECTIONS[name]) if name in _DIRECTIONS else None


def _angle(a, b):
    return np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1., 1.)))


def _nearest(a, b):
    """Distance to the origin along a segment, including both ends."""
    delta = b - a
    t = np.clip(-(a @ delta) / max(1e-10, delta @ delta), 0., 1.)
    return np.linalg.norm(a + t * delta)


def _excursion(values):
    """Distance travelled in both directions, excluding a one-way reach."""
    return max((max(0., min(b - a, b - c), min(a - b, c - b))
                for a, b, c in combinations(values, 3)), default=0.)


class Hand(NamedTuple):
    point: np.ndarray       # resting hand surface, in metres
    fingers: np.ndarray    # direction along that surface, towards the fingers
    normal: np.ndarray     # palm facing
    elbow: np.ndarray
    shoulder: np.ndarray
    wrist: np.ndarray
    tip: np.ndarray
    rotation: np.ndarray

    def segments(self):
        return self.elbow - self.shoulder, self.wrist - self.elbow

    def tilt(self, target: PalmTarget):
        direction = _direction(target.side, target.anchor)
        return max(_angle(segment, direction) for segment in self.segments())

    def facing(self, target: PalmTarget):
        if not target.facing.startswith("tip"):
            return self.normal
        return self.rotation @ target.tip_axis if target.tip_axis else self.fingers


class _FrameFit(NamedTuple):
    cost: float
    tips: np.ndarray
    pads: np.ndarray
    arm: tuple[float, ...]
    fingers: tuple[float, ...]


def _array(values, shape):
    data = np.asarray(values, dtype=float)
    if data.shape != shape or not np.isfinite(data).all():
        raise ValueError(f"Expected finite calibration data of shape {shape}")
    return data


class Arm:
    # Driver order: lift, bend, wrist, reach, twist, shoulder. The sample file
    # stores local rotations, so interpolation does not change bone lengths.
    drivers = ((5,), (0, 3, 4), (1, 2, 4), (2,))

    def __init__(self, data):
        self.base = _array(data["base"], (3,))
        self.offsets = _array(data["offsets"], (4, 3))
        self.length = float(np.linalg.norm(self.offsets[1:3], axis=1).sum())
        self.axes = _array(data["hand_axes"], (2, 3)).T
        self.tip_offset = (_array(data["tip"], (3,)) - self.offsets[3] if "tip" in data
                           else .16 * self.length * self.axes[:, 0])
        self.tip_measured = "tip" in data
        if min(np.linalg.norm(self.offsets[1:3], axis=1)) <= 0 or not np.allclose(self.axes.T @ self.axes, np.eye(2), atol=.001):
            raise ValueError("Invalid arm length or palm orientation")
        n = len(data["grid"][0])
        if not 2 <= n <= 33 or len(data["grid"]) != 4:
            raise ValueError("Invalid arm sampling grid")
        self.steps = n - 1
        # Some controllers straighten the forearm progressively with lift.
        if np.ndim(data["grid"][2]) == 5:
            self.drivers = ((5,), (0, 3, 4), (0, 1, 2, 4), (2,))
        self.tables = []
        for table, drivers in zip(data["grid"], self.drivers):
            q = _array(table, (n,) * len(drivers) + (4,))
            if not np.allclose(np.linalg.norm(q, axis=-1), 1, atol=.001):
                raise ValueError("Invalid joint quaternion")
            # The exporter chooses a continuous sign for adjacent quaternions.
            if any(np.any(np.linalg.norm(np.diff(q, axis=i), axis=-1) >= 1.4)
                   for i in range(len(drivers))):
                raise ValueError("Discontinuous rotation grid")
            self.tables.append(q)
        self.travel_curves = self._travel_curves()

    def _travel_curves(self):
        """Mean joint rotation per interval, measured over the other joint settings."""
        travel = np.zeros((6, self.steps))
        for rotations, drivers in zip(self.tables, self.drivers):
            for i, axis in enumerate(drivers):
                chords = np.linalg.norm(np.diff(rotations, axis=i), axis=-1)
                angles = 4 * np.arcsin(chords / 2)
                travel[axis] += np.moveaxis(angles, i, 0).reshape(self.steps, -1).mean(axis=1)
        curves = []
        for low, steps in zip(_LOW, travel):
            if steps.min() <= 1e-6 or np.ptp(steps) < .01 * steps.mean():
                curves.append(())
            else:
                values = np.linspace(low, 1., self.steps + 1)
                curves.append(tuple(zip(values.tolist(), np.r_[0., steps.cumsum()].tolist())))
        return tuple(curves)

    def interpolate(self, start, end, fractions):
        """Use the playback curve when estimating path clearance and speed."""
        t = np.asarray(fractions)
        positions = start + t[:, None] * np.subtract(end, start)
        for i, curve in enumerate(self.travel_curves):
            if curve:
                x, y = zip(*curve)
                a, b = np.interp([start[i], end[i]], x, y)
                positions[:, i] = np.interp(a + t * (b - a), y, x)
        return positions

    def forward(self, values, tip_local=()) -> Hand:
        coords = np.array(values, dtype=float)
        coords[2:] = (coords[2:] + 1) / 2
        coords = np.clip(coords, 0, 1) * self.steps
        cell = np.minimum(coords.astype(int), self.steps - 1)
        weight = coords - cell
        joints = []
        for table, drivers in zip(self.tables, self.drivers):
            corners = table[tuple(slice(cell[i], cell[i] + 2) for i in drivers)]
            for i in drivers:
                corners = (1 - weight[i]) * corners[0] + weight[i] * corners[1]
            joints.append(corners)
        rotation, point = np.eye(3), self.base
        for i, local in enumerate(Rotation.from_quat(joints).as_matrix()):
            rotation = rotation @ local
            point = point + rotation @ self.offsets[i]
            if i == 0:
                shoulder = point
            elif i == 1:
                elbow = point
            elif i == 2:
                wrist = point
        fingers, normal = (rotation @ self.axes).T
        tip = wrist + rotation @ tip_local if len(tip_local) else point + rotation @ self.tip_offset
        return Hand(point, fingers, normal, elbow, shoulder, wrist, tip, rotation)


class ArmModel:
    def __init__(self, path: str, parameters: tuple[str, ...], bits: tuple[int, ...] = ()) -> None:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if data["version"] not in (1, 2) or tuple(data["parameters"]) != parameters or len(parameters) != 12:
            raise ValueError("Arm calibration does not match the profile's arm and shoulder axes")
        self.parameters = parameters
        self._straight_reaches = {}
        # Lift and bend are unsigned, the other four axes are signed.
        self.levels = tuple((1 << (width - int(i >= 2))) - 1 for i, width in enumerate(bits))
        self.left, self.right = Arm(data["left"]), Arm(data["right"])
        self.scale = (self.left.length + self.right.length) / 2
        self.shoulder_y = (self.left.base[1] + self.right.base[1]) / 2
        self.anchors = {"chest": np.zeros(3)}
        for side in ("left", "right"):
            self.anchors[side + "_shoulder"] = getattr(self, side).forward(np.zeros(6)).shoulder
        self.head = None
        if head := data.get("head"):
            centre, radii = (_array(head[key], (3,)) for key in ("centre", "radii"))
            if min(radii) <= 0 or centre[1] <= self.shoulder_y:
                raise ValueError("Invalid head calibration")
            self.head = centre, radii
            for name in ("crown", "forehead", "left_cheek", "right_cheek"):
                self.anchors[name] = _array(head[name], (3,))

    def hands(self, axes) -> tuple[Hand, Hand]:
        return self.left.forward(axes[:6]), self.right.forward(axes[6:])

    def _straight_reach(self, target):
        # Mirrored reaches always use a neutral reference. Reuse the same
        # solutions when planning and when describing this avatar's range.
        if target not in self._straight_reaches:
            self._straight_reaches[target] = self._fit(target, (0.,) * 6, paired=True)
        return self._straight_reaches[target]

    @cached_property
    def reach_summary(self) -> str:
        def estimate(side, direction):
            target = PalmTarget(side, direction, elbow="straight")
            fits = self._straight_reach(target)
            arm = getattr(self, side)
            return f"{arm.forward(fits[0][0]).tilt(target):.0f}°" if fits else "不可达"

        return "标定预计双臂伸直时的偏角（左/右）" + "，".join(
            f"{label} {estimate('left', key)}/{estimate('right', key)}" for key, label in REACH_DIRECTIONS.items()
        )

    def _nearby_grid(self, fit, primary, limit, *, fingers=()):
        """Shortlist nearby grid points using the continuous fit's derivatives."""
        count = len(fit.x)
        if fingers:
            # Jointly round six arm axes and four finger axes. Unquantised
            # axes retain their continuous fit. At most 3**6 * 2**4 points.
            levels = (*(self.levels or (0,) * 6), *fingers)
            choices = []
            for i, (x, n) in enumerate(zip(fit.x, levels)):
                if not n:
                    choices.append([x])
                    continue
                options = (np.rint(x*n) + np.arange(-1, 2) if i < 6
                           else np.unique([np.floor(x*n), np.ceil(x*n)]))
                choices.append(options[(options >= (0 if i < 2 else -n)) & (options <= n)] / n)
            grid = np.stack(np.meshgrid(*choices, indexing="ij"), axis=-1).reshape(-1, count)
        else:
            levels = np.array(self.levels * (count // 6))
            width = 4 if count == 6 else 2
            steps = np.indices((width,) * count).reshape(count, -1).T - (width // 2 - 1)
            grid = (np.floor(fit.x * levels) + steps) / levels
            grid = grid[((grid >= np.tile(_LOW, count // 6)) & (grid <= 1)).all(axis=1)]
        predicted = fit.fun + np.einsum("ij,kj->ki", fit.jac, grid - fit.x)

        rank = np.sum(predicted**2, axis=1) + 8 * np.sum(predicted[:, :primary]**2, axis=1)
        return grid[np.argsort(rank, kind="stable")[:limit]]

    def _synced(self, fit, residual, primary, limit):
        if not self.levels:
            return [(fit.x, fit.cost)]

        def cost(errors):
            # Give facing a say among sub-centimetre alternatives.
            return np.sum(errors**2) + np.sum(errors[:primary]**2)

        grid = self._nearby_grid(fit, primary, limit)
        return sorted(((x, cost(residual(x))) for x in grid), key=lambda item: item[1])

    def _palm_pairs(self, fit, residual):
        """Snap both arms together. A coarse twist can need several finer steps to compensate."""
        if not self.levels:
            yield fit.x
            return
        levels = np.array(self.levels * 2)
        # Keep the requested gap and centre line. For height, depth and joint
        # travel, stay near the feasible continuous pose rather than reaching
        # farther just to improve one axis after rounding.
        reference = np.zeros_like(fit.fun)
        reference[4:6] = fit.fun[4:6]
        reference[-12:] = fit.fun[-12:]
        weights = np.ones_like(fit.fun)
        # A gap error moves each palm by half as much as a centre error.
        # The residual already scales those terms by 6 and 4 respectively.
        weights[:6] = (3, 3, 3, 9, 6, 6)
        weights[-12:] = 8
        slope = fit.jac * weights[:, None] / levels
        poses = fit.x[None]
        errors = ((fit.fun - reference) * weights)[None]
        # Expand the largest physical steps first. Bound the search at each
        # joint instead of constructing the full twelve-axis product.
        for j in np.argsort(-np.linalg.norm(slope, axis=0)):
            centre = fit.x[j] * levels[j]
            steps = np.floor(centre) + np.arange(-4, 6)
            steps = steps[(steps >= _LOW[j % 6] * levels[j]) & (steps <= levels[j])]
            options = errors[:, None] + (steps - centre)[:, None] * slope[:, j]
            costs = np.einsum("ijk,ijk->ij", options, options)
            count = min(128, costs.size)
            keep = np.argpartition(costs.ravel(), count - 1)[:count]
            row, col = np.unravel_index(keep, costs.shape)
            poses, errors = poses[row], options[row, col]
            poses[:, j] = steps[col] / levels[j]
        # Recheck the best estimates and the nearest grid corners with the
        # actual nonlinear geometry. The linearisation is only a shortlist.
        candidates = poses[np.argsort(np.sum(errors**2, axis=1))[:16]]
        nearby = self._nearby_grid(fit, primary=3, limit=64)
        def score(x):
            return np.linalg.norm((residual(x) - reference) * weights)

        yield from sorted([*candidates, *nearby[:16]], key=score)
        # At a wrist limit every leading fit can fail the exact facing test.
        # Only spend more forward solves if the first group was exhausted.
        yield from sorted(nearby[16:], key=score)

    def from_current(self, goal: PalmGoal, sides, axes) -> PalmGoal:
        """Resolve each palm offset once, keeping the target fixed throughout the hold."""
        starts = {side: getattr(self, side).forward(axes[6*i:6*i+6]).point
                  for i, side in enumerate(sides)}
        targets = []
        for target in goal.targets:
            if target.anchor == "current":
                point = 100 * starts[target.side] + target.offset_cm
                target = replace(target, anchor="chest", offset_cm=tuple(round(float(x), 2) for x in point))
            targets.append(target)
        return replace(goal, targets=tuple(targets))

    def path(self, goal: PalmGoal, start):
        if goal.frame_digit:
            # This goal needs a joint arm/finger solve, never a straight reach.
            return None
        if goal.gap_cm is not None:
            return self.approach(goal.gap_cm, start)
        choices = []
        for i, target in enumerate(goal.targets):
            # Use the same reference on both sides for a mirrored request,
            # even when one arm starts from a very different posture.
            if goal.mirrored and not target.offset_cm:
                part = self._straight_reach(target)
            else:
                rest = (0.,) * 6 if goal.mirrored else start[6*i:6*i+6]
                part = self._fit(target, rest, paired=goal.mirrored)
            if not part:
                return None
            choices.append(part)
        if len(choices) == 2 and goal.mirrored and goal.targets[0].tips:
            # Matching the two errors preserves the requested separation even
            # if the nearest representable position is just off the landmark.
            left, right = choices
            def pair_cost(pair):
                a, b = pair
                delta = (a[2] - b[2]) / self.scale
                return a[1] + b[1] + 160**2 * (delta @ delta)
            best = min(((a, b) for a in left for b in right), key=pair_cost)
        else:
            best = [group[0] for group in choices]
        end = tuple(v for solution in best for v in solution[0])
        return self._route(start, end, goal.sides, goal.mirrored)

    def _route(self, start, end, sides, separate):
        via = self._clear_midpoint(start, end, sides, separate)
        release = via if not any(start) else self._clear_midpoint(end, (0.,) * len(end), sides, separate)
        return [via] if via else [], end, release

    def _frame_candidates(self, fingers, side, digit, reach, aim_weight):
        """Fit the thumb below a long finger, keeping the opening clear from the front."""
        i = int(side == "right")
        sign = 1 if i else -1
        arm = getattr(self, side)
        size = np.linalg.norm(fingers.points(side, (0.,) * 7)[digit, 0])
        if size < 1e-6:
            return []
        radii = fingers.radii[i, [0, digit]]
        # Both sides work in the same chest frame. Allow the opening to
        # shift in height and depth more easily than across the midline.
        target = np.array([[0., .5 * self.shoulder_y + k * .2 * size, reach * self.scale] for k in (-1, 1)])
        inward = np.array([[-sign * .8, -.6, 0.], [-sign * .65, -.76, 0.]])
        rest = fingers.synced((0., .87, .87, .87, .87, 0., 0.))
        other = [k for k in range(1, 5) if k != digit]
        controls = (0, digit, 5, 6)

        def evaluate(x):
            hand = arm.forward(x[:6])
            shape = list(rest)
            shape[0], shape[digit], shape[5], shape[6] = x[6:]
            points = fingers.points(side, shape) @ hand.rotation.T + hand.wrist
            tips, pads = points[[0, digit]].transpose(1, 0, 2)
            directions = (tips - pads) / radii[:, None]
            # Position, last-phalanx direction, folded fingers outside the
            # opening, then body clearance and a small joint-travel cost.
            errors = np.concatenate((
                ((tips - target) * (80., 35., 35.) / self.scale).ravel(),
                ((directions - inward) * aim_weight).ravel(),
                7 * np.minimum(sign * points[other, 0, 0] / size - .18, 0),
                7 * np.maximum((points[other, 0, 2] - target[0, 2]) / size + .06, 0),
                [5 * min(0., sign * hand.point[0] / size - .32),
                 3 * min(0., sign * hand.elbow[0] / self.scale - .38),
                 6 * min(0., _nearest(hand.elbow[::2], hand.point[::2]) / self.scale - .3),
                 3 * min(0., self._head_clearance(hand) - 1.)],
                x * .12,
            ))
            return errors, hand, tuple(shape), points, tips, pads

        fit = least_squares(lambda x: evaluate(x)[0], [.2, .7, -.5, .2, -.25, 0., -.7, .3, .7, .6],
                            bounds=(np.r_[_LOW, [-1.] * 4], 1.), max_nfev=36, ftol=1e-5)
        levels = tuple(fingers.levels[k] if fingers.levels else 0 for k in controls)
        choices = []
        for x in self._nearby_grid(fit, 6, 96, fingers=levels):
            errors, hand, shape, points, tips, pads = evaluate(x)
            if (self._head_clearance(hand) < .95 or sign * hand.point[0] < .18 * size
                    or np.max(np.linalg.norm(tips - target, axis=1)) > .15 * size
                    or min(sign * points[other, 0, 0]) < .1 * size or min(sign * pads[:, 0]) < 0
                    or tips[1, 1] - tips[0, 1] < .25 * size):
                continue
            choices.append(_FrameFit(float(errors @ errors), tips, pads, tuple(x[:6]), shape))
        return choices

    @lru_cache(maxsize=8)
    def _frame_pose(self, fingers, digit):
        # Prefer a visible inward/downward bend at the top. A limited wrist
        # may need a closer position and less emphasis on the last phalanx.
        # The separation requirements are identical for both attempts.
        radii = fingers.radii[:, [0, digit]].sum(axis=0)
        for reach, aim in ((.55, 2.), (.50, .8)):
            left, right = (self._frame_candidates(fingers, side, digit, reach, aim)
                           for side in ("left", "right"))
            if result := self._pair_frame(left, right, radii):
                return result
        return None

    @staticmethod
    def _pair_frame(left, right, radii):
        """Choose both hands together. Independent rounding can miss one pair entirely."""
        if not left or not right:
            return None

        def distances(field):
            a = np.array([getattr(p, field) for p in left])
            b = np.array([getattr(p, field) for p in right])
            return np.linalg.norm(a[:, None] - b, axis=-1) / radii

        tips, pads = distances("tips"), distances("pads")
        cost = np.array([p.cost for p in left])[:, None] + np.array([p.cost for p in right])
        cost += np.sum(4 * tips**2 + 20 * np.minimum(0., pads - 1.)**2, axis=-1)
        cost[np.any((tips > 1.) | (pads < .7), axis=-1)] = np.inf
        i, j = np.unravel_index(cost.argmin(), cost.shape)
        if not np.isfinite(cost[i, j]):
            return None
        return left[i].arm + right[j].arm, left[i].fingers, right[j].fingers

    def frame(self, fingers, goal, start):
        result = self._frame_pose(fingers, DIGITS.index(goal.frame_digit))
        if result is None:
            return None, {}
        end, left, right = result
        # Only the endpoint depends solely on calibration. Start from the live pose.
        return self._route(start, end, goal.sides, True), {"left_fingers": left, "right_fingers": right}

    def _point(self, target):
        name = target.anchor
        if name in {"shoulder", "cheek"}:
            name = target.side + "_" + name
        if name in self.anchors:
            return self.anchors[name] + np.array(target.offset_cm) / 100
        return None

    def _head_clearance(self, hand):
        if self.head is None:
            return 2.
        centre, radii = self.head
        points = (hand.shoulder, hand.elbow, hand.wrist, hand.point, hand.tip)
        scaled = (np.asarray(points) - centre) / radii
        return min(_nearest(a, b) for a, b in zip(scaled, scaled[1:]))

    def reach(self, side: str, point_cm, start):
        fits = self._fit(PalmTarget(side, "chest", tuple(point_cm)), start, paired=False)
        return fits[0][0] if fits else None

    def _fit(self, goal: PalmTarget, start, *, paired):
        """Fit a point or a direction. Elbow and palm cues select among feasible solutions."""
        arm = getattr(self, goal.side)
        length = arm.length
        sign = -1 if goal.side == "left" else 1
        target = self._point(goal)
        side = _direction(goal.side, "side")
        facing = _direction(goal.side, goal.facing.removeprefix("tip"))
        if goal.offset_cm:
            if goal.digit and not goal.tip_local:
                return None
            if goal.tips and not (goal.tip_local or arm.tip_measured):
                return None
            if target is None or np.linalg.norm(target - arm.base) > 1.4 * length:
                return None
            if target[1] <= self.shoulder_y:
                # A relaxed palm at the side can sit slightly behind the
                # chest origin. Keep the trunk clear and bound the rear
                # plane on that side by the calibrated shoulder.
                radius = .30 * length
                behind = min(0., self.anchors[goal.side + "_shoulder"][2]) if sign * target[0] >= radius else 0.
                if target[2] < behind or np.hypot(*target[::2]) < radius:
                    return None
            direction = (target - arm.base) / length
        else:
            direction = _direction(goal.side, goal.anchor)
        rest = np.asarray(start, dtype=float)
        bones = np.linalg.norm(arm.offsets[1:3], axis=1)

        def residual(x):
            hand = arm.forward(x, goal.tip_local)
            u, v = hand.segments()
            u, v = u / bones[0], v / bones[1]
            # Keep the target first so quantisation ranks position (or both
            # bone directions) ahead of wrist preference and joint travel.
            errors = []
            if target is not None:
                errors.append(16 * ((hand.tip if goal.tips else hand.point) - target) / length)
            else:
                errors.extend((3 * (u - direction), 3 * (v - direction)))
                if facing is None:
                    errors.append(.48 * (hand.fingers - direction))
            errors.extend((.10 * (x - rest), .035 * x))
            if facing is not None:
                errors.append(.48 * (hand.facing(goal) - facing))
            if goal.elbow == "straight":
                errors.append((4.5 if target is None else 2) * (u - v))
            elif goal.elbow == "out":
                # Prefer the lateral bend plane, not a fixed joint angle.
                errors.append(.65 * (u - v - 1.6 * side))
            if paired:
                edge = min(sign * hand.point[0], sign * hand.tip[0]) / length
                errors.append([6 * min(0., edge)])
            clearance = 1.
            if min(hand.elbow[1], hand.point[1]) < self.shoulder_y:
                clearance = _nearest(hand.elbow[::2], hand.point[::2]) / length
            errors.append([min(0., sign * hand.elbow[0] / length - .20), 2 * min(0., clearance - .30),
                           2 * min(0., self._head_clearance(hand) - 1.03)])
            return np.concatenate(errors)

        # Start above the singularity of a hanging arm for high reaches.
        seed = np.clip(rest, _LOW + .02, .98)
        if direction[1] > .45 or goal.elbow == "out":
            seed[[0, 1, 5]] = (.95, .5 if target is not None else .02, .9)

        def solve(x):
            return least_squares(residual, x, bounds=(_LOW, 1), max_nfev=36, ftol=1e-5)

        match_tips = paired and goal.tips
        primary = 3 if target is not None else 6

        def feasible(fit):
            for axes, cost in self._synced(fit, residual, primary, 40 if match_tips else 16):
                hand = arm.forward(axes, goal.tip_local)
                error = (hand.tip if goal.tips else hand.point) - target if target is not None else None
                if error is not None and np.linalg.norm(error) > .02 * length:
                    continue
                if target is None and max(_angle(b, direction) for b in hand.segments()) > 55:
                    continue
                if self._head_clearance(hand) < .82:
                    continue
                if paired and min(sign * hand.point[0], sign * hand.tip[0]) < -.02 * length:
                    continue
                yield tuple(map(float, axes)), cost, error
                if not match_tips:
                    return

        first = solve(seed)
        solutions = list(feasible(first))
        # A good continuous fit may have no close neighbour on the controller's
        # discrete axes. Try the other wrist branch before declaring it unreachable.
        if target is not None and (not solutions or facing is not None or first.cost > .04):
            alternate = np.array([.3, .8, .9, .65, 0., 0.])
            if first.x[2] >= -.5:
                alternate = seed.copy()
                alternate[2] = -.98
            solutions.extend(feasible(solve(alternate)))
            solutions.sort(key=lambda item: item[1])
        if not solutions and target is not None and facing is not None:
            # Facing is a preference. Keep the hard position and clearance
            # limits, and measure any remaining angle against the original goal.
            return self._fit(replace(goal, facing="free"), start, paired=paired)
        if not solutions and rest.any():
            # The previous pose can trap both wrist seeds on the same side of
            # a joint limit. Retry the fit only. The path still starts at the
            # measured pose and goes through the usual clearance checks.
            return self._fit(goal, (0.,) * 6, paired=paired)
        return solutions if match_tips else solutions[:1]

    def approach(self, gap_cm: float, start, *, pad_tilt: float = 0.):
        """Near contact, get the palm normals aligned before closing the gap."""
        end = self.solve(gap_cm, -1., pad_tilt) if pad_tilt else self.solve(gap_cm, -1.)
        if not end:
            return None
        clearance = round(16 * self.scale, 1)  # 16% of arm length in cm
        via = self.solve(clearance, -1.) if gap_cm < .6 * clearance else None
        if np.max(np.abs(np.subtract(start, end))) < .15:
            return [], end, via
        approach = [via] if via else []
        waypoint = self._clear_midpoint(start, via or end)
        if waypoint:
            approach.insert(0, waypoint)
        return approach, end, via

    def _clear_midpoint(self, start, end, sides=("left", "right"), separate=True):
        """Detour only when a joint-space segment crosses the head or opposing hand."""
        start, end = np.asarray(start), np.asarray(end)
        arms = [(getattr(self, side), -1 if side == "left" else 1, slice(6*i, 6*i+6))
                for i, side in enumerate(sides)]

        def edge(hand, sign):
            return min(sign * hand.point[0], sign * hand.tip[0]) / self.scale

        samples = [arm.interpolate(start[part], end[part], np.linspace(0, 1, 21)[1:-1])
                   for arm, _, part in arms]
        for row in zip(*samples):
            hands = [(arm.forward(x), sign) for x, (arm, sign, _) in zip(row, arms)]
            if (separate and sum(edge(h, sign) for h, sign in hands) < -.005
                    or any(self._head_clearance(h) < .95 for h, _ in hands)):
                break
        else:
            return None

        def midpoint(arm, sign, a, b):
            centre = np.clip(arm.interpolate(a, b, [.5])[0], _LOW, 1)
            reference = (arm.forward(a).point + arm.forward(b).point) / 2
            margin = np.array([.012, .04, .07, .1, .07, .04, .012])

            def residual(x):
                before = arm.interpolate(a, x, [.1, .3, .5])
                after = arm.interpolate(x, b, [.5, .7, .9])
                points = [arm.forward(u) for u in (*before, x, *after)]
                clearance = np.array([edge(h, sign) for h in points]) if separate else margin
                # Leave room for the arc between samples, even if both ends are clear.
                head = [min(0., self._head_clearance(h) - 1.08) for h in points]
                return np.r_[14 * np.minimum(clearance - margin, 0),
                             4 * np.array(head),
                             1.6 * (points[3].point - reference) / self.scale, x - centre]

            return least_squares(residual, centre, bounds=(_LOW, 1), max_nfev=12).x

        return tuple(float(v) for arm, sign, part in arms for v in midpoint(arm, sign, start[part], end[part]))

    def travel_ms(self, side, start, end):
        """Estimate peak speed along the eased arc, including nonlinear arm axes."""
        arm = self.left if side == "left" else self.right
        t = np.linspace(0, 1, 13)
        points = [arm.forward(x).point for x in arm.interpolate(start, end, t*t * (3 - 2*t))]
        peak = 12 * np.linalg.norm(np.diff(points, axis=0), axis=1).max()
        return round(1000 * peak / (3 * arm.length))

    def lateral_sweep(self, side, poses, locked):
        """Fit elbow flexion to an authored oscillation. Never add a beat or choose a hand.

        Return revised bends by keyframe, {} if already visible, or None when
        the plan needs a different stroke. Measure in the avatar's synced grid.
        """
        arm = getattr(self, side)
        # Repeating beats and candidate bends share poses within this one plan.
        forward = lru_cache(maxsize=None)(arm.forward)

        def project(path):
            if self.levels:
                path = np.rint(path * self.levels) / self.levels
            return [forward(tuple(row)) for row in path]

        def raised(h):
            return h.point[1] >= h.shoulder[1] - .15 * arm.length

        def span(hands):
            return _excursion(h.point[0] for h in hands)

        if len(poses) < 3:
            return None
        path = np.asarray(poses, dtype=float)
        hands = project(path)
        # A visible sweep can originate at any joint, including the shoulder.
        if any(up and span(run) >= .16 * arm.length for up, run in groupby(hands, key=raised)):
            return {}
        # Only reshape a forearm stroke. Do not join separate lifts or
        # include a reach that follows the wave.
        strokes = []
        for i, hand in enumerate(hands):
            if not raised(hand):
                continue
            if (not strokes or strokes[-1][-1] != i - 1
                    or np.linalg.norm(hand.elbow - hands[i - 1].elbow) > .25 * arm.length):
                strokes.append([])
            strokes[-1].append(i)
        # Only amplify an existing reversal in elbow flexion or wrist rotation.
        rhythm = ((path[indices, axis], indices) for indices in strokes if len(indices) >= 3 for axis in (1, 2))
        signal, indices = max(rhythm, key=lambda item: _excursion(item[0]), default=((), []))
        if _excursion(signal) < .04 or locked.issuperset(indices):
            return None
        stroke = path[indices]
        phase = (signal - signal.min()) / np.ptp(signal)
        movable = np.array([i not in locked for i in indices])
        # Prefer the smallest change that produces about a hand's width.
        for gain in (.08, .14, .20, .26):
            for offset in (phase, 1 - phase, -phase, phase - 1):
                candidate = stroke.copy()
                candidate[:, 1] = np.clip(stroke[:, 1] + gain * offset * movable, 0, 1)
                projected = project(candidate)
                if span(projected) >= .20 * arm.length and all(
                        raised(h) and self._head_clearance(h) >= 1 for h in projected):
                    return {i: float(b) for i, b in zip(indices, candidate[:, 1]) if b != path[i, 1]}
        return None

    @lru_cache(maxsize=24)
    def solve(self, gap_cm: float, height_cm: float, pad_tilt: float = 0.) -> tuple[float, ...] | None:
        """Fit the distance and facing of both surfaces. Height is a preference
        relative to the shoulders, not a reason to twist a wrist beyond its limits.
        """
        length = self.scale
        height = self.shoulder_y + height_cm / 100
        gap = gap_cm / 100
        if not (0 <= gap <= length and abs(height_cm / 100) <= length):
            return None
        # When closing flat hands, align the measured palm-to-pad planes.
        # The outer digits amplify a small angular error at the wrist.
        sin, cos = np.sin(pad_tilt), np.cos(pad_tilt)
        priority = 2. if pad_tilt else 1.

        def residual(axes):
            left, right = self.hands(axes)
            centre = (left.point + right.point) / 2
            lf, rf = (cos * h.fingers - sin * h.normal for h in (left, right))
            ln, rn = (cos * h.normal + sin * h.fingers for h in (left, right))
            # Keep clearance for discretisation of the controller axes.
            separation = (right.point - left.point) / length
            return np.r_[
                6 * (separation - [gap / length + .004, 0, 0]),
                4 * centre[0] / length, .6 * (centre[1] - height) / length,
                .6 * (centre[2] / length - .52),
                .4 * (lf - rf),
                priority * (ln - [1, 0, 0]), priority * (rn - [-1, 0, 0]),
                .225 * ((lf + rf) / 2 - [0, 1, 0]),
                1.2 * max(0, left.elbow[0] / length + .19),
                1.2 * min(0, right.elbow[0] / length - .19),
                .015 * axes,
            ]

        fit = least_squares(
            residual, [.2, .7, 0, .55, -.25, 0] * 2,
            bounds=([0, 0, -1, -1, -1, -1] * 2, 1), ftol=1e-6, max_nfev=36,
        )
        for axes in self._palm_pairs(fit, residual):
            left, right = self.hands(axes)
            error = right.point - left.point - [gap, 0, 0]
            if (np.linalg.norm(error) > .025 * length or right.point[0] < left.point[0]
                    or min(left.normal[0], -right.normal[0]) < .95
                    or min(left.fingers[1], right.fingers[1]) < .60
                    or min(left.point[2], right.point[2]) < .15 * length):
                continue
            return tuple(map(float, axes))
        return None

    @staticmethod
    def separation(left: Hand, right: Hand) -> str:
        distance = np.linalg.norm(left.point - right.point)
        if distance > .01:
            across = (right.point - left.point) / distance
            facing = min(left.normal @ across, -right.normal @ across) > .8
        else:
            facing = left.normal @ right.normal < -.9
        direction = "掌心相对" if facing else "未正对"
        return f"两掌面参考点相距约{distance * 100:.1f}厘米，{direction}。无法确认真实接触。"

    def result(self, goal: PalmGoal, axes) -> str:
        if goal.gap_cm is not None:
            return self.separation(*self.hands(axes))
        if goal.frame_digit:
            pairs = []
            downward = []
            for hand, target in zip(self.hands(axes), goal.targets):
                tips = np.array([target.thumb_local, target.tip_local])
                pairs.append(tips @ hand.rotation.T + hand.wrist)
                if target.tip_axis:
                    x, y, _ = hand.rotation @ target.tip_axis
                    downward.append(y < 0 and (x > 0 if target.side == "left" else x < 0))
            thumb, upper = np.linalg.norm(pairs[0] - pairs[1], axis=1) * 100
            opening = np.mean([p[1, 1] - p[0, 1] for p in pairs]) * 100
            label = DIGIT_LABELS[DIGITS.index(goal.frame_digit)]
            direction = "高" if opening >= 0 else "低"
            bend = ""
            if len(downward) == 2:
                bend = "两侧末节都朝内下方，" if all(downward) else "末节未同时朝内下方，"
            return (f"两拇指尖相距约{thumb:.1f}厘米，两{label}尖相距约{upper:.1f}厘米，"
                    f"{label}尖比拇指尖平均{direction}{abs(opening):.1f}厘米，{bend}接触未知。")
        status = []
        tips = []
        for i, t in enumerate(goal.targets):
            hand = getattr(self, t.side).forward(axes[6*i:6*i+6], t.tip_local)
            if t.tips:
                tips.append(hand.tip)
            name = "左" if t.side == "left" else "右"
            upper, lower = hand.segments()
            if t.offset_cm:
                error = 100 * np.linalg.norm((hand.tip if t.tips else hand.point) - self._point(t))
                label = DIGIT_LABELS[DIGITS.index(t.digit)] + "尖" if t.digit else ("手指尖" if t.tips else "掌")
                status.append(f"{name}{label}离目标约{error:.1f}厘米")
                if t.elbow == "straight":
                    status.append(f"屈肘{_angle(upper, lower):.0f}°")
            else:
                tilt = hand.tilt(t)
                status.append(f"{name}臂偏离指定方向最多{tilt:.0f}°，屈肘{_angle(upper, lower):.0f}°")
            if t.facing != "free":
                aim = _direction(t.side, t.facing.removeprefix("tip"))
                fingers = t.facing.startswith("tip")
                angle = _angle(hand.facing(t), aim)
                status.append(f"{'指尖' if fingers else '掌心'}朝向偏差{angle:.0f}°")
        if len(tips) == 2:
            status.append(f"两手指尖相距约{100 * np.linalg.norm(tips[0] - tips[1]):.1f}厘米，接触未知")
        return "，".join(status) + "。"

    def placement(self, side: str, hand: Hand) -> str:
        """Name the palm's region using this rig's shoulders, reach and optional head."""
        x, y, z = hand.point
        length = getattr(self, side).length
        sign = -1 if side == "left" else 1
        height = (y - hand.shoulder[1]) / length
        out = sign * (x - hand.shoulder[0]) / length
        if "crown" in self.anchors and y > self.anchors["crown"][1]:
            region = "举过头顶"
        elif self.head and y >= self.head[0][1] - self.head[1][1] and abs(x) < 1.5 * self.head[1][0]:
            region = "在脸前" if z > self.head[0][2] + self.head[1][2] else "在头部高度"
        elif height > .12:
            region = "举过肩"
        elif out > .55:
            region = "向侧面伸开"
        elif z - hand.shoulder[2] > .8 * length:
            region = "向前伸出"
        elif height > -.12:
            region = "在肩前" if z > .22 * length else "在肩旁"
        elif y < -.35 * length and z < .25 * length:
            region = "垂在身侧"
        elif y < -.12 * length:
            region = "在腰前" if z > .2 * length else "在腰旁"
        else:
            region = "在胸前" if z > .15 * length else "在胸部高度"
        return region + ("并越过中线" if sign * x < -.05 * length else "")

    def describe(self, axes, source: str, *, show_tips=True, brief=False) -> str:
        left, right = self.hands(axes)
        a, b = self.placement("left", left), self.placement("right", right)
        posture = "双手" + a if a == b else f"左手{a}，右手{b}"
        if brief:
            gap = np.linalg.norm(left.point - right.point)
            if gap < .45 * self.scale:
                posture += f"，两掌参考点相距约{gap * 100:.1f}厘米"
            return f"按{source}估计，{posture}。"

        def point(v):
            return ",".join(f"{value * 100:.1f}" for value in v)

        def describe_hand(label, arm, hand):
            text = f"{label}肘({point(hand.elbow)})掌({point(hand.point)})"
            if show_tips and arm.tip_measured:
                text += f"放松指尖参考({point(hand.tip)})"
            return text

        return (f"双臂几何估计（{source}，胸部原点，右/上/前，厘米）{posture}。"
                + describe_hand("左", self.left, left) + "，" + describe_hand("右", self.right, right)
                + "。" + self.separation(left, right))
