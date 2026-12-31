"""Measured hand-local fingertip and pad geometry for coupled or independent digits."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .contact import DIGITS, DIGIT_LABELS, PalmGoal


class FingerModel:
    """Each fingertip depends on a pair of axes. Distances here are metres."""

    def __init__(self, path: str, parameters: tuple[str, ...], bits: tuple[int, ...] = ()):
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if data["version"] != 1 or len(parameters) not in (4, 14) or tuple(data["parameters"]) != parameters:
            raise ValueError("Finger calibration does not match both hands' axes")
        self.width = len(parameters) // 2
        if bits and len(bits) != self.width:
            raise ValueError("Finger precision does not match the hand layout")
        n = data["size"]
        if type(n) is not int or not 3 <= n <= 65 or n % 2 == 0:
            raise ValueError("Invalid finger grid size")
        self.parameters = parameters
        sign_bit = 1 if self.width == 7 else 0
        self.levels = tuple((1 << (width - sign_bit)) - 1 for width in bits)
        self.radii = np.asarray(data["radii"], dtype=float).reshape(2, 5)
        self.grid = np.asarray(data["samples"], dtype=float).reshape(n, n, 2, 5, 2, 3)
        if (not np.isfinite(self.grid).all() or not np.isfinite(self.radii).all()
                or np.any(self.radii <= 0)):
            raise ValueError("Invalid fingertip samples")
        self.travel_curves = tuple(self._travel_curves(side) for side in range(2))
        # Consider values representable on the other client. Keep the search
        # bounded for high-precision or unquantised controllers.
        self.axes = []
        if self.width == 2:
            return
        for width, limit in zip(bits or (8,) * 7, (14, 14, 14, 14, 14, 14, 6)):
            half = (1 << (width - 1)) - 1
            self.axes.append(np.rint(np.linspace(-half, half, min(2 * half, limit) + 1)) / half)

    def _travel_curves(self, side):
        # A relaxed finger is usually much closer to straight than to curled.
        # Equal parameter steps either side of zero would abruptly change speed.
        def travel(points):
            steps = np.linalg.norm(np.diff(points, axis=0), axis=-1)
            distances = steps.reshape(len(steps), -1).mean(axis=1)
            if np.any(distances < 1e-8):
                return ()
            low = 0. if self.width == 2 else -1.
            return tuple(zip(np.linspace(low, 1., len(points)).tolist(), np.r_[0., distances.cumsum()].tolist()))

        tips = self.grid[:, :, side, :, 0]
        if self.width == 2:
            return travel(tips), travel(tips.swapaxes(0, 1))
        curls = tuple(travel(tips[:, :, i]) for i in range(5))
        fanned = tips.swapaxes(0, 1)
        return (*curls, travel(fanned[:, :, 0]), travel(fanned[:, :, 1:]))

    def _sample(self, side, digit, curl, fan):
        last = len(self.grid) - 1
        u, v = np.broadcast_arrays(curl, fan)
        xy = np.stack((u, v))
        if self.width == 7:
            xy = (xy + 1) / 2
        xy = np.clip(xy * last, 0, last)
        i, j = np.minimum(xy.astype(int), last - 1)
        a, b = (xy - (i, j))[..., None, None]

        def row(r):
            return ((1 - b) * self.grid[r, j, side, digit]
                    + b * self.grid[r, j + 1, side, digit])

        return (1 - a) * row(i) + a * row(i + 1)

    def points(self, side: str, pose):
        """Wrist-relative tips and pad centres in thumb-to-little order."""
        if self.width == 2:
            return self._sample(int(side == "right"), np.arange(5), *pose)
        return self._sample(int(side == "right"), np.arange(5), pose[:5], [pose[5]] + [pose[6]] * 4)

    def synced(self, pose):
        if not self.levels:
            return pose
        return tuple(round(x * n) / n for x, n in zip(pose, self.levels))

    def clasp(self, arms, start):
        """Use the four long fingers to fit one common closing angle for both wrists."""
        sides = ("left", "right")
        relaxed = (0.,) * self.width
        shapes = {side + "_fingers": relaxed for side in sides}
        along, depth = [], []
        for k, side in enumerate(sides):
            arm = getattr(arms, side)
            pads = self.points(side, relaxed)[1:, 1]
            u, n = ((pads - arm.offsets[3]) @ arm.axes).T
            along.extend(u)
            depth.extend(n + self.radii[k, 1:])
        tilt = float(np.arctan2(-np.dot(along, depth), np.dot(along, along)))
        # Stay inside the palm facing limit. Incomplete or incompatible
        # measurements must not make an otherwise reachable target fail.
        path = arms.approach(0., start, pad_tilt=tilt) if np.cos(tilt) >= .95 else None
        if path is None:
            return arms.approach(0., start), shapes
        left, right = arms.hands(path[1])
        plane = np.clip(0., left.point[0], right.point[0])
        for k, hand in enumerate((left, right)):
            pose = list(relaxed)
            for digit in range(5):
                # Open the thumb across the palm and extend the other fingers.
                # Respect the controller grid and leave space for the thicker thumb base.
                axis = digit or 5
                options = self.axes[axis]
                options = options[options <= 0.]
                pads = self._sample(k, digit, options if digit else 0., 0. if digit else options)[:, 1]
                x = hand.wrist[0] + pads @ hand.rotation[0] - plane
                error = (x if k == 0 else -x) / self.radii[k, digit] + (1.5 if digit else 2.)
                cost = error**2 + 5 * np.maximum(error, 0.)**2 + options**2
                pose[axis] = float(options[cost.argmin()])
            shapes[sides[k] + "_fingers"] = tuple(pose)
        return path, shapes

    def _pad_gaps(self, side, points):
        pads = points[:, 1]
        radii = self.radii[int(side == "right")]
        return np.linalg.norm(pads[1:] - pads[0], axis=1) - radii[0] - radii[1:]

    def gaps(self, side: str, pose):
        return self._pad_gaps(side, self.points(side, pose))

    def bind(self, goal: PalmGoal, shapes) -> PalmGoal:
        """Use the requested hand shape for IK, and the echoed shape when checking its result."""
        def bind_one(t):
            if not t.tips:
                return t
            pose = shapes[t.side + "_fingers"]
            points = self.points(t.side, pose)
            point, pad = points[DIGITS.index(t.digit or "middle")]
            # The last phalanx can point away from the hand when curled.
            direction = point - pad
            length = np.linalg.norm(direction)
            axis = tuple(direction / length) if length > 1e-8 else ()
            return replace(t, tip_local=tuple(point), tip_axis=axis,
                           thumb_local=tuple(points[0, 0]) if goal.frame_digit else ())

        return replace(goal, targets=tuple(bind_one(t) for t in goal.targets))

    def describe(self, side, pose, hand, source):
        points = self.points(side, pose)
        name = "左手" if side == "left" else "右手"
        text = f"{name}（{source}估计）"
        # At zero the avatar can return to native tracking. A neutral reference
        # is useful, but it cannot tell us what the tracked fingers are doing.
        if not any(pose):
            if hand is None:
                return text + "手指控制已归零。"
            middle = hand.rotation @ points[2, 0] + hand.wrist
            return text + "放松时中指尖参考（胸部右/上/前厘米）(" + ",".join(f"{x * 100:.1f}" for x in middle) + ")。"
        if hand is not None:
            tips = points[:, 0] @ hand.rotation.T + hand.wrist
            text += "指尖相对胸部右/上/前厘米" + "".join(
                label[0] + "(" + ",".join(f"{x * 100:.1f}" for x in point) + ")"
                for label, point in zip(DIGIT_LABELS, tips)
            ) + "，"
        gaps = self._pad_gaps(side, points)
        nearest = int(gaps.argmin())
        return text + f"拇指与{DIGIT_LABELS[nearest + 1]}指腹最近，约{max(0., gaps[nearest]) * 100:.1f}厘米，接触未知。"

    @lru_cache(maxsize=48)
    def pinch(self, side: str, digit: str, gap_cm: float):
        """Find a thumb/finger pair at the requested pad distance, or decline an impossible reach."""
        i = int(side == "right")
        k = DIGITS.index(digit)
        if self.width != 7 or not k or not 0 <= gap_cm <= 15:
            return None
        thumb, oppose = np.meshgrid(self.axes[0], self.axes[5], indexing="ij")
        curl, spread = np.meshgrid(self.axes[k], self.axes[6], indexing="ij")
        t = self._sample(i, 0, thumb.ravel(), oppose.ravel())
        f = self._sample(i, k, curl.ravel(), spread.ravel())
        delta = f[None, :, 1] - t[:, None, 1]
        distance = np.linalg.norm(delta, axis=-1)
        direction = delta / np.maximum(distance[..., None], 1e-9)
        r, s = self.radii[i, [0, k]]
        gap = distance - r - s
        # Prefer the ends of both pads facing one another, not crossed or
        # deeply overlapping phalanges. Scale the tolerance to this hand.
        facing_t = np.sum(direction * (t[:, 0] - t[:, 1])[:, None], axis=-1) / r
        facing_f = -np.sum(direction * (f[:, 0] - f[:, 1]), axis=-1) / s
        error = (gap - gap_cm / 100) / (r + s)
        cost = (36 * error**2 + 80 * (np.minimum(gap, 0) / (r + s))**2
                + np.maximum(.35 - facing_t, 0)**2 + np.maximum(.35 - facing_f, 0)**2
                + .04 * np.square(spread.ravel()))
        a, b = np.unravel_index(np.argmin(cost), cost.shape)
        if abs(error[a, b]) > .25:
            return None
        return (float(thumb.flat[a]), float(curl.flat[b]), float(oppose.flat[a]), float(spread.flat[b]))
