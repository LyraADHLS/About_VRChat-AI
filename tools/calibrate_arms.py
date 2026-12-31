"""Build a private arm calibration from a humanoid sampled by MeasureArms.cs."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aiplayer.motion.arm_kinematics import Arm
from aiplayer.motion.profile import ARM_AXIS_KEYS


def unit(v):
    return v / np.linalg.norm(v)


def hand_plane(vertices, fingers, normal):
    """Fit a supporting plane to the relaxed skin near the distal palm.
    Limit tilt so an accessory or thumb cannot turn the hand inside out.
    """
    basis = np.column_stack((normal, fingers, np.cross(normal, fingers)))
    local = vertices @ basis
    fit = linprog(
        [-local[:, 1].max() / 3, 0, 1],
        A_ub=np.column_stack((local[:, 1:], -np.ones(len(local)))), b_ub=-local[:, 0],
        bounds=[(-.17, .17), (-.20, .20), (0, None)],
    )
    if not fit.success:
        raise ValueError("Could not estimate a palm surface")
    n = unit(basis @ [1, *fit.x[:2]])
    return n * max(vertices @ n), unit(fingers - n * (fingers @ n)), n


def head_landmarks(vertices):
    """Estimate neutral landmarks on the head skin, ignoring outlying vertices."""
    if len(vertices) < 100 or not np.isfinite(vertices).all():
        return None
    low, high = np.quantile(vertices, [.003, .997], axis=0)
    radii = (high - low) / 2
    if min(radii) < .35 * max(radii) or min(radii) <= 0:
        return None
    centre = (low + high) / 2
    relative = (vertices - centre) / radii

    def surface(direction):
        # Use a small neighbourhood rather than a single vertex on a lash or accessory.
        d = np.linalg.norm(relative - direction, axis=1)
        return np.median(vertices[np.argpartition(d, 12)[:12]], axis=0).tolist()

    return dict(centre=centre.tolist(), radii=radii.tolist(),
                crown=surface([0, 1, 0]), forehead=surface([0, .32, 1]),
                left_cheek=surface([-.62, -.36, .74]), right_cheek=surface([.62, -.36, .74]))


def fit_arm(samples, surface, side, n=9):
    if (surface.ndim != 2 or surface.shape[1] != 3 or len(surface) < 4
            or not np.isfinite(surface).all() or not np.isfinite(samples).all()):
        raise ValueError("Arm and hand samples must be finite, with skin vertices for both hands")
    controls = samples[:, :6]
    bones = samples[:, 6:].reshape(-1, 7, 7)
    xyz = bones[:, :, :3]
    world = Rotation.from_quat(bones[:, :4, 3:].reshape(-1, 4)).as_matrix().reshape(-1, 4, 3, 3)
    local = world.copy()
    local[:, 1:] = world[:, :-1].swapaxes(-1, -2) @ world[:, 1:]
    grid = []
    count = len(samples) - 350
    if count not in (n**3, n**4):
        raise ValueError("Unexpected number of arm samples")
    for j in range(4):
        q = Rotation.from_matrix(local[:count, j]).as_quat().reshape(-1, n, n, n, 4)
        if count == n**3:
            q = q[0]
        elif j != 2:
            q = q[:, 0]
        elif np.min(np.abs((q * q[0]).sum(axis=-1))) > 1 - 1e-8:
            q = q[0]  # A separable elbow needs only bend, wrist and twist.
        for axis in range(q.ndim - 1):
            rows = q.swapaxes(0, axis)
            for i in range(1, n):
                rows[i] *= np.where((rows[i] * rows[i-1]).sum(axis=-1, keepdims=True) < 0, -1., 1.)
        if j == 0:
            q = q[0, 0]
        elif j == 3:
            q = q[0, :, 0]
        grid.append(q.round(7).tolist())

    rest = xyz[0]
    links = [world[0, j].T @ (rest[j + 1] - rest[j]) for j in range(3)]
    hand = world[0, 3].T
    fingers = hand @ (rest[4] - rest[3])
    across = hand @ (rest[5] - rest[6])
    normal = unit(np.cross(fingers, across)) * (1 if side else -1)
    centre = .63 * fingers
    delta, tangent, facing = hand_plane(surface - centre, unit(fingers), normal)
    links.append(centre + delta)
    reach = surface @ tangent
    tip = np.median(surface[reach >= np.quantile(reach, .992)], axis=0)
    result = dict(base=rest[0].tolist(), offsets=np.array(links).tolist(), tip=tip.tolist(),
                  hand_axes=np.array([tangent, facing]).tolist(), grid=grid)

    # Fingers, elbows and palm orientation must also agree on poses outside
    # the Cartesian grid. A controller with coupled or missing axes may not fit.
    arm = Arm(result)
    errors = []
    for i in range(count, len(samples)):
        estimate = arm.forward(controls[i])
        palm = xyz[i, 3] + world[i, 3] @ links[-1]
        errors.append([np.linalg.norm(estimate.point - palm), np.linalg.norm(estimate.elbow - xyz[i, 2]),
                       np.linalg.norm(estimate.shoulder - xyz[i, 1]), np.linalg.norm(estimate.wrist - xyz[i, 3]),
                       np.linalg.norm(estimate.tip - (xyz[i, 3] + world[i, 3] @ tip)),
                       np.linalg.norm(estimate.normal - world[i, 3] @ facing),
                       np.linalg.norm(estimate.fingers - world[i, 3] @ tangent)])
    worst = np.max(errors, axis=0)
    print(f"{len(errors)} check poses, maximum palm error {worst[0]*1000:.2f} mm, "
          f"elbow {worst[1]*1000:.2f} mm, shoulder {worst[2]*1000:.2f} mm, "
          f"wrist {worst[3]*1000:.2f} mm, fingertip reference {worst[4]*1000:.2f} mm, "
          f"palm normal {np.degrees(2*np.arcsin(min(1, worst[5]/2))):.2f}°")
    if not np.isfinite(worst).all() or max(worst[:5]) > arm.length * .025 or max(worst[5:]) > .08:
        raise ValueError("Measured motion does not match this arm model, refusing to export")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("folder", type=Path, help="Private working directory outside the Unity Assets folder")
    parser.add_argument("--prepare", action="store_true", help="Write arm and optional finger axes for Unity")
    args = parser.parse_args()
    profile = tomllib.loads(args.profile.read_text(encoding="utf-8-sig"))
    names = []
    for side in ("left", "right"):
        axes = profile.get("arm_axes", {}).get(side, {})
        shoulder = profile.get("body_axes", {}).get(side + "_shoulder", [])
        if not isinstance(shoulder, list) or len(shoulder) != 1 or not all(axes.get(k) for k in ARM_AXIS_KEYS):
            parser.error(f"Expected [arm_axes.{side}] with {', '.join(ARM_AXIS_KEYS)} and [body_axes] {side}_shoulder")
        names.extend(axes[k] for k in ARM_AXIS_KEYS)
        names.extend(shoulder)
    if (not all(isinstance(v, str) and v.strip() and len(v.splitlines()) == 1 for v in names)
            or len(set(names)) != 12):
        parser.error("Expected twelve distinct, non-empty float parameter names")
    axes = args.folder / "arm-axes.txt"
    if args.prepare:
        hands = [profile.get("body_axes", {}).get(side + "_fingers", []) for side in ("left", "right")]
        fingers = []
        if all(isinstance(h, list) and len(h) in (2, 7) for h in hands) and len(hands[0]) == len(hands[1]):
            fingers = hands[0] + hands[1]
        if fingers and (not all(isinstance(v, str) and v.strip() and len(v.splitlines()) == 1 for v in fingers)
                        or len(set(names + fingers)) != len(names) + len(fingers)):
            parser.error("Expected distinct finger parameters separate from the arm axes")
        args.folder.mkdir(parents=True, exist_ok=True)
        axes.write_text("\n".join(names), encoding="utf-8")
        print(axes)
        if fingers:
            path = args.folder / "finger-axes.txt"
            path.write_text("\n".join(fingers), encoding="utf-8")
            print(path)
        return
    grid = args.folder / "arm-grid.csv"
    if not grid.exists() or not (args.folder / "arm-surfaces.csv").exists():
        parser.error("Run Tools / VRC AI / Measure arms in Unity before fitting")
    with grid.open(encoding="utf-8-sig") as handle:
        if [handle.readline().rstrip("\n") for _ in names] != ["# " + name for name in names]:
            parser.error("Axis order changed since sampling. Prepare and measure this profile again")
    samples = np.loadtxt(grid, delimiter=",", encoding="utf-8-sig").reshape(-1, 2, 55)
    surfaces = np.loadtxt(args.folder / "arm-surfaces.csv", delimiter=",", ndmin=2)
    if surfaces.shape[1] != 4:
        parser.error("Expected hand skin samples in the format side,x,y,z")
    data = dict(version=2 if len(samples) == 9**4 + 350 else 1, parameters=names)
    head = args.folder / "arm-head.csv"
    if data["version"] == 2 and head.exists() and head.stat().st_size:
        landmarks = head_landmarks(np.loadtxt(head, delimiter=",", ndmin=2))
        if landmarks:
            data["head"] = landmarks
            print("Neutral crown estimate (cm)", np.round(np.array(landmarks["crown"]) * 100, 1))
    if "head" not in data:
        print("No usable head surface. Head-relative targets will be unavailable.")
    for side, key in enumerate(("left", "right")):
        print(key)
        data[key] = fit_arm(samples[:, side], surfaces[surfaces[:, 0] == side, 1:], side)
    output = args.folder / "arm-calibration.json"
    output.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
