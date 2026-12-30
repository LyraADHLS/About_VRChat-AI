"""Optional local follow controller using only VRChat's official OSC inputs.

This plugin is intentionally independent from the main dialogue runtime. It
receives relative target updates from a perception layer and produces smooth
forward/turn input at a fixed local rate. It never calls an LLM.

JSON line examples:

    {"cmd":"follow","bearing":0.25,"distance":2.1}
    {"cmd":"manual","forward":0.25,"turn":-0.1,"look_h":-0.1}
    {"cmd":"stop"}
    {"cmd":"quit"}

`bearing` is normalized to [-1, 1], where negative means left and positive
means right. `distance` is an optional approximate meters value. The plugin is
a supervised local controller, not a navigation system.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import socket
import sys
import time
from dataclasses import dataclass
from typing import Callable

from aiplayer.osc import encode_message


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _number(value: object, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


@dataclass(frozen=True)
class MotionSettings:
    host: str = "127.0.0.1"
    port: int = 9000
    tick_hz: float = 20.0
    max_forward: float = 0.45
    max_backward: float = 0.2
    max_turn: float = 0.75
    forward_gain: float = 0.55
    turn_gain: float = 1.0
    desired_distance: float = 1.5
    distance_deadband: float = 0.25
    bearing_deadband: float = 0.08
    target_timeout_s: float = 1.0
    smoothing: float = 0.28


class DirectOscSender:
    """Small UDP sender so the plugin does not depend on the dialogue runtime."""

    def __init__(self, host: str, port: int, dry_run: bool = False) -> None:
        self.host = host
        self.port = port
        self.dry_run = dry_run
        self.sent: list[tuple[str, tuple[object, ...]]] = []
        self._socket: socket.socket | None = None
        if not dry_run:
            self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def move(
        self,
        vertical: float = 0.0,
        horizontal: float = 0.0,
        look_horizontal: float = 0.0,
        look_vertical: float = 0.0,
        run: bool = False,
    ) -> None:
        values = (
            ("/input/Vertical", float(vertical)),
            ("/input/Horizontal", float(horizontal)),
            ("/input/LookHorizontal", float(look_horizontal)),
            ("/input/LookVertical", float(look_vertical)),
            ("/input/Run", int(run)),
        )
        for address, value in values:
            self.sent.append((address, (value,)))
            if self._socket is not None:
                self._socket.sendto(
                    encode_message(address, value),
                    (self.host, self.port),
                )

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None


class MotionController:
    """Deterministic local controller for target-follow input."""

    def __init__(
        self,
        sender: DirectOscSender,
        settings: MotionSettings | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.sender = sender
        self.settings = settings or MotionSettings()
        self.clock = clock
        self.mode = "idle"
        self.last_target_at: float | None = None
        self.target_bearing = 0.0
        self.target_distance: float | None = None
        self.forward = 0.0
        self.turn = 0.0
        self.look_vertical = 0.0
        self._manual_forward = 0.0
        self._manual_turn = 0.0
        self._manual_look_vertical = 0.0
        self._manual_run = False
        self._last_output = (0.0, 0.0, 0.0, False)
        self.sender.move(
            vertical=0.0,
            horizontal=0.0,
            look_horizontal=0.0,
            look_vertical=0.0,
            run=False,
        )

    def follow(
        self,
        *,
        bearing: float,
        distance: float | None = None,
    ) -> None:
        self.mode = "follow"
        self.target_bearing = _clamp(_number(bearing), -1.0, 1.0)
        self.target_distance = (
            None if distance is None else max(0.0, _number(distance))
        )
        self.last_target_at = self.clock()
        self._manual_run = False

    def manual(
        self,
        *,
        forward: float = 0.0,
        turn: float = 0.0,
        look_vertical: float = 0.0,
        run: bool = False,
    ) -> None:
        self.mode = "manual"
        self._manual_forward = _clamp(_number(forward), -1.0, 1.0)
        self._manual_turn = _clamp(_number(turn), -1.0, 1.0)
        self._manual_look_vertical = _clamp(
            _number(look_vertical),
            -1.0,
            1.0,
        )
        self._manual_run = bool(run)

    def stop(self) -> None:
        self.mode = "idle"
        self.last_target_at = None
        self.forward = 0.0
        self.turn = 0.0
        self.look_vertical = 0.0
        self._manual_forward = 0.0
        self._manual_turn = 0.0
        self._manual_look_vertical = 0.0
        self._manual_run = False
        self._last_output = (0.0, 0.0, 0.0, False)
        self.sender.move(
            vertical=0.0,
            horizontal=0.0,
            look_horizontal=0.0,
            look_vertical=0.0,
            run=False,
        )

    def _follow_target(self, now: float) -> tuple[float, float]:
        if self.last_target_at is None:
            return 0.0, 0.0
        if now - self.last_target_at > self.settings.target_timeout_s:
            self.stop()
            return 0.0, 0.0

        bearing = self.target_bearing
        if abs(bearing) < self.settings.bearing_deadband:
            bearing = 0.0
        turn = _clamp(
            bearing * self.settings.turn_gain,
            -self.settings.max_turn,
            self.settings.max_turn,
        )

        forward = 0.0
        if self.target_distance is not None:
            error = self.target_distance - self.settings.desired_distance
            if abs(error) > self.settings.distance_deadband:
                forward = _clamp(
                    error * self.settings.forward_gain,
                    0.0,
                    self.settings.max_forward,
                )
            # Turn toward a target before moving quickly.
            if abs(bearing) > 0.55:
                forward *= 0.25
        return forward, turn

    def _smooth(self, current: float, target: float) -> float:
        delta = target - current
        return current + _clamp(
            delta,
            -self.settings.smoothing,
            self.settings.smoothing,
        )

    def tick(self) -> tuple[float, float, float]:
        now = self.clock()
        if self.mode == "follow":
            target_forward, target_turn = self._follow_target(now)
            target_look_vertical = 0.0
            run = False
        elif self.mode == "manual":
            target_forward = _clamp(
                self._manual_forward,
                -self.settings.max_backward,
                self.settings.max_forward,
            )
            target_turn = _clamp(
                self._manual_turn,
                -self.settings.max_turn,
                self.settings.max_turn,
            )
            target_look_vertical = self._manual_look_vertical
            run = self._manual_run
        else:
            target_forward = 0.0
            target_turn = 0.0
            target_look_vertical = 0.0
            run = False

        self.forward = self._smooth(self.forward, target_forward)
        self.turn = self._smooth(self.turn, target_turn)
        self.look_vertical = self._smooth(
            self.look_vertical,
            target_look_vertical,
        )
        output = (
            round(self.forward, 4),
            round(self.turn, 4),
            round(self.look_vertical, 4),
            run,
        )
        if output != self._last_output:
            self.sender.move(
                vertical=output[0],
                horizontal=0.0,
                look_horizontal=output[1],
                look_vertical=output[2],
                run=output[3],
            )
            self._last_output = output
        return output[0], output[1], output[2]

    def close(self) -> None:
        self.stop()
        self.sender.close()


def _handle_command(controller: MotionController, line: str) -> bool:
    try:
        payload = json.loads(line)
    except json.JSONDecodeError:
        print("[motion] invalid JSON", file=sys.stderr, flush=True)
        return True
    if not isinstance(payload, dict):
        print("[motion] command must be an object", file=sys.stderr, flush=True)
        return True
    command = str(payload.get("cmd", "")).strip().lower()
    if command == "follow":
        controller.follow(
            bearing=_number(payload.get("bearing")),
            distance=(
                None
                if payload.get("distance") is None
                else _number(payload.get("distance"))
            ),
        )
        return True
    if command == "manual":
        controller.manual(
            forward=_number(payload.get("forward")),
            turn=_number(payload.get("turn")),
            look_vertical=_number(payload.get("look_v")),
            run=bool(payload.get("run", False)),
        )
        return True
    if command == "stop":
        controller.stop()
        return True
    if command in {"quit", "exit"}:
        return False
    print(f"[motion] unknown command: {command}", file=sys.stderr, flush=True)
    return True


async def _run(args: argparse.Namespace) -> None:
    settings = MotionSettings(host=args.host, port=args.port)
    sender = DirectOscSender(args.host, args.port, dry_run=args.dry_run)
    controller = MotionController(sender, settings)
    tick_interval = 1.0 / max(1.0, args.tick_hz)
    tick_task = asyncio.create_task(
        _tick_loop(controller, tick_interval),
        name="bai-motion-tick",
    )
    try:
        while True:
            line = await asyncio.to_thread(sys.stdin.readline)
            if not line:
                break
            if not _handle_command(controller, line.strip()):
                break
    finally:
        tick_task.cancel()
        await asyncio.gather(tick_task, return_exceptions=True)
        controller.close()


async def _tick_loop(
    controller: MotionController,
    interval: float,
) -> None:
    while True:
        controller.tick()
        await asyncio.sleep(interval)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--tick-hz", type=float, default=20.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        asyncio.run(_run(args))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
