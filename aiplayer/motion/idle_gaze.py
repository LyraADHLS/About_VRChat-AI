"""Small eye movements between explicit actions, driven by the current focus."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Callable


class IdleGaze:
    def __init__(self, send: Callable[[float, float], None], focus: Callable[[], str]):
        self._send = send
        self._focus = focus
        self._timer: asyncio.TimerHandle | None = None
        self._angles = (0.0, 0.0)

    def resume(self) -> None:
        if self._timer is None:
            self._wait_at_center()

    def pause(self, *, center: bool = True) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if center and self._angles != (0.0, 0.0):
            self._send(0.0, 0.0)
        self._angles = (0.0, 0.0)

    def _wait_at_center(self) -> None:
        # Listening leaves longer stretches facing forward.
        delay = (2.8, 6.0) if self._focus() == "listen" else (1.2, 4.2)
        self._timer = asyncio.get_running_loop().call_later(random.uniform(*delay), self._glance)

    def _glance(self) -> None:
        listening = self._focus() == "listen"
        yaw = random.uniform(3.0, 6.0) if listening else random.uniform(5.0, 12.0)
        pitch = random.uniform(-2.0, 3.0) if listening else random.uniform(-4.0, 6.0)
        self._shift((pitch, random.choice((-yaw, yaw))), 3)

    def _shift(self, target: tuple[float, float], steps_left: int) -> None:
        pitch, yaw = self._angles
        self._angles = (
            pitch + (target[0] - pitch) / steps_left,
            yaw + (target[1] - yaw) / steps_left,
        )
        self._send(*self._angles)
        loop = asyncio.get_running_loop()
        if steps_left > 1:
            self._timer = loop.call_later(0.035, self._shift, target, steps_left - 1)
        elif target != (0.0, 0.0):
            self._timer = loop.call_later(random.uniform(0.35, 1.2), self._shift, (0.0, 0.0), 3)
        else:
            self._wait_at_center()
