"""Timed VRChat gestures and discrete hand/arm presets.

A slot owns its parameter until the reset actually runs. Reading a status message
cannot end a pose. Replacing a slot cannot reset the new pose from the old timer.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from .profile import Avatar

if TYPE_CHECKING:
    from ..osc import VRChatOSC

DEFAULT_GESTURE_MS = 700
DEFAULT_POSE_MS = 700


@dataclass(frozen=True)
class _Pulse:
    param: str
    reset: int | bool
    label: str
    until: float
    task: asyncio.Task[None]


class AvatarPresets:
    """One gesture slot and independent left/right hand and arm slots."""

    def __init__(self, avatar: Avatar, osc: VRChatOSC, log: Callable[[str], None]) -> None:
        self._avatar = avatar
        self._osc = osc
        self._log = log
        self._slots: dict[str, _Pulse] = {}
        self._params = {
            "hand": {"left": avatar.left_hand_pose_param, "right": avatar.right_hand_pose_param},
            "arm": {"left": avatar.left_arm_pose_param, "right": avatar.right_arm_pose_param},
        }
        self._defaults = {
            "hand": avatar.hand_pose_values.get(avatar.default_hand_pose, 0),
            "arm": avatar.arm_pose_values.get(avatar.default_arm_pose, 0),
        }

    @property
    def active(self) -> bool:
        return bool(self._slots)

    @property
    def gesturing(self) -> bool:
        return "gesture" in self._slots

    @property
    def horizon(self) -> float:
        return max((slot.until for slot in self._slots.values()), default=0.)

    def occupied(self) -> set[str]:
        return {side if kind == "arm" else side + "_fingers"
                for kind, _, side in (key.partition(":") for key in self._slots) if side}

    def gesture(self, name: str) -> tuple[bool, str]:
        param = self._avatar.gesture_params.get(name)
        if not param:
            return False, "missing_gesture_parameter"
        value = self._avatar.gesture_values.get(name, True)
        reset = False if isinstance(value, bool) else 0
        self._start("gesture", param, value, reset, name, DEFAULT_GESTURE_MS / 1000)
        return True, ""

    def pose(self, kind: str, side: str, name: str, ms: int) -> tuple[bool, str]:
        values = self._avatar.hand_pose_values if kind == "hand" else self._avatar.arm_pose_values
        if name not in values:
            self._log(f"[action] unknown {kind} pose: {name}")
            return False, f"unknown_{kind}_pose"
        sides = ("left", "right") if side == "both" else (side,)
        params = self._params[kind]
        missing = [limb for limb in sides if not params.get(limb)]
        if missing:
            self._log(f"[action] {kind} profile has no parameter for " + ",".join(missing))
            return False, f"missing_{kind}_parameter"
        seconds = max(100, ms or DEFAULT_POSE_MS) / 1000
        for limb in sides:
            self._start(f"{kind}:{limb}", params[limb], values[name], self._defaults[kind], name, seconds)
        return True, ""

    def _start(
        self, key: str, param: str, value: int | bool, reset: int | bool, label: str, seconds: float,
    ) -> None:
        old = self._slots.get(key)
        if old:
            old.task.cancel()
            if old.param != param:
                self._osc.set_param(old.param, old.reset)
        task = asyncio.create_task(self._pulse(key, param, value, seconds))
        self._slots[key] = _Pulse(param, reset, label, time.monotonic() + seconds, task)

    async def _pulse(self, key: str, param: str, value: int | bool, seconds: float) -> None:
        try:
            self._osc.set_param(param, value)
            await asyncio.sleep(seconds)
            slot = self._slots.get(key)
            if slot and slot.task is asyncio.current_task():
                self._osc.set_param(param, slot.reset)
        finally:
            slot = self._slots.get(key)
            if slot and slot.task is asyncio.current_task():
                del self._slots[key]

    def clear(self, *, restore: bool) -> None:
        """Forget slots on avatar change. Restore defaults only on the same avatar."""
        gesture = self._slots.get("gesture")
        for slot in self._slots.values():
            slot.task.cancel()
        self._slots.clear()
        if restore:
            if gesture:
                self._osc.set_param(gesture.param, gesture.reset)
            for kind, params in self._params.items():
                for param in params.values():
                    if param:
                        self._osc.set_param(param, self._defaults[kind])

    def describe(self, now: float) -> list[str]:
        lines = []
        for key in sorted(self._slots, key=lambda k: (k != "gesture", k)):
            slot = self._slots[key]
            ms = max(0, int((slot.until - now) * 1000))
            if key == "gesture":
                lines.append(f"手势：{slot.label}，约 {ms}ms 后结束")
            else:
                kind, _, side = key.partition(":")
                label = "手型" if kind == "hand" else "手臂"
                lines.append(f"{label}：{side} {slot.label}，约 {ms}ms 后恢复默认")
        return lines
