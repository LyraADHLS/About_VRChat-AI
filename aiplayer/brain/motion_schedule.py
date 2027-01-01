"""Schedule body decisions around player requests and live avatar transitions."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from .conversation import Input
from .motion_request import BODY_RESULT_QUESTION, STOP_MOTION, MotionRequest

if TYPE_CHECKING:
    from ..motion.controller import Dispatcher
    from ..motion.plan import ActionPlan
    from .conversation import DialogueInput


_MAX_REVIEWS = 3


class MotionSchedule:
    """One pending review. A live handoff can continue while dialogue is thinking."""

    def __init__(self, dispatcher: Dispatcher) -> None:
        self.dispatcher = dispatcher
        self.revision = 0
        self._context_at = 0.0
        self.waiting_for: Input | None = None
        self.last_heard: Input | None = None
        self.reserved_until = 0.0
        self.feedback: Input | None = None
        self.reviews_left = _MAX_REVIEWS
        self.last_review_at = time.monotonic()
        self.rest_count = 0
        self._planning = False
        self._last_feedback = ""
        self._wake = asyncio.Event()

    def change_scene(self, now: float, *, new_room: bool) -> None:
        # Keep the event the running loop is waiting on. An avatar change
        # invalidates the old pose but preserves the current conversation.
        self.revision += 1
        self._context_at = now
        self.reserved_until = 0.0
        self.feedback = None
        if new_room:
            self.waiting_for = self.last_heard = None

    def player_left(self, name: str) -> None:
        if self.last_heard and self.last_heard.source != "console" and self.last_heard.speaker == name:
            self.last_heard = None

    def hear(self, item: Input, text: str, *, independent: bool) -> None:
        request = MotionRequest.parse([text])
        # Even without a background model, a new instruction can supersede
        # a gesture waiting for speech playback.
        if request:
            self.waiting_for = item
            if STOP_MOTION.fullmatch(text.rstrip("。.!！")):
                self.revision += 1
                self.dispatcher.cancel_pose_continuation()
        if independent:
            self.last_heard = None if request or BODY_RESULT_QUESTION.fullmatch(text) else item
            self._restart_reviews()

    def reserve(self, inputs: DialogueInput) -> None:
        # A request may become clear only after merging utterances. Never
        # replace a newer request that arrived while this turn was opening.
        if inputs.motion.specific and self.waiting_for is None:
            self.waiting_for = inputs.speech[-1]

    def release(self, batch: list[Input]) -> None:
        if self.waiting_for is not None and any(item is self.waiting_for for item in batch):
            self.waiting_for = None
            self._wake.set()

    def superseded(self, revision: int, feedback: Input) -> bool:
        return revision != self.revision or (self.waiting_for is not None and not feedback.continues_motion)

    def on_dispatch(
        self, plan: ActionPlan, dispatched: tuple[str, ...], *, started_at: float, requested: bool,
    ) -> bool:
        """Return whether the accepted channels take control from an earlier plan."""
        if plan.idle == "still" or {"move", "view", "motion_path", "view_path"}.intersection(dispatched):
            self._context_at = time.monotonic()
        if not plan.takes_body_control(dispatched):
            return False
        self.revision += 1
        if requested:
            self.dispatcher.cancel_pose_continuation()
            if self.feedback and not self.feedback.continues_motion:
                self.feedback = None
        if requested or self.dispatcher.tracking_turn:
            self.reserved_until = self.dispatcher.motion_horizon()
        if self.last_heard and self.last_heard.ts <= started_at:
            self.last_heard = None
        self._wake.set()
        return True

    def _restart_reviews(self) -> None:
        self.reviews_left = _MAX_REVIEWS
        self._last_feedback = ""
        self._wake.set()

    def request(self, reason: str, *, quiet: bool = False) -> None:
        if not quiet:
            self.rest_count = 0
        self.feedback = Input(reason, "", source="motion", quiet_body_review=quiet)
        self._restart_reviews()

    def review_if_idle(self, now: float, review_seconds: float) -> None:
        if (not self.dispatcher.autonomous_motion_enabled or self._planning or self.waiting_for is not None
                or self.feedback is not None or self.dispatcher.finite_motion_active):
            return
        base = max(10.0, 2 * review_seconds)
        interval = min(max(30.0, base), base * (2 ** self.rest_count))
        if now - max(self.last_review_at, self.reserved_until) >= interval:
            self.request(
                "身体歇了一段时间。可以继续休息，也可以接着做一件想做的原地活动。"
                "如果在听人讲话，按现场节奏决定幅度和时机。",
                quiet=True,
            )

    def signal(self, item: Input) -> None:
        if not self.reviews_left or (item.pose_continuation is None and item.text == self._last_feedback):
            return
        pending = self.feedback
        if pending and (
            (pending.view_generation is not None and self.dispatcher.can_continue_view(pending.view_generation))
            or (pending.pose_continuation is not None and self.dispatcher.can_continue_pose(pending.pose_continuation))
        ):
            return
        self.feedback = item
        self._wake.set()

    def recover_pose(self) -> None:
        # A failed handoff gets one fresh review, never a repeated handoff.
        if self.dispatcher.autonomous_motion_enabled and self.feedback is None:
            self.reviews_left = max(1, self.reviews_left)
            self.signal(Input(
                "上一段姿势正在自然收尾或已经收尾。按当前身体状态决定接下来做什么，也可以休息。",
                "", source="motion",
            ))

    def current(self, item: Input) -> bool:
        return (
            item.ts >= self._context_at
            and (item.view_generation is None or self.dispatcher.can_continue_view(item.view_generation))
            and (item.arm_continuation is None or self.dispatcher.can_continue_arm(*item.arm_continuation))
            and (item.pose_continuation is None or self.dispatcher.can_continue_pose(item.pose_continuation))
        )

    async def run(self, review_seconds: float, plan: Callable[[Input], Awaitable[bool | None]]) -> None:
        minimum = max(1.0, review_seconds)
        next_review = 0.0
        if self.feedback is None:
            self.request(
                "刚开始自由活动。可以决定自己想做的事，从当前身体状态自然接上。"
                "也可以选择安静待一会儿。", quiet=self.last_heard is None,
            )
        while True:
            self._wake.clear()
            feedback = self.feedback
            if (not self.dispatcher.autonomous_motion_enabled or feedback is None or not self.reviews_left
                    or (self.waiting_for is not None and not feedback.continues_motion)):
                await self._wake.wait()
                continue
            if feedback.view_generation is not None or feedback.pose_continuation is not None:
                due = 0.0  # Useful only while the current segment is still playing.
            elif feedback.arm_continuation is not None:
                due = next_review
            else:
                due = max(next_review, self.reserved_until)
            delay = due - time.monotonic()
            if delay > 0:
                try:
                    await asyncio.wait_for(self._wake.wait(), delay)
                except TimeoutError:
                    pass
                continue
            self.feedback = None
            if not self.current(feedback):
                continue
            self.reviews_left -= 1
            self._last_feedback = feedback.text
            next_review = time.monotonic() + minimum
            revision = self.revision
            self._planning = True
            try:
                moved = await plan(feedback)
            finally:
                self._planning = False
                self.last_review_at = time.monotonic()
            if moved:
                self.rest_count = 0
            elif moved is False and revision == self.revision and self.feedback is None:
                self.rest_count = min(4, self.rest_count + 1)
