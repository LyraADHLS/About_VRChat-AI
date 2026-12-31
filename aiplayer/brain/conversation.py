"""Conversation order and speaker context, independent of the model and audio devices."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .motion_request import BODY_RESULT_QUESTION, MotionRequest

if TYPE_CHECKING:
    from ..speech.speakers import SpeakerLabel
    from ..speech.tts import PlaybackProgress
    from ..speech.voice_activity import SpeechTiming
    from .presence import AttentionFocus


_BODY_REPORT_REQUEST = re.compile(
    r"(?:刚才|刚刚|这轮|上次).{0,12}(?:在干嘛|做了什么|怎么动|动了哪|动了吗|做了哪些动作)"
    r"|你(?:现在|刚才)?(?:在做什么|在干嘛|是怎么动的)"
    r"|(?:说说|解释|描述|汇报).{0,12}(?:姿势|动作|轨迹|怎么动|怎么走)"
    r"|(?:动作|运动)轨迹(?:是|怎么|是什么)"
)
_BODY_REPLY_AFTER = re.compile(
    r"(?:做完|试完|动作(?:结束|完成|以后|后)).{0,16}(?:回应我|回复我|告诉我|说一声|再说)"
    r"|(?:回应我|回复我|告诉我|说一声).{0,16}(?:做完|试完|动作(?:结束|完成|以后|后))"
)


@dataclass
class Input:
    text: str
    speaker: str
    ts: float = field(default_factory=time.monotonic)
    source: str = "console"
    addressed: bool = False
    completed: asyncio.Event | None = None
    view_generation: int | None = None
    arm_continuation: tuple[str, float] | None = None
    speech_focus: AttentionFocus | None = None
    pose_continuation: float | None = None
    quiet_body_review: bool = False
    voice_label: SpeakerLabel | None = None
    photo_id: int | None = None
    photo_save: asyncio.Task[str] | None = None
    speech_timing: SpeechTiming | None = None

    @property
    def started_at(self) -> float:
        """Use the speech onset for conversational order. ts stays the delivery time."""
        return self.speech_timing.started if self.speech_timing else self.ts

    @property
    def photo_operation(self) -> bool:
        return self.photo_id is not None or self.photo_save is not None

    @property
    def registered_voice(self) -> str:
        voice = self.voice_label
        if self.source == "stt" and voice and voice.registered and voice.number is None and not voice.session:
            return voice.name.strip()
        return ""

    @property
    def continues_motion(self) -> bool:
        return (self.view_generation is not None or self.pose_continuation is not None
                or self.arm_continuation is not None)

    def request_text(self, address: re.Pattern[str] | None) -> str:
        """Remove a vocative for intent checks only. Keep the transcript intact."""
        if self.photo_operation:
            # A pose mentioned in a photo question is not a live motion request.
            return ""
        text = self.text.strip()
        if address and (match := address.match(text)):
            return text[match.end():].lstrip(" \t,，、:：。!?！？")
        return text


def conversation_partner(batch: list[Input]) -> tuple[str, str] | None:
    """Conversation hint only. Never grants identity or authorizes a write."""
    partners = {(item.source, item.speaker) for item in batch}
    return next(iter(partners)) if len(partners) == 1 else None


@dataclass(frozen=True)
class DialogueInput:
    """Interpret spoken requests once, keeping body feedback out of the transcript."""

    batch: list[Input]
    speech: list[Input]
    opportunity: AttentionFocus | None
    requests: list[str]
    motion: MotionRequest
    asking_about_result: bool
    reply_after_motion: bool
    describing_movement: bool

    @classmethod
    def parse(
        cls, batch: list[Input], opportunity: AttentionFocus | None, address: re.Pattern[str] | None,
    ) -> DialogueInput:
        speech = [item for item in batch if item.source != "motion"]
        requests = [item.request_text(address) for item in speech]
        asking = len(requests) == 1 and bool(BODY_RESULT_QUESTION.fullmatch(requests[0].strip()))
        after = any(item.addressed and (
            _BODY_REPLY_AFTER.search(item.text)
            or (len(speech) > 1 and BODY_RESULT_QUESTION.fullmatch(item.text.strip()))
        ) for item in speech)
        describing = asking or any(_BODY_REPORT_REQUEST.search(item.text) for item in speech)
        return cls(batch, speech, opportunity, requests, MotionRequest.parse(requests), asking, after, describing)

    @property
    def single_request(self) -> str:
        return self.requests[0] if len(self.requests) == 1 else ""

    @property
    def partner(self) -> tuple[str, str] | None:
        return self.opportunity.partner if self.opportunity else conversation_partner(self.speech)

    @property
    def text(self) -> str:
        return "\n".join(f"{item.speaker}：{item.text}" for item in self.speech)

    @property
    def ambient(self) -> bool:
        return bool(self.speech) and all(
            item.source in {"stt", "chat"} and not item.addressed for item in self.speech
        )

    @property
    def has_feedback(self) -> bool:
        return len(self.batch) != len(self.speech)

    @property
    def about_motion(self) -> bool:
        return bool(self.motion) or self.describing_movement or self.reply_after_motion

    @property
    def console(self) -> Input | None:
        if len(self.speech) == 1 and self.speech[0].source == "console":
            return self.speech[0]
        return None

    @property
    def photo_save(self) -> asyncio.Task[str] | None:
        return self.speech[0].photo_save if len(self.speech) == 1 else None


def _playback_position(playback: PlaybackProgress, when: float) -> str:
    """Report completed audio boundaries only. Captions and speech can be in different languages."""
    if playback.started is None or when < playback.started or (playback.ended is not None and when >= playback.ended):
        return ""
    if playback.first_ended is not None and when >= playback.first_ended:
        if playback.tail_started is None or when < playback.tail_started:
            return "你只播完了首段，后半段尚未开始"
        return "你已播完首段，后半段正在播"
    return f"你上句刚播放了约 {when - playback.started:.1f} 秒"


def listening_context(
    batch: list[Input], *, ambient: bool, unknown_voice: str,
    last_partner: tuple[str, str] | None, last_output: float | None,
    playback: PlaybackProgress | None,
) -> str:
    note = "【听觉处境】无需有人先叫名字。" if ambient else ""
    if len(batch) > 1:
        note += "把连续发言放在一起理解，补充和改口合起来答，保留不同说话人的区别。"
    if last_output is not None:
        onset = playback.started if playback and playback.started is not None else last_output
        early = [str(i) for i, item in enumerate(batch, 1) if item.started_at < onset]
        if early:
            which = "本轮发言都" if len(early) == len(batch) else "本轮第" + "、".join(early) + "条"
            note += f"{which}在你上次开口前就已开始。别把这些话当成对上句的反应。"
        if playback:
            positions = []
            for i, item in enumerate(batch, 1):
                if item.speech_timing and (position := _playback_position(playback, item.started_at)):
                    positions.append(f"第{i}条开始时{position}")
            if positions:
                note += "。".join(positions) + "。别假定对方听完了整句，单纯附和可以不接话。"
    if not ambient:
        return note
    source = conversation_partner(batch)
    if (source and last_partner and source[0] == last_partner[0] and last_output is not None
            and abs(batch[-1].started_at - last_output) <= 30):
        unknown = unknown_voice if source[0] == "stt" else "某人"
        if unknown in (source[1], last_partner[1]):
            return note + "刚才还在交谈，有一方的说话人未确认。内容接得上就顺着聊，别猜身份。"
        if source == last_partner:
            return note + "刚才你回应过同一来源。把这句放回你们的交流里理解，除非对方明显在和别人说话。"
    return note + "现场的声音可能在和你聊，也可能是旁人的交谈。结合上下文判断，无关时用 <<silence>>。"
