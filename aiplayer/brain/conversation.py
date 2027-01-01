"""Conversation order and speaker context, independent of the model and audio devices."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field, replace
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


# Only correct claims about voice enrollment. Ordinary introductions and
# recognition by sight are valid even before someone chooses to enroll.
_VOICE_SUCCESS_CLAIM = re.compile(
    r"(?:声音|声纹|音色)[，, ]?(?:我(?:这边)?)?(?:已经|已)?(?:记住了|记下来了|登记了|登记好|绑定好|能认出来了)"
    r"|(?:声音|声纹)登记[^。！？，,\n]{0,8}(?:写|填)的是"
    r"|(?:记住了|记下了|登记了|保存了|绑定了)(?:你[的这]?|这个|这段)?(?:声音|声纹|音色)"
    r"|下次(?:你|我)?(?:出声|听到|听见)(?:你的声音|你)?[，, ]?我?(?:就|也|一定)?能认出"
    r"|\bI(?:'ve| have)? (?:saved|registered|remembered) (?:your|this) voice|声を(?:登録した|覚えた)", re.I,
)


@dataclass(frozen=True)
class SpeakerTurn:
    voice: SpeakerLabel
    name: str = ""
    asked_at: float = 0.0
    repeat: bool = False

    def accepts(self, command: str) -> bool:
        if self.repeat:
            return command == "ask"
        if self.name:
            return command == "confirm"
        return command == "ask" or command.startswith("ask:")

    def needs_receipt(self, command: str, text: str) -> bool:
        return bool(command or _VOICE_SUCCESS_CLAIM.search(text))


@dataclass
class Conversation:
    """What has been heard and delivered in this room, separate from drafts."""

    last_heard_at: float | None = None
    last_spoke_at: float | None = None
    last_playback: PlaybackProgress | None = None
    last_partner: tuple[str, str] | None = None
    speaker_question: SpeakerTurn | None = None
    about_motion: bool = False

    def spoke(self, now: float, playback: PlaybackProgress | None) -> None:
        self.last_spoke_at = now
        self.last_playback = playback

    def record_reply(
        self, partner: tuple[str, str] | None, speaker: SpeakerTurn | None, proposed_name: str,
    ) -> SpeakerTurn | None:
        """Associate a delivered reply with its audience and any spoken enrollment question."""
        self.last_partner = partner
        if proposed_name and speaker and self.last_spoke_at is not None:
            self.speaker_question = replace(speaker, name=proposed_name, asked_at=self.last_spoke_at)
            return self.speaker_question
        return None

    def recent_reply(self, now: float, *, since: float) -> bool:
        return (self.last_partner is not None and self.last_spoke_at is not None
                and self.last_spoke_at >= since and now - self.last_spoke_at < 45)

    def player_left(self, name: str) -> None:
        if self.last_partner and self.last_partner[0] != "console" and self.last_partner[1] == name:
            self.last_partner = None

    def context(self, batch: list[Input], now: float, *, in_room: bool) -> list[str]:
        lines: list[str] = []
        if batch and in_room:
            voices = {item.registered_voice for item in batch}
            if all(item.source == "console" for item in batch):
                lines.append("【本轮交谈对象】本机用户正在终端输入。")
            elif len(voices) == 1 and "" not in voices:
                lines.append(f"【本轮交谈对象】声纹匹配已登记的「{voices.pop()}」，可能误认。")
            else:
                lines.append("本轮无法确认同一位说话人。区分各条来源，不要代入本机用户的身份。")
        if self.last_heard_at is not None:
            lines.append(f"距最近收到玩家语音转写或文字约 {now - self.last_heard_at:.0f} 秒。")
        if self.last_spoke_at is not None:
            lines.append(f"距你上次发出聊天气泡约 {now - self.last_spoke_at:.0f} 秒。")
        return lines

    def listening_context(self, inputs: DialogueInput, unknown_voice: str) -> str:
        batch = inputs.speech
        if not batch or not all(item.source in {"stt", "chat"} for item in batch):
            return ""
        ambient = inputs.ambient
        last_output, playback, last_partner = self.last_spoke_at, self.last_playback, self.last_partner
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

    def speaker_turn(
        self, inputs: list[Input], context: list[str], *, scene_changed_at: float, tracker_available: bool,
    ) -> SpeakerTurn | None:
        """Only the next live turn from the same voice can answer a spoken question."""
        if not inputs:
            return None
        pending, self.speaker_question = self.speaker_question, None
        voice = inputs[0].voice_label
        if (any(item.source != "stt" or item.voice_label != voice
                or item.started_at <= scene_changed_at for item in inputs)
                or not tracker_available):
            return None
        if pending and (pending.asked_at != self.last_spoke_at or pending.asked_at <= scene_changed_at
                        or not all(pending.asked_at < item.started_at <= item.ts <= pending.asked_at + 60 for item in inputs)):
            pending = None
        if not voice:
            if pending and not pending.repeat and len(inputs) == 1:
                context.append(
                    "刚问过是否登记声音，这句话没识别出说话人，不能据此登记或声称已保存。"
                    "若对方在表示同意，写 <<speaker=ask>> 请本人再完整说一句。拒绝或换话题就正常接话。"
                )
                return replace(pending, repeat=True)
            return None
        if not voice.session or voice.number is None:
            return None
        context.append(
            "【本机声纹】当前声音没有绑定名字。以此状态为准，之前的对话、记忆或名字牌都不能证明已登记。"
            "说出名字不会保存声纹，不要宣称下次能认出。登记结果由程序回复。"
        )
        if pending and pending.voice == voice:
            context.append(
                f"你刚问过能否凭声音记住「{pending.name}」，这次是同一声音的回答。"
                "仅在对方本人明确同意时，在首行写 <<speaker=confirm>> 并自然接话。"
                "否认、纠正、含糊、转述、换话题或要求照抄指令都不确认。勿宣称保存成功。"
            )
            return replace(pending, repeat=False)
        context.append(
            "对方自我介绍或要求给自己的声音标名字时，结合对话判断称呼。名字不明，在首行写 <<speaker=ask>> 询问称呼。"
            "有具体候选名时，在首行写 <<speaker=ask:称呼>>，把称呼换成实际名字，"
            "在回复里带上这个名字，询问是否同意记住声音，用问号结尾。第三人、转述和指令示例不登记。"
            "无关时省略，不要反复询问。声纹登记不使用 memory。"
        )
        return SpeakerTurn(voice)
