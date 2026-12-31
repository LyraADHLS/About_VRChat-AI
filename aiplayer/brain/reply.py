"""Read a streamed reply and separate its control, caption and speech script.

All state is local to one generation attempt. This module never dispatches an
action, plays audio or commits the reply to memory.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from ..motion.plan import MAX_CONTROL_LINE_CHARS, ActionPlan, Guard, parse_control_line
from .motion_request import RELATIVE_STEP, WAVE, WAVE_VERB

if TYPE_CHECKING:
    from ..config import Chatbox
    from ..latency import TurnTrace


# 注意：不要把"……"算作句末。它是拖长音的开头，按它 flush 会推出半截气泡再立刻覆盖，
# 反而变成闪烁。
SENTENCE_ENDS = ("。", "！", "？", "!", "?", ".", "\n")
REPLY_SECTION_RE = re.compile(r"(?i)<<(speech|display)(?:=([a-zA-Z_-]+))?>>[ \t]*")
SPEECH_LANGUAGES = {"auto", "zh", "ja", "en"}
_BODY_ACTION_ACCEPTANCE = re.compile(
    rf"(?:^|[，,。！!\n])\s*(?:我(?:来|试试|这就)|(?:我(?:来|这就)?)?{WAVE_VERB}(?:一下)?给你看)(?:[，,。！!\s]|$)"
)
_BODY_RECEIPT_TEXT = {
    "partial": {
        "zh": "只发出了部分动作指令，没能把整套动作做完。",
        "ja": "動きの指示は一部しか送れなかったよ。",
        "en": "I could only send part of the movement.",
    },
    "sent": {
        "zh": "动作指令已经发出，我还没确认画面效果。",
        "ja": "動きの指示は出したよ。実際に動けたかはまだ確認できてない。",
        "en": "I sent the movement command. I haven't seen how it turned out yet.",
    },
    "blocked": {
        "zh": "这次动作指令没能发出去。",
        "ja": "今回は動きの指示を出せなかったよ。",
        "en": "I couldn't send the movement command this time.",
    },
    "unconfirmed": {
        "zh": "我这边还没确认刚才的动作效果。",
        "ja": "さっきの動きがどう見えたかはまだ確認できてない。",
        "en": "I haven't seen how that movement turned out yet.",
    },
}
_MOTION_NARRATION = re.compile(
    r"^(?:(?:那我|我|然后|接着|刚才|刚刚|刚|现在|已经|这就|先|再|又|稍微|把)\s*){0,8}"
    r"(?:(?:左|右|双|两)?(?:手臂|胳膊|手腕|手|肩膀|肩|腰|骨盆|膝盖|腿|脚|视线|头)(?:也|再|又|刚|先|往[左右前后])*)?"
    r"(?:活动(?:一下|一会儿)?|动(?:了|一下|一动|一会儿)|抬(?:起|手|头)|举(?:起|到|(?:左|右|双)?手)|放下|放回|收(?:完|回|了)|"
    rf"摆|晃|侧一侧|屈膝|弯腰|蹲下|起身|站(?:住|定)|{WAVE}|低头|转身|[左右]转|转回|"
    rf"{RELATIVE_STEP}|(?:往|向)?[前后左右]?(?:走|退|挪|迈))"
    r"[^吗呢你想看?？]{0,22}(?:给你看)?$"
)


@dataclass(frozen=True)
class ReplyParts:
    display: str
    speech: str | None = None  # At playback, None reads fresh text and "" keeps captions silent.
    speech_language: str = ""


def _control_prefix(text: str) -> tuple[ActionPlan | None, str] | None:
    """Wait only while the first nonblank line could still be a control."""
    line = text.lstrip()
    if not line or line == "<":
        return None
    if not line.startswith("<<"):
        return None, text
    control, closing, rest = line.partition(">>")
    if "\n" in control:
        return None, text
    if not closing:
        return (None, text) if len(line) > MAX_CONTROL_LINE_CHARS else None
    plan = parse_control_line(control + closing)
    if plan is None or not plan.declared:
        return None, text
    return plan, rest


def split_reply(text: str, *, require_display: bool = False) -> ReplyParts | None:
    """Keep all paragraphs in either order, including repeated section pairs."""
    matches = list(REPLY_SECTION_RE.finditer(text))
    if not matches:
        return None
    sections: dict[str, list[str]] = {"speech": [], "display": []}
    for index, match in enumerate(matches):
        name = match.group(1).lower()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        value = text[match.end() : end].strip()
        if value:
            sections[name].append(value)
    display = "\n".join(sections["display"])
    speech = "\n".join(sections["speech"])
    speech_language = _speech_marker_language(text)
    if not (display or speech and not require_display):
        return None
    return ReplyParts(
        display=display or speech,
        speech=speech,
        speech_language=speech_language,
    )


def _speech_marker_language(text: str) -> str:
    for match in REPLY_SECTION_RE.finditer(text):
        if match.group(1).lower() == "speech":
            language = (match.group(2) or "").lower()
            return language if language in SPEECH_LANGUAGES else ""
    return ""


def _without_motion_narration(text: str) -> str:
    parts = re.split(r"([，,。！？!?；;\n]+)", text)
    kept: list[tuple[str, str]] = []
    removed = False
    for index in range(0, len(parts), 2):
        clause = parts[index]
        punctuation = parts[index + 1] if index + 1 < len(parts) else ""
        if _MOTION_NARRATION.fullmatch(clause.strip()) and not any(mark in punctuation for mark in "?？"):
            removed = True
            if kept and kept[-1][1] in {"，", ","} and punctuation and punctuation[0] not in "，,":
                kept[-1] = (kept[-1][0], punctuation)
        else:
            kept.append((clause, punctuation))
    if not removed:
        return text
    return "".join(clause + punctuation for clause, punctuation in kept).strip().rstrip("，,")


def normalize_text(text: str) -> str:
    """比较两段文字是否同一句：忽略空白和标点。"""
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE)


def voice_units(text: str) -> int:
    """Count nonempty lines or sentences, including older single-line replies."""
    return sum(any(c.isalnum() for c in part)
               for part in re.split(r"[。！？!?\n]+|\.(?=\s|$)", text))


def promises_movement(body: str) -> bool:
    parts = split_reply(body)
    caption = parts.display if parts else body
    return bool(_BODY_ACTION_ACCEPTANCE.search(caption) or _without_motion_narration(caption) != caption)


@dataclass
class ReplyDraft:
    """Keep a possible control prefix private until it is unambiguous."""

    body: str = ""
    plan: ActionPlan | None = None
    silent: bool = False
    sent_len: int = 0
    action_declared: bool = False
    _reading_prefix: bool = True
    last_flush: float = field(default_factory=time.monotonic)

    def append(self, text: str) -> bool:
        """Return true exactly once, when the leading control (or its absence) is known."""
        self.body += text
        if not self._reading_prefix:
            return False
        prefix = _control_prefix(self.body)
        if prefix is None:
            return False
        self._reading_prefix = False
        self.plan, self.body = prefix
        if self.plan:
            self.action_declared = self.plan.action_none or bool(self.plan.focus) or self.plan.has_body_action()
        return True

    def recover_caption(self) -> bool:
        """Only a following speech marker proves that the caption was complete."""
        sections = list(REPLY_SECTION_RE.finditer(self.body))
        if self._reading_prefix or not sections or sections[-1][1].lower() != "speech":
            return False
        caption = split_reply(self.body[:sections[-1].start()], require_display=True)
        if not caption:
            return False
        self.body = caption.display
        return True

    def filter_parameters(self, trace: TurnTrace) -> None:
        filtered = Guard.strip_tool_parameters(self.body)
        if filtered == self.body:
            return
        trace.mark("tool_parameters_filtered")
        self.body = filtered
        if REPLY_SECTION_RE.search(filtered):
            # The old script could contain a spoken version of the parameters.
            parts = split_reply(filtered, require_display=True)
            self.body = parts.display if parts else ""

    def visible(self) -> str:
        if self._reading_prefix:
            return ""
        # Match the final caption's offsets even when a control's separator
        # arrives in the next chunk, or before an unfinished trailing control.
        return Guard.strip_control_lines(self.body, streaming=True).strip()

    def has_text(self) -> bool:
        return bool(REPLY_SECTION_RE.sub("", Guard.strip_control_lines(self.body)).strip())

    def trailing_action(self) -> ActionPlan | None:
        """Recover only a missing body control. Never execute embedded tools or edits."""
        if self.action_declared or not self.body.strip():
            return None
        tail = parse_control_line(self.body.rstrip().rsplit("\n", 1)[-1])
        if (tail is None or not tail.has_body_action() or tail.action_none or tail.lookup or tail.look
                or tail.silence or tail.memory or tail.voice != "unchanged" or tail.speaker):
            return None
        return tail

    def add_motion(self, intent: ActionPlan) -> None:
        """Keep the dialogue controls when the model put the motion after the caption."""
        current = self.plan
        if current is None:
            self.plan = intent
            return
        self.plan = replace(
            current,
            declared=True,
            action_none=intent.action_none,
            continue_activity=intent.continue_activity or current.continue_activity,
            idle=intent.idle or current.idle,
            balance=intent.balance or current.balance,
            contact=intent.contact or current.contact,
            palms=intent.palms or current.palms,
            gesture=intent.gesture,
            move=intent.move,
            activity=intent.activity or current.activity,
            head=intent.head,
            gaze=intent.gaze or current.gaze,
            neck=intent.neck or current.neck,
            view_path=intent.view_path or current.view_path,
            motion_path=intent.motion_path or current.motion_path,
            torso=intent.torso,
            hand_side=intent.hand_side,
            hand_pose=intent.hand_pose,
            arm_side=intent.arm_side,
            arm_pose=intent.arm_pose,
            arm_paths=intent.arm_paths or current.arm_paths,
            body_paths=current.body_paths | intent.body_paths,
            pose_path=intent.pose_path or current.pose_path,
            pose_release=intent.pose_release if intent.pose_path else current.pose_release,
            power=intent.power,
            ms=intent.ms,
            move_cm=intent.move_cm,
            head_power=intent.head_power,
            head_ms=intent.head_ms,
            head_degrees=intent.head_degrees,
            torso_power=intent.torso_power,
            torso_ms=intent.torso_ms,
            hand_ms=intent.hand_ms,
            arm_ms=intent.arm_ms,
            blocked=current.blocked | intent.blocked,
        )

    def flush_due(self, fresh: str, cfg: Chatbox) -> bool:
        if not fresh.strip():
            return False
        if fresh.rstrip().endswith(SENTENCE_ENDS):
            return True
        elapsed_ms = (time.monotonic() - self.last_flush) * 1000
        return len(fresh) >= cfg.flush_min_chars and elapsed_ms >= cfg.flush_min_interval_ms

    def can_stream(self, visible: str, *, describing_movement: bool, moving: bool) -> bool:
        if not self.action_declared or REPLY_SECTION_RE.search(visible):
            return False
        if describing_movement:
            return True
        return (visible[self.sent_len:].rstrip().endswith(SENTENCE_ENDS)
                and (not moving or _without_motion_narration(visible) == visible))


def final_reply(
    body: str, trace: TurnTrace, *, receipt: str, suppress_narration: bool,
    display_language: str, speech_language: str, previous: str,
    speech_requested: bool, opportunity: bool,
) -> ReplyParts | None:
    """Choose one caption and its matching draft before any voice request."""
    body = Guard.strip_control_lines(body).strip()
    reply = split_reply(body) or ReplyParts(REPLY_SECTION_RE.sub("", body))
    # Validate the two sections independently before a translation request,
    # speech synthesis or a memory write sees either one.
    if Guard.has_control_payload(reply.display):
        trace.mark("tool_parameters_filtered")
        return None
    if reply.speech and Guard.has_control_payload(reply.speech):
        trace.mark("tool_parameters_filtered")
        reply = ReplyParts(reply.display)
    intended = speech_requested or (opportunity and reply.speech)
    if receipt or suppress_narration:
        caption = _without_motion_narration(reply.display)
        if caption != reply.display:
            trace.mark("motion_narration_suppressed")
            # The old draft could still narrate the removed motion.
            reply = ReplyParts(caption)
            if not caption and not receipt:
                return None
    if receipt and (receipt in {"blocked", "partial"} or not reply.display.strip()):
        wording = _BODY_RECEIPT_TEXT[receipt]
        caption = wording.get(display_language, wording["zh"])
        reply = ReplyParts(caption, wording.get(speech_language, caption), speech_language)
    if previous and reply.display.strip() and normalize_text(reply.display) == normalize_text(previous):
        trace.mark("idle_repeat_suppressed")
        return None
    if reply.display.strip() and not intended:
        trace.mark("motion_narration_suppressed")
        return None
    return reply
