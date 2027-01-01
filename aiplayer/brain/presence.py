"""State that carries over between dialogue and body decisions."""

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..motion.plan import ActionPlan


@dataclass(frozen=True)
class AttentionFocus:
    kind: str
    subject: str
    since: float
    partner: tuple[str, str] | None = None
    topic_turn: int | None = None

    def describe(self, now: float) -> str:
        label = {"listen": "在等对方接着说", "consider": "还想接着聊", "act": "正在做的事",
                 "review": "可以接着聊的话题"}[self.kind]
        return f"【此刻的打算】{label}：{self.subject}。已持续约 {max(0, round(now - self.since))} 秒。"


@dataclass
class PreparingSpeech:
    """A private, short-lived cue, separate from what has actually been said."""
    turn: int
    since: float
    text: str
    cue: "ActionPlan | None"
    autonomous: bool
    visitor: str = ""
    allow_body_cue: bool = False
    # Body planning may finish on either side of the first audible word.
    topic: str = ""
    exchange: AttentionFocus | None = None


class Presence:
    def __init__(self, now: float) -> None:
        self.preparing: PreparingSpeech | None = None
        self.focus: AttentionFocus | None = None
        self.activity: AttentionFocus | None = None
        self.speech_review: AttentionFocus | None = None
        self.quiet_since = now
        self.audio_active = False
        self.listening = False
        self._last_audio_end = float("-inf")
        self._audio_start = now
        self._gap = 0.0
        self._attempted: AttentionFocus | None = None
        self._retried: AttentionFocus | None = None

    def update(self, now: float, *, audio_active: bool, busy: bool, last_heard: float | None) -> None:
        if audio_active and not self.audio_active:
            self._audio_start = now
        if not audio_active and self.audio_active:
            self._gap = 0.6 * self._gap + 0.4 * min(6.0, now - self._audio_start)
            self._last_audio_end = now
        self.audio_active = audio_active
        if audio_active or busy:
            self.quiet_since = now
        # Keep the conversational intent, but let the posture relax when
        # the speaker pauses. A long-lived focus must not pin the body.
        last = max(self._last_audio_end, last_heard if last_heard is not None else self._last_audio_end)
        waiting = self.focus is not None and self.focus.kind == "listen"
        if waiting:
            last = max(last, self.focus.since)
        self.listening = audio_active or now - last < (self._reply_gap() if waiting else .65)

    def _reply_gap(self) -> float:
        return 1.25 + self._gap * .65

    def opportunity(self, now: float, limit: float) -> AttentionFocus | None:
        focus = self.focus if self.focus and self.focus.kind == "consider" else self.speech_review
        if limit <= 0 or self.audio_active or not focus or focus == self._attempted:
            return None
        pause = limit if focus.kind == "review" else min(limit, self._reply_gap())
        if now - max(focus.since, self.quiet_since) >= pause:
            self._attempted = focus
            return focus
        return None

    def review_after_quiet(self, subject: str, now: float, partner: tuple[str, str] | None = None) -> None:
        if ((self.focus and self.focus.kind in {"listen", "consider"})
                or (self.speech_review and self.speech_review.topic_turn)):
            # A new arrival should not displace an ongoing conversation.
            return
        self.speech_review = AttentionFocus("review", subject, now, partner)

    def conversation(self, partner: tuple[str, str] | None, now: float, *, answered: bool,
                     topic_turn: int | None = None, draft: PreparingSpeech | None = None) -> None:
        """Keep the wait while the same partner continues, until an answer is delivered."""
        if self.focus and partner and self.focus.partner and self.focus.partner != partner:
            self.focus = None
        elif (answered and self.focus and (self.focus.kind == "listen" or self.focus == self._retried)
              and (self.focus.partner is None or self.focus.partner == partner)):
            # A new answer supersedes an interrupted opening on the same topic.
            self.focus = None
        if self.focus and self.focus.kind in {"listen", "consider"}:
            if (topic_turn and self.focus.kind == "consider" and self.focus.partner == partner
                    and self.focus.topic_turn is None):
                self.focus = replace(self.focus, topic_turn=topic_turn)
            return
        self.speech_review = AttentionFocus("review", "接着刚才一起聊的事，想想还有没有想分享的细节",
                                            now, partner, topic_turn)
        if draft:
            draft.exchange = self.speech_review
            if draft.topic:
                self.offer_topic(draft.topic, now, self.speech_review)

    def offer_topic(self, subject: str, now: float, exchange: AttentionFocus | None = None,
                    draft: PreparingSpeech | None = None) -> bool:
        """Link a new thought to the delivered exchange, never to a discarded draft."""
        if draft:
            if draft.autonomous:
                return False
            # A pending answer may itself end a wait for the other speaker.
            # Leave the idea on the draft until that answer is committed.
            exchange = draft.exchange
            if exchange is None:
                draft.topic = draft.topic or subject
                return False
        if self.focus and self.focus.kind != "act":
            return False
        if exchange and not self.is_current(exchange):
            return False
        self.focus = AttentionFocus("consider", subject, now, exchange.partner if exchange else None,
                                    exchange.topic_turn if exchange else None)
        return True

    def update_focus(self, plan: "ActionPlan", now: float, *, may_start_topic: bool,
                     partner: tuple[str, str] | None, topic_turn: int | None) -> bool:
        """Apply a dialogue decision. A late caption must not restart a released pose."""
        if plan.focus == "clear":
            self.focus = None
            self.speech_review = None
            return True
        kind, _, subject = plan.focus.partition(":")
        if kind == "act" and plan.pose_release:
            return False
        current = self.focus
        if kind == "consider" and not may_start_topic:
            return False
        if kind in {"listen", "consider"}:
            self.speech_review = None
        owner = partner if kind != "act" else None
        if not owner and current and (current.kind, current.subject) == (kind, subject):
            return False
        if (not current or (current.kind, current.subject, current.partner) != (kind, subject, owner)
                or (kind == "consider" and topic_turn and current.topic_turn != topic_turn)):
            self.focus = AttentionFocus(kind, subject, now, owner, topic_turn)
            return True
        return False

    def start_activity(self, subject: str, now: float, *, take_focus: bool) -> bool:
        """Track the movement without displacing a conversation."""
        if self.activity is None or self.activity.subject != subject:
            self.activity = AttentionFocus("act", subject, now)
        if not take_focus or (self.focus and self.focus.kind != "act") or self.focus == self.activity:
            return False
        self.focus = self.activity
        return True

    def clear_activity(self) -> bool:
        self.activity = None
        if self.focus and self.focus.kind == "act":
            self.focus = None
            return True
        return False

    def intent_context(self, now: float, *, include_activity: bool = True) -> list[str]:
        focus = self.focus
        lines = [focus.describe(now)] if focus and (include_activity or focus.kind != "act") else []
        if include_activity and self.activity and self.activity != self.focus:
            lines.append(
                f"【身体活动意图】{self.activity.subject}。"
                "根据当前姿势和对话，决定是接着做、放下，还是继续听。"
            )
        if self.listening:
            lines.append("当前注意力偏向听对方；若没有新的转写，暂时无法确认声音的内容或来源。")
        return lines

    def player_left(self, name: str) -> None:
        for attr in ("focus", "speech_review"):
            focus = getattr(self, attr)
            if focus and focus.partner and focus.partner[0] != "console" and focus.partner[1] == name:
                setattr(self, attr, None)

    def is_current(self, focus: AttentionFocus) -> bool:
        return focus == (self.speech_review if focus.kind == "review" else self.focus)

    def defer(self, focus: AttentionFocus) -> None:
        if self._attempted == focus and self.is_current(focus):
            self._attempted = None

    def retry_after_quiet(self, focus: AttentionFocus, now: float) -> bool:
        """Give an undelivered idea at most one more quiet gap, without replaying speech."""
        if self._attempted != focus or not self.is_current(focus) or self._retried == focus:
            return False
        self._retried = focus
        self._attempted = None
        self.quiet_since = now
        return True

    def resolve(self, focus: AttentionFocus) -> None:
        if self._attempted != focus or not self.is_current(focus):
            return
        if focus.kind == "review":
            self.speech_review = None
        else:
            self.focus = None
            if self.speech_review and self.speech_review.since <= focus.since:
                self.speech_review = None
