"""Compose dialogue messages and translate the model's tool protocol.

The caller supplies the current memory and available tools at each request.
Only the runtime can actually capture a frame or perform a lookup.
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from ..memory.recall import Memory
from ..motion.plan import ActionPlan, Guard
from .llm import ChatClient, LLMError, OutputTruncated, ToolCallRequest
from .motion_request import SINGLE_YAW_REQUEST
from .prompt import build_messages
from .reply import ReplyParts, normalize_text, split_reply, voice_units

if TYPE_CHECKING:
    from ..latency import TurnTrace
    from ..memory.photos import PhotoAlbum
    from ..memory.store import Photo
    from ..motion.profile import Avatar
    from .conversation import DialogueInput


LOOK_SCENE_TOOL = {
    "type": "function",
    "function": {
        "name": "look_scene",
        "description": (
            "Capture the AI client’s current VRChat window and return its pixels "
            "to the next model generation. Use this when the user invites "
            "the AI to look, observe the scene, view the scenery, look again, "
            "or when the answer depends on something visible in the scene. "
            "Speech, corrections, conversational timing and personal opinions need no screenshot. "
            "A relative move or turn that is already specified does not require a screenshot."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
}
RECALL_AVATAR_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_avatar",
        "description": ("Recall your own saved portrait for the active Avatar when asked about your appearance. "
                        "This is a past photo, not a live view or a picture of the other player."),
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}
RECALL_PHOTO_TOOL = {
    "type": "function",
    "function": {
        "name": "recall_photo",
        "description": (
            "在已获授权的对话里回看以前保存的一张照片。已有记忆能回答时直接聊天。"
            "想核实旧照细节时用照片编号或地点、景物等线索检索。不要用它观察现在。"
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "照片编号或关键线索。继续看刚才谈的照片时留空。"}},
            "additionalProperties": False,
        },
    },
}
MEMORY_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_memory",
        "description": (
            "Search active facts by name, fact ID, or keywords, with related "
            "episode summaries and original context. Use the user's actual "
            "keyword to identify the target of a requested fact edit."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "A compact set of topic, person, place, or time keywords."
                    ),
                },
                "reason": {
                    "type": "string",
                    "description": "Why this past experience is needed now.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

ROOM_MEMORY_SEARCH_TOOL = {
    **MEMORY_SEARCH_TOOL,
    "function": {
        **MEMORY_SEARCH_TOOL["function"],
        "description": "Recall a shared experience by person, place or topic. No private records or IDs.",
    },
}


def parse_tool_request(event: ToolCallRequest) -> ActionPlan | None:
    memory = next((call for call in event.calls if call.name in {"search_memory", "recall_photo"}), None)
    if memory:
        try:
            arguments = json.loads(memory.arguments or "{}")
        except json.JSONDecodeError:
            arguments = None
        query = arguments.get("query") if isinstance(arguments, dict) else None
        if memory.name == "recall_photo":
            if isinstance(arguments, dict) and (not arguments or
                    (arguments.keys() == {"query"} and isinstance(query, str))):
                return ActionPlan(look="photo", query=(query or "").strip())
        elif isinstance(query, str) and query.strip():
            return ActionPlan(lookup="memory", query=query.strip())
    if any(call.name == "recall_avatar" for call in event.calls):
        return ActionPlan(look="avatar")
    if any(call.name == "look_scene" for call in event.calls):
        return ActionPlan(look="scene")
    return None


@dataclass(frozen=True)
class SceneObservation:
    text: str = ""
    image: bytes | None = None
    capture_id: str = ""
    capture_at: str = ""
    photo: Photo | None = None
    association: int | None = None

    def attach(self, messages: list[dict[str, Any]], detail: str) -> list[dict[str, Any]]:
        """Attach pixels to the current user turn for direct multimodal reasoning."""
        if not messages or self.image is None:
            return messages
        if messages[-1].get("role") != "user":
            # An autonomous observation adds camera input after the runtime state.
            messages.append({"role": "user", "content": ""})
        current = messages[-1]
        text = str(current.get("content") or "")
        encoded = base64.b64encode(self.image).decode("ascii")
        if self.photo:
            notice = self.photo.notice
        else:
            captured_at = self.capture_at or time.strftime("%Y-%m-%d %H:%M:%S")
            notice = (
                "[附件是 AI 当前 VRChat 视角的最新截图，"
                f"capture_id={self.capture_id or 'unknown'}，捕获时间 {captured_at}。"
                "它唯一代表当前画面。"
                "此前对话里关于人物、颜色、动作或场景的描述都只是"
                "历史记录，可能已经过期；如与本图冲突，一律以本图"
                "为准。请重新观察图片，不要复用旧视觉结论，"
                "也不要假装看见图片里没有出现的内容。]"
            )
        messages[-1] = {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": text + "\n\n" + notice,
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64," + encoded,
                        "detail": detail.strip() or "original",
                    },
                },
            ],
        }
        return messages


def speech_guidance(inputs: DialogueInput, unknown_voice: str) -> list[str]:
    """Keep source and turn-taking guidance separate from the player's own words."""
    batch, opportunity = inputs.speech, inputs.opportunity
    notes = []
    if not batch:
        if opportunity and opportunity.kind == "review":
            notes.append(
                f"现场有了说话的空档。{opportunity.subject}。"
                "想分享就用 <<say=on>>，先说最想说的一小句，留给对方接话。"
                "有具体想法但想再等一个空档，可以写 <<silence focus=consider:想法>>。"
                "刚问过的问题留给对方答，没新鲜话就安静陪着。"
            )
        elif opportunity:
            notes.append(
                f"现场出现了开口的空档。你先前想聊「{opportunity.subject}」。"
                "现在还合适就用 <<say=on>> 简短起头，话题已过就安静。"
            )
        else:
            notes.append("现场暂时没有新的发言记录。你可以继续手头的事或静静待一会儿。")
        if opportunity and opportunity.partner and opportunity.partner[0] != "console":
            partner = opportunity.partner[1]
            if partner not in (unknown_voice, "某人"):
                notes.append(f"这次接话对应的来源标签为「{partner}」。不要念出声音编号，注意对方是否还在。")
        if opportunity and opportunity.topic_turn:
            notes.append(
                "从标记的那次交流往下想。可以接一个没说完的细节，讲自己的联想，或提议一起做件事。"
                "留意后来有没有改口。刚问过的问题、做过的动作都不要重来，没新想法就安静。"
            )
        notes.append("这次没有新的玩家发言。已说过的话无需再复述。")
    elif any(item.source == "stt" for item in batch):
        notes.append(
            f"游戏音频可能来自玩家、视频或其他播放源。「{unknown_voice}」表示说话人未识别。"
            "转写可能有同音错字、停顿和重复。结合前后文听意思。对方纠正时，放下你刚才的猜测，"
            "以对方重新说明的内容为准。关键处仍有歧义，先问清楚再行动。"
            "声音编号和会话编号仅用于区分来源，回复时省略这些编号。"
            "姓名表示音色与已确认的称呼匹配，仍可能来自录音。"
            "现场玩家各有自己的称呼，不能把记忆中的用户身份套给所有人，也不要用玩家的自我介绍改写用户资料。"
        )
    return notes


def motion_guidance(inputs: DialogueInput, avatar: Avatar) -> list[str]:
    """A report about a previous gesture is distinct from a new action request."""
    request = inputs.motion
    notes = []
    if inputs.asking_about_result:
        notes.append("玩家正在核对上一段动作的结果。只根据实测、玩家观察或派发记录回答，等待新的指令再行动。")
    elif inputs.reply_after_motion:
        notes.append(
            "玩家要求动作结束后再说话。控制行写动作决定，想对玩家说的原话放进正常的回复稿。"
            "程序会等动作收尾后再播。"
        )
    if (SINGLE_YAW_REQUEST.fullmatch(inputs.single_request) and avatar.angular_y_scale
            and not avatar.head_horizontal_param):
        notes.append("如果决定响应这次转身，保留请求的角度，写 head=方向:度数deg。方向用 left 或 right。")
    elif request:
        notes.append(
            "这句话可能在邀请你做动作。先判断是不是对你说的。决定做时在首行写出真实可用的动作，"
            "再自然接话。只改活动模式不会完成具体动作。动作请求无需先截图，截图也不能代替控制行。"
        )
        if request.specific:
            notes.append(
                "若照做，需要覆盖 " + request.hint(avatar) +
                "。斜线表示可选，加号表示都要用，箭头表示不同阶段。"
                "注视和表情不能替代指定部位。派发不代表实际到位。"
            )
    return notes


@dataclass
class DialoguePrompt:
    """Keep lookups and captures across retries, rebuilding the live history each time."""

    system: str
    scene: str
    state: str
    brief_motion: bool
    allow_photos: bool
    has_photo_hints: bool
    observation: SceneObservation | None = None
    lookup_result: str | None = None
    retried_visual_decision: bool = False

    def messages(
        self, memory: Memory, user_text: str, *, photos: PhotoAlbum, detail: str,
        topic_turn: int | None, pending_reply: tuple[str, str] | None, previous_sent: bool,
    ) -> list:
        state, view, observation = self.state, self.scene, self.observation
        if pending_reply:
            state += (
                "\n\n同一来源在你开口前继续说了话。上一条标注为未播的草稿只供你参考，对方没听到。"
                "如果是改口或补充，原稿已经不合适，在首行加 say=revise，按最新意思一次答完整。"
                "如果是独立的问题，正常接着回答，原稿会保留。请勿提及内部草稿。"
            )
        elif previous_sent:
            state += "\n\n上一句已经发出。本轮发言在你开口前就已收到，别把它当成对上句的反应。"
        if observation and observation.association is not None:
            state += "\n" + photos.association_hint(observation.association)
        if observation and observation.text:
            if observation.photo:
                state += "\n" + observation.text
            else:
                view = (self.scene + "\n\n" + observation.text).strip()
        messages = build_messages(
            self.system, memory, view, user_text, runtime_state=state,
            lookup_result=self.lookup_result or "", lookup_used=self.lookup_result is not None,
            topic_turn=topic_turn,
            pending_reply=pending_reply,
        )
        return observation.attach(messages, detail) if observation else messages

    def tools(self, memory: Memory, *, vision: bool, portrait: bool, allow_lookup: bool) -> list:
        tools = []
        if vision and self.observation is None:
            tools.append(LOOK_SCENE_TOOL)
            if portrait:
                tools.append(RECALL_AVATAR_TOOL)
            if self.allow_photos:
                tools.append(RECALL_PHOTO_TOOL)
        if allow_lookup and self.lookup_result is None and memory.available:
            tools.append(ROOM_MEMORY_SEARCH_TOOL if memory.in_room else MEMORY_SEARCH_TOOL)
        return tools


async def stream_reply(llm: ChatClient, messages: list, model: str, tools: list):
    if tools and hasattr(llm, "stream_with_tools"):
        stream = llm.stream_with_tools(messages, tools, model)
    else:
        stream = llm.stream(messages, model)
    try:
        async for event in stream:
            yield event
    except OutputTruncated as exc:
        # Only the dialogue consumer can recover a completed caption.
        yield exc


async def prepare_speech(
    llm: ChatClient, reply: ReplyParts, trace: TurnTrace, *,
    display_language: str, speech_language: str, report: Callable[[str, str], None],
) -> ReplyParts:
    """Check one bilingual reply. An incomplete script gets at most one rewrite."""
    spoken = voice_units(reply.speech or "")
    expected = voice_units(reply.display)
    if spoken and spoken >= expected:
        trace.mark("speech_ready")
        return reply
    if spoken:
        trace.mark("speech_draft_short")
    trace.mark("speech_rewrite_started")
    target = reply.speech_language or speech_language or "auto"
    rewritten = await _rewrite_speech(llm, reply.display, display_language, target, report)
    trace.mark("speech_rewrite_done")
    # Natural translations can merge sentences. Never discard a usable
    # draft solely because a second attempt used different punctuation.
    if spoken and (not rewritten or voice_units(rewritten[0]) < expected):
        trace.mark("speech_draft_kept")
        return reply
    if rewritten is None:
        report("[tts] 这一轮没拿到语音稿，只显示文字、不朗读", "[tts] No usable speech script. Showing captions only.")
        return ReplyParts(reply.display, "")
    trace.mark("format_repaired")
    trace.mark("speech_ready")
    return ReplyParts(reply.display.strip(), *rewritten)


async def _rewrite_speech(
    llm: ChatClient, body: str, display_language: str, target: str, report: Callable[[str, str], None],
) -> tuple[str, str] | None:
    """把这一轮已经生成的显示文字改写成语音稿。

    请求里只放这一句本身，不带对话历史：带上整段对话时，模型会把
    上一轮回复当成“要修复的那一条”重新格式化，把新回答覆盖成旧回答。
    改写结果的 display 段必须和原句一致，否则整段作废、宁可这一轮不朗读。
    """
    messages = [
        {
            "role": "system",
            "content": (
                "你是语音稿改写器。把用户给出的整段字幕按顺序逐句改写成"
                "适合 TTS 直接朗读的完整口语稿。每句一行，严格对应原文的每一句，不合并、不概括、不漏句、不增加新内容，"
                "不回答它，不评价它。严格按下面的格式输出，不要输出"
                "控制行、解释或任何多余段落：\n"
                f"<<speech={target}>>\n（改写后的语音稿）\n"
                f"<<display={display_language}>>\n（原句，逐字照抄）"
            ),
        },
        {"role": "user", "content": body.strip()},
    ]
    chunks: list[str] = []
    try:
        async for chunk in llm.stream(messages):
            chunks.append(chunk)
    except LLMError as exc:
        report(f"[tts] 语音稿改写失败：{exc}", f"[tts] Speech rewrite failed. {exc}")
        return None
    rewritten = "".join(chunks)
    if Guard.strip_tool_parameters(rewritten) != rewritten:
        report("[tts] 语音稿混入内部参数，已丢弃", "[tts] Discarded speech containing internal parameters.")
        return None
    parts = split_reply(Guard.strip_control_lines(rewritten), require_display=True)
    if parts is None or not normalize_text(parts.speech or "") or Guard.has_control_payload(parts.speech):
        report("[tts] 语音稿改写没有返回 speech 段", "[tts] Missing speech section.")
        return None
    if normalize_text(parts.display) != normalize_text(body):
        # 改写跑偏了（典型情况：返回的是上一轮的旧话），不要用它盖掉正文
        report("[tts] 语音稿改写和正文对不上，已丢弃", "[tts] Discarded speech that did not match the captions.")
        return None
    return parts.speech, parts.speech_language
