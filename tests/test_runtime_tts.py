"""Runtime tests for whole-turn Chinese display and Japanese speech."""

from __future__ import annotations

import asyncio
import os
import shutil
import textwrap
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path

from aiplayer.brain.llm import OutputTruncated
from aiplayer.brain.reply import split_reply
from aiplayer.config import Avatar, load_config
from aiplayer.latency import LatencyLog, TurnTrace
from aiplayer.motion.plan import ActionPlan, parse_body_decision, parse_control_line
from aiplayer.osc import VRChatOSC
from aiplayer.perception.logtail import LogEvent
from aiplayer.runtime import (
    Input,
    Player,
)

ROOT = Path(__file__).resolve().parents[1]


class _FakeLlm:
    def __init__(self, *, dual_language: bool = True) -> None:
        self.translation_inputs: list[str] = []
        self.translation_system = ""
        self.prompts: list[list[dict[str, str]]] = []
        self.dual_language = dual_language

    def choose_model(self, _user_text: str) -> str:
        return "fake"

    async def stream(self, messages, _model=None):
        self.prompts.append(messages)
        system = messages[0].get("content", "")
        user = messages[-1].get("content", "")
        if "你是语音翻译器" in system:
            self.translation_system = system
            self.translation_inputs.append(user)
            yield "\u200b。「やあ、元気？」"
            return
        chunks = ["<<emotion=happy gesture=wave say=on>>\n"]
        if self.dual_language:
            chunks.extend(
                (
                    "<<speech=ja>>\n",
                    "やあ、元気？\n",
                    "<<display=zh>>\n",
                    "哟，来啦。今天也一起玩。",
                )
            )
        else:
            chunks.append("你好，我在听。")
        for chunk in chunks:
            yield chunk
            await asyncio.sleep(0)

    def abort(self) -> None:
        return

    async def aclose(self) -> None:
        return


class _EnglishLlm(_FakeLlm):
    async def stream(self, messages, _model=None):
        self.prompts.append(messages)
        for chunk in (
            "<<action=none emotion=neutral>>\n",
            "<<speech=en>>\n",
            "Hello, I can see you.\n",
            "<<display=zh>>\n",
            "你好，我能看见你。",
        ):
            yield chunk
            await asyncio.sleep(0)


class _JapaneseChoiceLlm(_FakeLlm):
    async def stream(self, messages, _model=None):
        self.prompts.append(messages)
        for chunk in (
            "<<action=none emotion=neutral>>\n",
            "<<speech=ja>>\n",
            "おや、また会ったね。\n",
            "<<display=zh>>\n",
            "哦，又见面了。",
        ):
            yield chunk
            await asyncio.sleep(0)


class _NoSpeechLanguageMarkerLlm(_FakeLlm):
    async def stream(self, messages, _model=None):
        self.prompts.append(messages)
        for chunk in (
            "<<action=none emotion=neutral>>\n",
            "<<speech>>\n",
            "Hello, I can hear you.\n",
            "<<display=zh>>\n",
            "你好，我能听见。",
        ):
            yield chunk
            await asyncio.sleep(0)


class _VoiceControlLlm(_FakeLlm):
    def __init__(self) -> None:
        super().__init__()
        self.voice = "off"

    async def stream(self, messages, _model=None):
        self.prompts.append(messages)
        for chunk in (
            f"<<action=none emotion=neutral voice={self.voice}>>\n",
            "<<speech=ja>>\n",
            "またね。\n",
            "<<display=zh>>\n",
            "待会儿见。",
        ):
            yield chunk
            await asyncio.sleep(0)


class _FakeTts:
    def __init__(self, on_wait=None) -> None:
        self.started = True
        self.pending = 0
        self.items: list[str] = []
        self.languages: list[str] = []
        self.gates: list[threading.Event] = []
        self.interrupts = 0
        self._on_wait = on_wait or (lambda: None)

    def enqueue(self, text: str, language: str | None = None) -> None:
        self.items.append(text)
        self.languages.append(language or "")
        self.pending += 1

    def enqueue_prepared(
        self,
        text: str,
        language: str | None = None,
    ) -> threading.Event:
        gate = threading.Event()
        self.gates.append(gate)
        self.enqueue(text, language=language)
        return gate

    def wait_idle(self, _timeout: float | None = None, *, cancel=None) -> bool:
        self.pending = 0
        return True

    def wait_playback_started(self, _timeout: float | None = None, *, cancel=None) -> bool:
        self._on_wait()
        return True

    def interrupt(self) -> None:
        self.interrupts += 1
        self.pending = 0

    def close(self) -> None:
        pass


class _LookupLlm:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def choose_model(self, _user_text: str) -> str:
        return "fake"

    async def stream(self, messages, _model=None):
        self.calls.append(messages)
        visible = "\n".join(message["content"] for message in messages)
        if "本轮主动查询结果" in visible:
            yield "<<action=none emotion=neutral>>\nUserA。"
            return
        yield "<<lookup=memory query=名字>>\n"

    def abort(self) -> None:
        return

    async def aclose(self) -> None:
        return


class _SilenceLlm:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def choose_model(self, _user_text: str) -> str:
        return "fake"

    async def stream(self, messages, _model=None):
        self.calls.append(messages)
        yield "<<silence>>\n"

    def abort(self) -> None:
        return

    async def aclose(self) -> None:
        return


class _AmbientReplyLlm:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def choose_model(self, _user_text: str) -> str:
        return "fake"

    async def stream(self, messages, _model=None):
        self.calls.append(messages)
        yield "<<action=none emotion=neutral>>\n"
        yield "我在听。"

    def abort(self) -> None:
        return

    async def aclose(self) -> None:
        return


class _RepairingLlm(_FakeLlm):
    def __init__(self) -> None:
        super().__init__(dual_language=False)

    async def stream(self, messages, _model=None):
        self.prompts.append(messages)
        if len(self.prompts) == 1:
            yield "原意保持不变的正文。\n<<emotion=neutral>>"
            return
        for chunk in (
            "<<speech=zh>>\n",
            "原意保持不变的正文。\n",
            "<<display=zh>>\n",
            "原意保持不变的正文。",
        ):
            yield chunk
            await asyncio.sleep(0)


class _StaleSpeechRewriteLlm(_FakeLlm):
    """语音稿改写返回上一轮的旧话，而不是这一轮刚生成的回答。"""

    def __init__(self) -> None:
        super().__init__(dual_language=False)

    async def stream(self, messages, _model=None):
        self.prompts.append(messages)
        if len(self.prompts) == 1:
            yield "这一轮才该显示的新回答。"
            return
        for chunk in (
            "<<speech=ja>>\n",
            "まえのこたえ。\n",
            "<<display=zh>>\n",
            "上一轮那句旧回答。",
        ):
            yield chunk
            await asyncio.sleep(0)


class RuntimeTtsTests(unittest.TestCase):
    def test_latency_report_separates_replies_from_silent_body_decisions(self) -> None:
        latency = LatencyLog()
        for index in range(3):
            latency.add(TurnTrace(index, "", t_start=0, marks={"sent": 0, "ttft": .1, "done": .25}))
        trace = TurnTrace(4, "你好", t_start=5, marks={
            "input_ready": 4.4, "sent": 5, "ttft": 5.8, "speech_rewrite_started": 6,
            "speech_rewrite_done": 6.5, "tts_synthesis_started": 6.5, "tts_audio_ready": 8.9,
            "first_visible": 9, "done": 9.1,
        })
        latency.add(trace)
        self.assertEqual(trace.to_dict()["input_to_visible_ms"], 4600)
        self.assertEqual(trace.to_dict()["speech_rewrite_ms"], 500)
        report = latency.report(3000)
        self.assertIn("TTFT p50 800ms", report)
        self.assertIn("语音合成 p50 2400ms", report)
        self.assertIn("1/1", report)

    def test_adjacent_reply_sections_keep_voice_caption_and_control_separate(self) -> None:
        class Dialogue(_FakeLlm):
            async def stream(self, messages, model=None):
                self.prompts.append(messages)
                for chunk in ("<<action=none>><<spe", "ech=en>>Still here.<<dis", "play=zh>>还在呢。"):
                    yield chunk

        async def scenario():
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False), stt=replace(cfg.stt, enabled=False),
                          language=replace(cfg.language, display="zh", speech="en", allow_runtime_switch=True),
                          tts=replace(cfg.tts, whole_turn=True), latency=replace(cfg.latency, merge_window_ms=0),
                          chatbox=replace(cfg.chatbox, display_ms=0))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            llm, tts = Dialogue(), _FakeTts()
            player = Player(cfg, osc, llm, tts=tts, logger=lambda _: None, latency=LatencyLog())
            player.feed("还在吗？")
            await player.run(exit_after_turns=1, perception_enabled=False)
            self.assertEqual(tts.items, ["Still here."])
            self.assertEqual(tts.languages, ["en"])
            self.assertEqual([args[0] for _, address, args in osc.sent if address == "/chatbox/input"], ["还在呢。"])
            self.assertEqual(len(llm.prompts), 1)
            prompt = "\n".join(m["content"] for m in llm.prompts[0] if m["role"] == "system")
            self.assertIn("默认语音语言始终是英语", prompt)
            self.assertNotIn("默认语音语言始终是日语", prompt)
            self.assertIn("<<speech=en>>", llm.prompts[0][-2]["content"])

        asyncio.run(scenario())

    def test_whole_voice_keeps_later_sections_and_does_not_inherit_caption_limit(self) -> None:
        last = "一緒に行きませんか？" * 14

        class Dialogue(_FakeLlm):
            async def stream(self, messages, model=None):
                yield "<<action=none>>\n<<display=zh>>明天出发。<<speech=ja>>明日出発です。"
                yield "<<display=zh>>一起去吗？<<speech=ja>>" + last + "秘密"

        async def scenario():
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          safety=replace(cfg.safety, max_line_chars=8, banned_words=["秘密"]),
                          tts=replace(cfg.tts, whole_turn=True), chatbox=replace(cfg.chatbox, display_ms=0))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            tts = _FakeTts()
            player = Player(cfg, osc, Dialogue(), tts=tts, logger=lambda _: None, latency=LatencyLog())
            try:
                await player._run_turn([Input("说完吧", "你")])
                self.assertEqual(tts.items, ["明日出発です。\n" + last + "……"])
                record = player.latency._recent[-1]
                self.assertEqual(record["speech_chars"], len(tts.items[0]))
                self.assertNotIn(last, str(record))
                self.assertEqual(len([1 for _, addr, _ in osc.sent if addr == "/chatbox/input"]), 1)
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()
        asyncio.run(scenario())

    def test_token_limit_repairs_only_a_closed_caption_and_never_reads_a_fragment(self) -> None:
        class Dialogue(_FakeLlm):
            async def stream(self, messages, model=None):
                self.prompts.append(messages)
                if len(self.prompts) == 1:
                    yield "<<action=none>>\n" + initial
                else:
                    yield "<<speech=ja>>来たよ。待ってる。<<display=zh>>我到了。等你。"
                    if repair_ok:
                        return
                raise OutputTruncated("length")

        async def scenario():
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          tts=replace(cfg.tts, whole_turn=True), chatbox=replace(cfg.chatbox, display_ms=0))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            llm, tts = Dialogue(), _FakeTts()
            player = Player(cfg, osc, llm, tts=tts, logger=lambda _: None, latency=LatencyLog())
            try:
                await player._run_turn([Input("到了吗？", "你")])
                self.assertIn("reply_truncated", player.latency._recent[-1]["marks_s"])
                self.assertEqual(tts.items, ["来たよ。待ってる。"] if repair_ok else [])
                self.assertEqual(len(llm.prompts), calls)
                if calls == 2:
                    self.assertEqual(llm.prompts[1][-1]["content"], "我到了。等你。")
                captions = [args[0] for _, addr, args in osc.sent if addr == "/chatbox/input"]
                self.assertEqual(captions, ["我到了。等你。"] if calls == 2 else [])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()
        for initial, repair_ok, calls in (
            ("<<display=zh>>我到了。等你。<<speech=ja>>来た", True, 2),
            ("<<display=zh>>我到了。等你。<<speech=ja>>来た", False, 2),
            ("<<speech=ja>>来た", False, 1),
            ("<<display=zh>>我到", False, 1),
        ):
            with self.subTest(initial=initial, repair=repair_ok):
                asyncio.run(scenario())

    def test_short_voice_without_token_cutoff_is_checked_once_before_playback(self) -> None:
        caption = "我到了。外面在下雨。你带伞了吗？"
        opening = "着いたよ。"
        complete = "着いたよ。\n外は雨だよ。\n傘は持ってきた？"

        class Dialogue(_FakeLlm):
            async def stream(self, messages, model=None):
                self.prompts.append(messages)
                if len(self.prompts) == 1:
                    yield f"<<action=none>>\n<<display=zh>>{caption}<<speech=ja>>{draft}"
                else:
                    yield f"<<speech=ja>>{repair}<<display=zh>>{caption}"

        async def scenario():
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          tts=replace(cfg.tts, whole_turn=True), chatbox=replace(cfg.chatbox, display_ms=0))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            llm, tts = Dialogue(), _FakeTts()
            player = Player(cfg, osc, llm, tts=tts, logger=lambda _: None, latency=LatencyLog())
            try:
                await player._run_turn([Input("到了吗？", "你")])
                self.assertEqual(len(llm.prompts), calls)
                self.assertEqual(tts.items, [expected])
                self.assertEqual([args[0] for _, address, args in osc.sent if address == "/chatbox/input"], [caption])
                marks = player.latency._recent[-1]["marks_s"]
                self.assertNotIn("reply_truncated", marks)
                self.assertEqual("speech_draft_short" in marks, calls == 2)
                if calls == 2:
                    self.assertEqual(llm.prompts[1][-1]["content"], caption)
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        for draft, repair, expected, calls in [
            (opening, complete, complete, 2),
            (complete, "", complete, 1),
            (opening, opening, opening, 2),
        ]:
            with self.subTest(repair=repair):
                asyncio.run(scenario())

    def test_caption_without_draft_repairs_only_the_missing_voice(self) -> None:
        class Dialogue(_FakeLlm):
            async def stream(self, messages, model=None):
                self.prompts.append(messages)
                if len(self.prompts) == 1:
                    yield "<<action=none>>\n<<display=zh>>我在听。"
                else:
                    yield "<<speech=ja>>聞いてるよ。<<display=zh>>我在听。"

        async def scenario():
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          tts=replace(cfg.tts, whole_turn=True), chatbox=replace(cfg.chatbox, display_ms=0))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            llm, tts = Dialogue(), _FakeTts()
            player = Player(cfg, osc, llm, tts=tts, logger=lambda _: None, latency=LatencyLog())
            try:
                await player._run_turn([Input("听见了吗？", "你")])
                self.assertEqual(tts.items, ["聞いてるよ。"])
                self.assertEqual(len(llm.prompts), 2)
                self.assertEqual(llm.prompts[1][-1]["content"], "我在听。")
                self.assertEqual([args[0] for _, address, args in osc.sent if address == "/chatbox/input"], ["我在听。"])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_stream_boundaries_preserve_one_action_and_only_the_spoken_reply(self) -> None:
        control = "<<pose_path=700:right_arm:0.45:0.3:0 say=on>>"
        reply = "\n<<speech=zh>>在，刚收完胳膊。\n<<display=zh>>在，刚收完胳膊。"

        async def scenario(chunks):
            class Dialogue(_FakeLlm):
                async def stream(self, messages, model=None):
                    for chunk in chunks:
                        yield chunk

            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False), stt=replace(cfg.stt, enabled=False),
                          language=replace(cfg.language, display="zh", speech="zh"),
                          tts=replace(cfg.tts, whole_turn=True), latency=replace(cfg.latency, merge_window_ms=0),
                          chatbox=replace(cfg.chatbox, display_ms=0), avatar=Avatar(right_arm_axes=("A", "B", "C")))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            tts, spoken, events = _FakeTts(), [], []
            player = Player(cfg, osc, Dialogue(), tts=tts, on_speech=spoken.append, logger=events.append,
                            latency=LatencyLog())
            player.feed("在吗？")
            await player.run(exit_after_turns=1, perception_enabled=False)
            self.assertEqual(sum("dispatched=pose_path " in line for line in events), 1)
            self.assertEqual(spoken, ["在。"])
            self.assertEqual(tts.items, spoken)
            self.assertEqual([args[0] for _, addr, args in osc.sent if addr == "/chatbox/input"], spoken)

        for chunks in ([control + reply], ["\r\n", control, reply], list("\n " + control + reply)):
            with self.subTest(chunks=len(chunks)):
                asyncio.run(scenario(chunks))

    def test_streamed_tool_parameters_never_reach_voice_chatbox_or_memory(self) -> None:
        class LeakingLlm(_FakeLlm):
            async def stream(self, messages, model=None):
                for chunk in (
                    '<<action=none>>\n我在听。<par',
                    'ameter name="action">pose_path=800:torso:0.15:0.45\n',
                    '+left_arm:0.25:0.3:0:0.2</para',
                    'meter>你慢慢说。',
                ):
                    yield chunk

        async def scenario() -> None:
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          chatbox=replace(cfg.chatbox, display_ms=0),
                          language=replace(cfg.language, display="zh", speech="zh"),
                          tts=replace(cfg.tts, whole_turn=False))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True)
            tts = _FakeTts()
            player = Player(cfg, osc, LeakingLlm(), tts=tts, latency=LatencyLog(), logger=lambda _: None)
            try:
                await player._run_turn([Input("听得见吗", "你", addressed=True)])
                self.assertEqual(tts.items, ["我在听。", "你慢慢说。"])
                captions = [args[0] for _, address, args in osc.sent if address == "/chatbox/input"]
                self.assertEqual(captions, ["我在听。", "我在听。你慢慢说。"])
                self.assertEqual(player.memory.render()[-1]["content"], "我在听。你慢慢说。")
                self.assertIn("tool_parameters_filtered", player.latency._recent[-1]["marks_s"])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_embedded_controls_never_reach_speech_chat_or_memory(self) -> None:
        class MixedReply(_FakeLlm):
            async def stream(self, messages, model=None):
                yield "<<action=none>>\n"
                if bilingual:
                    yield "<<speech=ja>>うん。<<right_fingers=300:1:0>>聞いてるよ。\n<<display=zh>>"
                for chunk in ("嗯。<", "<pose_path=800:torso:0.", "15:0.45/hold:900>", ">我在听。"):
                    yield chunk

        async def scenario() -> None:
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          chatbox=replace(cfg.chatbox, display_ms=0),
                          language=replace(cfg.language, display="zh", speech="ja" if bilingual else "zh"),
                          tts=replace(cfg.tts, whole_turn=bilingual))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            tts = _FakeTts()
            player = Player(cfg, osc, MixedReply(), tts=tts, latency=LatencyLog(), logger=lambda _: None)
            try:
                await player._run_turn([Input("听得见吗", "你", addressed=True)])
                captions = [args[0] for _, address, args in osc.sent if address == "/chatbox/input"]
                self.assertEqual(captions, ["嗯。我在听。"] if bilingual else ["嗯。", "嗯。我在听。"])
                self.assertEqual(tts.items, ["うん。聞いてるよ。"] if bilingual else ["嗯。", "我在听。"])
                self.assertEqual(player.memory.render()[-1]["content"], "嗯。我在听。")
                self.assertEqual(player.latency._recent[-1]["actions"], [])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        for bilingual in (False, True):
            with self.subTest(bilingual=bilingual):
                asyncio.run(scenario())

    def test_tool_parameters_cannot_be_translated_or_reused_as_a_speech_draft(self) -> None:
        class LeakingLlm(_FakeLlm):
            async def stream(self, messages, model=None):
                self.prompts.append(messages)
                if "语音稿改写器" in messages[0]["content"]:
                    yield "<<speech=ja>>\n聞いてるよ。\n<<display=zh>>\n我在听。"
                    return
                yield '<<speech=ja>>\nポーズパス、八百。\n<<display=zh>>\n'
                if mixed:
                    yield '我在听。\n'
                yield '<parameter name="action">pose_path=800:torso:0.15:0.45'

        async def scenario() -> None:
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          chatbox=replace(cfg.chatbox, display_ms=0),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          tts=replace(cfg.tts, whole_turn=True))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True)
            llm, tts = LeakingLlm(), _FakeTts()
            player = Player(cfg, osc, llm, tts=tts, latency=LatencyLog(), logger=lambda _: None)
            try:
                await player._run_turn([Input("听得见吗", "你", addressed=True)])
                captions = [args[0] for _, address, args in osc.sent if address == "/chatbox/input"]
                self.assertEqual(captions, ["我在听。"] if mixed else [])
                self.assertEqual(tts.items, ["聞いてるよ。"] if mixed else [])
                self.assertEqual(len(llm.prompts), 2 if mixed else 1)
                if mixed:
                    self.assertEqual(llm.prompts[-1][-1]["content"], "我在听。")
                self.assertEqual(player.latency._recent[-1]["actions"], [])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        for mixed in (False, True):
            with self.subTest(mixed=mixed):
                asyncio.run(scenario())

    def test_unwrapped_machine_output_is_not_a_voice_draft(self) -> None:
        action = "pose_path=800:torso:0.15:0.45/hold:900"

        class Dialogue(_FakeLlm):
            async def stream(self, messages, model=None):
                self.prompts.append(messages)
                if len(self.prompts) == 1:
                    yield "<<action=none>>\n" + text
                else:
                    self_prompt = messages[-1]["content"]
                    if self_prompt != "我来啦。":
                        raise AssertionError("Only the clean caption may be translated")
                    yield "<<speech=ja>>来たよ。<<display=zh>>我来啦。"

        async def scenario(expected_text, expected_audio):
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          tts=replace(cfg.tts, whole_turn=True), chatbox=replace(cfg.chatbox, display_ms=0))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True)
            tts = _FakeTts()
            player = Player(cfg, osc, Dialogue(), tts=tts, latency=LatencyLog(), logger=lambda _: None)
            try:
                await player._run_turn([Input("在吗？", "你", addressed=True)])
                self.assertEqual([a[0] for _, addr, a in osc.sent if addr == "/chatbox/input"], expected_text)
                self.assertEqual(tts.items, expected_audio)
                self.assertNotIn(action, str(player.memory.render()))
                self.assertEqual(player.latency._recent[-1]["actions"], [])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        for text, captions, spoken in (
                (action, [], []),
                ('{"action":"' + action + '"}', [], []),
                ("<<speech=ja>>" + action + "\n<<display=zh>>我来啦。", ["我来啦。"], ["来たよ。"]),
                ("<<speech=ja>>説明だよ。<<display=zh>>pose_path 是姿势路径。", ["pose_path 是姿势路径。"], ["説明だよ。"]),
        ):
            with self.subTest(text=text):
                asyncio.run(scenario(captions, spoken))

    def test_plain_dialogue_keeps_speech_only_fallback(self) -> None:
        class PlainLlm(_FakeLlm):
            async def stream(self, messages, model=None):
                self.prompts.append(messages)
                yield "<<speech=ja>>聞いてるよ。\n<<display=zh>>"

        async def scenario() -> None:
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          chatbox=replace(cfg.chatbox, display_ms=0),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          tts=replace(cfg.tts, whole_turn=True))
            llm = PlainLlm()
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            tts = _FakeTts()
            player = Player(cfg, osc, llm, tts=tts, latency=LatencyLog(), logger=lambda _: None)
            try:
                await player._run_turn([Input("没有回我？", "你", addressed=True)])
                self.assertEqual(len(llm.prompts), 1)
                self.assertEqual(tts.items, ["聞いてるよ。"])
                self.assertEqual(player.latency._recent[-1]["actions"], [])
                self.assertFalse(tts.gates)
                self.assertIn("first_visible", player.latency._recent[-1]["marks_s"])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_autonomous_pose_retains_its_endpoint_until_explicit_release(self) -> None:
        class MotionLlm(_FakeLlm):
            async def stream(self, messages, model=None):
                self.prompts.append(messages)
                hold = ("hold", "hold:400/release", "hold:400")[len(self.prompts) - 1]
                yield f"<<pose_path=200:neck:0.45:0/{hold}>>"

        async def scenario() -> None:
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          avatar=replace(cfg.avatar, neck_horizontal_param="NeckYaw", neck_vertical_param="NeckPitch"))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            player = Player(cfg, osc, _FakeLlm(), body_llm=MotionLlm(),
                            latency=LatencyLog(), logger=lambda _: None)
            feedback = [Input("继续调整姿势。", "", source="motion")]

            def latest_yaw() -> float:
                return [args[0] for _, addr, args in osc.sent if addr == "/avatar/parameters/NeckYaw"][-1]

            try:
                await player._run_motion_turn(feedback, background=True)
                await asyncio.wait_for(player.dispatcher._motion_task, 2)
                self.assertGreater(latest_yaw(), 0.3)
                self.assertTrue(player.latency._recent[-1]["actions"][0]["details"][0].endswith("/hold"))
                await player._run_motion_turn(feedback, background=True)
                await asyncio.wait_for(player.dispatcher._motion_task, 2)
                self.assertEqual(latest_yaw(), 0.0)
                await player._run_motion_turn(feedback, background=True)
                await asyncio.wait_for(player.dispatcher._motion_task, 2)
                self.assertEqual(latest_yaw(), 0.0)
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_body_decision_recovers_fields_outside_closing_delimiter(self) -> None:
        plan = parse_body_decision("<<silence 站稳>> balance=0:0.35")
        self.assertIsNotNone(plan)
        self.assertAlmostEqual(plan.balance.sway, 0.35)
        self.assertIsNone(parse_body_decision("<<silence>> I suggest balance=0:0.35"))

    def test_body_can_decide_while_dialogue_waits_for_speech(self) -> None:
        async def scenario() -> None:
            release = threading.Event()
            waiting = asyncio.Event()
            loop = asyncio.get_running_loop()

            class DelayedTts(_FakeTts):
                def wait_playback_started(self, timeout=None, *, cancel=None):
                    loop.call_soon_threadsafe(waiting.set)
                    return release.wait(4)

            class BodyLlm(_FakeLlm):
                async def stream(self, messages, model=None):
                    self.prompts.append(messages)
                    yield "<<head=left:normal:200>>\n转一下头。"

            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          tts=replace(cfg.tts, whole_turn=True),
                          chatbox=replace(cfg.chatbox, display_ms=0))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            tts = DelayedTts()
            body_llm = BodyLlm()
            player = Player(cfg, osc, _JapaneseChoiceLlm(), tts=tts, body_llm=body_llm,
                            latency=LatencyLog(), logger=lambda _: None)

            async def decide_during_synthesis():
                await waiting.wait()
                await player._body_loop()

            player.feed("能聊天吗？")
            dialogue = asyncio.create_task(player._run_turn([player.inputs.get_nowait()]))
            body = asyncio.create_task(decide_during_synthesis())
            try:
                async with asyncio.timeout(2):
                    while not any(addr == "/input/LookHorizontal" and args[0] < 0 for _, addr, args in osc.sent):
                        await asyncio.sleep(0.02)
                self.assertFalse(dialogue.done())
                self.assertIn("能聊天吗", body_llm.prompts[0][-1]["content"])
                self.assertIn("尚未开口", body_llm.prompts[0][-1]["content"])
                self.assertEqual(tts.items, ["おや、また会ったね。"])
                self.assertFalse(any(addr == "/chatbox/input" for _, addr, _ in osc.sent))
                release.set()
                await asyncio.wait_for(dialogue, 1)
                self.assertTrue(any(addr == "/chatbox/input" for _, addr, _ in osc.sent))
            finally:
                release.set()
                body.cancel()
                dialogue.cancel()
                await asyncio.gather(body, dialogue, return_exceptions=True)
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_caption_is_sent_when_voice_playback_fails_to_start(self) -> None:
        class FailedTts(_FakeTts):
            def __init__(self, worker_pending):
                super().__init__()
                self.worker_pending = worker_pending
                self.failure_stage = "playback" if not worker_pending else ""

            def wait_playback_started(self, timeout=None, *, cancel=None):
                self.pending = int(self.worker_pending)
                return False

            def interrupt(self):
                # An in-flight synthesis worker can outlive cancellation.
                self.interrupts += 1

            def wait_idle(self, timeout=None, *, cancel=None):
                raise AssertionError("attempted a second wait after playback start failed")

        async def scenario(worker_pending: bool) -> None:
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          tts=replace(cfg.tts, whole_turn=True, playback=True),
                          chatbox=replace(cfg.chatbox, display_ms=0))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            tts = FailedTts(worker_pending)
            player = Player(cfg, osc, _JapaneseChoiceLlm(), tts=tts,
                            latency=LatencyLog(), logger=lambda _: None)
            try:
                await player._run_turn([Input("在吗？", "你", addressed=True)])
                captions = [args[0] for _, addr, args in osc.sent if addr == "/chatbox/input"]
                marks = player.latency._recent[-1]["marks_s"]
                self.assertEqual(len(captions), 1)
                self.assertIn("tts_start_failed", marks)
                self.assertIn("tts_start_timeout" if worker_pending else "tts_playback_failed", marks)
                self.assertIn("first_visible", marks)
                self.assertNotIn("tts_playing", marks)
                self.assertEqual(tts.interrupts, int(worker_pending))
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        for worker_pending in (False, True):
            with self.subTest(worker_pending=worker_pending):
                asyncio.run(scenario(worker_pending))

    def test_body_action_without_speech_intent_drops_generated_narration(self) -> None:
        class NarrationLlm(_FakeLlm):
            async def stream(self, messages, model=None):
                yield "<<head=left:normal:200>>\n"
                yield "<<speech=ja>>左を向く。\n<<display=zh>>"
                yield "我现在左转。"

        async def scenario() -> None:
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          tts=replace(cfg.tts, whole_turn=True))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            tts = _FakeTts()
            player = Player(cfg, osc, NarrationLlm(), tts=tts, latency=LatencyLog(), logger=lambda _: None)
            try:
                await player._run_turn([Input("自己活动一下。", "你")])
                report = player.latency._recent[-1]
                self.assertIn("motion_narration_suppressed", report["marks_s"])
                self.assertTrue(any("view" in item["dispatched"] for item in report["actions"]))
                self.assertFalse(any(addr == "/chatbox/input" for _, addr, _ in osc.sent))
                self.assertEqual(tts.items, [])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_first_voice_draft_survives_an_action_control_line(self) -> None:
        async def scenario(control: str, addressed: bool, valid_action: bool) -> None:
            class SpeakingLlm(_FakeLlm):
                async def stream(self, messages, model=None):
                    self.prompts.append(messages)
                    yield control + "\n"
                    yield "<<speech=ja>>このあとどこに行く？\n<<display=zh>>接下来你想去哪儿？"

            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          tts=replace(cfg.tts, whole_turn=True),
                          chatbox=replace(cfg.chatbox, display_ms=0))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            tts = _FakeTts()
            llm = SpeakingLlm()
            player = Player(cfg, osc, llm, tts=tts, latency=LatencyLog(), logger=lambda _: None)
            try:
                await player._run_turn([Input("等会儿想去哪儿？", "玩家", source="stt", addressed=addressed)])
                trace = player.latency._recent[-1]
                self.assertEqual(len(llm.prompts), 1)
                self.assertEqual(trace["actions"][0]["dispatched"], ["view"] if valid_action else [])
                if not valid_action:
                    self.assertIn("pose_path", trace["actions"][0]["blocked"])
                self.assertEqual(tts.items, ["このあとどこに行く？"])
                self.assertEqual(tts.interrupts, 0)
                self.assertEqual([args[0] for _, addr, args in osc.sent if addr == "/chatbox/input"],
                                 ["接下来你想去哪儿？"])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        for control, addressed, valid_action in (
            ("<<head=left:normal:200>>", True, True),
            ("<<silence head=left:normal:200 say=on>>", True, True),
            ("<<head=left:normal:200>>", False, True),
            ("<<pose_path=broken>>", False, False),
        ):
            with self.subTest(control=control, addressed=addressed):
                asyncio.run(scenario(control, addressed, valid_action))

    def test_requested_motion_reply_follows_a_silent_action_in_the_same_batch(self) -> None:
        class MotionLlm(_FakeLlm):
            async def stream(self, messages, model=None):
                yield "<<silence head=left:normal:200>>\n"

        async def scenario() -> None:
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          chatbox=replace(cfg.chatbox, display_ms=0))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            tts = _FakeTts()
            spoken = []
            player = Player(cfg, osc, MotionLlm(), tts=tts, latency=LatencyLog(), logger=lambda _: None)
            player._on_speech = lambda line: spoken.append((line, player.dispatcher.finite_motion_active))
            try:
                await player._run_turn([
                    Input("转左边试试", "你", addressed=True),
                    Input("记得回应我。你做了动作后", "你", addressed=True),
                ])
                report = player.latency._recent[-1]
                self.assertEqual(report["actions"][0]["dispatched"], ["view"])
                self.assertIn("motion_reply_requested", report["marks_s"])
                self.assertLess(report["marks_s"]["tts_enqueued"], report["marks_s"]["motion_settled_for_reply"])
                self.assertTrue(tts.gates[0].is_set())
                self.assertEqual(spoken, [("动作指令已经发出，我还没确认画面效果。", False)])
                self.assertEqual(tts.items, ["動きの指示は出したよ。実際に動けたかはまだ確認できてない。"])
                self.assertEqual(tts.languages, ["ja"])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_motion_reply_reports_partial_execution_without_claiming_completion(self) -> None:
        class MotionLlm(_FakeLlm):
            async def stream(self, messages, model=None):
                yield "<<palms=right:index:16:14:25:1300 right_fingers=300:1:0>>\n"
                yield "<<speech=ja>>できたよ。\n<<display=zh>>我做完了。"

        async def scenario() -> None:
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          avatar=Avatar(body_axes={"right_fingers": ("Grip", "Index")}),
                          chatbox=replace(cfg.chatbox, display_ms=0))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            tts = _FakeTts()
            player = Player(cfg, osc, MotionLlm(), tts=tts, latency=LatencyLog(), logger=lambda _: None)
            try:
                await player._run_turn([Input("指一下，做完再说。", "你", addressed=True)])
                report = player.latency._recent[-1]
                self.assertEqual(report["actions"][0]["dispatched"], ["right_fingers"])
                self.assertEqual(report["actions"][0]["blocked"]["palms"], "missing_arm_calibration")
                captions = [args[0] for _, address, args in osc.sent if address == "/chatbox/input"]
                self.assertIn("部分", captions[0])
                self.assertIn("一部", tts.items[0])
                self.assertEqual(player.memory.render()[-1]["content"], captions[0])
                self.assertIn("motion_settled_for_reply", report["marks_s"])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_requested_motion_reply_uses_the_receipt_after_a_failed_retry(self) -> None:
        class MotionLlm(_FakeLlm):
            async def stream(self, messages, model=None):
                self.prompts.append(messages)
                yield "<<pose_path=invalid>>\n"
                yield "<<speech=ja>>できたよ。\n<<display=zh>>做完了。"

        async def scenario() -> None:
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          tts=replace(cfg.tts, whole_turn=True), chatbox=replace(cfg.chatbox, display_ms=0))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            tts = _FakeTts()
            llm = MotionLlm()
            player = Player(cfg, osc, llm, tts=tts, latency=LatencyLog(), logger=lambda _: None)
            try:
                await player._run_turn([Input("蹲下再弯腰，做完再说。", "你", addressed=True)])
                report = player.latency._recent[-1]
                self.assertEqual(len(llm.prompts), 2)
                self.assertIn("arm_format_failed", report["marks_s"])
                self.assertNotIn("action_sent", report["marks_s"])
                self.assertEqual([args[0] for _, addr, args in osc.sent if addr == "/chatbox/input"],
                                 ["这次动作指令没能发出去。"])
                self.assertEqual(tts.items, ["今回は動きの指示を出せなかったよ。"])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_requested_motion_reply_preserves_the_first_authored_sentence(self) -> None:
        class MotionLlm(_FakeLlm):
            def __init__(self, separator):
                super().__init__()
                self.separator = separator

            async def stream(self, messages, model=None):
                yield "<<silence head=left:normal:200>"
                yield ">" + self.separator
                yield "<<speech=ja>>このあとどこに行く？\n<<display=zh>>接下来你想去哪儿？"

        async def scenario(separator: str) -> None:
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          tts=replace(cfg.tts, whole_turn=True), chatbox=replace(cfg.chatbox, display_ms=0))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            tts = _FakeTts()
            spoken = []
            player = Player(cfg, osc, MotionLlm(separator), tts=tts, latency=LatencyLog(), logger=lambda _: None)
            player._on_speech = lambda text: spoken.append((text, player.dispatcher.finite_motion_active))
            try:
                await player._run_turn([Input("向左转一下，做完再说。", "你", addressed=True)])
                trace = player.latency._recent[-1]
                self.assertIn("motion_reply_requested", trace["marks_s"])
                self.assertEqual(trace["actions"][0]["dispatched"], ["view"])
                self.assertEqual(spoken, [("接下来你想去哪儿？", False)])
                self.assertEqual(tts.items, ["このあとどこに行く？"])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        for separator in ("\n", ""):
            with self.subTest(separator=separator):
                asyncio.run(scenario(separator))

    def test_greeting_drops_track_report_and_its_old_speech_draft(self) -> None:
        class NarratingLlm(_FakeLlm):
            async def stream(self, messages, model=None):
                yield "<<action=none say=on>>\n<<speech=ja>>いるよ。腕を下ろした。\n<<display=zh>>在，刚收完胳膊。"

        async def scenario() -> None:
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="zh"),
                          tts=replace(cfg.tts, whole_turn=True))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            tts = _FakeTts()
            spoken = []
            player = Player(cfg, osc, NarratingLlm(), tts=tts, on_speech=spoken.append,
                            latency=LatencyLog(), logger=lambda _: None)
            try:
                player._on_motion_settled("手臂收势")
                await player._run_turn([Input("在吗？", "你"), player.inputs.get_nowait()])
                self.assertEqual(spoken, ["在。"])
                self.assertEqual(tts.items, ["在。"])
                self.assertIn("motion_narration_suppressed", player.latency._recent[-1]["marks_s"])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_text_and_game_speech_both_queue_during_voice_wait(self) -> None:
        async def scenario(phase: str, console: bool) -> None:
            loop = asyncio.get_running_loop()
            waiting = asyncio.Event()
            release = threading.Event()
            movement_at_followup = []
            class HeldTts(_FakeTts):
                def wait_for_test(self):
                    loop.call_soon_threadsafe(waiting.set)
                    return release.wait(2)

                def wait_playback_started(self, timeout=None, *, cancel=None):
                    return self.wait_for_test() if phase == "start" else True

                def wait_idle(self, timeout=None, *, cancel=None):
                    completed = self.wait_for_test()
                    if completed:
                        self.pending = 0
                    return completed

            class Dialogue(_FakeLlm):
                async def stream(self, messages, model=None):
                    self.prompts.append(messages)
                    if len(self.prompts) == 1:
                        yield "<<head=right:normal:2000 activity=环顾房间 say=on>>\n<<speech=ja>>あっちを見てくるよ。\n<<display=zh>>我转过去看看。"
                    else:
                        movement_at_followup.append(player.dispatcher.finite_motion_active)
                        yield "<<silence idle=still focus=listen:等你说完>>"

            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          chatbox=replace(cfg.chatbox, display_ms=5000),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          tts=replace(cfg.tts, whole_turn=True),
                          latency=replace(cfg.latency, merge_window_ms=0, voice_merge_window_ms=0))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            tts = HeldTts()
            player = Player(cfg, osc, Dialogue(), tts=tts, latency=LatencyLog(), logger=lambda _: None)
            player.feed("那边有什么？")
            player._exit_after_turns = 2
            running = asyncio.create_task(player._turns())
            presence = asyncio.create_task(player._presence_loop())
            try:
                await asyncio.wait_for(waiting.wait(), 1)
                self.assertEqual(any(addr == "/chatbox/input" for _, addr, _ in osc.sent), phase == "idle")
                player._on_stt_transcript("あっちを見てくるよ。", "ja")
                self.assertEqual(tts.interrupts, 0)
                if console:
                    player.feed("先别动，听我讲。")
                else:
                    player._on_stt_transcript("AI，先别动，听我讲。", "zh")
                await asyncio.sleep(0.08)
                # The previous voice is protected in both phases. Once it
                # starts, a new request is allowed to reach the model.
                self.assertEqual(len(player.llm.prompts), 1 if phase == "start" else 2)
                self.assertEqual(player.inputs.qsize(), 2 if phase == "start" else 0)
                self.assertEqual(tts.interrupts, 0)
                release.set()
                await asyncio.wait_for(running, 2)
                self.assertEqual(tts.interrupts, 0)
                context = "\n".join(m["content"] for m in player.llm.prompts[-1])
                self.assertIn("先别动，听我讲", context)
                self.assertLess(context.index("あっちを見てくるよ"), context.index("先别动，听我讲"))
                # A stop supersedes a gesture still waiting for its voice.
                # Once started, the turn can observe it before asking for stillness.
                already_moving = phase == "idle"
                self.assertEqual(movement_at_followup, [already_moving])
                self.assertEqual("正在做的事：环顾房间" in context, already_moving)
                marks = player.latency._recent[0]["marks_s"]
                self.assertEqual("speech_cue" in marks, already_moving)
                self.assertEqual("speech_cue_superseded" in marks, not already_moving)
                self.assertIn("站定开关：开启", player.dispatcher.body_state_text())
                self.assertIsNone(player.presence.activity)
                self.assertTrue(any(addr == "/chatbox/input" for _, addr, _ in osc.sent))
            finally:
                release.set()
                running.cancel()
                presence.cancel()
                await asyncio.gather(running, presence, return_exceptions=True)
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        for phase in ("start", "idle"):
            for console in (False, True):
                with self.subTest(phase=phase, console=console):
                    asyncio.run(scenario(phase, console))

    def test_idle_repeat_cannot_enqueue_bilingual_speech(self) -> None:
        async def scenario():
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="ja"),
                          tts=replace(cfg.tts, whole_turn=True))
            tts = _FakeTts()
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            player = Player(cfg, osc, _JapaneseChoiceLlm(), tts=tts, latency=LatencyLog(),
                            logger=lambda _: None)
            try:
                player.memory.add("你好", "哦，又见面了！")
                for _ in range(20):
                    await player._run_turn([])
                    self.assertIn("idle_repeat_suppressed", player.latency._recent[-1]["marks_s"])
                self.assertEqual(tts.items, [])
                self.assertFalse(any(addr == "/chatbox/input" for _, addr, _ in osc.sent))
                self.assertEqual(len(player.memory.render()), 2)
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_empty_display_does_not_warn_about_missing_speech(self) -> None:
        class EmptyReply(_FakeLlm):
            async def stream(self, messages, model=None):
                yield "<<action=none>>\n"

        async def scenario():
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False),
                          language=replace(cfg.language, display="zh", speech="ja"))
            logs = []
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            player = Player(cfg, osc, EmptyReply(), tts=_FakeTts(), latency=LatencyLog(), logger=logs.append)
            try:
                await player._run_turn([])
                self.assertFalse(any("没拿到语音稿" in entry for entry in logs))
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_inline_reply_markers_are_excluded_from_chat_and_memory(self) -> None:
        class InlineReplyLlm(_FakeLlm):
            async def stream(self, messages, _model=None):
                yield "<<action=none>>\n"
                yield "<<speech=ja>>聞いてるよ。\n"
                yield "<<display=zh>>我在听。"

        async def scenario() -> None:
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True)
            player = Player(cfg, osc, InlineReplyLlm(), latency=LatencyLog(), logger=lambda _: None)
            try:
                await player._run_turn([Input("你在听吗？", "你")])
                displayed = [args[0] for _, address, args in osc.sent if address == "/chatbox/input"]
                self.assertEqual(displayed, ["我在听。"])
                self.assertEqual(player.memory.render()[-1]["content"], "我在听。")
                parts = split_reply("<<speech=ja>>聞いてるよ。\n<<display=zh>>我在听。")
                self.assertEqual((parts.display, parts.speech, parts.speech_language), ("我在听。", "聞いてるよ。", "ja"))
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_arm_goal_survives_chat_and_releases_when_entering_a_world(self) -> None:
        class GoalLlm(_FakeLlm):
            async def stream(self, messages, _model=None):
                self.prompts.append(messages)
                replies = (
                    "<<silence right_arm=330:0.6:0.5:0:0.2/hold>>",
                    "<<action=none>>\n我在听。",
                    "<<silence pose_path=320:right_arm:keep:keep:0.35:keep+neck:0.35:-0.2/hold>>",
                )
                yield replies[len(self.prompts) - 1]

        async def scenario() -> None:
            cfg = load_config()
            cfg = replace(
                cfg,
                avatar=replace(
                    cfg.avatar, right_arm_axes=("Lift", "Bend", "Wrist", "Reach"),
                    neck_horizontal_param="NeckYaw", neck_vertical_param="NeckPitch",
                ),
                memory=replace(cfg.memory, enabled=False),
            )
            llm = GoalLlm()
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True)
            player = Player(cfg, osc, llm, latency=LatencyLog(), logger=lambda _: None)
            try:
                await player._run_turn([])
                await asyncio.wait_for(player.dispatcher._motion_task, 1)
                await player._run_turn([Input("我继续讲，你听就好。", "你")])
                self.assertEqual(player.dispatcher._pose_values["right"], (0.6, 0.5, 0.0, 0.2))
                self.assertFalse(player.latency._recent[-1]["actions"])
                self.assertTrue(any("正在跨回合保持目标" in m["content"] for m in llm.prompts[1]))
                await player._run_turn([Input("肩肘保持，翻腕同时低头看手。", "你")])
                await asyncio.wait_for(player.dispatcher._motion_task, 1)
                self.assertEqual(player.dispatcher._pose_values["right"], (0.6, 0.5, 0.35, 0.2))
                self.assertEqual(player.dispatcher._pose_values["neck"], (0.35, -0.2))
                self.assertTrue(player.inputs.empty())

                player._handle_event(LogEvent("world", "", data={"world": "new"}))
                await asyncio.wait_for(player.dispatcher._motion_task, 1)
                self.assertEqual(player.dispatcher._pose_values["right"], (0.0, 0.0, 0.0, 0.0))
                self.assertEqual(player.dispatcher._pose_values["neck"], (0.0, 0.0))
                self.assertNotIn("正在跨回合保持目标", player.dispatcher.body_state_text())
                self.assertEqual(len(llm.prompts), 3)
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_retries_an_incompatible_arm_command_with_the_configured_axis_syntax(self) -> None:
        async def scenario(
            wrong: str, rejected: str, idle: str, expected: list[str],
            corrected: str = "right_arm=600:0.40:0.60:0",
        ) -> None:
            class RepairArmLlm(_FakeLlm):
                async def stream(self, messages, _model=None):
                    self.prompts.append(messages)
                    if len(self.prompts) == 1:
                        yield f"<<silence {idle}{wrong}>>\n我已经抬手了。"
                    else:
                        yield f"<<silence {idle}{corrected}>>\n"

            cfg = load_config()
            cfg = replace(
                cfg,
                avatar=replace(
                    cfg.avatar, capabilities={"arms": True, "torso": True},
                    right_arm_axes=("Lift", "Bend", "Wrist"),
                    neck_horizontal_param="NeckYaw", neck_vertical_param="NeckPitch",
                    torso_horizontal_param="Twist", torso_vertical_param="Lean",
                    body_axes={"waist": ("Waist",), "pelvis": ("PelvisSide", "PelvisForward", "PelvisDrop")},
                ),
                memory=replace(cfg.memory, enabled=False),
            )
            llm = RepairArmLlm()
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            spoken = []
            player = Player(cfg, osc, llm, latency=LatencyLog(), on_speech=spoken.append, logger=lambda _: None)
            try:
                if idle:
                    await player.dispatcher.apply(parse_control_line("<<idle=still>>"))
                await player._run_turn([Input("右臂动一动", "你")])
                self.assertEqual(len(llm.prompts), 2)
                self.assertNotIn("arm=right:reach", llm.prompts[0][0]["content"])
                self.assertTrue(any(
                    f"{rejected} 未执行" in entry["content"] and "pose_path=" in entry["content"]
                    for entry in llm.prompts[1]
                ))
                self.assertEqual(spoken, [])
                trace = player.latency._recent[-1]
                self.assertIn("arm_format_retry", trace["marks_s"])
                self.assertEqual(len(trace["actions"]), 1)
                self.assertEqual(trace["actions"][0]["dispatched"], expected)
            finally:
                await player.dispatcher.aclose()
                player.memory.close()

        for args in (
            ("arm=right:raise", "arm=right:raise", "", ["right_arm"]),
            ("right_arm=650:0.8:0.6", "right_arm", "idle=free ", ["idle", "right_arm"]),
            (
                "pose_path=650:right_arm:0.6:0.4:0+neck:0.4:0:0", "pose_path", "", ["pose_path"],
                "pose_path=650:right_arm:0.6:0.4:0+neck:0.4:0",
            ),
            ("torso=twist_left:soft:650", "torso", "", ["pose_path"],
             "pose_path=650:torso:-0.4:0/650:torso:0.4:keep"),
            ("pelvis=600:-0.4/600:0.4", "pelvis", "", ["pelvis"],
             "pelvis=600:-0.4:keep:keep/600:0.4:keep:keep"),
        ):
            with self.subTest(control=args[0]):
                asyncio.run(scenario(*args))

    def test_arm_hold_feedback_continues_silently_from_the_same_pose(self) -> None:
        class ArmLlm(_FakeLlm):
            async def stream(self, messages, _model=None):
                self.prompts.append(messages)
                yield (
                    "<<silence right_arm=200:0.4:0.5:-0.3 "
                    "gaze=right:soft:800 move=back>>\n"
                )

        async def scenario() -> None:
            cfg = load_config()
            cfg = replace(
                cfg,
                avatar=replace(
                    cfg.avatar, right_arm_axes=("Lift", "Bend", "Wrist"),
                    capabilities={"arms": True, "gaze": True}, motion_tick_ms=10,
                ),
                memory=replace(cfg.memory, enabled=False),
            )
            spoken: list[str] = []
            llm = ArmLlm()
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            latency = LatencyLog()
            player = Player(cfg, osc, llm, on_speech=spoken.append, latency=latency, logger=lambda _: None)
            try:
                await player.dispatcher.apply(parse_control_line(
                    "<<activity=看手 right_arm=100:0.4:0.5:0.3/hold:1000>>"
                ))
                feedback = await asyncio.wait_for(player.inputs.get(), 0.5)
                assert feedback.arm_continuation is not None
                await player._run_turn([feedback])
                self.assertEqual(spoken, [])
                self.assertEqual(player.dispatcher._pose_paths["right"][1], (0.4, 0.5, 0.3))
                self.assertFalse(player.dispatcher.can_continue_arm(*feedback.arm_continuation))
                actions = latency._recent[-1]["actions"]
                self.assertEqual({action for receipt in actions for action in receipt["dispatched"]}, {"right_arm", "gaze"})
                self.assertTrue(any("保持目标姿势" in item["content"] for item in llm.prompts[0]))
                await asyncio.wait_for(player.dispatcher._motion_task, 1.5)
                self.assertEqual(player.dispatcher._pose_values["right"], (0.0, 0.0, 0.0))
            finally:
                await player.dispatcher.aclose()
                player.memory.close()

        asyncio.run(scenario())

    def test_motion_feedback_keeps_actions_and_suppresses_narration(self) -> None:
        class FeedbackLlm(_FakeLlm):
            async def stream(self, messages, _model=None):
                self.prompts.append(messages)
                replies = (
                    "<<neck=right:soft:400>>\n<<speech=ja>>振り向いたよ。\n<<display=zh>>我转过去了。",
                    "我再往前走。",
                    "<<action=none>>\n<<speech=ja>>聞いてるよ。\n<<display=zh>>我在听。",
                )
                yield replies[len(self.prompts) - 1]

        async def scenario() -> None:
            cfg = load_config()
            cfg = replace(
                cfg, chatbox=replace(cfg.chatbox, display_ms=0),
                avatar=replace(cfg.avatar, neck_horizontal_param="NeckYaw", neck_vertical_param="NeckPitch"),
                language=replace(cfg.language, display="zh", speech="ja"),
                tts=replace(cfg.tts, whole_turn=True),
                memory=replace(cfg.memory, enabled=False),
            )
            llm = FeedbackLlm()
            tts = _FakeTts()
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            spoken = []
            player = Player(cfg, osc, llm, tts=tts, on_speech=spoken.append,
                            latency=LatencyLog(), logger=lambda _: None)
            try:
                player._on_motion_settled("上一段输入已结束")
                await player._run_turn([player.inputs.get_nowait()])
                report = player.latency._recent[-1]
                self.assertEqual(report["actions"][0]["dispatched"], ["neck"])
                self.assertIn("motion_narration_suppressed", report["marks_s"])
                self.assertEqual(report["chars"], 0)

                player._on_motion_settled("等待你决定下一步")
                await player._run_turn([player.inputs.get_nowait()])
                self.assertEqual(len(llm.prompts), 2)
                self.assertEqual(player.latency._recent[-1]["actions"], [])
                self.assertEqual((spoken, tts.items), ([], []))
                self.assertEqual(player.memory.render(), [])
                self.assertFalse(any(address == "/chatbox/input" for _, address, _ in osc.sent))

                player._on_motion_settled("上一段输入已结束")
                await player._run_turn([player.inputs.get_nowait(), Input("你还在听吗？", "你")])
                self.assertEqual(spoken, ["我在听。"])
                self.assertEqual(tts.items, ["聞いてるよ。"])
            finally:
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()

        asyncio.run(scenario())

    def test_action_trace_distinguishes_blocked_move_and_dispatched_center(
        self,
    ) -> None:
        temp = ROOT / f".action-receipt-test-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [tts]
                    enabled = false

                    [memory]
                    enabled = false

                    [safety]
                    allow_move = false
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                _SilenceLlm(),
                latency=LatencyLog(),
                logger=lambda _message: None,
            )

            blocked_trace = TurnTrace(turn_id=1, user_text="move")
            center_trace = TurnTrace(turn_id=2, user_text="center")

            async def scenario() -> None:
                await player._dispatch_action(
                    ActionPlan(move="forward", power=0.5, ms=200),
                    blocked_trace,
                )
                await player._dispatch_action(
                    ActionPlan(
                        head="center",
                        head_power=0.6,
                        head_ms=200,
                    ),
                    center_trace,
                )
                await player.dispatcher.aclose()
                await player.llm.aclose()

            asyncio.run(scenario())

            self.assertIn("action_requested", blocked_trace.marks)
            self.assertIn("action_blocked", blocked_trace.marks)
            self.assertNotIn("action_sent", blocked_trace.marks)
            self.assertIn("action_requested", center_trace.marks)
            self.assertIn("action_sent", center_trace.marks)
            self.assertNotIn("action_blocked", center_trace.marks)
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_display_chinese_once_and_speak_full_turn_once_in_japanese(self) -> None:
        temp = ROOT / f".runtime-test-{os.getpid()}"
        temp.mkdir(exist_ok=True)
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [language]
                    display = "zh"
                    speech = "ja"

                    [chatbox]
                    display_ms = 0
                    flush_min_chars = 2
                    flush_min_interval_ms = 0

                    [tts]
                    enabled = true
                    provider = "gpt-sovits"
                    text_lang = "ja"
                    whole_turn = true

                    [memory]
                    enabled = false

                    [latency]
                    merge_window_ms = 0

                    [avatar]
                    gesture_params = { wave = "GestureWave" }
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _FakeLlm()
            events: list[object] = []
            tts = _FakeTts(on_wait=lambda: events.append("audio"))
            osc = VRChatOSC(
                cfg.osc,
                cfg.chatbox,
                dry_run=True,
                logger=lambda _message: None,
            )
            player = Player(
                cfg,
                osc,
                llm,
                tts=tts,
                on_speech=lambda text: events.append(("text", text)),
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            original_apply = player.dispatcher.apply

            async def tracked_apply(plan):
                events.append("action")
                return await original_apply(plan)

            player.dispatcher.apply = tracked_apply

            asyncio.run(player._run_turn([Input("你好", "Kai")]))

            self.assertEqual(
                events,
                [
                    "audio",
                    "action",
                    ("text", "哟，来啦。今天也一起玩。"),
                ],
            )
            self.assertEqual(llm.translation_inputs, [])
            self.assertEqual(tts.items, ["やあ、元気？"])
            self.assertFalse(tts.gates)
            prompt = "\n".join(
                item["content"] for item in llm.prompts[0]
            )
            self.assertIn("<<speech=ja>>", prompt)
            self.assertIn("<<display=zh>>", prompt)
            self.assertIn("默认使用自然、口语的日语语音稿", prompt)
            self.assertIn("`AI` 写成 `エーアイ`", prompt)
            self.assertIn("语音语言由你决定，但默认语音语言始终是日语", prompt)
            self.assertIn("off 只关闭 TTS 声音", prompt)
            self.assertIn("整轮不表达才用 `<<silence>>`", prompt)
            self.assertEqual(tts.languages, ["ja"])
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_speech_language_marker_controls_tts_per_turn(self) -> None:
        temp = ROOT / f".speech-language-test-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [language]
                    display = "zh"
                    speech = "ja"
                    allow_runtime_switch = true

                    [chatbox]
                    display_ms = 0
                    flush_min_chars = 2
                    flush_min_interval_ms = 0

                    [tts]
                    enabled = true
                    provider = "gpt-sovits"
                    text_lang = "ja"
                    whole_turn = true

                    [memory]
                    enabled = false

                    [latency]
                    merge_window_ms = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _EnglishLlm()
            tts = _FakeTts()
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                llm,
                tts=tts,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            asyncio.run(
                player._run_turn([Input("接下来用英语说。", "Kai")])
            )
            self.assertEqual(tts.items, ["Hello, I can see you."])
            self.assertEqual(tts.languages, ["en"])
            parts = split_reply(
                "<<speech=en>>\nHello.\n<<display=zh>>\n你好。"
            )
            self.assertIsNotNone(parts)
            assert parts is not None
            self.assertEqual(parts.speech_language, "en")
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_malformed_bilingual_reply_does_not_feed_text_to_wrong_tts_language(
        self,
    ) -> None:
        temp = ROOT / f".speech-format-guard-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [language]
                    display = "zh"
                    speech = "ja"

                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = true
                    provider = "gpt-sovits"
                    text_lang = "ja"
                    whole_turn = true

                    [memory]
                    enabled = false

                    [latency]
                    merge_window_ms = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            tts = _FakeTts()
            spoken: list[str] = []
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                _FakeLlm(dual_language=False),
                tts=tts,
                on_speech=spoken.append,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )

            asyncio.run(player._run_turn([Input("你好", "Kai")]))

            self.assertEqual(spoken, ["你好，我在听。"])
            self.assertEqual(tts.items, [])
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_malformed_bilingual_reply_is_repaired_once(self) -> None:
        temp = ROOT / f".speech-format-repair-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [language]
                    display = "zh"
                    speech = "ja"

                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = true
                    provider = "gpt-sovits"
                    text_lang = "ja"
                    whole_turn = true

                    [memory]
                    enabled = false

                    [latency]
                    merge_window_ms = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _RepairingLlm()
            tts = _FakeTts()
            spoken: list[str] = []
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                llm,
                tts=tts,
                on_speech=spoken.append,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )

            asyncio.run(player._run_turn([Input("随便聊聊", "Kai")]))

            self.assertEqual(len(llm.prompts), 2)
            self.assertEqual(llm.prompts[-1][-1]["content"], "原意保持不变的正文。")
            self.assertEqual(spoken, ["原意保持不变的正文。"])
            self.assertEqual(tts.items, ["原意保持不变的正文。"])
            self.assertEqual(tts.languages, ["zh"])
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_stale_speech_rewrite_never_replaces_the_fresh_reply(self) -> None:
        temp = ROOT / f".speech-stale-rewrite-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [language]
                    display = "zh"
                    speech = "ja"

                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = true
                    provider = "gpt-sovits"
                    text_lang = "ja"
                    whole_turn = true

                    [memory]
                    enabled = false

                    [latency]
                    merge_window_ms = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _StaleSpeechRewriteLlm()
            tts = _FakeTts()
            spoken: list[str] = []
            logs: list[str] = []
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                llm,
                tts=tts,
                on_speech=spoken.append,
                latency=LatencyLog(),
                logger=logs.append,
            )

            asyncio.run(player._run_turn([Input("随便聊聊", "Kai")]))

            # 改写跑偏时必须保留这一轮的新回答，也不能把旧话送去朗读。
            self.assertEqual(spoken, ["这一轮才该显示的新回答。"])
            self.assertEqual(tts.items, [])
            self.assertFalse(any("上一轮那句旧回答" in line for line in spoken))
            # 改写请求只带这一句，不带整段对话；否则模型会去“修复”上一轮。
            rewrites = [
                prompt
                for prompt in llm.prompts
                if "语音稿改写器" in prompt[0].get("content", "")
            ]
            self.assertEqual(len(rewrites), 1)
            self.assertEqual(len(rewrites[0]), 2)
            self.assertEqual(rewrites[0][1]["content"], "这一轮才该显示的新回答。")
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_missing_speech_language_falls_back_to_auto_not_japanese(self) -> None:
        temp = ROOT / f".speech-auto-fallback-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [language]
                    display = "zh"
                    speech = "ja"

                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = true
                    provider = "gpt-sovits"
                    text_lang = "ja"
                    whole_turn = true

                    [memory]
                    enabled = false

                    [latency]
                    merge_window_ms = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            tts = _FakeTts()
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                _NoSpeechLanguageMarkerLlm(),
                tts=tts,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )

            asyncio.run(player._run_turn([Input("你好", "Kai")]))

            self.assertEqual(tts.items, ["Hello, I can hear you."])
            self.assertEqual(tts.languages, ["auto"])
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_player_wording_does_not_override_model_language_choice(self) -> None:
        temp = ROOT / f".speech-autonomy-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [language]
                    display = "zh"
                    speech = "ja"
                    allow_runtime_switch = true

                    [chatbox]
                    display_ms = 0
                    flush_min_chars = 2
                    flush_min_interval_ms = 0

                    [tts]
                    enabled = true
                    provider = "gpt-sovits"
                    text_lang = "ja"
                    whole_turn = true

                    [memory]
                    enabled = false

                    [latency]
                    merge_window_ms = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _JapaneseChoiceLlm()
            tts = _FakeTts()
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                llm,
                tts=tts,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            asyncio.run(
                player._run_turn([Input("这一句改用中文说。", "Kai")])
            )

            self.assertEqual(tts.items, ["おや、また会ったね。"])
            self.assertEqual(tts.languages, ["ja"])
            self.assertEqual(llm.translation_inputs, [])
            prompt = "\n".join(
                item["content"] for item in llm.prompts[0]
            )
            self.assertIn("语音语言由你决定，但默认语音语言始终是日语", prompt)
            self.assertIn("不会因为玩家某句话替你切换语言", prompt)
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_voice_off_persists_then_voice_on_restores_tts(self) -> None:
        temp = ROOT / f".voice-control-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [language]
                    display = "zh"
                    speech = "ja"

                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = true
                    provider = "gpt-sovits"
                    whole_turn = true
                    allow_runtime_voice_control = true

                    [memory]
                    enabled = false

                    [latency]
                    merge_window_ms = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _VoiceControlLlm()
            tts = _FakeTts()
            spoken: list[str] = []
            osc = VRChatOSC(
                cfg.osc,
                cfg.chatbox,
                dry_run=True,
                logger=lambda _message: None,
            )
            player = Player(
                cfg,
                osc,
                llm,
                tts=tts,
                on_speech=spoken.append,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )

            asyncio.run(player._run_turn([Input("先别说。", "Kai")]))
            self.assertFalse(player._voice_output_enabled)
            self.assertEqual(tts.interrupts, 1)
            self.assertEqual(tts.items, [])
            self.assertEqual(spoken, ["待会儿见。"])
            self.assertTrue(
                any(
                    address == "/chatbox/input"
                    and args
                    and args[0] == "待会儿见。"
                    for _stamp, address, args in osc.sent
                )
            )

            llm.voice = "on"
            asyncio.run(player._run_turn([Input("可以开口了。", "Kai")]))
            self.assertTrue(player._voice_output_enabled)
            self.assertEqual(tts.items, ["またね。"])
            self.assertEqual(tts.languages, ["ja"])

            second_prompt = "\n".join(
                item["content"] for item in llm.prompts[1]
            )
            self.assertIn("语音输出当前是关闭", second_prompt)
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_voice_control_cannot_override_disabled_boundary(self) -> None:
        temp = ROOT / f".voice-boundary-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [language]
                    display = "zh"
                    speech = "ja"

                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = true
                    provider = "gpt-sovits"
                    whole_turn = true
                    allow_runtime_voice_control = false

                    [memory]
                    enabled = false

                    [latency]
                    merge_window_ms = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _VoiceControlLlm()
            tts = _FakeTts()
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                llm,
                tts=tts,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )

            asyncio.run(player._run_turn([Input("先别说。", "Kai")]))

            self.assertTrue(player._voice_output_enabled)
            self.assertEqual(tts.interrupts, 0)
            self.assertEqual(tts.items, ["またね。"])
            prompt = "\n".join(
                item["content"] for item in llm.prompts[0]
            )
            self.assertIn("不允许改变语音开关", prompt)
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_model_receives_core_memory_before_optional_lookup(self) -> None:
        temp = ROOT / f".lookup-test-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    f"""
                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = false

                    [memory]
                    enabled = true
                    db_path = "{(temp / 'memory.sqlite3').as_posix()}"
                    settings_dir = "{(temp / 'settings').as_posix()}"
                    recent_turns = 100

                    [latency]
                    merge_window_ms = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _LookupLlm()
            spoken: list[str] = []
            osc = VRChatOSC(
                cfg.osc,
                cfg.chatbox,
                dry_run=True,
                logger=lambda _message: None,
            )
            player = Player(
                cfg,
                osc,
                llm,
                on_speech=spoken.append,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            player.memory.remember_fact(
                "用户称呼（名字）",
                "UserA",
                source="test",
                confidence=1.0,
            )

            asyncio.run(player._run_turn([Input("请帮我确认一件事。", "Kai")]))

            self.assertEqual(len(llm.calls), 2)
            first_prompt = "\n".join(
                item["content"] for item in llm.calls[0]
            )
            second_prompt = "\n".join(
                item["content"] for item in llm.calls[1]
            )
            self.assertIn("当前认知", first_prompt)
            self.assertIn("UserA", first_prompt)
            self.assertIn("本轮主动查询结果", second_prompt)
            self.assertIn("UserA", second_prompt)
            self.assertEqual(spoken, ["UserA。"])
            player.memory.close()
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_memory_question_receives_fact_without_waiting_for_lookup(self) -> None:
        temp = ROOT / f".lookup-on-demand-test-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    f"""
                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = false

                    [memory]
                    enabled = true
                    db_path = "{(temp / 'memory.sqlite3').as_posix()}"
                    settings_dir = "{(temp / 'settings').as_posix()}"
                    recent_turns = 100

                    [latency]
                    merge_window_ms = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _LookupLlm()
            spoken: list[str] = []
            osc = VRChatOSC(
                cfg.osc,
                cfg.chatbox,
                dry_run=True,
                logger=lambda _message: None,
            )
            player = Player(
                cfg,
                osc,
                llm,
                on_speech=spoken.append,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            player.memory.remember_fact(
                "用户称呼（名字）",
                "UserA",
                source="test",
                confidence=1.0,
            )

            asyncio.run(player._run_turn([Input("我叫什么名字？", "Kai")]))

            self.assertEqual(len(llm.calls), 2)
            first_prompt = "\n".join(
                item["content"] for item in llm.calls[0]
            )
            second_prompt = "\n".join(
                item["content"] for item in llm.calls[1]
            )
            self.assertNotIn("本轮主动查询结果", first_prompt)
            self.assertIn("当前认知", first_prompt)
            self.assertIn("UserA", first_prompt)
            self.assertIn("本轮主动查询结果", second_prompt)
            self.assertIn("UserA", second_prompt)
            self.assertEqual(spoken, ["UserA。"])
            player.memory.close()
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_all_audio_is_sent_to_ai_without_name_or_duplicate_gate(self) -> None:
        temp = ROOT / f".stt-test-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [stt]
                    enabled = true
                    speaker_label = "朋友"

                    [attention]
                    mode = "sense"

                    [tts]
                    enabled = false

                    [memory]
                    enabled = false
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                _FakeLlm(),
                latency=LatencyLog(),
                logger=lambda _message: None,
            )

            player._on_stt_transcript("今天天气不错", "zh")
            first = player.inputs.get_nowait()
            self.assertEqual(first.speaker, "朋友")
            self.assertEqual(first.text, "今天天气不错")
            self.assertFalse(first.addressed)

            player._on_stt_transcript("今天天气不错", "zh")
            second = player.inputs.get_nowait()
            self.assertEqual(second.text, "今天天气不错")
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_ambient_audio_can_end_in_ai_chosen_silence_without_typing(self) -> None:
        temp = ROOT / f".ambient-attention-test-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [attention]
                    mode = "sense"

                    [tts]
                    enabled = false

                    [memory]
                    enabled = false
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _SilenceLlm()
            osc = VRChatOSC(
                cfg.osc,
                cfg.chatbox,
                dry_run=True,
                logger=lambda _message: None,
            )
            player = Player(
                cfg,
                osc,
                llm,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )

            asyncio.run(
                player._run_turn(
                    [
                        Input(
                            "别人的背景聊天",
                            "VRChat玩家",
                            source="stt",
                            addressed=False,
                        )
                    ]
                )
            )

            self.assertEqual(len(llm.calls), 1)
            prompt = "\n".join(
                item["content"] for item in llm.calls[0]
            )
            self.assertIn("听觉处境", prompt)
            self.assertIn("无需有人先叫名字", prompt)
            self.assertIn("<<silence>>", prompt)
            self.assertFalse(
                any(
                    address == "/chatbox/typing" and args == (True,)
                    for _stamp, address, args in osc.sent
                )
            )
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_ambient_audio_shows_typing_only_after_ai_chooses_reply(self) -> None:
        temp = ROOT / f".ambient-reply-test-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [attention]
                    mode = "sense"

                    [tts]
                    enabled = false

                    [memory]
                    enabled = false
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _AmbientReplyLlm()
            osc = VRChatOSC(
                cfg.osc,
                cfg.chatbox,
                dry_run=True,
                logger=lambda _message: None,
            )
            player = Player(
                cfg,
                osc,
                llm,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )

            asyncio.run(
                player._run_turn(
                    [
                        Input(
                            "这句话好像可以让 AI 加入",
                            "VRChat玩家",
                            source="stt",
                            addressed=False,
                        )
                    ]
                )
            )

            self.assertEqual(len(llm.calls), 1)
            self.assertTrue(
                any(
                    address == "/chatbox/typing" and args == (True,)
                    for _stamp, address, args in osc.sent
                )
            )
            self.assertTrue(
                any(
                    address == "/chatbox/input"
                    for _stamp, address, _args in osc.sent
                )
            )
            self.assertFalse(player.inputs.qsize())
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_ai_can_choose_silence_without_tts_or_bubble(self) -> None:
        temp = ROOT / f".silence-test-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [tts]
                    enabled = false

                    [memory]
                    enabled = false
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            spoken: list[str] = []
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                _SilenceLlm(),
                on_speech=spoken.append,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )

            asyncio.run(player._run_turn([Input("我听见了", "Kai")]))

            self.assertEqual(spoken, [])
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_bilingual_reply_sections_are_parsed_without_marker_leakage(self) -> None:
        parts = split_reply(
            "<<emotion=happy>>\n"
            "<<speech=ja>>\n"
            "うん、面白いね。\n"
            "<<display=zh>>\n"
            "嗯，挺有意思的。"
        )
        self.assertIsNotNone(parts)
        assert parts is not None
        self.assertEqual(parts.speech, "うん、面白いね。")
        self.assertEqual(parts.display, "嗯，挺有意思的。")

    def test_same_display_and_speech_language_needs_no_translation(self) -> None:
        temp = ROOT / f".same-language-test-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [language]
                    display = "zh"
                    speech = "zh"

                    [chatbox]
                    display_ms = 0
                    flush_min_chars = 2
                    flush_min_interval_ms = 0

                    [tts]
                    enabled = true
                    provider = "gpt-sovits"
                    whole_turn = true

                    [memory]
                    enabled = false

                    [latency]
                    merge_window_ms = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _FakeLlm(dual_language=False)
            tts = _FakeTts()
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                llm,
                tts=tts,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )

            asyncio.run(player._run_turn([Input("你好", "Kai")]))

            self.assertEqual(llm.translation_inputs, [])
            self.assertEqual(tts.items, ["你好，我在听。"])
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_completed_inputs_do_not_wait_for_another_message(self) -> None:
        temp = ROOT / f".voice-merge-test-{os.getpid()}"
        shutil.rmtree(temp, ignore_errors=True)
        temp.mkdir()
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [tts]
                    enabled = false

                    [memory]
                    enabled = false

                    [latency]
                    merge_window_ms = 600
                    voice_merge_window_ms = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                _FakeLlm(),
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            async def scenario():
                for first in (Input("语音", "玩家", source="stt"),
                              Input("", "", source="presence"),
                              Input("回车", "你", addressed=True),
                              Input("已等过", "玩家", source="chat", ts=time.monotonic() - 1)):
                    self.assertEqual(await asyncio.wait_for(player._merge([first]), 0.2), [first])
                chat = Input("聊天", "玩家", source="chat")
                player.feed("回车")
                merged = await asyncio.wait_for(player._merge([chat]), 0.2)
                self.assertEqual([item.text for item in merged], ["聊天", "回车"])
                chat = Input("聊天", "玩家", source="chat")
                speech = Input("插一句", "玩家", source="stt")
                asyncio.get_running_loop().call_soon(player.inputs.put_nowait, speech)
                self.assertEqual(await asyncio.wait_for(player._merge([chat]), 0.2), [chat, speech])

            asyncio.run(scenario())
        finally:
            shutil.rmtree(temp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
