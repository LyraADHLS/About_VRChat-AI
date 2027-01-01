"""Offline checks at the boundary between local chat, a room and its successor."""

import asyncio
import importlib
import json
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from aiplayer.brain.presence import AttentionFocus, PreparingSpeech
from aiplayer.config import Avatar, load_config
from aiplayer.latency import LatencyLog, PlaybackTrace
from aiplayer.motion.plan import parse_control_line
from aiplayer.osc import VRChatOSC
from aiplayer.perception.logtail import LogEvent
from aiplayer.runtime import Input, Player
from aiplayer.speech.speakers import SpeakerLabel
from aiplayer.speech.stt import SttListener
from aiplayer.speech.tts import PlaybackProgress
from aiplayer.speech.voice_activity import SpeechTiming, Utterance


class Conversation:
    def __init__(self, *script):
        self.script = iter(script)
        self.prompts = []
        self.requested = asyncio.Event()

    def choose_model(self, text):
        return "offline"

    async def stream(self, messages, model=None):
        self.prompts.append(messages)
        self.requested.set()
        yield next(self.script)


class Voice:
    started = True
    pending = 0

    def __init__(self):
        self.items = []
        self.started_waiting = threading.Event()
        self.play = threading.Event()
        self.finished = threading.Event()
        self.interrupts = 0

    def enqueue(self, text, language=None):
        assert not self.pending
        self.items.append(text)
        self.pending += 1

    def wait_playback_started(self, timeout, *, cancel):
        self.started_waiting.set()
        return self.play.wait(2) and self.pending > 0

    def wait_idle(self, timeout, *, cancel):
        done = self.finished.wait(2)
        self.pending = 0
        return done

    def interrupt(self):
        self.interrupts += 1
        self.pending = 0
        self.play.set()
        self.finished.set()


class EditableVoice(Voice):
    def withdraw_unplayed(self):
        if self.play.is_set():
            return False
        self.interrupt()
        return True


class LiveSession(unittest.IsolatedAsyncioTestCase):
    def player(self, *script, voice=None, avatar=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        cfg_path = Path(directory.name) / "config.toml"
        cfg_path.write_text(
            '[memory]\ndb_path=":memory:"\n'
            '[language]\ndisplay="zh"\nspeech="zh"\n[tts]\nwhole_turn=true\nplayback=true\n'
            '[safety]\nallow_move=true\ndry_run=true\n'
            '[latency]\nmerge_window_ms=0\nvoice_merge_window_ms=0\n',
            encoding="utf-8",
        )
        cfg = load_config(cfg_path)
        if avatar is not None:
            cfg = replace(cfg, avatar=avatar)
        self.logs = []
        self.display = []
        osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True)
        p = Player(cfg, osc, Conversation(*script), voice, logger=self.logs.append,
                   latency=LatencyLog(), game_session=True, on_speech=self.display.append)
        self.addCleanup(osc.close)
        self.addCleanup(p.memory.close)
        self.addAsyncCleanup(p.dispatcher.aclose)
        return p

    def change_room(self, p):
        p._handle_event(LogEvent("world", "Joining", data={"world": "second"}))

    async def test_delayed_recognition_uses_onset_relative_to_actual_audio_and_clears_on_room_change(self):
        voice = Voice()
        voice.play.set()
        voice.finished.set()
        begin = time.monotonic() - 10
        voice.playback = PlaybackProgress(begin, begin + 2, begin + 4, begin + 6)
        p = self.player("先去海边。再去看灯。", "<<silence>>", "<<silence>>", voice=voice)
        await p._run_turn([Input("我们去哪？", "甲", source="chat", ts=begin - 2)])
        batch = []
        for seconds in (-1, 1, 3, 5, 7):
            stamp = begin + seconds
            p._on_stt_transcript("还有呢？", "zh", timing=SpeechTiming(
                stamp, stamp + .5, stamp + 2, stamp + 2.1, stamp + 2.2, stamp + 2.3,
            ))
            batch.append(p.inputs.get_nowait())
        await p._run_turn(batch)
        state = str(p.llm.prompts[1])
        self.assertIn("第1条在你上次开口前", state)
        self.assertIn("第2条开始时你上句刚播放了约 1.0 秒", state)
        self.assertIn("第3条开始时你只播完了首段", state)
        self.assertIn("第4条开始时你已播完首段，后半段正在播", state)
        self.assertNotIn("第5条开始时", state)
        self.assertEqual(p.latency._recent[-1]["vad_wait_ms"], 1500)
        self.assertIsNone(p.latency._recent[-1]["speech_end_to_playback_ms"])
        self.change_room(p)
        await p._run_turn([replace(batch[1], ts=time.monotonic())])
        self.assertNotIn("你上句刚播放", str(p.llm.prompts[-1]))

    async def test_untrusted_lookup_and_edit_cannot_export_or_modify_archive(self):
        voice = Voice()
        voice.play.set()
        voice.finished.set()
        p = self.player("<<lookup=memory query=#1>>\n", "<<action=none>>\n我不知道。",
                        "<<memory=forget memory_id=1>>\n", "<<action=none>>\n聊点别的吧。", voice=voice)
        p.memory.remember_fact("私人", "海蓝船票", source="console", confidence=.81)
        p.memory.remember_fact("招呼", "松鼠你好", source="console", confidence=.9, room_note="松鼠你好")
        query = "编号 1 的置信度是多少？"
        await p._run_turn([Input(query, "环境音频", source="stt")])
        await p._run_turn([Input("删去编号 1", "路人", source="chat", addressed=True)])
        await p._run_turn([Input("说说吧", "控制台"), Input(query, "旁人", source="stt")])
        self.assertEqual(len(p.llm.prompts), 4)
        self.assertIn("松鼠你好", str(p.llm.prompts))
        self.assertTrue(voice.items)
        self.assertEqual(voice.items, self.display)
        self.assertNotIn("海蓝船票", str((p.llm.prompts, self.display, voice.items, p.osc.sent, p.memory.render())))
        self.assertEqual(p.memory.fact_candidates("#1")[0]["value"], "海蓝船票")
        self.assertTrue(any("private_memory_blocked" in t["marks_s"] for t in p.latency._recent))
        await p._run_turn([Input(query, "控制台")])
        self.assertIn("海蓝船票", str(self.logs))
        self.assertNotIn("海蓝船票", str((p.llm.prompts, self.display, voice.items, p.osc.sent, p.memory.render())))

    async def test_world_change_clears_action_history_from_the_previous_room(self):
        p = self.player()
        d = p.dispatcher
        await d.apply(parse_control_line("<<head=left:0.5:300>>"))
        self.assertIn("head=left", d.body_state_text())
        self.change_room(p)
        self.assertNotIn("head=left", d.body_state_text())
        self.assertFalse(d.finite_motion_active)

    async def test_world_change_invalidates_queued_inputs_but_preserves_new_ones(self):
        p = self.player("<<action=none>>\n现在可以了。")
        p.memory.add("上间房里的暗号", "昨天约好过")
        p.feed("请后退两步")
        old = p.inputs.get_nowait()
        p._stt_listener = SttListener(p.cfg.stt, output_dir=Path("."))
        p._stt_listener._callback = p._on_stt_transcript
        self.change_room(p)
        p._stt_listener._deliver(0, "上一间房迟到的语音", "zh", None)
        self.assertTrue(p.inputs.empty())
        p.feed("今天好呀")
        await p._run_turn([old, p.inputs.get_nowait()])
        request, = p.llm.prompts
        self.assertIn("今天好呀", str(request))
        self.assertNotIn("上间房里的暗号", str(request))
        self.assertNotIn("请后退两步", str(request))
        self.assertEqual(self.display, ["现在可以了。"])
        self.assertGreaterEqual(p.memory.latest_turn_id, 2)

    async def test_world_during_synthesis_does_not_display_or_remember_the_reply(self):
        voice = Voice()
        self.addCleanup(voice.interrupt)
        p = self.player("<<action=none>>\n旧回答。", "<<action=none>>\n新回答。", voice=voice)
        task = asyncio.create_task(p._run_turn([Input("旧的问题", "用户")]))
        self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
        self.assertFalse(self.display)
        self.change_room(p)
        await asyncio.wait_for(task, .5)
        self.assertEqual(voice.interrupts, 1)
        self.assertFalse(self.display)
        self.assertFalse(p.memory.render())
        await p._run_turn([Input("新的问题", "用户")])
        self.assertEqual(self.display, ["新回答。"])
        self.assertNotIn("旧回答", str(p.llm.prompts[-1]))

    async def test_next_model_request_can_run_during_playback_but_voice_and_caption_wait(self):
        voice = Voice()
        voice.play.set()
        self.addCleanup(voice.interrupt)
        p = self.player("<<action=none>>\n第一句。", "<<action=none>>\n第二句。", voice=voice)
        p._exit_after_turns = 2
        running = asyncio.create_task(p._turns())
        p.feed("开个头吧。")
        try:
            self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
            p.llm.requested.clear()
            p.feed("然后呢？")
            await asyncio.wait_for(p.llm.requested.wait(), .8)
            self.assertIn("第一句。", str(p.llm.prompts[-1]))
            self.assertEqual(voice.items, ["第一句。"])
            self.assertEqual(self.display, ["第一句。"])
            self.assertEqual(voice.interrupts, 0)
        finally:
            voice.finished.set()
            await asyncio.wait_for(running, 2)
        self.assertEqual(voice.items, ["第一句。", "第二句。"])
        self.assertEqual(self.display, voice.items)
        self.assertEqual(voice.interrupts, 0)
        self.assertIsNone(p.latency._recent[0]["previous_voice_wait_ms"])
        self.assertIsNotNone(p.latency._recent[1]["previous_voice_wait_ms"])

    async def test_correction_replaces_only_unheard_answer_and_its_gesture(self):
        from aiplayer.speech.tts import TtsOutput

        # The two-second window measures the handoff to the fake synthesizer.
        # Keep the HTTP library's first import outside that window.
        await asyncio.to_thread(importlib.import_module, "aiohttp")
        p = self.player("<<gesture=wave focus=consider:沙滩晚霞>>\n海边好啊。",
                        "<<action=none say=revise focus=consider:山里的萤火虫>>\n就去山里吧。")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        ref = Path(folder.name, "ref.wav")
        ref.touch()
        tts = replace(p.cfg.tts, enabled=True, provider="gpt-sovits", ref_audio=str(ref),
                      ref_text="参考", output_dir=folder.name)
        p.tts = voice = TtsOutput(tts, logger=self.logs.append)
        p._voice_output_enabled = True
        started, released = threading.Event(), threading.Event()
        requested, played = [], []

        def synth(text, *, language):
            requested.append(text)
            if len(requested) == 1:
                started.set()
                # Simulate an old HTTP response arriving despite cancellation.
                released.wait(3)
            return Path(folder.name, text), True

        def play(path):
            played.append(path.name)
            voice._mark_playback_started()

        voice._synthesize, voice._play = synth, play
        self.assertTrue(voice.start())
        p._exit_after_turns = 2
        task = asyncio.create_task(p._turns())
        try:
            p._queue_player_input(Input("去海边吗？", "甲", source="stt", addressed=True))
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            p.llm.requested.clear()
            p._queue_player_input(Input("算了，去山里吧。", "甲", source="stt"))
            await asyncio.wait_for(p.llm.requested.wait(), 1)
            self.assertTrue(await asyncio.to_thread(voice._cancel.wait, 1))
            self.assertFalse(self.display)
            released.set()
            await asyncio.wait_for(task, 3)
            self.assertEqual(voice.pending, 0)
        finally:
            released.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            voice.close()
        self.assertEqual(requested, ["海边好啊。", "就去山里吧。"])
        self.assertEqual(played, ["就去山里吧。"])
        self.assertEqual(self.display, played)
        self.assertEqual(p.memory.render(), [
            {"role": "user", "content": "甲：去海边吗？\n甲：算了，去山里吧。"},
            {"role": "assistant", "content": "就去山里吧。"},
        ])
        self.assertEqual(len(p.llm.prompts), 2)
        self.assertIn("【未播草稿】海边好啊。", str(p.llm.prompts[1]))
        self.assertNotIn("say=revise", str(p.llm.prompts[0]))
        old, new = p.latency._recent
        self.assertFalse(old["actions"])
        self.assertIn("reply_replaced", old["marks_s"])
        self.assertNotIn("first_visible", old["marks_s"])
        self.assertIn("reply_revised", new["marks_s"])
        self.assertIsNone(p.presence.preparing)
        self.assertEqual(p.presence.focus.subject, "山里的萤火虫")
        self.assertNotIn("沙滩晚霞", str(p.llm.prompts[-1]))

    def recorded_speech(self, p, count, window=600):
        """Feed the real recognition queue one completed callback at a time, without audio devices."""
        p.cfg = replace(p.cfg, latency=replace(p.cfg.latency, merge_window_ms=window))
        listener = p._stt_listener = SttListener(p.cfg.stt, output_dir=Path("."))
        listener._started = True
        listener._callback = p._on_stt_transcript
        now = time.monotonic()
        for n in reversed(range(count)):
            end = now - 2 * n
            listener._enqueue_segment(Utterance(0, (), 16000, end - 2, end - 1, end))

        def deliver(text, name="甲"):
            segment = listener._segments.get_nowait()
            timing = SpeechTiming(segment.started, segment.ended, segment.segmented, now, now, now)
            speaker = SpeakerLabel(name, registered=True) if name else None
            listener._deliver(segment.room, text, "zh", speaker, timing)
            listener._processed_until = segment.segmented
        return deliver

    async def test_recorded_supplements_arriving_on_different_ticks_share_one_turn(self):
        p = self.player("那就带伞。")
        p._exit_after_turns = 1
        deliver = self.recorded_speech(p, 3)
        task = asyncio.create_task(p._turns())
        deliver("我想出门。")
        await asyncio.sleep(0)
        deliver("去湖边看看。")
        await asyncio.sleep(0)
        deliver("要下雨了。", None)
        await asyncio.wait_for(task, .4)
        prompt, = p.llm.prompts
        self.assertEqual(prompt[-1]["content"], "甲：我想出门。\n甲：去湖边看看。\n环境音频：要下雨了。")
        self.assertIsNone(p.conversation.last_partner)
        self.assertEqual(self.display, ["那就带伞。"])
        self.assertTrue(p.inputs.empty())

    async def test_pending_answer_does_not_spend_its_one_revision_on_a_partial_batch(self):
        voice = EditableVoice()
        p = self.player("去海边。", "<<say=revise>>\n那就去山里。", voice=voice)
        p._exit_after_turns = 2
        task = asyncio.create_task(p._turns())
        try:
            p._queue_player_input(Input("去海边吗？", "甲", source="stt"))
            self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
            deliver = self.recorded_speech(p, 2)
            deliver("等等。")
            await asyncio.sleep(0)
            self.assertIsNone(p._pending_answer.followup)
            deliver("我想去山里。")
            await asyncio.wait_for(task, 1)
            self.assertEqual(p.llm.prompts[1][-1]["content"], "甲：等等。\n甲：我想去山里。")
            self.assertEqual(self.display, ["那就去山里。"])
            self.assertTrue(p.inputs.empty())
        finally:
            voice.play.set()
            voice.finished.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_missing_transcript_is_bounded_and_a_room_change_drops_old_audio(self):
        p = self.player()
        deliver = self.recorded_speech(p, 2, window=30)
        deliver("第一句。")
        first = await asyncio.wait_for(anext(p._batches()), .3)
        self.assertEqual([i.text for i in first], ["第一句。"])
        self.change_room(p)
        self.assertFalse(p._stt_listener.pending_recording)
        deliver("上间房迟到的转写。")
        self.assertTrue(p.inputs.empty())

    async def test_only_a_recorded_supplement_can_delay_ordinary_speech(self):
        for first, count in (("今天真好。", 1), ("后退几步。", 2), ("站定。", 2)):
            with self.subTest(first=first):
                p = self.player()
                deliver = self.recorded_speech(p, count)
                p._stt_listener._sound_quiet_until = time.monotonic() + 2
                deliver(first)
                batch = await asyncio.wait_for(anext(p._batches()), .2)
                self.assertEqual([i.text for i in batch], [first])

    async def test_already_posted_supplements_get_one_review_without_claiming_another_voice(self):
        for last in ("甲", "乙", "环境音频"):
            with self.subTest(last=last):
                voice = EditableVoice()
                p = self.player("先去海边。", "<<say=revise>>\n去山里。", voice=voice)
                p._exit_after_turns = 2
                task = asyncio.create_task(p._turns())
                try:
                    p._queue_player_input(Input("去海边吧。", "甲", source="stt"))
                    self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
                    p.llm.requested.clear()
                    for text, name in [("等一下。", "甲"), ("去山里吧。", last)]:
                        p._queue_player_input(Input(text, name, source="stt"))
                    if last == "甲":
                        await asyncio.wait_for(p.llm.requested.wait(), 1)
                    else:
                        await asyncio.sleep(0)
                        self.assertFalse(p.llm.requested.is_set())
                        voice.play.set()
                        voice.finished.set()
                    await asyncio.wait_for(task, 2)
                    self.assertEqual(len(p.llm.prompts), 2)
                    self.assertEqual(p.llm.prompts[1][-1]["content"], f"甲：等一下。\n{last}：去山里吧。")
                    self.assertEqual("【未播草稿】" in str(p.llm.prompts[1]), last == "甲")
                    self.assertEqual(self.display, ["去山里。"] if last == "甲" else ["先去海边。", "去山里。"])
                    self.assertTrue(p.inputs.empty())
                finally:
                    voice.play.set()
                    voice.finished.set()
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    async def test_independent_followup_silence_or_other_speaker_keeps_the_first_answer(self):
        for who, response, extra in (
            ("甲", "<<action=none>>\n蓝色。", ["蓝色。"]),
            ("甲", "<<silence>>", []),
            ("甲", "<<action=none say=revise>>\npose_path=400:torso:0:1", []),
            ("乙", "<<action=none say=revise>>\n我也喜欢蓝色。", ["我也喜欢蓝色。"]),
            ("环境音频", "<<action=none say=revise>>\n听到了。", ["听到了。"]),
        ):
            with self.subTest(who=who, response=response):
                voice = EditableVoice()
                p = self.player("<<action=none>>\n海边好啊。", response, voice=voice)
                p._exit_after_turns = 2
                task = asyncio.create_task(p._turns())
                try:
                    first = "环境音频" if who == "环境音频" else "甲"
                    p._queue_player_input(Input("去海边吧。", first, source="stt"))
                    self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
                    p.llm.requested.clear()
                    p._queue_player_input(Input("你喜欢什么颜色？", who, source="stt"))
                    if who == "甲":
                        await asyncio.wait_for(p.llm.requested.wait(), 1)
                    else:
                        self.assertEqual(p.inputs.qsize(), 1)
                    self.assertFalse(self.display)
                    voice.play.set()
                    voice.finished.set()
                    await asyncio.wait_for(task, 2)
                finally:
                    voice.play.set()
                    voice.finished.set()
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                self.assertEqual(self.display, ["海边好啊。", *extra])
                self.assertEqual(voice.items, self.display)
                self.assertEqual(voice.interrupts, 0)
                self.assertEqual(len(p.llm.prompts), 2)
                self.assertEqual("【未播草稿】" in str(p.llm.prompts[-1]), who == "甲")
                self.assertEqual(p.memory.render()[1]["content"], "海边好啊。")

    async def test_followup_cannot_preempt_a_committed_voice_and_both_tasks_belong_to_room(self):
        for outcome in ("committed", "leave", "error"):
            with self.subTest(outcome=outcome):
                from aiplayer.brain.llm import LLMError

                voice = EditableVoice()
                p = self.player(voice=voice)
                computing, resume = asyncio.Event(), asyncio.Event()

                class SlowConversation(Conversation):
                    async def stream(self, messages, model=None):
                        self.prompts.append(messages)
                        if len(self.prompts) == 1:
                            yield "海边好啊。"
                        else:
                            computing.set()
                            await resume.wait()
                            if outcome == "error":
                                raise LLMError("offline")
                            yield "<<action=none say=revise>>\n那就去山里吧。"

                p.llm = SlowConversation()
                p._exit_after_turns = 2
                task = asyncio.create_task(p._turns())
                try:
                    p._queue_player_input(Input("去海边吧。", "甲", source="chat"))
                    self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
                    p._queue_player_input(Input("改成去山里。", "甲", source="chat"))
                    await asyncio.wait_for(computing.wait(), 1)
                    self.assertEqual(voice.interrupts, 0)
                    if outcome == "leave":
                        self.change_room(p)
                    else:
                        voice.play.set()
                        voice.finished.set()
                    resume.set()
                    await asyncio.wait_for(task, 2)
                finally:
                    resume.set()
                    voice.play.set()
                    voice.finished.set()
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                self.assertIsNone(p._active_turn)
                self.assertIsNone(p._pending_answer)
                self.assertIsNone(p.presence.preparing)
                self.assertEqual(voice.interrupts, int(outcome == "leave"))
                if outcome == "leave":
                    self.assertFalse(p.memory.render())
                    self.assertEqual(self.display, [])
                elif outcome == "error":
                    self.assertEqual(self.display, ["海边好啊。"])
                else:
                    self.assertEqual(self.display, ["海边好啊。", "那就去山里吧。"])
                    self.assertEqual([m["content"] for m in p.memory.render() if m["role"] == "assistant"],
                                     self.display)

    async def test_queued_correction_can_change_its_gesture_but_not_chain_more_rewrites(self):
        voice = EditableVoice()
        voice.play.set()
        voice.finished.set()
        p = self.player(voice=voice)

        class ConversationWithInput(Conversation):
            async def stream(self, messages, model=None):
                self.prompts.append(messages)
                if len(self.prompts) == 1:
                    p._queue_player_input(Input("等等，我想改一下。", "甲", source="stt"))
                    p._queue_player_input(Input("去山里。", "甲", source="stt"))
                    yield "<<gesture=wave>>\n海边好啊。"
                elif len(self.prompts) == 2:
                    p._queue_player_input(Input("你喜欢绿色吗？", "甲", source="stt"))
                    yield "<<gesture=wave say=revise>>\n去山里吧。"
                else:
                    yield "喜欢啊。"

        p.llm = ConversationWithInput()
        p._exit_after_turns = 3
        p._queue_player_input(Input("去海边。", "甲", source="stt"))
        await asyncio.wait_for(p._turns(), 3)
        self.assertEqual(self.display, ["去山里吧。", "喜欢啊。"])
        self.assertEqual(voice.items, self.display)
        self.assertEqual(voice.interrupts, 0)
        self.assertIn("draft_review", p.latency._recent[0]["marks_s"])
        self.assertNotIn("tts_enqueued", p.latency._recent[0]["marks_s"])
        self.assertEqual(p.llm.prompts[1][-1]["content"], "甲：等等，我想改一下。\n甲：去山里。")
        self.assertEqual(p.latency._recent[1]["reply_turn"], 1)
        self.assertNotIn("未播草稿", str(p.llm.prompts[-1]))
        self.assertEqual(["speech_cue" in t["marks_s"] for t in p.latency._recent], [False, True, False])

    async def test_mixed_queue_cannot_claim_a_draft_or_reorder_speakers(self):
        voice = EditableVoice()
        voice.play.set()
        voice.finished.set()
        p = self.player(voice=voice)

        class Group(Conversation):
            async def stream(self, messages, model=None):
                self.prompts.append(messages)
                if len(self.prompts) == 1:
                    p._queue_player_input(Input("我带相机。", "乙", source="stt"))
                    p._queue_player_input(Input("我带水。", "甲", source="stt"))
                    yield "好啊，出发。"
                else:
                    yield "<<say=revise>>\n那我带零食。"

        p.llm = Group()
        p._exit_after_turns = 2
        p._queue_player_input(Input("去海边吧。", "甲", source="stt"))
        await asyncio.wait_for(p._turns(), 2)
        self.assertEqual(voice.items, ["好啊，出发。", "那我带零食。"])
        self.assertEqual(self.display, voice.items)
        self.assertEqual(p.llm.prompts[1][-1]["content"], "乙：我带相机。\n甲：我带水。")
        self.assertNotIn("【未播草稿】", str(p.llm.prompts[1]))
        self.assertNotIn("draft_review", p.latency._recent[0]["marks_s"])

    async def test_lookup_returning_after_first_caption_sees_only_the_committed_answer(self):
        voice = EditableVoice()
        voice.finished.set()
        p = self.player("海边好啊。", "<<lookup=memory query=地点>>", "后来你说的是山里。", voice=voice)
        searching, release = threading.Event(), threading.Event()

        def lookup(*_):
            searching.set()
            release.wait(2)
            return "已查完"

        with patch.object(p, "_query_library", lookup):
            task = asyncio.create_task(p._run_turn([Input("去海边吧。", "甲", source="stt")]))
            try:
                self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
                original = p._active_turn
                p._queue_player_input(Input("上次我还说了哪儿？", "甲", source="stt"))
                self.assertTrue(await asyncio.to_thread(searching.wait, 1))
                voice.play.set()
                await asyncio.wait_for(original, 1)
            finally:
                voice.play.set()
                release.set()
                await asyncio.wait_for(task, 2)
        self.assertIn("【未播草稿】", str(p.llm.prompts[1]))
        final = str(p.llm.prompts[2])
        self.assertNotIn("【未播草稿】", final)
        self.assertNotIn("say=revise", final)
        self.assertEqual(final.count("海边好啊。"), 1)
        self.assertEqual(self.display, ["海边好啊。", "后来你说的是山里。"])

    async def test_delayed_answer_does_not_recreate_a_departed_players_topic(self):
        voice = EditableVoice()
        p = self.player("<<focus=consider:那座山>>\n我想去看看。", voice=voice)
        p._handle_event(LogEvent("player_join", "", data={"name": "甲"}))
        task = asyncio.create_task(p._run_turn([Input("附近有座山。", "甲", source="chat")]))
        try:
            self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
            p._handle_event(LogEvent("player_leave", "", data={"name": "甲"}))
        finally:
            voice.play.set()
            voice.finished.set()
            await asyncio.wait_for(task, 2)
        self.assertIsNone(p.presence.focus)
        self.assertIsNone(p.presence.speech_review)
        self.assertIsNone(p.conversation.last_partner)

    async def test_pending_followup_cannot_hold_the_first_voice_past_its_budget(self):
        for declared in (True, False):
            with self.subTest(declared=declared):
                voice = EditableVoice()
                voice.play.set()
                voice.finished.set()
                p = self.player(voice=voice)
                budget = 2000 if declared else 100
                p.cfg = replace(p.cfg, latency=replace(p.cfg.latency, turn_deadline_ms=budget))
                release = asyncio.Event()

                class SlowSecondAnswer(Conversation):
                    async def stream(self, messages, model=None):
                        self.prompts.append(messages)
                        if len(self.prompts) == 1:
                            p._queue_player_input(Input("还有件事。", "甲", source="stt"))
                            yield "我来带路。"
                        else:
                            if declared:
                                yield "<<action=none>>\n"
                            await release.wait()
                            yield "你说吧。"

                p.llm = SlowSecondAnswer()
                task = asyncio.create_task(p._run_turn([Input("你带路吧。", "甲", source="stt")]))
                try:
                    self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
                    self.assertEqual(voice.items, ["我来带路。"])
                finally:
                    release.set()
                    await asyncio.wait_for(task, 2)
                self.assertEqual(self.display, ["我来带路。", "你说吧。"])
                self.assertEqual("draft_review_timeout" in p.latency._recent[0]["marks_s"], not declared)

    def test_missing_voice_and_zero_volume_are_distinct(self):
        sample = PlaybackTrace(1)
        for value in (None, True, -2, 42, float("nan")):
            sample.observe({"Voice": value, "MuteSelf": None})
        self.assertIsNone(sample.voice_peak)
        self.assertEqual(sample.muted_samples + sample.unmuted_samples, 0)
        sample.observe({"MuteSelf": True, "Voice": 0})
        self.assertEqual(sample.voice_peak, 0)
        sample.observe({"MuteSelf": False, "Voice": .45})
        sample.observe({"Voice": .25})
        self.assertEqual(sample.voice_samples, 3)
        self.assertEqual(sample.voice_peak, .45)
        self.assertEqual((sample.muted_samples, sample.unmuted_samples), (1, 1))

    async def test_client_mic_sample_follows_playback_without_controlling_mute(self):
        voice = Voice()
        voice.play.set()
        self.addCleanup(voice.interrupt)
        p = self.player("<<action=none>>\n水面上有只小船。", "<<action=none>>\n看见啦。", voice=voice)
        with tempfile.TemporaryDirectory() as folder:
            p.latency = LatencyLog(Path(folder) / "latency.jsonl")
            await p._run_turn([Input("你看见什么？", "客人", source="chat")], overlap_playback=True)
            with (patch("aiplayer.runtime.newest_log", return_value=Path("VRChat.log")),
                  patch("aiplayer.runtime.motion_query_port", return_value=9002),
                  patch("aiplayer.runtime.query_motion_parameters",
                        return_value={"MuteSelf": True, "Voice": 0.0}) as query):
                task = asyncio.create_task(p._motion_feedback())
                try:
                    async with asyncio.timeout(1):
                        while not p._mic_readback.muted_samples:
                            await asyncio.sleep(.01)
                    self.assertTrue({"Voice", "MuteSelf"} <= set(query.call_args.args[1]))
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                    voice.audio_seconds = voice.submitted_seconds = 1.4
                    voice.tail_wait_ms, voice.failure_stage = 210, "synthesis"
                    voice.finished.set()
                    await p._drain_playback()
            self.assertIn("均为自身静音", str(self.logs))
            self.assertFalse(any("MuteSelf" in address for _, address, _ in p.osc.sent))
            self.assertIsNone(p._mic_readback)
            voice.tail_wait_ms, voice.failure_stage = None, ""
            await p._run_turn([Input("还有呢？", "客人", source="chat")])
            payload = (Path(folder) / "playback.jsonl").read_text(encoding="utf-8")
            self.assertNotIn("小船", payload)
            first, second = map(json.loads, payload.splitlines())
            self.assertEqual(first["session"], p.latency._recent[0]["session"])
            self.assertEqual(first["voice_peak"], 0.0)
            self.assertGreater(first["muted_samples"], 0)
            self.assertEqual((first["audio_ms"], first["submitted_ms"]), (1400, 1400))
            self.assertEqual((first["tail_wait_ms"], first["failure_stage"]), (210, "synthesis"))
            self.assertEqual((second["tail_wait_ms"], second["failure_stage"]), (None, ""))
            self.assertEqual(second["turn"], 2)
            self.assertEqual(second["muted_samples"], 0)
            self.assertIsNone(second["voice_peak"])

    async def test_voice_status_failure_does_not_end_the_next_turn(self):
        for stage in ("wait_playback_started", "wait_idle"):
            with self.subTest(stage=stage):
                voice = Voice()
                voice.play.set()
                p = self.player("<<action=none>>\n第一句。", "<<action=none>>\n第二句。", voice=voice)
                original = getattr(voice, stage)

                def failed(*args, **kwargs):
                    raise OSError("device disconnected")

                setattr(voice, stage, failed)
                await p._run_turn([Input("先说一句。", "用户")])
                self.assertIn("device disconnected", str(self.logs))
                self.assertEqual(voice.interrupts, 1)
                setattr(voice, stage, original)
                await p._run_turn([Input("继续。", "用户")])
                self.assertEqual(self.display, ["第一句。", "第二句。"])
                self.assertEqual(voice.items, self.display)

    async def test_changing_rooms_releases_the_previous_playback_waiter(self):
        voice = Voice()
        voice.play.set()
        self.addCleanup(voice.interrupt)
        p = self.player("<<action=none>>\n旧回答。", "<<action=none>>\n新回答。", voice=voice)
        await p._run_turn([Input("旧房间", "用户")], overlap_playback=True)
        self.assertEqual(self.display, ["旧回答。"])
        self.change_room(p)
        await asyncio.wait_for(p._run_turn([Input("新房间", "用户")]), 1)
        self.assertEqual(voice.interrupts, 1)
        self.assertEqual(self.display, ["旧回答。", "新回答。"])
        self.assertNotIn("旧回答", str(p.llm.prompts[-1]))

    async def test_player_does_not_wait_for_an_idle_model_but_direct_turns_finish_in_order(self):
        p = self.player()
        idle = asyncio.Event()
        direct = asyncio.Event()
        release = asyncio.Event()

        class SlowConversation(Conversation):
            async def stream(self, messages, model=None):
                self.prompts.append(messages)
                if len(self.prompts) == 1:
                    idle.set()
                    await release.wait()
                    yield "<<say=on>>\n旧话题。"
                elif len(self.prompts) == 2:
                    direct.set()
                    await release.wait()
                    yield "听见了。"
                else:
                    yield "继续说吧。"

        p.llm = SlowConversation()
        p.presence.review_after_quiet("刚才的事", 0)
        focus = p.presence.opportunity(p.presence.quiet_since + 2, 1)
        self.assertIsNotNone(focus)
        p.inputs.put_nowait(Input("", "", source="presence", speech_focus=focus))
        p._exit_after_turns = 3
        task = asyncio.create_task(p._turns())
        try:
            await asyncio.wait_for(idle.wait(), 2)
            p._on_stt_transcript("听得见吗", "zh")
            await asyncio.wait_for(direct.wait(), 2)
            p.feed("我接着说。")
            await asyncio.sleep(0)
            self.assertEqual(len(p.llm.prompts), 2)
            release.set()
            await asyncio.wait_for(task, 2)
        finally:
            release.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(self.display, ["听见了。", "继续说吧。"])
        self.assertNotIn("旧话题", str(p.memory.render()))
        self.assertIn("idle_yielded_to_audio", p.latency._recent[0]["marks_s"])
        self.assertIn("presence_retry_pending", p.latency._recent[0]["marks_s"])

    async def test_player_input_supersedes_an_unplayed_idle_remark(self):
        voice = EditableVoice()
        p = self.player("<<action=none say=on>>\n咱们去哪？", voice=voice)
        task = asyncio.create_task(p._run_turn([]))
        self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
        p.feed("等等，我有个问题。")
        await asyncio.wait_for(task, 1)
        self.assertEqual(voice.interrupts, 1)
        self.assertFalse(p.memory.render())
        self.assertFalse(self.display)
        self.assertEqual(p.inputs.get_nowait().text, "等等，我有个问题。")
        self.assertIn("idle_yielded_to_audio", p.latency._recent[-1]["marks_s"])

    async def test_withdrawn_question_keeps_the_subject_once_without_waiting_for_an_answer(self):
        voice = EditableVoice()
        self.addCleanup(voice.interrupt)
        p = self.player("<<say=on focus=listen:等你猜>>\n猜猜湖边有什么？", "<<silence>>",
                        "<<say=on>>\n灯塔好像亮了。", voice=voice)
        p.presence.focus = AttentionFocus("consider", "湖边的灯塔", time.monotonic(), ("chat", "访客"))
        for attempt in range(2):
            gap = p.presence.opportunity(time.monotonic() + 5, 1)
            self.assertEqual((gap.kind, gap.subject), ("consider", "湖边的灯塔"))
            speaking = asyncio.create_task(p._run_turn([Input("", "", source="presence", speech_focus=gap)]))
            self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
            self.assertEqual(p.presence.focus, gap)
            p._on_stt_transcript("把杯子给我。", "zh")
            await asyncio.wait_for(speaking, 2)
            self.assertFalse(self.display)
            self.assertEqual("presence_retry_pending" in p.latency._recent[-1]["marks_s"], attempt == 0)
            if attempt == 0:
                self.assertFalse(p.memory.render())
                self.assertIsNone(p.presence.opportunity(time.monotonic(), 1))
                await p._run_turn([p.inputs.get_nowait()])
                voice.started_waiting.clear()
                voice.play.clear()
                voice.finished.clear()
        self.assertEqual(voice.items, ["猜猜湖边有什么？", "灯塔好像亮了。"])
        self.assertNotIn("猜猜湖边", str(p.llm.prompts[-1]))
        self.assertIsNone(p.presence.opportunity(time.monotonic() + 100, 1))

    async def test_a_delivered_answer_supersedes_an_interrupted_opening(self):
        voice = EditableVoice()
        self.addCleanup(voice.interrupt)
        p = self.player("<<say=on>>\n灯塔亮了。", "好，我们回去吧。", voice=voice)
        p.presence.focus = AttentionFocus("consider", "湖边的灯塔", time.monotonic(), ("console", "小雨"))
        gap = p.presence.opportunity(time.monotonic() + 5, 1)
        speaking = asyncio.create_task(p._run_turn([Input("", "", source="presence", speech_focus=gap)]))
        self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
        p.feed("该回去了。", "小雨")
        await asyncio.wait_for(speaking, 2)
        await p._run_turn([p.inputs.get_nowait()])
        self.assertEqual(self.display, ["好，我们回去吧。"])
        self.assertIsNone(p.presence.focus)
        self.assertEqual(p.presence.speech_review.topic_turn, p.memory.latest_turn_id)

    async def test_body_thought_follows_its_spoken_exchange_in_either_order(self):
        for finish_first, listening in ((True, False), (False, False), (True, True), (False, True)):
            with self.subTest(body_first=finish_first, listening=listening):
                voice = Voice()
                self.addCleanup(voice.interrupt)
                p = self.player("一起去湖边吧。", voice=voice)
                p._handle_event(LogEvent("player_join", "", data={"name": "访客"}))
                if listening:
                    p.presence.focus = AttentionFocus("listen", "等你说完", time.monotonic(), ("chat", "访客"))
                before = p.presence.focus
                release = asyncio.Event()

                class Thought(Conversation):
                    async def stream(self, messages, model=None):
                        self.requested.set()
                        await asyncio.wait_for(release.wait(), 2)
                        yield "<<silence focus=consider:湖边的灯塔>>"

                p._body_llm = Thought()
                spoken = asyncio.create_task(p._run_turn([Input("去哪儿？", "访客", source="chat", addressed=True)]))
                self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
                feedback = Input("站姿", "", source="motion", quiet_body_review=True)
                motion = asyncio.create_task(p._run_motion_turn([feedback], background=True))
                await asyncio.wait_for(p._body_llm.requested.wait(), 1)
                if finish_first:
                    release.set()
                    await asyncio.wait_for(motion, 1)
                    self.assertEqual(p.presence.focus, before)
                voice.play.set()
                voice.finished.set()
                await asyncio.wait_for(spoken, 2)
                release.set()
                await asyncio.wait_for(motion, 1)
                focus = p.presence.focus
                self.assertIsNotNone(focus)
                self.assertEqual((focus.subject, focus.partner, focus.topic_turn),
                                 ("湖边的灯塔", ("chat", "访客"), p.memory.latest_turn_id))
                p._handle_event(LogEvent("player_leave", "", data={"name": "访客"}))
                self.assertIsNone(p.presence.opportunity(time.monotonic() + 100, 1))

    async def test_body_cannot_rehearse_a_motion_answer_while_voice_is_pending(self):
        voice = Voice()
        self.addCleanup(voice.interrupt)
        p = self.player("<<gesture=wave>>\n好，挥给你看。", voice=voice,
                        avatar=Avatar(gesture_params={"wave": "Wave"}))
        p._body_llm = Conversation("<<silence>>", "<<silence>>")
        p._on_stt_transcript("能挥挥手吗？", "zh")
        speaking = asyncio.create_task(p._run_turn([p.inputs.get_nowait()]))
        feedback = Input("身体空闲", "", source="motion", quiet_body_review=True)
        try:
            self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
            await p._run_motion_turn([feedback], background=True)
        finally:
            voice.play.set()
            voice.finished.set()
            await asyncio.wait_for(speaking, 2)
        await p._run_motion_turn([feedback], background=True)
        self.assertEqual(voice.items, ["好，挥给你看。"])
        self.assertEqual(self.display, voice.items)
        for prompt in p._body_llm.prompts:
            self.assertNotIn("挥给你看", str(prompt))
        self.assertEqual([a["dispatched"] for t in p.latency._recent for a in t["actions"]], [["gesture"]])

    async def test_body_can_prepare_for_the_current_reply_without_claiming_it_was_said(self):
        voice = Voice()
        self.addCleanup(voice.interrupt)
        p = self.player("<<gesture=wave say=on>>\n那就去湖边吧！", voice=voice)
        p._body_llm = Conversation("<<silence focus=consider:湖边的灯塔>>", "<<silence>>")
        p.feed("你想去哪？")
        speaking = asyncio.create_task(p._run_turn([p.inputs.get_nowait()]))
        self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
        feedback = Input("准备站姿", "", source="motion", quiet_body_review=True)
        try:
            await p._run_motion_turn([feedback], background=True)
            context = p._body_llm.prompts[-1]
            self.assertIn({"role": "assistant", "content": "那就去湖边吧！"}, context)
            self.assertIn("尚未开口", str(context))
            self.assertIn("已经安排了手势", str(context))
            self.assertEqual(p.latency._recent[-1]["reply_turn"], 1)
            self.assertFalse(p.memory.render())
            self.assertFalse(self.display)
            p.feed("等一下。")
            await p._run_motion_turn([feedback], background=True)
            self.assertNotIn("去湖边", str(p._body_llm.prompts[-1]))
        finally:
            voice.play.set()
            voice.finished.set()
            await asyncio.wait_for(speaking, 2)
        self.assertIsNone(p.presence.preparing)
        self.assertIsNone(p.presence.focus)
        self.assertEqual(self.display, ["那就去湖边吧！"])

    async def test_a_departed_visitor_does_not_get_a_late_greeting(self):
        p = self.player()
        p._handle_event(LogEvent("player_join", "", data={"name": "访客"}))
        now = time.monotonic() + 4
        focus = p.presence.opportunity(now, 1)
        self.assertIsNotNone(focus)
        p._handle_event(LogEvent("player_leave", "", data={"name": "访客"}))
        await p._run_turn([Input("", "", source="presence", speech_focus=focus)])
        self.assertFalse(p.llm.prompts)

    async def test_only_the_intended_visitor_leaving_can_cancel_a_pending_greeting(self):
        for departing in ("访客", "旁人"):
            with self.subTest(leaving=departing):
                voice = EditableVoice()
                self.addCleanup(voice.interrupt)
                p = self.player("<<action=none say=on focus=listen:等访客回答>>\n嗨，刚到吗？", voice=voice)
                p._handle_event(LogEvent("player_join", "", data={"name": "访客"}))
                focus = p.presence.opportunity(time.monotonic() + 4, 1)
                task = asyncio.create_task(p._run_turn([Input("", "", source="presence", speech_focus=focus)]))
                self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
                self.assertIsNone(p.presence.focus)
                p._handle_event(LogEvent("player_leave", "", data={"name": departing}))
                voice.play.set()
                voice.finished.set()
                await asyncio.wait_for(task, 1)
                self.assertEqual(voice.interrupts, int(departing == "访客"))
                self.assertEqual(self.display, [] if departing == "访客" else ["嗨，刚到吗？"])
                self.assertEqual(bool(p.memory.render()), bool(self.display))
                self.assertEqual("idle_partner_left" in p.latency._recent[-1]["marks_s"], departing == "访客")
                if departing == "访客":
                    self.assertIsNone(p.presence.focus)
                else:
                    self.assertEqual((p.presence.focus.kind, p.presence.focus.partner), ("listen", ("chat", "访客")))

    async def test_listening_cancels_default_nudge_and_new_partner_replaces_old_topic(self):
        p = self.player("<<silence focus=listen:等下半句>>", "<<silence focus=consider:一会儿再聊>>")
        p.feed("听我说。", "甲")
        await p._run_turn([p.inputs.get_nowait()])
        self.assertIsNone(p.presence.speech_review)
        p.feed("我说完了。", "甲")
        await p._run_turn([p.inputs.get_nowait()])
        self.assertEqual(p.presence.focus.subject, "一会儿再聊")
        p.feed("说说今天的事。", "乙")
        self.assertIsNone(p.presence.focus)
        self.assertEqual(p.presence.speech_review.partner, ("console", "乙"))

    async def test_brief_chat_can_move_free_joints_on_voice_without_another_model_call(self):
        avatar = Avatar(
            left_arm_axes=("LLift", "LBend", "LWrist"), right_arm_axes=("RLift", "RBend", "RWrist"),
            torso_horizontal_param="Yaw", torso_vertical_param="Lean", capabilities={"torso": True},
        )
        voice = Voice()
        self.addCleanup(voice.interrupt)
        p = self.player("<<pose_path=520:torso:0.2:0.18+right_arm:0.42:0.3/hold:300/release>>\n"
                        "你看，那边有只小鸟！", voice=voice, avatar=avatar)
        p._body_llm = Conversation()
        await p.dispatcher.apply(parse_control_line("<<pose_path=200:left_arm:0.5:0.4/hold>>"))
        left_start = p.dispatcher._pose_paths["left"][0]
        p.dispatcher._advance_pose_paths(left_start + 2)
        self.assertEqual(p.dispatcher._held_poses["left"], left_start)
        task = asyncio.create_task(p._run_turn([Input("你在看什么？", "访客")]))
        try:
            self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
            prompt, = p.llm.prompts
            self.assertIn("pose_path=毫秒", prompt[0]["content"])
            self.assertIn("right_arm:抬臂(0～1):屈肘(0～1)", prompt[0]["content"])
            self.assertNotIn("上臂前后", prompt[0]["content"])
            self.assertNotIn("【身体能力边界】", prompt[0]["content"])
            self.assertIn("正在运动或保持姿势的关节：left_arm", str(prompt))
            self.assertNotIn("right", p.dispatcher._pose_paths)
            self.assertNotIn("torso", p.dispatcher._pose_paths)
            self.assertFalse(self.display)
        finally:
            voice.play.set()
            voice.finished.set()
            await asyncio.wait_for(task, 2)
        self.assertFalse(p._body_llm.prompts)
        self.assertIn("right", p.dispatcher._pose_paths)
        self.assertIn("torso", p.dispatcher._pose_paths)
        self.assertEqual(p.dispatcher._held_poses["left"], left_start)
        self.assertNotIn("left", p.dispatcher._pose_paths)
        self.assertEqual(self.display, ["你看，那边有只小鸟！"])
        self.assertEqual(voice.items, self.display)

    async def test_body_can_attach_one_finite_pose_to_a_plain_reply(self):
        avatar = Avatar(body_axes={"waist": ("Bend",)}, neck_horizontal_param="Yaw", neck_vertical_param="Pitch",
                        torso_horizontal_param="Turn", torso_vertical_param="Lean", capabilities={"torso": True})
        voice = Voice()
        self.addCleanup(voice.interrupt)
        p = self.player("我喜欢湖边。", voice=voice, avatar=avatar)
        p._body_llm = Conversation("<<silence sync=speech pose_path=500:waist:0.12+torso:0.2:0.1/release>>",
                                   "<<silence sync=speech pose_path=500:neck:0.1>>",
                                   "<<silence pose_path=400:neck:0.2/release>>")
        p.feed("你喜欢去哪儿？")
        speaking = asyncio.create_task(p._run_turn([p.inputs.get_nowait()]))
        try:
            self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
            feedback = Input("站姿", "", source="motion", quiet_body_review=True)
            await p._run_motion_turn([feedback], background=True)
            first = str(p._body_llm.prompts[0])
            self.assertIn("单轴 waist:", first)
            self.assertIn("2轴 torso:", first)
            self.assertIn("2轴 neck:", first)
            self.assertIn("sync=speech", first)
            self.assertIn("speech_cue_ready", p.latency._recent[-1]["marks_s"])
            await p._run_motion_turn([feedback], background=True)
            self.assertIn("已经安排了手势", str(p._body_llm.prompts[-1]))
            self.assertIn("speech_cue_skipped", p.latency._recent[-1]["marks_s"])
            self.assertFalse(p.dispatcher.finite_motion_active)
            self.assertTrue(await p._run_motion_turn([feedback], background=True))
            self.assertEqual(set(p.dispatcher._pose_paths), {"neck"})
            self.assertFalse(self.display)
        finally:
            voice.play.set()
            voice.finished.set()
            await asyncio.wait_for(speaking, 2)
        self.assertEqual(len(p.llm.prompts), 1)
        self.assertEqual(len(p._body_llm.prompts), 3)
        self.assertEqual(self.display, ["我喜欢湖边。"])
        self.assertEqual(voice.items, self.display)
        self.assertEqual(set(p.dispatcher._pose_paths), {"neck", "waist", "torso"})
        turn = p.latency._recent[-1]
        self.assertEqual([a["dispatched"] for a in turn["actions"]], [["pose_path"]])
        marks = turn["marks_s"]
        self.assertLessEqual(marks["tts_playing"], marks["action_sent"])
        self.assertLessEqual(marks["action_sent"], marks["first_visible"])

    async def test_body_gesture_is_discarded_if_the_line_or_free_joint_is_lost(self):
        for case in ("new input", "held", "avatar", "TTS failed", "late", "repaired"):
            with self.subTest(case=case):
                voice = Voice()
                self.addCleanup(voice.interrupt)
                p = self.player("我选靠窗的。", voice=voice, avatar=Avatar(body_axes={"waist": ("Bend",)}))
                p._body_llm = Conversation("<<silence sync=speech pose_path=500:waist:0.15:0.2>>",
                                           "<<silence pose_path=500:waist:0.15>>")
                speaking = asyncio.create_task(p._run_turn([Input("哪桌？", "甲")]))
                try:
                    self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
                    feedback = Input("站姿", "", source="motion", quiet_body_review=True)
                    if case != "late":
                        await p._run_motion_turn([feedback], background=True)
                        self.assertIn("speech_cue_ready", p.latency._recent[-1]["marks_s"])
                        self.assertFalse(p.dispatcher.finite_motion_active)
                    if case == "new input":
                        p.feed("还是外面好。")
                    elif case == "held":
                        await p.dispatcher.apply(parse_control_line("<<pose_path=600:waist:-0.2/hold>>"))
                        original = p.dispatcher._pose_paths["waist"]
                    elif case == "avatar":
                        p._on_osc("/avatar/change", ["avtr_new"])
                    elif case == "TTS failed":
                        voice.interrupt()
                finally:
                    voice.play.set()
                    voice.finished.set()
                    await asyncio.wait_for(speaking, 2)
                if case == "late":
                    await p._run_motion_turn([feedback], background=True)
                    self.assertEqual(len(p._body_llm.prompts), 1)
                self.assertEqual(self.display, ["我选靠窗的。"])
                self.assertEqual(voice.items, self.display)
                self.assertEqual(any("action_sent" in t["marks_s"] for t in p.latency._recent), case == "repaired")
                if case == "held":
                    self.assertEqual(p.dispatcher._pose_paths["waist"], original)

    async def test_inflight_gesture_cannot_follow_a_replaced_speech_draft(self):
        p = self.player(avatar=Avatar(body_axes={"waist": ("Bend",)}))
        original = PreparingSpeech(1, time.monotonic(), "我选靠窗的。", None, False, allow_body_cue=True)
        p.presence.preparing = original
        resume = asyncio.Event()

        class SlowGesture(Conversation):
            async def stream(self, messages, model=None):
                yield "<<silence sync=speech "
                self.requested.set()
                await resume.wait()
                yield "pose_path=500:waist:0.15>>"

        p._body_llm = SlowGesture()
        feedback = Input("站姿", "", source="motion", quiet_body_review=True)
        gesture = asyncio.create_task(p._run_motion_turn([feedback], background=True))
        try:
            await asyncio.wait_for(p._body_llm.requested.wait(), 1)
            # A new draft can replace the original even within the same turn.
            replacement = replace(original, text="还是坐外面吧。")
            p.presence.preparing = replacement
        finally:
            resume.set()
            await asyncio.wait_for(gesture, 2)
        self.assertIsNone(original.cue)
        self.assertIsNone(replacement.cue)
        self.assertIn("speech_cue_skipped", p.latency._recent[-1]["marks_s"])
        self.assertFalse(p.dispatcher.finite_motion_active)

    async def test_body_cannot_attach_a_step_or_persistent_hold_to_a_reply(self):
        avatar = Avatar(body_axes={"waist": ("Bend",), "pelvis": ("X", "Z", "Y")})
        voice = Voice()
        self.addCleanup(voice.interrupt)
        p = self.player("还行。", voice=voice, avatar=avatar)
        commands = ("500:waist:0.12/hold", "500:waist:0.12+pelvis:0.1",
                    "500:waist:0.12 move=left", "500:waist:0.12 head=right")
        p._body_llm = Conversation(*(f"<<silence sync=speech pose_path={cmd}>>" for cmd in commands))
        speaking = asyncio.create_task(p._run_turn([Input("今天好吗？", "甲")]))
        try:
            self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
            for _ in commands:
                await p._run_motion_turn([Input("站姿", "", source="motion", quiet_body_review=True)], background=True)
                self.assertIn("speech_cue_skipped", p.latency._recent[-1]["marks_s"])
        finally:
            voice.play.set()
            voice.finished.set()
            await asyncio.wait_for(speaking, 2)
        self.assertFalse(any(t["actions"] for t in p.latency._recent))
        self.assertEqual(self.display, ["还行。"])

    async def test_steps_start_before_voice_even_when_control_follows_the_reply(self):
        for control, at_end in (("move=forward:0.6:600", True), ("move=right:0.5:600", False),
                                ("move=left:0.5:600 gesture=wave", True)):
            with self.subTest(control=control, at_end=at_end):
                voice = Voice()
                line = f"<<{control}>>"
                reply = "这边光线好。"
                script = f"{reply}\n{line}" if at_end else f"{line}\n{reply}"
                p = self.player(script, voice=voice, avatar=Avatar(gesture_params={"wave": "Wave"}))
                task = asyncio.create_task(p._run_turn([Input("这边怎么样？", "甲", source="stt", addressed=True)]))
                try:
                    self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
                    self.assertTrue(p.dispatcher.finite_motion_active)
                    self.assertFalse(self.display)
                    self.assertFalse(any(addr.endswith("/Wave") for _, addr, _ in p.osc.sent))
                finally:
                    voice.play.set()
                    voice.finished.set()
                    await asyncio.wait_for(task, 1)
                self.assertEqual(voice.items, [reply])
                self.assertEqual(self.display, [reply])
                trace = p.latency._recent[-1]
                self.assertEqual("action_control_recovered" in trace["marks_s"], at_end)
                actions = [action["dispatched"] for action in trace["actions"]]
                self.assertEqual(actions, [["move"], ["gesture"]] if "wave" in control else [["move"]])
                self.assertEqual("speech_cue" in trace["marks_s"], "wave" in control)

    async def test_new_step_can_run_during_synthesis_without_revising_another_speakers_reply(self):
        right = "这里亮一些。\n<<move=right:0.5:250>>"
        glance = "<<head=right:0.6:500>>\n这里亮一些。"
        for first, initial, next_line, reply, moves in (
            ("环境音频", right, "<<move=back:0.5:600 say=revise>>\n这里吗？", "这里吗？", True),
            ("甲", right, "<<silence move=back:0.5:600>>", "", True),
            ("甲", glance, "<<move=back:0.5:600>>\n这里吗？", "这里吗？", True),
            ("甲", glance, "我先不动。", "我先不动。", False),
        ):
            with self.subTest(first=first, initial=initial, reply=reply):
                voice = EditableVoice()
                p = self.player(initial, next_line, voice=voice)
                p._exit_after_turns = 2
                task = asyncio.create_task(p._turns())
                try:
                    p._queue_player_input(Input("那边怎么样？", first, source="stt"))
                    self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
                    p.llm.requested.clear()
                    p._queue_player_input(Input("后退几步。", "甲", source="stt"))
                    await asyncio.wait_for(p.llm.requested.wait(), .6)
                    if moves:
                        async with asyncio.timeout(1):
                            while not any(addr == "/input/Vertical" and args[0] < 0 for _, addr, args in p.osc.sent):
                                await asyncio.sleep(.01)
                    self.assertNotIn("这里亮一些", str(p.llm.prompts[-1]))
                    self.assertEqual(voice.items, ["这里亮一些。"])
                    self.assertFalse(self.display)
                    voice.play.set()
                    voice.finished.set()
                    await asyncio.wait_for(task, 2)
                    expected = ["这里亮一些。"] + ([reply] if reply else [])
                    self.assertEqual(voice.interrupts, 0)
                    self.assertEqual(voice.items, expected)
                    self.assertEqual(self.display, expected)
                    recorded = [m["content"] for m in p.memory.render() if m["role"] == "assistant"]
                    self.assertEqual(recorded, ["这里亮一些。", reply])
                    if initial == glance:
                        marks = p.latency._recent[0]["marks_s"]
                        self.assertEqual("speech_cue" in marks, not moves)
                        self.assertEqual("speech_cue_superseded" in marks, moves)
                finally:
                    voice.play.set()
                    voice.finished.set()
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    async def test_co_speech_gesture_begins_at_playback(self):
        voice = Voice()
        self.addCleanup(voice.interrupt)
        p = self.player("<<gesture=wave say=on>>\n这边这边！", voice=voice)
        actions = []
        async def dispatch(plan, trace, **kwargs):
            actions.append((plan.gesture, "tts_playing" in trace.marks))
        p._dispatch_action = dispatch
        task = asyncio.create_task(p._run_turn([Input("你在哪儿呀", "用户")]))
        self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
        self.assertFalse(actions)
        self.assertFalse(self.display)
        voice.play.set()
        voice.finished.set()
        await asyncio.wait_for(task, 1)
        self.assertEqual(actions, [("wave", True)])
        self.assertEqual(self.display, ["这边这边！"])

    async def test_speech_pose_yields_only_to_conflicting_motion_during_synthesis(self):
        avatar = Avatar(body_axes={"waist": ("Bend",)}, torso_horizontal_param="Turn",
                        torso_vertical_param="Lean", capabilities={"torso": True},
                        emotion_params={"happy": "Happy"})
        for joint, target in (("waist", "-0.45"), ("torso", "0:0.3")):
            with self.subTest(joint=joint):
                voice = EditableVoice()
                p = self.player("<<emotion=happy pose_path=500:waist:0.12/release>>\n这边风景好。",
                                voice=voice, avatar=avatar)
                p._body_llm = Conversation(f"<<silence pose_path=1500:{joint}:{target}>>")
                task = asyncio.create_task(p._run_turn([Input("你觉得呢？", "甲", source="stt")]))
                try:
                    self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
                    await p._run_motion_turn([Input("站姿", "", source="motion", quiet_body_review=True)],
                                             background=True)
                    active = p.dispatcher._pose_paths[joint]
                finally:
                    voice.play.set()
                    voice.finished.set()
                    await asyncio.wait_for(task, 2)
                self.assertIs(p.dispatcher._pose_paths[joint], active)
                marks = p.latency._recent[-1]["marks_s"]
                self.assertEqual("speech_cue_superseded" in marks, joint == "waist")
                self.assertEqual("speech_cue" in marks, joint != "waist")
                self.assertIn("waist", p.dispatcher._pose_paths)
                self.assertIn("emotion", p.latency._recent[-1]["actions"][0]["dispatched"])
                self.assertEqual(self.display, ["这边风景好。"])
                self.assertEqual(voice.items, self.display)
                self.assertEqual(voice.interrupts, 0)

    async def test_new_pose_and_pending_speech_keep_one_outcome_per_cue(self):
        avatar = Avatar(body_axes={"waist": ("Bend",)}, torso_horizontal_param="Turn",
                        torso_vertical_param="Lean", capabilities={"torso": True})
        for attached, accept in ((True, True), (False, False)):
            with self.subTest(attached=attached, accept=accept):
                voice = EditableVoice()
                first = "我喜欢湖边。"
                gesture = "pose_path=500:waist:0.12/release"
                answer = "好呀。" if accept else "我先不动。"
                p = self.player(first if attached else f"<<{gesture}>>\n{first}",
                                "<<pose_path=420:torso:0:0.3/release>>\n" + answer if accept else answer,
                                voice=voice, avatar=avatar)
                p._body_llm = Conversation(f"<<silence sync=speech {gesture}>>")
                speaking = asyncio.create_task(p._run_turn([Input("想去哪里？", "甲", source="stt")]))
                try:
                    self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
                    if attached:
                        await p._run_motion_turn([Input("站姿", "", source="motion", quiet_body_review=True)],
                                                 background=True)
                        self.assertIn("speech_cue_ready", p.latency._recent[-1]["marks_s"])
                    p.llm.requested.clear()
                    p._queue_player_input(Input("可以弯腰吗？", "乙", source="stt", addressed=True))
                    await asyncio.wait_for(p.llm.requested.wait(), 1)
                finally:
                    voice.play.set()
                    voice.finished.set()
                    await asyncio.wait_for(speaking, 2)
                self.assertEqual(voice.interrupts, 0)
                self.assertEqual(self.display, [first, answer])
                self.assertEqual(voice.items, self.display)
                initial, request = [r for r in p.latency._recent if "body_loop" not in r["marks_s"]]
                self.assertEqual("speech_cue_superseded" in initial["marks_s"], accept)
                self.assertEqual("speech_cue" in initial["marks_s"], not accept)
                self.assertEqual(bool(initial["actions"]), not accept)
                self.assertEqual(bool(request["actions"]), accept)

    async def test_new_motion_can_replace_a_waiting_gesture_without_interrupting_speech(self):
        for message, expected in (("先停下", []), ("请举左手", []), ("我看到你了", ["wave"])):
            with self.subTest(message=message):
                voice = Voice()
                self.addCleanup(voice.interrupt)
                p = self.player("<<gesture=wave say=on>>\n这边这边！", voice=voice)
                actions = []

                async def dispatch(plan, trace, **kwargs):
                    actions.append(plan.gesture)

                p._dispatch_action = dispatch
                task = asyncio.create_task(p._run_turn([Input("你在哪儿呀", "用户")]))
                self.assertTrue(await asyncio.to_thread(voice.started_waiting.wait, 1))
                p.feed(message)
                voice.play.set()
                voice.finished.set()
                await asyncio.wait_for(task, 1)
                self.assertEqual(voice.interrupts, 0)
                self.assertEqual(self.display, ["这边这边！"])
                self.assertEqual(actions, expected)
                self.assertEqual(p.inputs.get_nowait().text, message)

    async def test_failed_chatbox_without_voice_does_not_count_as_public_speech(self):
        p = self.player("<<action=none>>\n没有发出。")
        p.osc.chatbox = lambda *args: False
        await p._run_turn([Input("说一句。", "用户")])
        marks = p.latency._recent[-1]["marks_s"]
        self.assertIn("caption_send_failed", marks)
        self.assertNotIn("first_visible", marks)
        self.assertIsNone(p.conversation.last_spoke_at)
        self.assertNotIn("没有发出", str(p.memory.render()))

    async def test_background_failure_is_reported_before_shutdown(self):
        p = self.player()
        async def fail():
            raise RuntimeError("planner offline")
        task = asyncio.create_task(fail(), name="body-decisions")
        task.add_done_callback(p._check_task)
        await asyncio.gather(task, return_exceptions=True)
        self.assertIn("body-decisions", str(self.logs))
        self.assertIn("planner offline", str(self.logs))
