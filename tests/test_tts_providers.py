"""云端 TTS provider 的离线协议测试，不需要真实 API Key。"""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import struct
import sys
import threading
import time
import unittest
import wave
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiplayer.config import Tts, _load_secret, _load_secret_value
from aiplayer.speech.tts import TTSError, TtsOutput, _sentence_pair

ROOT = Path(__file__).resolve().parents[1]

try:
    import av
    import numpy as np
except ImportError:
    av = None
    np = None


def _wav_bytes(*, frames: int = 2400, sample: int = 1200) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(24000)
        handle.writeframes(struct.pack("<h", sample) * frames)
    return output.getvalue()


def _mp3_bytes() -> bytes:
    assert av is not None and np is not None
    output = io.BytesIO()
    sample_rate = 24000
    samples = np.arange(2400) / sample_rate
    pcm = (np.sin(2 * np.pi * 440 * samples) * 3000).astype("<i2")
    with av.open(output, mode="w", format="mp3") as container:
        stream = container.add_stream("libmp3lame", rate=sample_rate)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(
            pcm.reshape(1, -1),
            format="s16",
            layout="mono",
        )
        frame.rate = sample_rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return output.getvalue()


class _TtsHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, object]] = []
    response_status = 200
    response_type = "audio/wav"
    response_body = b""

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        type(self).requests.append(
            {
                "path": self.path,
                "headers": dict(self.headers),
                "json": json.loads(body.decode("utf-8")),
            }
        )
        self.send_response(type(self).response_status)
        self.send_header("Content-Type", type(self).response_type)
        self.send_header("Content-Length", str(len(type(self).response_body)))
        self.end_headers()
        self.wfile.write(type(self).response_body)

    def log_message(self, format: str, *args: object) -> None:
        return


@contextmanager
def _server(
    *,
    response_status: int = 200,
    response_type: str = "application/json",
    response_body: bytes | None = None,
):
    _TtsHandler.requests = []
    _TtsHandler.response_status = response_status
    _TtsHandler.response_type = response_type
    _TtsHandler.response_body = response_body or b""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _TtsHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        yield f"http://{host}:{port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@contextmanager
def _output_dir():
    work = None
    for index in range(100):
        candidate = ROOT / f".tts-test-{os.getpid()}-{index}"
        try:
            candidate.mkdir()
        except FileExistsError:
            continue
        work = candidate
        break
    if work is None:
        raise RuntimeError("无法创建 TTS 测试目录")
    try:
        yield str(work)
    finally:
        shutil.rmtree(work, ignore_errors=True)


class TtsProviderTests(unittest.TestCase):
    def test_openai_compatible_returns_wav(self) -> None:
        audio = _wav_bytes()
        with _server(
            response_type="audio/wav", response_body=audio
        ) as base_url, _output_dir() as temp:
            cfg = Tts(
                enabled=True,
                provider="openai",
                voice="alloy",
                model="test-tts",
                base_url=base_url,
                api_key_env="AIPLAYER_TEST_TTS_KEY",
                playback=False,
                keep_audio=True,
                output_dir=temp,
            )
            with patch.dict(os.environ, {"AIPLAYER_TEST_TTS_KEY": "test-secret"}):
                output = TtsOutput(cfg)
                self.assertTrue(output.start())
                try:
                    path, keep = output._synthesize("你好，AI。")
                finally:
                    output.close()

            self.assertTrue(keep)
            self.assertEqual(path.read_bytes(), audio)
            request = _TtsHandler.requests[0]
            self.assertEqual(request["path"], "/v1/audio/speech")
            self.assertEqual(
                request["headers"].get("Authorization"), "Bearer test-secret"
            )
            payload = request["json"]
            self.assertEqual(payload["model"], "test-tts")
            self.assertEqual(payload["voice"], "alloy")
            self.assertEqual(payload["response_format"], "wav")

    def test_early_sentence_preserves_words_and_never_splits_short_or_unbalanced_drafts(self):
        for text in ("おかえり、今日はどこに行く？", "等等！我不知道刚才那句话是不是对我说的。",
                     "私、今度はあっちの丘まで歩いてみたいな。上からなら、海が見えるかもしれないよ。",
                     "这里从 0.8 到 1.0 之间没有其他停顿可以拆开。"):
            self.assertEqual(_sentence_pair(text), (text, ""))
        self.assertEqual(_sentence_pair("我想起来我们上次说到哪里了。先去看看海吧。"),
                         ("我想起来我们上次说到哪里了。", "先去看看海吧。"))
        self.assertEqual(_sentence_pair("さっきの話、ちょっと気になってたんだよね。あの後どうなったの？"),
                         ("さっきの話、ちょっと気になってたんだよね。", "あの後どうなったの？"))
        text = "我们沿着那条山路一直往前走就能看到一大片树林了。你也记得吗？去看看吧。"
        self.assertEqual(_sentence_pair(text, 1.), (text[:24], text[24:]))
        self.assertEqual(_sentence_pair(text, 4.), (text[:-5], "去看看吧。"))
        self.assertEqual(_sentence_pair(text, 8.), (text, ""))

    def test_early_sentence_uses_recent_synthesis_speed_for_prefetch_and_recovers(self):
        with _output_dir() as temp:
            ref = Path(temp) / "ref.wav"
            ref.write_bytes(_wav_bytes())
            output = TtsOutput(Tts(enabled=True, provider="gpt-sovits", ref_audio=str(ref),
                                   ref_text="测试", whole_turn=True, early_sentence=True,
                                   playback=True, output_dir=temp))
            draft = "我想起来我们上次说到哪里了。先去看看海吧。"
            calls, played = [], []
            release = threading.Event()
            elapsed = 0.

            def synth(text, *, language, draft=None):
                nonlocal elapsed
                calls.append(text)
                # The first request needs four seconds per second of speech.
                elapsed += 4. if len(calls) == 1 else .1
                return _wav_bytes(frames=24000)

            def play(path):
                played.append(path.stat().st_size)
                output._mark_playback_started()
                if len(played) == 1:
                    release.wait(3)

            output._gpt_sovits_audio, output._play = synth, play
            with patch("aiplayer.speech.tts.time", wraps=time) as clock:
                clock.monotonic.side_effect = lambda: time.monotonic() + elapsed
                self.assertTrue(output.start())
                try:
                    output.enqueue("听见了。", language="zh")
                    self.assertTrue(output.wait_playback_started(8))
                    item = output.prepare_next(draft, "zh")
                    self.assertIsNotNone(item)
                    release.set()
                    self.assertTrue(output.wait_idle(2))
                    output.enqueue_next(item, hold=False)
                    self.assertTrue(output.wait_idle(2))
                    self.assertEqual(calls, ["听见了。", draft])
                    self.assertIsNone(output.tail_wait_ms)
                    output.enqueue(draft, language="zh")
                    self.assertTrue(output.wait_idle(2))
                    self.assertEqual(calls[2:], ["我想起来我们上次说到哪里了。", "先去看看海吧。"])
                    self.assertEqual(len(played), 4)
                finally:
                    release.set()
                    output.close()

    def test_whole_draft_is_one_unbroken_request_by_default(self):
        with _output_dir() as temp:
            ref = Path(temp) / "ref.wav"
            ref.write_bytes(_wav_bytes())
            cfg = Tts(enabled=True, provider="gpt-sovits", ref_audio=str(ref), ref_text="测试",
                      whole_turn=True, playback=True, output_dir=temp)
            voice = TtsOutput(cfg)
            calls, played = [], []
            draft = "我想起来我们上次说到哪里了。先去看看海吧。"

            def synth(text, *, language):
                calls.append(text)
                return ref, True

            voice._synthesize, voice._play = synth, played.append
            self.assertTrue(voice.start())
            try:
                voice.enqueue(draft, language="zh")
                self.assertTrue(voice.wait_idle(2))
                self.assertEqual(calls, [draft])
                self.assertEqual(played, [ref])
            finally:
                voice.close()

    def test_next_reply_synthesizes_during_playback_but_cannot_steal_the_device_or_caption(self):
        from dataclasses import replace
        from aiplayer.config import load_config
        from aiplayer.latency import LatencyLog
        from aiplayer.osc import VRChatOSC
        from aiplayer.runtime import Input, Player

        class Dialogue:
            def choose_model(self, text):
                return "offline"

            async def stream(self, messages, model=None):
                text = messages[-1]["content"].partition("：")[2]
                yield ("<<say=revise>>\n" if text == "改口。" else "<<action=none>>\n") + text

        async def run(outcome, temp):
            split = outcome == "revision_behind_tail"
            revision = split or outcome == "revision"
            first = "我想起来我们上次说到哪里了。先去看看海吧。" if split else "前句。"
            ref = Path(temp) / "ref.wav"
            ref.write_bytes(_wav_bytes())
            tts = Tts(enabled=True, provider="gpt-sovits", ref_audio=str(ref), ref_text="参考",
                      whole_turn=True, early_sentence=split, playback=True, output_dir=temp)
            cfg = load_config()
            cfg = replace(cfg, memory=replace(cfg.memory, enabled=False), tts=tts,
                          language=replace(cfg.language, display="zh", speech="zh"))
            osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
            output = TtsOutput(tts)
            release, second, corrected = threading.Event(), threading.Event(), threading.Event()
            requests, played, captions = [], [], []

            if outcome == "timeout":
                # The first voice times out only when the second is ready.
                wait_idle = output.wait_idle
                def time_out_once(timeout, *, cancel=None):
                    output.wait_idle = wait_idle
                    release.wait(4)
                    return False
                output.wait_idle = time_out_once
                prepare = output.prepare_next
                def signal_ready(text, language):
                    item = prepare(text, language)
                    item.audio.add_done_callback(lambda _: second.set())
                    return item
                output.prepare_next = signal_ready

            if split:
                # Both drafts queue behind the first reply's tail. Wait for
                # submission, since synthesis must not start until release.
                submit = output.prepare_next

                def observe(text, language):
                    item = submit(text, language)
                    (second if text == "后句。" else corrected).set()
                    return item

                output.prepare_next = observe

            def synth(text, *, language, draft=None):
                requests.append(text)
                if split and len(requests) == 2:
                    release.wait(5)
                elif len(requests) == 2 and outcome != "timeout":
                    second.set()
                    if outcome == "failure":
                        raise TTSError("offline", stage="connection")
                if len(requests) == 3:
                    corrected.set()
                return _wav_bytes(frames=2400 * len(requests))

            def play(path):
                with wave.open(str(path), "rb") as wav:
                    played.append(wav.getnframes())
                output._mark_playback_started()
                if len(played) == 1:
                    (output._cancel if outcome == "timeout" else release).wait(5)

            output._gpt_sovits_audio, output._play = synth, play
            self.assertTrue(output.start())
            player = Player(cfg, osc, Dialogue(), tts=output, logger=lambda _: None,
                            on_speech=captions.append, latency=LatencyLog())
            try:
                await player._run_turn([Input(first, "你")], overlap_playback=True)
                source = "stt" if revision else "console"
                task = asyncio.create_task(player._run_turn([Input("后句。", "你", source=source)]))
                self.assertTrue(await asyncio.to_thread(second.wait, 3))
                self.assertEqual(played, [2400])
                self.assertEqual(len(captions), 1)
                self.assertEqual(output.pending, 1)
                self.assertEqual(output.failure_stage, "")
                if outcome == "room":
                    player._enter_room("new room")
                if revision:
                    player._queue_player_input(Input("改口。", "你", source=source))
                    self.assertTrue(await asyncio.to_thread(corrected.wait, 2))
                    self.assertEqual(played, [2400])
                    self.assertEqual(captions, [first])
                release.set()
                await asyncio.wait_for(task, timeout=3)
                if split:
                    self.assertEqual(requests, [*_sentence_pair(first), "改口。"])
                    self.assertEqual(played, [2400, 4800, 7200])
                    self.assertEqual(captions, [first, "改口。"])
                    self.assertIn("tts_prefetch_skipped", player.latency._recent[1]["marks_s"])
                elif revision:
                    self.assertEqual(requests, ["前句。", "后句。", "改口。"])
                    self.assertEqual(played, [2400, 7200])
                    self.assertEqual(captions, ["前句。", "改口。"])
                else:
                    self.assertEqual(len(requests), 2)
                    self.assertEqual(played, [2400, 4800] if outcome in {"ok", "timeout"} else [2400])
                self.assertEqual(len(captions), 1 if outcome == "room" else 2)
                if outcome in {"ok", "timeout"}:
                    r = player.latency._recent[-1]
                    self.assertEqual(r["tts_first_audio_ms"], 200)
                    self.assertIn("tts_preparing_during_playback", r["marks_s"])
                    self.assertLessEqual(r["marks_s"]["tts_synthesis_started"], r["marks_s"]["previous_voice_released"])
                if outcome == "failure":
                    self.assertIn("tts_start_failed", player.latency._recent[-1]["marks_s"])
                    self.assertIn("tts_connection_failed", player.latency._recent[-1]["marks_s"])
            finally:
                release.set()
                output.close()
                await player.dispatcher.aclose()
                player.memory.close()
                osc.close()
            self.assertEqual(list(Path(temp).glob("*.wav")), [ref])

        for outcome in ("ok", "failure", "room", "revision", "revision_behind_tail", "timeout"):
            with self.subTest(outcome=outcome), _output_dir() as temp:
                asyncio.run(run(outcome, temp))

    def test_next_turn_waits_behind_the_tail_and_has_its_own_duration(self):
        with _output_dir() as temp:
            ref = Path(temp) / "ref.wav"
            ref.write_bytes(_wav_bytes())
            output = TtsOutput(Tts(enabled=True, provider="gpt-sovits", ref_audio=str(ref),
                                   ref_text="测试", whole_turn=True, early_sentence=True,
                                   playback=True, output_dir=temp))
            calls, played = [], []
            hold, ready = threading.Event(), threading.Event()

            def synth(text, *, language, draft=None):
                calls.append(text)
                if len(calls) == 3:
                    ready.set()
                return _wav_bytes(frames=2400 * len(calls))

            def play(path):
                with wave.open(str(path), "rb") as wav:
                    played.append(wav.getnframes())
                output._mark_playback_started()
                if len(played) == 1:
                    hold.wait(5)

            output._gpt_sovits_audio, output._play = synth, play
            self.assertTrue(output.start())
            try:
                output.enqueue("我想起来我们上次说到哪里了。先去看看海吧。", language="zh")
                self.assertTrue(output.wait_playback_started(2))
                next_item = output.prepare_next("现在就走。", "zh")
                self.assertTrue(ready.wait(2))
                self.assertEqual(calls, ["我想起来我们上次说到哪里了。", "先去看看海吧。", "现在就走。"])
                self.assertEqual(played, [2400])
                self.assertAlmostEqual(output.first_audio_seconds, .1)
                self.assertAlmostEqual(output.audio_seconds, .3)
                hold.set()
                self.assertTrue(output.wait_idle(2))
                self.assertEqual(played, [2400, 4800])
                self.assertIsNotNone(output.tail_wait_ms)
                output.enqueue_next(next_item, hold=False)
                self.assertTrue(output.wait_idle(2))
                self.assertIsNone(output.tail_wait_ms)
                self.assertEqual(played, [2400, 4800, 7200])
                self.assertEqual(len(calls), 3)
                self.assertAlmostEqual(output.first_audio_seconds, .3)
                self.assertAlmostEqual(output.audio_seconds, .3)
            finally:
                hold.set()
                output.close()

    def test_one_voice_item_synthesizes_the_tail_during_first_playback(self):
        with _output_dir() as temp:
            ref = Path(temp) / "ref.wav"
            ref.write_bytes(_wav_bytes())
            cfg = Tts(enabled=True, provider="gpt-sovits", ref_audio=str(ref), ref_text="测试",
                      whole_turn=True, early_sentence=True, playback=True, output_dir=temp)
            output = TtsOutput(cfg)
            calls, played = [], []
            tail = threading.Event()
            release = threading.Event()

            def synth(text, *, language):
                calls.append((text, language))
                if len(calls) == 2:
                    tail.set()
                    release.wait(2)
                path = Path(temp) / f"{len(calls)}.wav"
                path.write_bytes(_wav_bytes())
                return path, False

            def play(path):
                played.append(path.name)
                output._mark_playback_started()

            output._synthesize, output._play = synth, play
            self.assertTrue(output.start())
            try:
                output.enqueue("我想起来我们上次说到哪里了。先去看看海吧。", language="zh")
                self.assertTrue(output.wait_playback_started(1))
                self.assertTrue(tail.wait(1))
                self.assertFalse(output.withdraw_unplayed())
                self.assertEqual(played, ["1.wav"])
                self.assertEqual(output.pending, 1)
                release.set()
                self.assertTrue(output.wait_idle(2))
                self.assertEqual(played, ["1.wav", "2.wav"])
                playback = output.playback
                self.assertLessEqual(playback.started, playback.first_ended)
                self.assertLessEqual(playback.first_ended, playback.tail_started)
                self.assertLessEqual(playback.tail_started, playback.ended)
                self.assertEqual(calls, [("我想起来我们上次说到哪里了。", "zh"), ("先去看看海吧。", "zh")])
                self.assertEqual(list(Path(temp).glob("*.wav")), [ref])
            finally:
                release.set()
                output.close()

    def test_tail_failure_does_not_replay_the_first_sentence_or_poison_the_next_turn(self):
        with _output_dir() as temp:
            ref = Path(temp) / "ref.wav"
            ref.write_bytes(_wav_bytes())
            voice = TtsOutput(Tts(enabled=True, provider="gpt-sovits", ref_audio=str(ref), ref_text="测试",
                                  whole_turn=True, early_sentence=True, playback=True, output_dir=temp))
            played = []

            def play(path):
                played.append(path.read_bytes())
                voice._mark_playback_started()

            audio = _wav_bytes(frames=4800)
            voice._play = play
            with patch.object(voice, "_gpt_sovits_audio", side_effect=[audio, TTSError("offline"), audio]):
                self.assertTrue(voice.start())
                try:
                    voice.enqueue("我想起来我们上次说到哪里了。先去看看海吧。")
                    self.assertTrue(voice.wait_idle(2))
                    self.assertEqual(played, [audio])
                    self.assertEqual(voice.failure_stage, "synthesis")
                    self.assertIsNotNone(voice.tail_wait_ms)
                    self.assertAlmostEqual(voice.audio_seconds, .2)
                    voice.enqueue("下一轮。")
                    self.assertTrue(voice.wait_idle(2))
                    self.assertEqual(played, [audio, audio])
                    self.assertIsNone(voice.tail_wait_ms)
                    self.assertEqual(voice.failure_stage, "")
                finally:
                    voice.close()

    def test_device_failure_or_room_change_cancels_inflight_tail_but_not_next_reply(self):
        for fail_device in (True, False):
            with self.subTest(fail_device=fail_device), _output_dir() as temp:
                ref = Path(temp) / "ref.wav"
                ref.write_bytes(_wav_bytes())
                cfg = Tts(enabled=True, provider="gpt-sovits", ref_audio=str(ref), ref_text="测试",
                          whole_turn=True, early_sentence=True, playback=True, output_dir=temp, timeout_s=15)
                voice = TtsOutput(cfg)
                tail_started, cancelled = threading.Event(), threading.Event()
                logs, played = [], []
                voice._log = logs.append

                async def stuck():
                    tail_started.set()
                    try:
                        await asyncio.Event().wait()
                    finally:
                        cancelled.set()

                def synth(text, *, language):
                    if text == "先去看看海吧。":
                        return voice._run_request(stuck)
                    path = Path(temp) / ("next.wav" if text == "下一轮。" else "first.wav")
                    path.write_bytes(_wav_bytes())
                    return path, False

                def play(path):
                    played.append(path.name)
                    if path.name == "first.wav" and fail_device:
                        if not tail_started.wait(1):
                            raise AssertionError("request did not start")
                        voice.enqueue("下一轮。")
                        raise TTSError("播放设备断开")
                    voice._mark_playback_started()
                    if path.name == "first.wav" and not voice._cancel.wait(2):
                        raise AssertionError("expected interruption during first playback")

                voice._synthesize, voice._play = synth, play
                self.assertTrue(voice.start())
                try:
                    voice.enqueue("我想起来我们上次说到哪里了。先去看看海吧。")
                    self.assertTrue(tail_started.wait(2))
                    if not fail_device:
                        self.assertTrue(voice.wait_playback_started(1))
                        interrupted = voice.playback
                        voice.interrupt()
                        voice.enqueue("下一轮。")
                    self.assertTrue(cancelled.wait(2))
                    self.assertTrue(voice.wait_idle(2))
                    if not fail_device:
                        self.assertIsNotNone(interrupted.ended)
                        self.assertIsNone(interrupted.first_ended)
                        self.assertIsNone(interrupted.tail_started)
                    self.assertEqual(played, ["first.wav", "next.wav"])
                    self.assertEqual("播放设备断开" in str(logs), fail_device)
                    self.assertEqual(list(Path(temp).glob("*.wav")), [ref])
                finally:
                    voice.close()

    def test_gpt_sovits_uses_reference_profile(self) -> None:
        audio = _wav_bytes()
        with _server(
            response_type="audio/wav", response_body=audio
        ) as base_url, _output_dir() as temp:
            ref_audio = Path(temp) / "reference.wav"
            ref_audio.write_bytes(audio)
            cfg = Tts(
                enabled=True,
                provider="gpt-sovits",
                voice="sample_voice",
                base_url=base_url.removesuffix("/v1"),
                ref_audio=str(ref_audio),
                ref_text="テスト用の参考音声です。",
                batch_size=4,
                prompt_lang="ja",
                text_lang="auto",
                playback=False,
                keep_audio=True,
                output_dir=temp,
            )
            output = TtsOutput(cfg)
            self.assertTrue(output.start())
            try:
                path, keep = output._synthesize("你好，我是 AI。")
            finally:
                output.close()

            self.assertTrue(keep)
            self.assertEqual(path.read_bytes(), audio)
            request = _TtsHandler.requests[0]
            self.assertEqual(request["path"], "/tts")
            payload = request["json"]
            self.assertEqual(payload["text"], "你好，我是 AI。")
            self.assertEqual(payload["text_lang"], "auto")
            self.assertEqual(payload["prompt_lang"], "ja")
            self.assertEqual(payload["text_split_method"], "cut5")
            self.assertEqual(payload["batch_size"], 4)
            self.assertEqual(payload["ref_audio_path"], str(ref_audio.resolve()))
            self.assertEqual(payload["prompt_text"], "テスト用の参考音声です。")
            self.assertFalse(payload["streaming_mode"])
            self.assertEqual(payload["seed"], 42)

    def test_local_startup_retries_only_until_the_first_response(self) -> None:
        import aiohttp

        # The first connection is refused before a POST can reach the API.
        post = aiohttp.ClientSession.post
        attempts = 0

        def starting(session, url, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 2:
                return post(session, url, **kwargs)
            key = SimpleNamespace(host="127.0.0.1", port=9880, ssl=False)
            raise aiohttp.ClientConnectorError(key, ConnectionRefusedError(10061, "refused"))

        audio = _wav_bytes()
        with _server(response_type="audio/wav", response_body=audio) as base_url, \
                patch.object(aiohttp.ClientSession, "post", starting), \
                patch.dict(os.environ, {"VRC_AI_STARTING_TTS": base_url}):
            output = TtsOutput(Tts(provider="gpt-sovits", base_url=base_url, timeout_s=2))
            self.assertEqual(output._gpt_sovits_audio("第一句"), audio)
            self.assertEqual([r["json"]["text"] for r in _TtsHandler.requests], ["第一句"])
            with self.assertRaises(TTSError) as error:
                output._gpt_sovits_audio("服务已退出")
            self.assertEqual(attempts, 3)
            self.assertEqual(error.exception.stage, "connection")

    def test_local_startup_never_replays_a_rejected_post(self) -> None:
        with _server(response_status=503) as base_url, \
                patch.dict(os.environ, {"VRC_AI_STARTING_TTS": base_url}):
            output = TtsOutput(Tts(provider="gpt-sovits", base_url=base_url, timeout_s=2))
            with self.assertRaisesRegex(TTSError, "HTTP 503"):
                output._gpt_sovits_audio("只发一次")
            self.assertEqual(len(_TtsHandler.requests), 1)

    def test_gpt_sovits_uses_per_item_text_language(self) -> None:
        audio = _wav_bytes()
        with _server(
            response_type="audio/wav", response_body=audio
        ) as base_url, _output_dir() as temp:
            ref_audio = Path(temp) / "reference.wav"
            ref_audio.write_bytes(audio)
            cfg = Tts(
                enabled=True,
                provider="gpt-sovits",
                voice="sample_voice",
                base_url=base_url.removesuffix("/v1"),
                ref_audio=str(ref_audio),
                ref_text="テスト用の参考音声です。",
                prompt_lang="ja",
                text_lang="ja",
                playback=False,
                output_dir=temp,
            )
            output = TtsOutput(cfg)
            self.assertTrue(output.start())
            try:
                path, keep = output._synthesize(
                    "Hello, I can see you.",
                    language="en",
                )
            finally:
                output.close()

            self.assertFalse(keep)
            self.assertEqual(path.read_bytes(), audio)
            payload = _TtsHandler.requests[0]["json"]
            self.assertEqual(payload["text_lang"], "en")
            self.assertEqual(payload["prompt_lang"], "ja")

    def test_gpt_sovits_requires_existing_reference(self) -> None:
        with _output_dir() as temp:
            cfg = Tts(
                enabled=True,
                provider="gpt-sovits",
                ref_audio=str(Path(temp) / "missing.wav"),
                ref_text="参考文本",
                playback=False,
                output_dir=temp,
            )
            output = TtsOutput(cfg)
            self.assertFalse(output.start())
            self.assertFalse(output.started)

    @unittest.skipUnless(av is not None and np is not None, "需要可选 Edge 依赖")
    def test_edge_converts_mp3_to_playable_wav(self) -> None:
        with _output_dir() as temp:
            cfg = Tts(
                enabled=True,
                provider="edge",
                voice="zh-CN-XiaoxiaoNeural",
                playback=False,
                keep_audio=True,
                output_dir=temp,
            )
            output = TtsOutput(cfg)
            self.assertTrue(output.start())
            try:
                with patch.object(
                    output, "_edge_audio", return_value=_mp3_bytes()
                ):
                    path, keep = output._synthesize("你好，我是 AI。")
            finally:
                output.close()

            self.assertTrue(keep)
            self.assertEqual(path.suffix, ".wav")
            TtsOutput._validate_wav(path)

    def test_tts_key_does_not_fall_back_to_llm_key(self) -> None:
        cfg = Tts(provider="openai", api_key_env="AIPLAYER_MISSING_TTS_KEY")
        with patch.dict(os.environ, {}, clear=True):
            with patch(
                "aiplayer.config._load_secret_value", return_value=None
            ) as loader:
                key, source = cfg.key_and_source()
        self.assertIsNone(key)
        self.assertIsNone(source)
        names = loader.call_args.args[0]
        self.assertNotIn("Your_key", names)

    def test_nested_tts_secret_stays_out_of_llm_key(self) -> None:
        with _output_dir() as temp:
            secret = Path(temp) / "secret.toml"
            secret.write_text(
                'Your_key = "llm-key"\n[tts]\napi_key = "tts-key"\n',
                encoding="utf-8",
            )
            self.assertEqual(_load_secret(secret), "llm-key")
            self.assertEqual(
                _load_secret_value(
                    ("api_key",), secret, allow_nested_tts=True
                ),
                "tts-key",
            )

    def test_worker_surfaces_service_error(self) -> None:
        response_body = json.dumps(
            {"error": {"message": "invalid key"}}
        ).encode("utf-8")
        with _server(
            response_status=401, response_body=response_body
        ) as base_url, _output_dir() as temp:
            cfg = Tts(
                enabled=True,
                provider="openai",
                voice="alloy",
                base_url=base_url,
                api_key_env="AIPLAYER_TEST_TTS_KEY",
                playback=False,
                output_dir=temp,
            )
            with patch.dict(os.environ, {"AIPLAYER_TEST_TTS_KEY": "bad-key"}):
                output = TtsOutput(cfg)
                self.assertTrue(output.start())
                output.enqueue("测试失败回传")
                self.assertTrue(output.wait_idle(5))
                error = output.last_error
                output.close()
            self.assertIsNotNone(error)
            self.assertIn("HTTP 401", error)
            self.assertIn("invalid key", error)
            self.assertEqual(output.failure_stage, "synthesis")

    def test_prepared_audio_waits_for_playback_gate(self) -> None:
        audio = _wav_bytes()
        with _server(
            response_type="audio/wav", response_body=audio
        ) as base_url, _output_dir() as temp:
            cfg = Tts(
                enabled=True,
                provider="openai",
                voice="alloy",
                base_url=base_url,
                api_key_env="AIPLAYER_TEST_TTS_KEY",
                playback=False,
                output_dir=temp,
            )
            with patch.dict(os.environ, {"AIPLAYER_TEST_TTS_KEY": "test-secret"}):
                output = TtsOutput(cfg)
                self.assertTrue(output.start())
                try:
                    gate = output.enqueue_prepared("先合成但不要播放")
                    self.assertFalse(output.wait_idle(0.3))
                    self.assertTrue(output.pending)
                    gate.set()
                    self.assertTrue(output.wait_idle(5))
                finally:
                    output.close()

    def test_wav_rejects_incomplete_body_even_if_header_claims_full_duration(self):
        with _output_dir() as temp:
            path = Path(temp) / "truncated.wav"
            path.write_bytes(_wav_bytes()[:-480])
            with self.assertRaisesRegex(TTSError, "不完整"):
                TtsOutput._validate_wav(path)
            path.write_bytes(_wav_bytes())
            self.assertAlmostEqual(TtsOutput._validate_wav(path), 0.1)

    def test_wav_rejects_one_sample_and_silence(self) -> None:
        with _output_dir() as temp:
            short_path = Path(temp) / "short.wav"
            short_path.write_bytes(_wav_bytes(frames=1))
            with self.assertRaisesRegex(TTSError, "过短"):
                TtsOutput._validate_wav(short_path)

            silent_path = Path(temp) / "silent.wav"
            silent_path.write_bytes(_wav_bytes(sample=0))
            with self.assertRaisesRegex(TTSError, "全静音"):
                TtsOutput._validate_wav(silent_path)

    def test_expiring_playback_preserves_only_the_next_live_request(self) -> None:
        normal = _TtsHandler.do_POST
        for held in ("next", "tail", "then_interrupt"):
            waiting, release = threading.Event(), threading.Event()
            played = []

            def respond(handler):
                if len(_TtsHandler.requests) != 1:
                    return normal(handler)
                waiting.set()
                release.wait(5)
                try:
                    normal(handler)
                except ConnectionError:  # The old tail or an abandoned draft was cancelled.
                    pass

            with (self.subTest(held=held), patch.object(_TtsHandler, "do_POST", respond),
                  _output_dir() as temp, _server(response_type="audio/wav", response_body=_wav_bytes()) as url):
                ref = Path(temp) / "ref.wav"
                ref.write_bytes(_wav_bytes())
                output = TtsOutput(Tts(enabled=True, provider="gpt-sovits", base_url=url,
                                       ref_audio=str(ref), ref_text="参考", whole_turn=True,
                                       early_sentence=held == "tail", playback=True, output_dir=temp))

                def play(path):
                    played.append(path.stat().st_size)
                    output._mark_playback_started()
                    if len(played) == 1:
                        output._cancel.wait(5)

                output._play = play
                self.assertTrue(output.start())
                try:
                    output.enqueue("我想起来我们上次说到哪里了。先去看看海吧。", language="zh")
                    self.assertTrue(output.wait_playback_started(3))
                    item = output.prepare_next("下一句。", "zh")
                    self.assertTrue(waiting.wait(3))
                    output.expire_playback()
                    self.assertTrue(output.wait_idle(2))
                    self.assertEqual(output.failure_stage, "playback")
                    self.assertNotIn("GPT-SoVITS", output.last_error)
                    if held == "then_interrupt":
                        output.interrupt()
                        with self.assertRaises(TTSError):
                            item.audio.result(timeout=2)
                    output.enqueue_next(item, hold=False)
                    release.set()
                    self.assertTrue(output.wait_idle(3))
                    self.assertEqual(len(played), 1 if held == "then_interrupt" else 2)
                    if held != "then_interrupt":
                        self.assertIsNone(output.last_error)
                        self.assertEqual(output.failure_stage, "")
                        requests = [entry["json"]["text"] for entry in _TtsHandler.requests]
                        self.assertEqual(requests.count("下一句。"), 1)
                finally:
                    release.set()
                    output.close()

    def test_interrupted_http_read_does_not_hold_the_next_reply(self) -> None:
        waiting = threading.Event()
        release = threading.Event()
        normal_request = _TtsHandler.do_POST

        def respond(handler):
            if waiting.is_set():
                return normal_request(handler)
            handler.rfile.read(int(handler.headers["Content-Length"]))
            handler.send_response(200)
            handler.send_header("Content-Type", "audio/wav")
            handler.send_header("Content-Length", "4096")
            handler.end_headers()
            handler.wfile.write(b"RIFF")
            waiting.set()
            release.wait(5)

        with patch.object(_TtsHandler, "do_POST", respond), _output_dir() as temp, _server(
            response_type="audio/wav", response_body=_wav_bytes()
        ) as base_url:
            cfg = Tts(enabled=True, provider="openai", voice="alloy", base_url=base_url,
                      api_key_env="AIPLAYER_TEST_TTS_KEY", playback=False, output_dir=temp)
            with patch.dict(os.environ, {"AIPLAYER_TEST_TTS_KEY": "test-secret"}):
                output = TtsOutput(cfg)
                self.assertTrue(output.start())
                try:
                    output.enqueue("上一句")
                    self.assertTrue(waiting.wait(2))
                    self.assertFalse(output.wait_playback_started(.1))
                    output.interrupt()
                    output.enqueue("下一句")
                    self.assertTrue(output.wait_playback_started(2))
                    self.assertTrue(output.wait_idle(1))
                    self.assertIsNone(output.last_error)
                finally:
                    release.set()
                    output.close()

    def test_interrupt_discards_old_audio_and_allows_the_next_reply(self) -> None:
        with _server(response_type="audio/wav", response_body=_wav_bytes()) as base_url, _output_dir() as temp:
            cfg = Tts(
                enabled=True, provider="openai", voice="alloy", base_url=base_url,
                api_key_env="AIPLAYER_TEST_TTS_KEY", playback=False, output_dir=temp,
            )
            with patch.dict(os.environ, {"AIPLAYER_TEST_TTS_KEY": "test-secret"}):
                output = TtsOutput(cfg)
                self.assertTrue(output.start())
                try:
                    old_gate = output.enqueue_prepared("上一句")
                    output.enqueue("排队的旧稿")
                    self.assertFalse(output.wait_playback_started(0.1))
                    output.interrupt()
                    new_gate = output.enqueue_prepared("下一句")
                    old_gate.set()
                    self.assertFalse(output.wait_playback_started(0.1))
                    new_gate.set()
                    self.assertTrue(output.wait_playback_started(2))
                    self.assertTrue(output.wait_idle(2))
                    self.assertEqual(output.pending, 0)
                finally:
                    output.close()

    @unittest.skipUnless(np is not None, "需要 NumPy")
    def test_device_playback_can_be_cancelled_between_blocks(self) -> None:
        with _output_dir() as temp:
            wav_path = Path(temp) / "play.wav"
            wav_path.write_bytes(_wav_bytes(frames=24000))
            output = TtsOutput(
                Tts(
                    enabled=True,
                    output_device="Fake Output",
                    playback=True,
                    output_dir=temp,
                )
            )
            played: list[int] = []

            class FakePlayer:
                def __enter__(self):
                    return self

                def __exit__(self, *_args) -> None:
                    return None

                def play(self, audio) -> None:
                    played.append(len(audio))
                    output._cancel.set()

            class FakeSpeaker:
                name = "Fake Output"

                def player(self, **_kwargs):
                    return FakePlayer()

            fake_sc = SimpleNamespace(
                all_speakers=lambda: [FakeSpeaker()],
            )
            with patch.dict(sys.modules, {"soundcard": fake_sc}):
                self.assertEqual(output.playback_level, 0.)
                output._play_to_device(wav_path)

            self.assertEqual(played, [1920])
            rms = 1200 / 32768
            self.assertAlmostEqual(output.playback_level, rms / (rms + .045))

    def test_synthesis_does_not_move_the_body_and_failed_playback_releases_it(self):
        with _output_dir() as temp, patch.dict(os.environ, {"AIPLAYER_TEST_TTS_KEY": "test-secret"}):
            output = TtsOutput(Tts(
                enabled=True, provider="openai", voice="alloy", output_dir=temp,
                api_key_env="AIPLAYER_TEST_TTS_KEY", playback=True,
            ))
            levels = []

            def fail_playback(_path):
                levels.append(output.playback_level)
                output.playback_level = .8
                raise OSError("disconnected")

            with (patch.object(output, "_synthesize", return_value=(Path(temp) / "mock.wav", True)),
                  patch.object(output, "_play", side_effect=fail_playback)):
                self.assertTrue(output.start())
                try:
                    gate = output.enqueue_prepared("等字幕就绪再播放。")
                    self.assertEqual(output.playback_level, 0.)
                    gate.set()
                    self.assertTrue(output.wait_idle(3))
                    self.assertEqual(levels, [0.])
                    self.assertEqual(output.playback_level, 0.)
                    self.assertEqual(output.failure_stage, "playback")
                finally:
                    output.close()


if __name__ == "__main__":
    unittest.main()
