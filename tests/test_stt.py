from __future__ import annotations

import unittest
import threading
import queue
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from aiplayer.config import Language, Stt
from aiplayer.perception.process_audio import ProcessAudioError
from aiplayer.speech.stt import (
    STTError,
    SttListener,
    infer_language_from_text,
    simplify_chinese,
)
from aiplayer.speech.voice_activity import Utterance


class _Stream:
    def __init__(self, text: str, language: str) -> None:
        self.accepted = None
        self.result = SimpleNamespace(text=text, lang=language)

    def accept_waveform(self, sample_rate: int, audio: np.ndarray) -> None:
        self.accepted = (sample_rate, audio)


class _Recognizer:
    def __init__(self, stream: _Stream) -> None:
        self.stream = stream

    def create_stream(self) -> _Stream:
        return self.stream

    def decode_stream(self, _stream: _Stream) -> None:
        return None


class SenseVoiceTests(unittest.TestCase):
    def test_new_room_drops_unfinished_audio_and_preserves_new_utterance(self):
        listener = SttListener(Stt(min_speech_ms=200, silence_ms=300), output_dir=Path("."))
        old = np.tile(np.array([.1, -.1], dtype=np.float32), 320)
        def stream():
            yield from [old] * 10
            listener.reset_room()
            yield from [old * 2] * 7
        listener._consume_audio_blocks(stream(), 16000)
        segment = listener._segments.get_nowait()
        self.assertEqual(segment.room, 1)
        self.assertEqual(len(segment.audio), 7 * len(old))
        self.assertTrue(listener._segments.empty())

    def test_temporary_speaker_failure_only_affects_one_utterance(self):
        from unittest.mock import Mock
        listener = SttListener(Stt(), output_dir=Path("."))
        tracker = Mock()
        tracker.identify.side_effect = [ValueError("bad sample"), "confirmed"]
        listener.speakers = tracker
        self.assertIsNone(listener._identify(None))
        self.assertEqual(listener._identify(None), "confirmed")

    def test_short_reply_and_background_clicks_have_separate_outcomes(self):
        block = np.array([.04, -.04] * 80, dtype=np.float32)
        for minimum, expected in [(Stt().min_speech_ms, [300, 480, 500, 640]), (500, [500, 640])]:
            kept = []
            for ms in (40, 160, 290, 300, 480, 500, 640):
                listener = SttListener(Stt(min_speech_ms=minimum), output_dir=Path("."))
                listener._consume_audio_blocks([block] * (ms // 10) + [block * 0] * 160, 16000)
                if not listener._segments.empty():
                    kept.append(ms)
            self.assertEqual(kept, expected)

    def test_queue_pressure_preserves_audio_and_end_marker_in_order(self) -> None:
        listener = SttListener(Stt(), output_dir=Path("."))
        listener._segments = queue.Queue(maxsize=1)
        first, second = (Utterance(0, np.zeros(160), 16000, i, i + .01, i + .1) for i in (1, 2))
        listener._enqueue_segment(first)
        def produce():
            listener._enqueue_segment(second)
            listener._close_segment_queue()
        producer = threading.Thread(target=produce, daemon=True)
        producer.start()
        try:
            self.assertEqual([listener._segments.get(timeout=1) for _ in range(3)], [first, second, None])
        finally:
            listener._stop.set()
            producer.join(1)

    def test_disconnect_flushes_completed_speech_then_reopens_process(self) -> None:
        from unittest.mock import Mock
        listener = SttListener(Stt(min_speech_ms=200, silence_ms=1000), output_dir=Path("."))
        listener._capture_sample_rate = 16000
        first, second = Mock(), Mock()
        audio = np.tile(np.array([.1, -.1], dtype=np.float32), 320)
        def open_again():
            listener._process_source = second
        def packets(source, np):
            if source is first:
                yield from [audio] * 10
            else:
                listener._stop.set()
        with patch.object(listener, "_process_blocks", side_effect=packets), \
                patch.object(listener, "_open_process_capture", side_effect=open_again) as reopen, \
                patch.object(listener._stop, "wait", return_value=False):
            listener._capture_process_loop(first, np)
        reopen.assert_called_once()
        first.close.assert_called_once()
        second.close.assert_called_once()
        self.assertEqual(len(listener._segments.get_nowait().audio), 6400)

    def test_default_capture_does_not_open_speakers_when_no_game_matches(self) -> None:
        listener = SttListener(Stt(), output_dir=Path("."), logger=lambda _: None)
        with patch("aiplayer.perception.process_audio.find_vrchat_pid", side_effect=ProcessAudioError("no game")) as select, \
                patch.object(listener, "_resolve_loopback") as speakers:
            with self.assertRaisesRegex(STTError, "no game"):
                listener._open_capture()
            select.assert_called_once_with("0", "VRChat.exe", allow_single_unprofiled=True, language=Language())
            speakers.assert_not_called()

    def test_failed_helper_closes_without_switching_to_speakers(self) -> None:
        listener = SttListener(Stt(), output_dir=Path("."), logger=lambda _: None)
        with patch("aiplayer.perception.process_audio.find_vrchat_pid", return_value=42), \
                patch("aiplayer.perception.process_audio.ProcessLoopbackSource") as helper, \
                patch.object(listener, "_resolve_loopback") as speakers:
            helper.return_value.start.side_effect = ProcessAudioError("helper failed")
            with self.assertRaisesRegex(STTError, "helper failed"):
                listener._open_capture()
            helper.return_value.close.assert_called_once()
            speakers.assert_not_called()

    def test_traditional_chinese_is_normalized(self) -> None:
        self.assertEqual(
            simplify_chinese("為什麼我說話時別時終了？"),
            "为什么我说话时别时终了？",
        )

    def test_result_language_and_simplified_text_are_returned(self) -> None:
        listener = object.__new__(SttListener)
        listener.cfg = SimpleNamespace(simplify_chinese=True, keep_audio=False)
        listener._capture_sample_rate = 16000
        stream = _Stream("那應該準備", "<|zh|>")

        text, language = listener._transcribe(
            _Recognizer(stream),
            np,
            np.zeros(1600, dtype=np.float32),
        )

        self.assertEqual(text, "那应该准备")
        self.assertEqual(language, "zh")
        self.assertEqual(stream.accepted[0], 16000)

    def test_cantonese_traditional_text_is_also_simplified(self) -> None:
        listener = object.__new__(SttListener)
        listener.cfg = SimpleNamespace(simplify_chinese=True, keep_audio=False)
        listener._capture_sample_rate = 16000
        stream = _Stream("廣東話準備好", "<|yue|>")

        text, language = listener._transcribe(
            _Recognizer(stream),
            np,
            np.zeros(1600, dtype=np.float32),
        )

        self.assertEqual(text, "广东话准备好")
        self.assertEqual(language, "yue")

    def test_script_corrects_language_for_very_short_text(self) -> None:
        self.assertEqual(infer_language_from_text("The.", "ja"), "en")
        self.assertEqual(infer_language_from_text("こんにちは", "en"), "ja")
        self.assertEqual(infer_language_from_text("测试", "en"), "zh")

    def test_packet_count_does_not_break_mid_sentence_context(self) -> None:
        listener = SttListener(Stt(), output_dir=Path("."))
        listener.cfg = SimpleNamespace(
            pre_roll_ms=500,
            silence_ms=1000,
            min_speech_ms=500,
            max_utterance_s=30,
            vad_threshold=0.01,
        )
        listener._stop = threading.Event()
        segments: list[np.ndarray] = []
        listener._enqueue_segment = lambda segment: segments.append(segment.audio)

        rate = 16000
        t = np.arange(160, dtype=np.float32) / rate
        voiced = (0.08 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        silence = np.zeros(160, dtype=np.float32)
        packets = (
            [voiced] * 50
            + [silence] * 30
            + [voiced] * 50
            + [silence] * 100
        )

        listener._consume_audio_blocks(iter(packets), rate)

        self.assertEqual(len(segments), 1)
        self.assertGreater(len(segments[0]) / rate, 1.0)

    def test_short_sound_does_not_include_thirty_seconds_of_silence(self) -> None:
        listener = SttListener(Stt(), output_dir=Path("."))
        listener.cfg = SimpleNamespace(
            pre_roll_ms=500, silence_ms=1500, min_speech_ms=500,
            max_utterance_s=30, vad_threshold=0.018,
        )
        listener._stop = threading.Event()
        segments: list[np.ndarray] = []
        listener._enqueue_segment = lambda segment: segments.append(segment.audio)
        rate = 16000
        t = np.arange(640, dtype=np.float32) / rate
        sound = 0.08 * np.sin(2 * np.pi * 220 * t)
        silence = np.zeros_like(sound)
        packets = [sound] * 7 + [silence] * 750
        packets += [sound] * 15 + [silence] * 40
        listener._consume_audio_blocks(iter(packets), rate)
        self.assertEqual(len(segments), 1)
        self.assertLess(len(segments[0]) / rate, 2.0)


if __name__ == "__main__":
    unittest.main()
