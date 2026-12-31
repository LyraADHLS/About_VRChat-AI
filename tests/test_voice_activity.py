"""Audio boundaries independent of packet size, device, model download and thread scheduling."""

import hashlib
import io
from unittest.mock import Mock

import numpy as np
import pytest

from aiplayer.config import Stt
from aiplayer.latency import TurnTrace
from aiplayer.speech.voice_activity import SpeechSegmenter, SpeechTiming, load_silero
from tools import setup_sensevoice


class Detector:
    def __init__(self):
        self.windows = []

    def window_size(self):
        return 576

    def reset(self):
        self.windows.clear()

    def is_speech(self, window):
        self.windows.append(window.copy())
        return bool(window[64:].any())


@pytest.mark.parametrize("packet", [1, 160, 441, 512, 4096, 48000])
def test_model_context_is_not_duplicated_and_silence_is_counted_once(packet):
    vad = Detector()
    stream = SpeechSegmenter(Stt(min_speech_ms=300, silence_ms=320), 16000, 2, vad)
    speech = np.arange(1, 5121, dtype=np.float32) / 1e7
    samples = np.pad(speech, (1024, 5120))
    result = []
    for i in range(0, len(samples), packet):
        block = samples[i:i + packet]
        result.extend(stream.feed(block, 10 + (i + len(block)) / 16000))
    segment, = result
    assert segment.room == 2 and segment.sample_rate == 16000
    np.testing.assert_array_equal(segment.audio, samples[:1024 + len(speech) + 2400])
    assert segment.started == pytest.approx(10.064)
    assert segment.ended == pytest.approx(10.384)
    assert segment.segmented == pytest.approx(10.704)
    assert stream.quiet_until == pytest.approx(segment.segmented)
    assert stream.finish(12) is None
    for i, window in enumerate(vad.windows):
        offset = 512 * i
        expected = samples[offset - 64:offset] if offset else np.zeros(64)
        np.testing.assert_array_equal(window[:64], expected)


def test_room_change_resets_model_partial_window_and_preroll():
    vad = Detector()
    cfg = Stt(min_speech_ms=100)
    old = SpeechSegmenter(cfg, 16000, 1, vad)
    assert not list(old.feed(np.full(7000, .9), 9))
    new = SpeechSegmenter(cfg, 16000, 2, vad)
    soft = np.full(1600, .0001, dtype="f4")
    assert not list(new.feed(soft, 10))
    packet = new.finish(12)
    assert packet.room == 2
    assert packet.ended == 10
    assert packet.segmented == 12
    np.testing.assert_array_equal(packet.audio, soft)
    assert not vad.windows[0][:64].any()
    assert not vad.windows[-1][-448:].any()


def test_energy_fallback_for_other_capture_rates_does_not_feed_16k_model():
    vad = Detector()
    stream = SpeechSegmenter(Stt(), 48000, 0, vad)
    block = np.array([.05, -.05] * 960, dtype=np.float32)
    for n in range(8):
        assert not list(stream.feed(block, 9 + n * .04))
    assert stream.finish(10).sample_rate == 48000
    assert not vad.windows


def test_input_latency_starts_at_last_voiced_frame_and_separates_output_modes():
    trace = TurnTrace(3, "private", t_start=20)
    trace.record_input(19.95, SpeechTiming(16, 18, 19.5, 19.7, 19.8, 19.85))
    trace.marks["first_visible"] = 21.1
    values = trace.to_dict()
    assert [values[name] for name in ("vad_wait_ms", "stt_queue_ms", "stt_ms", "speaker_ms")] == [1500, 200, 100, 50]
    assert values["speech_end_to_input_ms"] == 1950
    assert values["speech_end_to_visible_ms"] == 3100
    assert values["input_to_visible_ms"] == 1150
    assert values["speech_end_to_playback_ms"] is None
    assert "private" not in str(values)
    trace.marks["tts_playing"] = 21
    assert trace.to_dict()["speech_end_to_playback_ms"] == 3000
    assert TurnTrace(4, "chat").to_dict()["speech_end_to_visible_ms"] is None


def test_optional_model_upgrade_checks_digest_and_preserves_existing_install(tmp_path, monkeypatch):
    model = tmp_path / setup_sensevoice.MODEL_NAME
    model.mkdir()
    for name in ("model.int8.onnx", "tokens.txt"):
        (model / name).touch()
    monkeypatch.setattr("sys.argv", ["setup_sensevoice.py", "--models-dir", str(tmp_path)])
    target = tmp_path / "silero_vad.onnx"
    target.write_bytes(b"old")
    with pytest.raises(ValueError, match="checksum"):
        load_silero(target)
    download = Mock(side_effect=[io.BytesIO(b"wrong"), io.BytesIO(b"valid")])
    monkeypatch.setattr(setup_sensevoice.urllib.request, "urlopen", download)
    monkeypatch.setattr(setup_sensevoice, "SILERO_SHA256", hashlib.sha256(b"valid").hexdigest())
    assert setup_sensevoice.main() == 0
    assert target.read_bytes() == b"old"
    assert setup_sensevoice.main() == 0
    assert target.read_bytes() == b"valid"
    assert setup_sensevoice.main() == 0
    assert download.call_count == 2
