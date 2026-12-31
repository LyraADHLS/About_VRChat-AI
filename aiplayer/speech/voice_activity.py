"""Stream game audio into utterances. All timestamps use the local monotonic clock."""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from ..config import Stt


SILERO_URL = "https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad.onnx"
SILERO_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
_STEP = 512  # 32 ms of new audio at 16 kHz


def load_silero(path: Path):
    """Check the exact model before passing it to the native runtime."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != SILERO_SHA256:
        raise ValueError(f"Silero VAD checksum mismatch: {path}")
    import sherpa_onnx

    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = str(path)
    # Keep soft, short replies. A spike still has to pass the same duration check.
    cfg.silero_vad.threshold = 0.4
    # The segmenter owns minimum speech and end-of-turn silence for both detectors.
    cfg.silero_vad.min_speech_duration = _STEP / 16000
    cfg.silero_vad.min_silence_duration = _STEP / 16000
    if not cfg.validate():
        raise ValueError(f"Invalid Silero VAD settings: {path}")
    model = sherpa_onnx.VadModel.create(cfg)
    if model.window_size() != _STEP + 64:
        raise ValueError("Unexpected Silero VAD input size")
    return model


@dataclass(frozen=True)
class Utterance:
    room: int
    audio: np.ndarray
    sample_rate: int
    started: float
    ended: float
    segmented: float


@dataclass(frozen=True)
class SpeechTiming:
    """Times only. Do not hold captured samples after recognition."""
    started: float
    ended: float
    segmented: float
    recognition_started: float
    transcribed: float
    identified: float


class SpeechSegmenter:
    """A single stream and room. Packet sizes need not match the model window."""

    def __init__(self, cfg: Stt, sample_rate: int, room: int, vad=None):
        import numpy as np

        self.room = room
        self.rate = sample_rate
        self.threshold = cfg.vad_threshold
        self.pre_roll = max(1, sample_rate * cfg.pre_roll_ms // 1000)
        self.minimum = max(1, sample_rate * cfg.min_speech_ms // 1000)
        self.silence = max(1, sample_rate * cfg.silence_ms // 1000)
        self.maximum = int(sample_rate * max(1, cfg.max_utterance_s))
        self.quiet_until = 0.0
        self._vad = vad if sample_rate == 16000 else None
        if self._vad is not None:
            self._vad.reset()
            self._window = np.zeros(self._vad.window_size(), dtype=np.float32)
            self._filled = 0
            self._packet_end = 0.0
        self._frames: deque = deque()
        self._total = self._voice = self._tail = 0
        self._started = self._ended = 0.0

    def feed(self, chunk: np.ndarray, now: float):
        import numpy as np

        mono = np.asarray(chunk, dtype=np.float32)
        if not mono.size:
            return
        if mono.ndim > 1:
            mono = mono.mean(axis=1)
        if self._vad is None:
            mono = mono - float(mono.mean())
            voiced = float(np.sqrt(np.mean(mono * mono))) >= self.threshold
            segment = self._accept(mono, voiced, now)
            if segment:
                yield segment
            return

        # Silero needs the preceding 64 samples as context, once per 512 new
        # samples. Never duplicate that context in the audio sent to SenseVoice.
        self._packet_end = now
        while len(mono):
            take = min(_STEP - self._filled, len(mono))
            self._window[64 + self._filled:64 + self._filled + take] = mono[:take]
            mono = mono[take:]
            self._filled += take
            if self._filled == _STEP:
                segment = self._classify(now - len(mono) / self.rate)
                if segment:
                    yield segment

    def _classify(self, end: float) -> Utterance | None:
        frame = self._window[64:64 + self._filled].copy()
        self._window[64 + self._filled:] = 0
        voiced = self._vad.is_speech(self._window)
        self._window[:64] = self._window[-64:]
        self._filled = 0
        return self._accept(frame, voiced, end)

    def _accept(self, frame: np.ndarray, voiced: bool, end: float) -> Utterance | None:
        self._frames.append(frame)
        self._total += len(frame)
        if not self._voice:
            while self._total > self.pre_roll and len(self._frames) > 1:
                self._total -= len(self._frames.popleft())
            if not voiced:
                return None
            self._started = end - len(frame) / self.rate
        if voiced:
            self._voice += len(frame)
            self._tail = 0
            self._ended = end
            if self._voice >= self.minimum:
                self.quiet_until = end + self.silence / self.rate
        else:
            self._tail += len(frame)
        if self._tail >= self.silence or self._total >= self.maximum:
            return self._flush(end)
        return None

    def _flush(self, now: float) -> Utterance | None:
        import numpy as np

        segment = None
        if self._voice >= self.minimum:
            keep = self._total - max(0, self._tail - int(self.rate * 0.15))
            audio = np.concatenate(self._frames)[:keep]
            segment = Utterance(self.room, audio, self.rate, self._started, self._ended, now)
        self._frames.clear()
        self._total = self._voice = self._tail = 0
        return segment

    def finish(self, now: float) -> Utterance | None:
        """Flush a disconnected source without padding the captured audio."""
        if self._vad is not None and self._filled:
            # A disconnect can be reported long after the last audio arrived.
            segment = self._classify(self._packet_end)
            if segment:
                return replace(segment, segmented=now)
        return self._flush(now)
