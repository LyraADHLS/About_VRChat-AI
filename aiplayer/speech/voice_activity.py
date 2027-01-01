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


def _voice_side(frame: np.ndarray) -> int:
    """Left (-1) or right (+1) only when the earlier ear is also louder."""
    import numpy as np

    left, right = (frame - frame.mean(axis=0)).T.copy()
    # Search ±0.75 ms at 16 kHz. A positive lag means the right ear heard it first.
    right = right[12:-12]
    peaks = np.correlate(left, right, mode="valid")
    offset = int(peaks.argmax())
    left = left[offset:offset + len(right)]
    l_power, r_power = left @ left, right @ right
    if min(l_power, r_power) < len(right) * 1e-7 or peaks[offset] < .78 * np.sqrt(l_power * r_power):
        return 0
    lag = offset - 12
    if lag > 1 and r_power > 1.5 * l_power:
        return 1
    if lag < -1 and l_power > 1.5 * r_power:
        return -1
    return 0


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
        self.voice_side = 0
        self._onset: list[tuple[float, int]] = []
        self._vad = vad if sample_rate == 16000 else None
        if self._vad is not None:
            self._vad.reset()
            self._window = np.zeros(self._vad.window_size(), dtype=np.float32)
            process_only = cfg.capture_mode.strip().lower() in {"", "process"}
            self._stereo = np.zeros((_STEP, 2), dtype=np.float32) if process_only else None
            self._filled = 0
            self._packet_end = 0.0
        self._frames: deque = deque()
        self._total = self._voice = self._tail = 0
        self._started = self._ended = 0.0

    def feed(self, chunk: np.ndarray, now: float):
        import numpy as np

        samples = np.asarray(chunk, dtype=np.float32)
        if not samples.size:
            return
        mono = samples.mean(axis=1) if samples.ndim > 1 else samples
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
        stereo = self._stereo if samples.shape[1:] == (2,) else None
        while len(mono):
            take = min(_STEP - self._filled, len(mono))
            if stereo is not None:
                stereo[self._filled:self._filled + take] = samples[:take]
                samples = samples[take:]
            self._window[64 + self._filled:64 + self._filled + take] = mono[:take]
            mono = mono[take:]
            self._filled += take
            if self._filled == _STEP:
                segment = self._classify(now - len(mono) / self.rate, stereo)
                if segment:
                    yield segment

    def _classify(self, end: float, stereo: np.ndarray | None = None) -> Utterance | None:
        frame = self._window[64:64 + self._filled].copy()
        self._window[64 + self._filled:] = 0
        voiced = self._vad.is_speech(self._window)
        # Decide once from the strongest half of the first 320 ms of speech.
        # Later room noise and short pauses cannot pull the head to the other side.
        if voiced and stereo is not None and len(self._onset) < 10:
            self._onset.append((float((stereo * stereo).sum()), _voice_side(stereo)))
            if len(self._onset) == 10:
                cutoff = sorted(self._onset)[5][0]
                sides = {side for power, side in self._onset if power >= cutoff}
                self.voice_side = sides.pop() if len(sides) == 1 else 0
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
        self._onset.clear()
        self.voice_side = 0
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
