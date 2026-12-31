"""One reply's voice, from speculative synthesis to the first audible frame.

The runtime decides whether a reply is still wanted, and when to release its
caption and gesture. This module has no access to the room, model or avatar.
"""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from ..latency import TurnTrace
    from .tts import TtsItem, TtsOutput


async def wait_for_voice(wait: Callable[..., bool], timeout: float) -> bool:
    """Cancelling a waiter releases its thread. Only the owner can stop audio."""
    cancel = threading.Event()
    try:
        return await asyncio.to_thread(wait, timeout, cancel=cancel)
    finally:
        cancel.set()


@dataclass
class SpeechLine:
    output: TtsOutput
    text: str
    language: str
    trace: TurnTrace
    _prepared: TtsItem | None = field(default=None, init=False)

    def prefetch(self) -> Future | None:
        """Prepare the next line without reserving the device or showing a caption."""
        if hasattr(self.output, "prepare_next"):
            self._prepared = self.output.prepare_next(self.text, self.language)
            if self._prepared is not None:
                self.trace.mark("tts_preparing_during_playback")
                return self._prepared.audio
        return None

    def enqueue(self, *, hold: bool) -> threading.Event | None:
        """A held line may synthesize but must wait for the motion to finish."""
        self.trace.speech_chars += len(" ".join(self.text.split()))
        self.trace.mark("speech_ready")
        gate = None
        if self._prepared is not None:
            gate = self.output.enqueue_next(self._prepared, hold=hold)
        elif hold:
            gate = self.output.enqueue_prepared(self.text, language=self.language)
        else:
            self.output.enqueue(self.text, language=self.language)
        self.trace.mark("tts_enqueued")
        return gate

    def record_start(self, started: bool | None) -> None:
        """Called only if the draft still belongs to this turn after the wait."""
        output, trace = self.output, self.trace
        if timing := getattr(output, "timing", None):
            trace.marks["tts_enqueued"], trace.marks["tts_synthesis_started"], trace.marks["tts_audio_ready"] = timing
        if started:
            if getattr(output, "first_audio_seconds", 0):
                trace.tts_first_audio_ms = round(1000 * output.first_audio_seconds)
            playback = getattr(output, "playback", None)
            trace.marks["tts_playing"] = playback.started if playback and playback.started is not None else time.monotonic()
            return
        trace.mark("tts_start_failed")
        if output.pending:
            trace.mark("tts_wait_failed" if started is None else "tts_start_timeout")
            output.interrupt()
        elif stage := getattr(output, "failure_stage", ""):
            trace.mark(f"tts_{stage}_failed")
