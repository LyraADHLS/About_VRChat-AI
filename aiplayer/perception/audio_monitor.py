"""Play one VRChat process's audio on the physical output device."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

from ..config import AudioMonitor, Language
from .process_audio import (
    ProcessAudioError,
    ProcessAudioFormat,
    ProcessLoopbackSource,
    find_vrchat_pid,
)

__all__ = ["ProcessPlaybackMonitor", "decode_process_packet"]

_VIRTUAL_OUTPUT_MARKERS = (
    "voicemeeter",
    "cable input",
    "cable in",
)


def decode_process_packet(packet: bytes, audio_format: ProcessAudioFormat, np):
    """Decode the native helper's PCM packet into interleaved float32 audio."""
    if audio_format.is_float and audio_format.bits_per_sample == 32:
        samples = np.frombuffer(packet, dtype="<f4")
    elif not audio_format.is_float and audio_format.bits_per_sample == 16:
        samples = np.frombuffer(packet, dtype="<i2").astype(np.float32)
        samples /= 32768.0
    else:
        raise ProcessAudioError(
            "不支持的进程音频格式："
            f"{audio_format.bits_per_sample}bit "
            f"float={audio_format.is_float}"
        )

    channels = max(1, int(audio_format.channels))
    if samples.size % channels:
        raise ProcessAudioError("进程音频包长度与声道数不匹配")
    return np.asarray(samples.reshape(-1, channels), dtype=np.float32)


class ProcessPlaybackMonitor:
    """Continuously capture the player's process audio and send it to headphones."""

    def __init__(
        self,
        cfg: AudioMonitor,
        helper_path: Path,
        *,
        process_name: str = "VRChat.exe",
        logger: Callable[[str], None] | None = None,
        language: Language = Language(),
    ) -> None:
        self.cfg = cfg
        self._language = language
        self.helper_path = helper_path
        self.process_name = process_name
        self._log = logger or (lambda _message: None)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._source: ProcessLoopbackSource | None = None
        self._last_wait_message = ""

    def start(self) -> bool:
        if not self.cfg.enabled:
            return False
        if self._thread is not None and self._thread.is_alive():
            return True
        if not self.helper_path.is_file():
            self._log(self._language.ui("[audio-monitor] 进程音频工具不存在：", "[audio-monitor] Missing audio helper: ") + str(self.helper_path))
            return False

        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="aiplayer-player-audio",
            daemon=True,
        )
        self._thread.start()
        self._log(
            self._language.ui("[audio-monitor] 正在监听 玩家客户端 ", "[audio-monitor] Monitoring player client ")
            + f"profile={self.cfg.process_profile} -> "
            + (self.cfg.device or self._language.ui("默认扬声器", "default output"))
        )
        return True

    def stop(self) -> None:
        self._stop.set()
        source = self._source
        if source is not None:
            source.close()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=4)
        self._thread = None
        self._source = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                pid = find_vrchat_pid(
                    self.cfg.process_profile,
                    self.process_name,
                    language=self._language,
                )
                self._last_wait_message = ""
                self._play_process(pid)
            except ProcessAudioError as exc:
                self._log_once(str(exc))
            except Exception as exc:
                self._log_once(self._language.ui("音频转发失败：", "Audio forwarding failed: ") + str(exc))

            if not self._stop.is_set():
                self._stop.wait(max(0.5, float(self.cfg.retry_s)))

    def _play_process(self, pid: int) -> None:
        import numpy as np
        import soundcard as sc

        source = ProcessLoopbackSource(
            self.helper_path,
            pid,
            logger=self._log,
        )
        self._source = source
        try:
            audio_format = source.start()
            speaker = self._resolve_speaker(sc)
            self._log(
                self._language.ui("[audio-monitor] 已连接 玩家客户端 ", "[audio-monitor] Connected to player client ")
                + f"pid={pid} {audio_format.sample_rate}Hz/"
                f"{audio_format.channels}ch -> {speaker.name}"
            )
            self._play_packets(source, speaker, audio_format, np)
        finally:
            source.close()
            self._source = None

    def _resolve_speaker(self, sc):
        wanted = self.cfg.device.strip().casefold()
        if wanted:
            selected = next(
                (
                    item
                    for item in sc.all_speakers()
                    if wanted in item.name.casefold()
                ),
                None,
            )
            if selected is not None:
                return self._ensure_physical_output(selected)
            raise ProcessAudioError(self._language.ui("找不到播放设备：", "Playback device not found: ") + self.cfg.device)

        selected = sc.default_speaker()
        if selected is None:
            raise ProcessAudioError(self._language.ui("找不到默认播放设备", "No default playback device."))
        if self._is_virtual(selected):
            physical = [speaker for speaker in sc.all_speakers() if not self._is_virtual(speaker)]
            if len(physical) == 1:
                return physical[0]
        return self._ensure_physical_output(selected)

    @staticmethod
    def _is_virtual(speaker) -> bool:
        name = str(getattr(speaker, "name", "")).casefold()
        return any(marker in name for marker in _VIRTUAL_OUTPUT_MARKERS)

    def _ensure_physical_output(self, speaker):
        if self._is_virtual(speaker):
            raise ProcessAudioError(
                self._language.ui("玩家客户端 监听目标不能是虚拟输入设备，否则会形成回放环路：",
                                  "Choose physical headphones or speakers to avoid feedback. Virtual device: ")
                + str(getattr(speaker, "name", ""))
            )
        return speaker

    def _play_packets(
        self,
        source: ProcessLoopbackSource,
        speaker,
        audio_format: ProcessAudioFormat,
        np,
    ) -> None:
        block_frames = max(
            1,
            int(
                audio_format.sample_rate
                * max(20, int(self.cfg.buffer_ms))
                / 1000
            ),
        )
        pending: list = []
        pending_frames = 0

        with speaker.player(
            samplerate=audio_format.sample_rate,
            channels=audio_format.channels,
            blocksize=block_frames,
        ) as player:
            for packet in source.packets():
                if self._stop.is_set():
                    return
                audio = decode_process_packet(packet, audio_format, np)
                if not len(audio):
                    continue
                pending.append(audio)
                pending_frames += len(audio)
                if pending_frames < block_frames:
                    continue

                merged = np.concatenate(pending, axis=0)
                offset = 0
                while len(merged) - offset >= block_frames:
                    player.play(merged[offset : offset + block_frames])
                    offset += block_frames
                remainder = merged[offset:]
                pending = [remainder] if len(remainder) else []
                pending_frames = len(remainder)

            if pending and not self._stop.is_set():
                player.play(np.concatenate(pending, axis=0))

    def _log_once(self, message: str) -> None:
        if message == self._last_wait_message:
            return
        self._last_wait_message = message
        self._log(f"[audio-monitor] {message}")
