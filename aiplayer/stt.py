"""VRChat playback capture and local SenseVoice speech-to-text input."""

from __future__ import annotations

import asyncio
import queue
import re
import threading
import time
import warnings
import wave
import uuid
from collections import deque
from functools import lru_cache
from math import gcd
from pathlib import Path
from typing import Callable

from .config import Language, Stt
from .speakers import SpeakerLabel, Speakers

__all__ = [
    "STTError",
    "SttListener",
    "infer_language_from_text",
    "simplify_chinese",
]

_KANA_RE = re.compile(r"[\u3040-\u30ff]")
_CJK_RE = re.compile(r"[\u3400-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")


class STTError(RuntimeError):
    """Speech capture or recognition failed."""


@lru_cache(maxsize=1)
def _simplified_converter():
    try:
        from opencc import OpenCC
    except ImportError:
        return None
    return OpenCC("t2s")


def simplify_chinese(text: str) -> str:
    """Convert Traditional Chinese recognition output to Simplified Chinese."""
    converter = _simplified_converter()
    if converter is None or not text:
        return text
    return converter.convert(text)


def infer_language_from_text(text: str, detected: str) -> str:
    """Correct obvious script-based language mistakes on very short clips."""
    language = detected.lower()
    if _KANA_RE.search(text):
        return "ja"
    if _CJK_RE.search(text):
        return "zh" if language == "en" else language
    if _LATIN_RE.search(text) and not _CJK_RE.search(text):
        return "en"
    return language


class SttListener:
    """Capture VRChat output through WASAPI loopback and transcribe utterances."""

    def __init__(
        self,
        cfg: Stt,
        *,
        output_dir: Path,
        logger: Callable[[str], None] | None = None,
        language: Language = Language(),
    ) -> None:
        self.cfg = cfg
        self._language = language
        self.output_dir = output_dir
        self._log = logger or (lambda _message: None)
        self._stop = threading.Event()
        self._started = False
        self._thread: threading.Thread | None = None
        self._capture_thread: threading.Thread | None = None
        self._segments: queue.Queue = queue.Queue(maxsize=8)
        self._callback: Callable[[str, str, SpeakerLabel | None], None] | None = None
        self._room = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._speaker_error_at = float("-inf")
        self.speakers: Speakers | None = None
        self._sound_quiet_until = 0.0
        self._transcribing = False
        self._process_source = None
        self._process_format = None
        self._capture_sample_rate = max(8000, int(cfg.sample_rate))

    @property
    def sound_quiet_until(self) -> float:
        if self._started and (self._transcribing or not self._segments.empty()):
            return max(self._sound_quiet_until, time.monotonic() + 0.25)
        return self._sound_quiet_until

    @property
    def started(self) -> bool:
        return self._started

    def start(
        self, callback: Callable[[str, str, SpeakerLabel | None], None], *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> bool:
        if self._stop.is_set() and any(thread and thread.is_alive() for thread in (self._thread, self._capture_thread)):
            return False
        if self._started:
            return True
        if not self.cfg.enabled:
            return False
        self._stop.clear()
        self._callback = callback
        self._loop = loop
        self._started = True
        self._segments = queue.Queue(maxsize=8)
        self._thread = threading.Thread(
            target=self._run,
            name="aiplayer-stt",
            daemon=True,
        )
        self._thread.start()
        return True

    def _deliver(self, room: int, text: str, language: str, speaker: SpeakerLabel | None) -> None:
        # Check the capture generation on the consumer thread, even if the event
        # loop switched rooms after recognition and before this callback ran.
        if room == self._room and not self._stop.is_set() and self._callback is not None:
            self._callback(text, language, speaker)

    def reset_room(self) -> None:
        """Invalidate old queued and in-flight audio without reopening the device."""
        self._room += 1
        self._sound_quiet_until = 0.0
        if self.speakers is not None:
            self.speakers.reset_room()

    def stop(self) -> None:
        self._stop.set()
        if self._process_source is not None:
            self._process_source.close()
            self._process_source = None
        try:
            self._segments.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=8)
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=3)
        self._started = False
        self.speakers = None

    def _run(self) -> None:
        try:
            import numpy as np
            import sherpa_onnx
        except ImportError as exc:
            self._log(self._language.ui("[stt] 缺少依赖：", "[stt] Missing dependency: ") + str(exc))
            self._started = False
            return

        try:
            model_path = self.cfg.model_path
            tokens_path = self.cfg.tokens_path
            if not model_path.is_file():
                raise STTError(self._language.ui("SenseVoice 模型不存在：", "SenseVoice model missing: ") + str(model_path))
            if not tokens_path.is_file():
                raise STTError(self._language.ui("SenseVoice tokens 不存在：", "SenseVoice tokens missing: ") + str(tokens_path))
            self._log(self._language.ui("[stt] 加载 SenseVoice：", "[stt] Loading SenseVoice: ") + str(model_path))
            model = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model_path),
                tokens=str(tokens_path),
                num_threads=max(1, int(self.cfg.cpu_threads)),
                language=self.cfg.language.strip() or "auto",
                use_itn=bool(self.cfg.use_itn),
                provider="cpu",
            )
            process_only = (self.cfg.capture_mode.strip().lower() or "process") == "process"
            microphone = None if process_only else self._open_capture()
        except Exception as exc:
            self._log(self._language.ui("[stt] 初始化失败：", "[stt] Failed to start: ") + str(exc))
            if self._process_source is not None:
                self._process_source.close()
                self._process_source = None
            self._started = False
            return

        if self.cfg.speaker_model:
            try:
                if not self.cfg.speaker_model_path.is_file():
                    raise FileNotFoundError(self.cfg.speaker_model_path)
                self.speakers = Speakers(
                    self.cfg.speaker_model_path, self.cfg.speaker_profiles_path,
                    vad_threshold=self.cfg.vad_threshold, logger=self._log, language=self._language,
                )
                self._log(self._language.ui("[speaker] 本地说话人识别已启用", "[speaker] Local speaker recognition enabled"))
            except Exception as exc:
                self._log(self._language.ui("[speaker] 无法启用，继续正常转写：", "[speaker] Transcribing without speaker recognition: ") + str(exc))

        last_error = 0.0

        use_process = process_only or self._process_source is not None
        self._capture_thread = threading.Thread(
            target=self._capture_process_loop if use_process else self._capture_loop,
            args=(self._process_source if use_process else microphone, np),
            name="aiplayer-stt-capture",
            daemon=True,
        )
        self._capture_thread.start()
        try:
            while not self._stop.is_set():
                try:
                    segment = self._segments.get(timeout=0.5)
                except queue.Empty:
                    continue
                if segment is None:
                    break
                room, audio = segment
                if room != self._room:
                    continue
                try:
                    self._transcribing = True
                    audio_seconds = len(audio) / max(
                        1, int(self._capture_sample_rate)
                    )
                    started = time.monotonic()
                    audio = self._audio_at_16k(np, audio)
                    text, language = self._transcribe(model, np, audio)
                    elapsed_ms = int(
                        (time.monotonic() - started) * 1000
                    )
                    if room != self._room:
                        continue
                    if text and self._callback is not None:
                        speaker = self._identify(audio)
                        if room != self._room or self._stop.is_set():
                            continue
                        note = self.speakers.unidentified_reason if self.speakers and speaker is None else ""
                        self._log(self._language.ui(
                            f"[stt] 转写完成 {elapsed_ms}ms ({audio_seconds:.1f}s 音频)" + (f"，声纹未定（{note}）" if note else ""),
                            f"[stt] Transcribed {audio_seconds:.1f}s in {elapsed_ms}ms" + (" (unknown speaker)" if note else ""),
                        ))
                        if self._loop is None:
                            self._deliver(room, text, language, speaker)
                        else:
                            self._loop.call_soon_threadsafe(self._deliver, room, text, language, speaker)
                    else:
                        self._log(self._language.ui(f"[stt] 未识别或已过滤 {elapsed_ms}ms ({audio_seconds:.1f}s 音频)",
                                           f"[stt] No transcript for {audio_seconds:.1f}s ({elapsed_ms}ms)"))
                except Exception as exc:
                    now = time.monotonic()
                    if now - last_error > 5:
                        self._log(self._language.ui("[stt] 识别失败：", "[stt] Transcription failed: ") + str(exc))
                        last_error = now
                finally:
                    self._transcribing = False
        except Exception as exc:
            self._log(self._language.ui("[stt] 转写停止：", "[stt] Transcription stopped. ") + str(exc))
        finally:
            if self._capture_thread is not None:
                self._capture_thread.join(timeout=3)
            self._started = False

    def _identify(self, audio) -> SpeakerLabel | None:
        if self.speakers is not None:
            try:
                return self.speakers.identify(audio)
            except Exception as exc:
                now = time.monotonic()
                if now - self._speaker_error_at >= 5:
                    self._log(self._language.ui("[speaker] 本段识别失败，继续转写，下段重试：",
                                                "[speaker] Match failed. Retrying next segment. ") + str(exc))
                    self._speaker_error_at = now
        return None

    def _open_capture(self):
        mode = self.cfg.capture_mode.strip().lower() or "process"
        if mode not in {"process", "auto", "speaker"}:
            raise STTError(f"未知的语音捕获模式：{mode}")
        if mode != "speaker":
            try:
                self._open_process_capture()
            except Exception as exc:
                if mode == "process":
                    raise STTError(self._language.ui("只监听游戏进程，语音输入未启动：", "Game capture unavailable. ") + str(exc)) from exc
                self._log(self._language.ui("[stt] 进程音频不可用，回退系统回环：", "[stt] Using system loopback. ") + str(exc))
            else:
                return None

        import soundcard as sc

        speaker, microphone = self._resolve_loopback(sc)
        self._capture_sample_rate = max(8000, int(self.cfg.sample_rate))
        self._log(
            self._language.ui("[stt] 正在监听整个播放设备：", "[stt] Capturing the entire playback device: ")
            + f"{speaker.name} (VAD={self.cfg.vad_threshold:g})"
        )
        return microphone

    def _open_process_capture(self) -> None:
        from .process_audio import ProcessLoopbackSource, find_vrchat_pid

        pid = find_vrchat_pid(
            self.cfg.process_profile, self.cfg.process_name,
            allow_single_unprofiled=True, language=self._language,
        )
        source = ProcessLoopbackSource(
            self.cfg.process_helper_path, pid,
            sample_rate=self.cfg.process_sample_rate, logger=self._log,
        )
        try:
            audio_format = source.start()
        except Exception:
            source.close()
            raise
        self._process_source = source
        self._process_format = audio_format
        self._capture_sample_rate = audio_format.sample_rate
        self._log(
            self._language.ui("[stt] 正在监听进程：", "[stt] Listening to ")
            + f"{self.cfg.process_name} pid={pid} "
            f"format={audio_format.sample_rate}Hz/{audio_format.channels}ch/"
            f"{audio_format.bits_per_sample}bit (VAD={self.cfg.vad_threshold:g})"
        )

    def _capture_loop(self, microphone, np) -> None:
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=".*data discontinuity in recording.*",
                )
                with microphone.recorder(
                    samplerate=max(8000, int(self.cfg.sample_rate)),
                    channels=max(1, int(self.cfg.channels)),
                ) as recorder:
                    self._consume_audio_blocks(
                        self._speaker_blocks(recorder, np),
                        np,
                        self._capture_sample_rate,
                    )
        except Exception as exc:
            self._log(self._language.ui("[stt] 录音停止：", "[stt] Capture stopped. ") + str(exc))
        finally:
            self._close_segment_queue()

    def _capture_process_loop(self, source, np) -> None:
        previous_error = ""
        try:
            while not self._stop.is_set():
                try:
                    if source is None:
                        self._open_process_capture()
                        source = self._process_source
                    if self._stop.is_set():
                        break
                    previous_error = ""
                    self._consume_audio_blocks(self._process_blocks(source, np), np, self._capture_sample_rate)
                    message = "进程音频流已结束"
                except Exception as exc:
                    message = str(exc)
                finally:
                    if source is not None:
                        source.close()
                    self._process_source = source = None
                if self._stop.is_set():
                    break
                if message != previous_error:
                    self._log(f"[stt] {message}" + self._language.ui("，等待重新连接游戏进程", " Waiting to reconnect to the game."))
                    previous_error = message
                self._stop.wait(2.0)
        finally:
            self._close_segment_queue()

    def _speaker_blocks(self, recorder, np):
        block_frames = max(
            1,
            int(
                self._capture_sample_rate
                * self.cfg.block_ms
                / 1000
            ),
        )
        while not self._stop.is_set():
            chunk = recorder.record(numframes=block_frames)
            if chunk is None or len(chunk) == 0:
                continue
            yield np.asarray(chunk, dtype=np.float32)

    def _process_blocks(self, source, np):
        audio_format = self._process_format
        if source is None or audio_format is None:
            raise STTError("进程音频捕获格式未初始化")
        for packet in source.packets():
            if audio_format.is_float and audio_format.bits_per_sample == 32:
                samples = np.frombuffer(packet, dtype="<f4")
            elif not audio_format.is_float and audio_format.bits_per_sample == 16:
                samples = (
                    np.frombuffer(packet, dtype="<i2").astype(np.float32)
                    / 32768.0
                )
            else:
                raise STTError(
                    "不支持的进程音频格式："
                    f"{audio_format.bits_per_sample}bit "
                    f"float={audio_format.is_float}"
                )
            if audio_format.channels > 1:
                samples = samples.reshape(-1, audio_format.channels)
                samples = samples.mean(axis=1)
            yield np.asarray(samples, dtype=np.float32)

    def _consume_audio_blocks(self, blocks, np, sample_rate: int) -> None:
        sample_rate = max(1, int(sample_rate))
        pre_roll_samples = max(
            1,
            int(sample_rate * max(0, self.cfg.pre_roll_ms) / 1000),
        )
        silence_samples = max(
            1,
            int(sample_rate * max(0, self.cfg.silence_ms) / 1000),
        )
        min_speech_samples = max(
            1,
            int(sample_rate * max(0, self.cfg.min_speech_ms) / 1000),
        )
        max_samples = max(
            1,
            int(sample_rate * max(1, self.cfg.max_utterance_s)),
        )
        pre_roll: deque = deque()
        pre_roll_count = 0
        utterance: list = []
        active = False
        speech_samples = 0
        silent_samples = 0
        utterance_samples = 0

        room = self._room
        for chunk in blocks:
            if self._stop.is_set():
                return
            if room != self._room:
                room = self._room
                pre_roll.clear()
                utterance.clear()
                active = False
                pre_roll_count = speech_samples = silent_samples = utterance_samples = 0
            mono = np.asarray(chunk, dtype=np.float32)
            if not mono.size:
                continue
            if mono.ndim > 1:
                mono = mono.mean(axis=1)
            mono = mono - float(mono.mean())
            rms = float(np.sqrt(np.mean(mono * mono)))
            voiced = rms >= self.cfg.vad_threshold
            chunk_samples = len(mono)
            if voiced and speech_samples + chunk_samples >= min_speech_samples:
                self._sound_quiet_until = time.monotonic() + silence_samples / sample_rate

            if not active:
                pre_roll.append(mono.copy())
                pre_roll_count += chunk_samples
                while pre_roll_count > pre_roll_samples and len(pre_roll) > 1:
                    pre_roll_count -= len(pre_roll.popleft())
                if voiced:
                    active = True
                    speech_samples = chunk_samples
                    silent_samples = 0
                    utterance = list(pre_roll)
                    utterance_samples = pre_roll_count
                    pre_roll.clear()
                    pre_roll_count = 0
                continue

            utterance.append(mono.copy())
            utterance_samples += chunk_samples
            if voiced:
                speech_samples += chunk_samples
                silent_samples = 0
            else:
                silent_samples += chunk_samples

            ended_in_silence = silent_samples >= silence_samples
            too_long = utterance_samples >= max_samples
            if not ended_in_silence and not too_long:
                continue

            if speech_samples >= min_speech_samples:
                audio = np.concatenate(utterance)
                if ended_in_silence:
                    keep_silence = int(sample_rate * 0.15)
                    trim = max(0, silent_samples - keep_silence)
                    if trim and trim < len(audio):
                        audio = audio[:-trim]
                self._enqueue_segment((room, audio))
            utterance.clear()
            pre_roll.clear()
            active = False
            pre_roll_count = 0
            speech_samples = 0
            silent_samples = 0
            utterance_samples = 0

        if not self._stop.is_set() and speech_samples >= min_speech_samples and utterance:
            self._enqueue_segment((room, np.concatenate(utterance)))

    def _close_segment_queue(self) -> None:
        self._enqueue_segment(None)

    def _enqueue_segment(self, segment) -> None:
        while not self._stop.is_set():
            try:
                self._segments.put(segment, timeout=0.25)
                return
            except queue.Full:
                continue

    def _audio_at_16k(self, np, audio):
        sample_rate = max(8000, int(self._capture_sample_rate))
        if sample_rate != 16000:
            divisor = gcd(sample_rate, 16000)
            try:
                from scipy.signal import resample_poly

                audio = resample_poly(
                    audio,
                    16000 // divisor,
                    sample_rate // divisor,
                ).astype(np.float32)
            except ImportError:
                target = max(1, int(len(audio) * 16000 / sample_rate))
                positions = np.linspace(0, len(audio) - 1, target)
                audio = np.interp(
                    positions,
                    np.arange(len(audio)),
                    audio,
                ).astype(np.float32)
        return np.asarray(audio, dtype=np.float32)

    def _transcribe(self, model, np, audio) -> tuple[str, str]:
        stream = model.create_stream()
        stream.accept_waveform(16000, audio)
        model.decode_stream(stream)
        result = stream.result
        text = str(getattr(result, "text", "") or "").strip()
        detected_language = (
            str(getattr(result, "lang", "") or "")
            .strip("<|>")
            .strip()
            .lower()
        )
        text = " ".join(text.split())
        if not text:
            return "", detected_language
        detected_language = infer_language_from_text(text, detected_language)
        if (
            self.cfg.simplify_chinese
            and detected_language in {"zh", "yue"}
        ):
            text = simplify_chinese(text)
        if self.cfg.keep_audio:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            target = self.output_dir / f"stt-{uuid.uuid4().hex[:8]}.wav"
            with wave.open(str(target), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(16000)
                handle.writeframes(
                    (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
                )
        return text, detected_language

    def _resolve_loopback(self, sc):
        speakers = list(sc.all_speakers())
        selected = None
        wanted = self.cfg.device.strip().casefold()
        if wanted:
            selected = next(
                (
                    item
                    for item in speakers
                    if wanted in item.name.casefold()
                ),
                None,
            )
        if selected is None:
            selected = sc.default_speaker()
        if selected is None:
            raise STTError("找不到默认播放设备")
        microphone = sc.get_microphone(
            selected.name,
            include_loopback=True,
        )
        if microphone is None:
            raise STTError(f"无法打开输出回环：{selected.name}")
        return selected, microphone
