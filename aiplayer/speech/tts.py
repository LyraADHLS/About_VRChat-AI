"""可替换的语音输出层。

支持 Windows SAPI、免 API Key 的 Edge TTS、本地 GPT-SoVITS 和 OpenAI
兼容的 ``/audio/speech``。
上层只向 ``TtsOutput`` 提交一句话，由后台线程完成合成与播放，因此 LLM 可以
继续生成下一句。SAPI 不需要 API Key；云端 provider 的密钥与 LLM 密钥分开读取。
"""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse
import uuid
import wave
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Awaitable, Callable, TypeVar

from ..config import Language, Tts

_T = TypeVar("_T")

__all__ = ["PlaybackProgress", "TTSError", "TtsItem", "TtsOutput", "list_sapi_voices"]


class TTSError(RuntimeError):
    """语音合成或播放失败。"""

    def __init__(self, message: str, *, stage: str = "") -> None:
        super().__init__(message)
        self.stage = stage


_CLOUD_PROVIDERS = {"openai"}
_HTTP_PROVIDERS = _CLOUD_PROVIDERS | {"gpt-sovits"}
_DEFAULT_OPENAI_BASE = "https://api.openai.com/v1"
_DEFAULT_GPT_SOVITS_BASE = "http://127.0.0.1:9880"
_DEFAULT_EDGE_VOICE = "zh-CN-XiaoxiaoNeural"
_MAX_AUDIO_BYTES = 32 * 1024 * 1024
_MIN_AUDIO_SECONDS = 0.05


@dataclass
class PlaybackProgress:
    """Local output boundaries for one reply. Only the playback worker writes them."""
    started: float | None = None
    first_ended: float | None = None
    tail_started: float | None = None
    ended: float | None = None


@dataclass(frozen=True)
class TtsItem:
    first: str
    tail: str
    language: str
    generation: int
    queued_at: float
    start_gate: threading.Event | None = None
    audio: Future[tuple[float, bytes, float]] | None = None


_SAPI_SCRIPT = r"""
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
Add-Type -AssemblyName System.Speech
$text = [IO.File]::ReadAllText($env:AIPLAYER_TTS_TEXT, [Text.Encoding]::UTF8)
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    if ($env:AIPLAYER_TTS_VOICE) {
        $synth.SelectVoice($env:AIPLAYER_TTS_VOICE)
    }
    $synth.Rate = [int]$env:AIPLAYER_TTS_RATE
    $synth.Volume = [int]$env:AIPLAYER_TTS_VOLUME
    $synth.SetOutputToWaveFile($env:AIPLAYER_TTS_OUT)
    $synth.Speak($text)
}
finally {
    $synth.Dispose()
}
"""

_LIST_VOICES_SCRIPT = r"""
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()
Add-Type -AssemblyName System.Speech
$synth = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $items = @(
        $synth.GetInstalledVoices() |
        Where-Object { $_.Enabled } |
        ForEach-Object {
            [PSCustomObject]@{
                name = $_.VoiceInfo.Name
                culture = $_.VoiceInfo.Culture.Name
                gender = $_.VoiceInfo.Gender.ToString()
            }
        }
    )
    if ($items.Count -eq 0) {
        Write-Output "[]"
    }
    else {
        $items | ConvertTo-Json -Compress
    }
}
finally {
    $synth.Dispose()
}
"""


def _powershell() -> str:
    executable = shutil.which("powershell.exe") or shutil.which("powershell")
    if not executable:
        raise TTSError("找不到 Windows PowerShell，SAPI TTS 不可用")
    return executable


def _hidden_process_flags() -> int:
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0))


def list_sapi_voices() -> list[dict[str, str]]:
    """返回当前系统可用的 SAPI 音色，供配置和命令行检查。"""
    if os.name != "nt":
        raise TTSError("SAPI TTS 仅支持 Windows")
    try:
        proc = subprocess.run(
            [
                _powershell(),
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-Sta",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                _LIST_VOICES_SCRIPT,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            creationflags=_hidden_process_flags(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise TTSError(f"读取 SAPI 音色失败：{exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise TTSError(f"读取 SAPI 音色失败：{detail or proc.returncode}")
    try:
        payload = json.loads((proc.stdout or "[]").strip())
    except json.JSONDecodeError as exc:
        raise TTSError(f"SAPI 音色列表格式异常：{proc.stdout!r}") from exc
    return [item for item in payload if isinstance(item, dict)]


def _sentence_pair(text: str, synthesis_ratio: float = 2.) -> tuple[str, str]:
    """Split only where the second request is likely to fit into the first audio.

    Do not split short interjections, decimals or clauses at commas. One
    extra request at most, always using the already validated speech draft.
    """
    ratio = max(2., synthesis_ratio)
    if len(text) >= 20:
        for stop in re.finditer(r"""[。！？!?]+[」』”’"']*|[.](?=\s)""", text):
            first, rest = text[:stop.end()], text[stop.end():].lstrip()
            if len(first) >= ratio * len(rest) and len(rest) >= 5 and any(c.isalnum() for c in rest):
                return first, rest
    return text, ""


class TtsOutput:
    """按提交顺序播放。播放期间可提前合成后续语音。"""

    def __init__(
        self,
        cfg: Tts,
        logger: Callable[[str], None] | None = None,
        *,
        language: Language | None = None,
    ) -> None:
        self.cfg = cfg
        self._ui = (language or Language()).ui
        self._log = logger or (lambda _message: None)
        self._queue: queue.Queue[TtsItem | None] = queue.Queue()
        self._condition = threading.Condition()
        self._pending = 0
        self._generation = 0
        self._last_error: str | None = None
        self.failure_stage = ""
        self._timing: tuple[float, float, float] | None = None
        self._synthesis_ratio = 2.
        self._worker: threading.Thread | None = None
        self._synthesis = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts-next")
        self._started = False
        self._closed = False
        self._selected_voice = ""
        self._cancel = threading.Event()
        self._playback_started = threading.Event()
        self._play_committed = False
        self.playback = PlaybackProgress()
        self.playback_level = 0.0
        self.first_audio_seconds = 0.0
        self.audio_seconds = 0.0
        self.submitted_seconds = 0.0
        self.tail_wait_ms: int | None = None
        self._playback_device_logged = False
        self._proc: subprocess.Popen[str] | None = None
        self._proc_lock = threading.Lock()
        # Only a draft prepared *behind* playback carries a generation here.
        # A device timeout must stop the current tail, not that next request.
        self._requests: dict[asyncio.Task, int | None] = {}
        self._request_lock = threading.Lock()
        self._api_key = ""
        self._provider = cfg.provider.strip().lower()
        # Only a service launched alongside this player may still be loading.
        launching = os.environ.get("VRC_AI_STARTING_TTS")
        self._startup_until = 0.
        if self._provider == "gpt-sovits" and launching and launching == cfg.base_url.rstrip("/"):
            self._startup_until = time.monotonic() + 45
        if self._provider in {"openai-compatible", "openai_compatible"}:
            self._provider = "openai"
        self._text_language = (language.speech if language else cfg.text_lang).strip().lower() or "auto"

    @property
    def started(self) -> bool:
        return self._started

    @property
    def pending(self) -> int:
        with self._condition:
            return self._pending

    @property
    def last_error(self) -> str | None:
        """返回最近一个已完成句子的合成或播放错误。"""
        with self._condition:
            return self._last_error

    @property
    def timing(self) -> tuple[float, float, float] | None:
        """Monotonic timestamps for queue, synthesis start, and audio ready."""
        with self._condition:
            return self._timing

    def set_text_language(self, language: str) -> None:
        """Keep TTS input language aligned with the current speech mode."""
        self._text_language = language.strip().lower() or "auto"

    def start(self) -> bool:
        if self._started:
            return True
        if not self.cfg.enabled:
            return False
        ui = self._ui
        if self._provider == "edge":
            missing = [
                name
                for name in ("edge_tts", "av")
                if importlib.util.find_spec(name) is None
            ]
            if missing:
                self._log(
                    ui(f"[tts] Edge TTS 缺少可选依赖：{', '.join(missing)}；本次回退到 SAPI",
                       f"[tts] Missing Edge TTS dependencies ({', '.join(missing)}). Trying SAPI.")
                )
                self._provider = "sapi"
        if self._provider == "sapi":
            if os.name != "nt":
                self._log(ui("[tts] SAPI 仅支持 Windows，语音关闭", "[tts] SAPI requires Windows. Speech disabled."))
                return False
            try:
                voices = list_sapi_voices()
            except TTSError as exc:
                self._log(ui(f"[tts] {exc}，语音关闭", f"[tts] Could not list Windows voices. Speech disabled. {exc}"))
                return False
            if not voices:
                self._log(ui("[tts] 系统没有可用 SAPI 音色，语音关闭",
                             "[tts] No SAPI voices found. Install a Windows speech voice and restart."))
                return False

            selected = self.cfg.voice.strip()
            if selected and selected not in {item.get("name") for item in voices}:
                self._log(ui(f"[tts] 找不到音色 {selected!r}，尝试自动选择", f"[tts] Voice {selected!r} unavailable. Trying automatic selection."))
                selected = ""
            if not selected and self._text_language == "en":
                selected = next((v["name"] for v in voices if v.get("name") and
                                 v.get("culture", "").lower().split("-")[0] == "en"), "")
                if not selected:
                    self._log(ui("[tts] 未找到英文 SAPI 音色。请安装英文语音并重启，当前仅显示字幕。",
                                 "[tts] No English SAPI voice found. Install an English Windows voice and restart. Captions remain available."))
                    return False
            self._selected_voice = selected
            detail = (
                f"voice={selected or ui('系统默认', 'system default')} rate={self.cfg.rate} "
                f"volume={self.cfg.volume}"
            )
        elif self._provider == "edge":
            selected = self.cfg.voice.strip() or ("en-US-JennyNeural" if self._text_language == "en" else _DEFAULT_EDGE_VOICE)
            self._selected_voice = selected
            detail = (
                f"voice={selected} rate={self.cfg.rate} "
                f"volume={self.cfg.volume}"
            )
        elif self._provider == "gpt-sovits":
            prompt_text = self.cfg.ref_text.strip()
            if not self.cfg.ref_audio.strip():
                self._log(self._ui("[tts] GPT-SoVITS 缺少 ref_audio，语音关闭", "[tts] Set ref_audio to enable GPT-SoVITS."))
                return False
            ref_audio = self.cfg.ref_audio_path
            if not ref_audio.is_file():
                self._log(
                    ui(f"[tts] GPT-SoVITS 参考音频不存在：{ref_audio}，语音关闭",
                       f"[tts] GPT-SoVITS reference file missing: {ref_audio}")
                )
                return False
            if not prompt_text:
                self._log(self._ui("[tts] GPT-SoVITS 缺少 ref_text，语音关闭", "[tts] Set ref_text to enable GPT-SoVITS."))
                return False
            self._selected_voice = self.cfg.voice.strip() or ref_audio.stem
            detail = (
                f"voice={self._selected_voice} ref={ref_audio} "
                f"default_text_lang={self._text_language}"
            )
        elif self._provider in _CLOUD_PROVIDERS:
            selected = self.cfg.voice.strip()
            if not selected:
                self._log(
                    ui(f"[tts] provider={self._provider} 需要配置 voice，语音关闭",
                       f"[tts] Set a voice to use {self._provider}.")
                )
                return False
            api_key, source = self.cfg.key_and_source()
            if not api_key:
                env = self.cfg.api_key_env or self._provider.upper() + "_API_KEY"
                self._log(ui(f"[tts] 没有云端 TTS 密钥，设置环境变量 {env}，或在 secret.toml 填 tts_api_key，语音关闭",
                             f"[tts] Missing key. Set {env} or provide tts_api_key in secret.toml."))
                return False
            self._api_key = api_key
            self._selected_voice = selected
            detail = (
                f"voice={selected} "
                f"model={self.cfg.model or self._default_model()} "
                f"key={source}"
            )
        else:
            self._log(self._ui(f"[tts] 暂不支持 provider={self.cfg.provider!r}，语音关闭", f"[tts] Unsupported provider {self.cfg.provider!r}."))
            return False

        if self._provider in _HTTP_PROVIDERS and importlib.util.find_spec("aiohttp") is None:
            self._log(self._ui("[tts] HTTP TTS 需要安装 requirements-tts.txt，语音关闭", "[tts] Install requirements-tts.txt for HTTP speech."))
            return False
        self._started = True
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="aiplayer-tts",
            daemon=True,
        )
        self._worker.start()
        output_device = self.cfg.output_device.strip() or ui("系统默认", "system default")
        self._log(
            f"[tts] provider={self._provider} {detail} "
            f"playback={self.cfg.playback}"
            + (ui(" · 配置的输出设备：", " · Output: ") + output_device if self.cfg.playback else "")
        )
        return True

    def enqueue(self, text: str, language: str | None = None) -> None:
        """提交一句话；返回时不会等待合成或播放。"""
        self._enqueue(text, language=language, start_gate=None)

    def _make_item(self, text: str, language: str, gate: threading.Event | None = None) -> TtsItem:
        # Decide once. Prefetch and playback must use exactly the same boundary.
        first, tail = text, ""
        if (self._provider == "gpt-sovits" and self.cfg.early_sentence and self.cfg.whole_turn
                and self.cfg.playback and not self.cfg.keep_audio):
            first, tail = _sentence_pair(text, self._synthesis_ratio)
        return TtsItem(first, tail, language, self._generation, time.monotonic(), gate)

    def prepare_next(self, text: str, language: str) -> TtsItem | None:
        """Use idle synthesis time during playback, without joining the playing turn."""
        if self._provider != "gpt-sovits" or not self.cfg.whole_turn or not self.cfg.playback:
            return None
        with self._condition:
            if (self._closed or self._pending != 1 or self._cancel.is_set()
                    or not self._playback_started.is_set()):
                return None
            item = self._make_item(" ".join(text.split()), language)

            def fetch() -> tuple[float, bytes, float]:
                started = time.monotonic()
                if item.generation != self._generation:
                    raise TTSError("已取消上一轮语音")
                data = self._gpt_sovits_audio(item.first, language=item.language, draft=item.generation)
                return started, data, time.monotonic()

            return replace(item, audio=self._synthesis.submit(fetch))

    def enqueue_next(self, item: TtsItem, *, hold: bool) -> threading.Event | None:
        gate = threading.Event() if hold else None
        self._put(replace(item, start_gate=gate))
        return gate

    def enqueue_prepared(
        self,
        text: str,
        language: str | None = None,
    ) -> threading.Event:
        """Synthesize in the worker but hold playback until the gate is set."""
        gate = threading.Event()
        self._enqueue(text, language=language, start_gate=gate)
        return gate

    def _enqueue(
        self,
        text: str,
        *,
        language: str | None,
        start_gate: threading.Event | None,
    ) -> None:
        if not self._started or self._closed:
            return
        cleaned = " ".join(text.split())
        if not cleaned:
            return
        target_language = (
            language.strip().lower()
            if language and language.strip()
            else self._text_language
        )
        self._put(self._make_item(cleaned, target_language or "auto", start_gate))

    def _put(self, item: TtsItem) -> None:
        with self._condition:
            if self._closed or item.generation != self._generation:
                return
            self._playback_started.clear()
            self._play_committed = False
            self._pending += 1
            self._timing = None
            self._queue.put(item)

    def wait_idle(self, timeout: float | None = None, *, cancel: threading.Event | None = None) -> bool:
        """等待当前已提交的句子全部合成并播放完。"""
        deadline = time.monotonic() + (
            timeout if timeout is not None else self.cfg.wait_timeout_s
        )
        with self._condition:
            generation = self._generation
            while self._pending and generation == self._generation:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or (cancel is not None and cancel.is_set()):
                    return False
                self._condition.wait(min(remaining, 0.25))
            return generation == self._generation

    def wait_playback_started(
        self, timeout: float | None = None, *, cancel: threading.Event | None = None,
    ) -> bool:
        """等待下一条音频真正开始播放；合成失败时返回 False。"""
        deadline = time.monotonic() + (
            timeout if timeout is not None else self.cfg.wait_timeout_s
        )
        with self._condition:
            generation = self._generation
            while generation == self._generation:
                if self._playback_started.is_set():
                    return True
                remaining = deadline - time.monotonic()
                if not self._pending or remaining <= 0 or (cancel is not None and cancel.is_set()):
                    break
                self._condition.wait(min(remaining, 0.25))
            return False

    def withdraw_unplayed(self) -> bool:
        """Withdraw an unplayed draft atomically, never cut into a playback call."""
        with self._condition:
            if not self._pending or self._play_committed or self._playback_started.is_set():
                return False
            self.interrupt()
            return True

    def interrupt(self) -> None:
        """停止当前声音并清空待播放句子。"""
        self._stop(playback_only=False)

    def expire_playback(self) -> None:
        """Stop a stalled utterance without invalidating the next unsubmitted draft."""
        self._stop(playback_only=True)

    def _stop(self, *, playback_only: bool) -> None:
        with self._condition:
            if playback_only and (not self._pending or self._cancel.is_set()):
                return
            playing = self._playback_started.is_set()
            if playback_only and playing:
                # The tail's HTTP cancellation is a consequence of this stop.
                # Record the cause before the worker can report a provider error.
                self.failure_stage = "playback"
                self._last_error = self._ui("未能等到播放结束，已停止本句", "Stopped while waiting for playback.")
            keep_next = playback_only and playing and self._pending == 1
            if not keep_next:
                self._generation += 1
            self._cancel.set()
            self._playback_started.clear()
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                self._queue.task_done()
                if item is None:
                    self._queue.put(None)
                    break
                self._pending -= 1
            self._condition.notify_all()
        if os.name == "nt":
            try:
                import winsound

                winsound.PlaySound(None, winsound.SND_PURGE)
            except (ImportError, RuntimeError):
                pass
        with self._proc_lock:
            proc = self._proc
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
        self._cancel_request(keep_next=keep_next)

    def _cancel_request(self, *, keep_next: bool = False) -> None:
        with self._request_lock:
            for task, draft in self._requests.items():
                if not keep_next or draft is None:
                    task.get_loop().call_soon_threadsafe(task.cancel)

    def _run_request(self, send: Callable[[], Awaitable[_T]], *, draft: int | None = None) -> _T:
        """Own the cancellable request on the TTS worker, including response reads."""
        async def run() -> _T:
            task = asyncio.current_task()
            with self._request_lock:
                cancelled = self._cancel.is_set() if draft is None else draft != self._generation
                if cancelled:
                    raise TTSError("TTS 请求已取消")
                self._requests[task] = draft
            try:
                async with asyncio.timeout(max(1.0, self.cfg.timeout_s)):
                    return await send()
            finally:
                with self._request_lock:
                    self._requests.pop(task)

        try:
            return asyncio.run(run())
        except asyncio.CancelledError as exc:
            raise TTSError("TTS 请求已取消") from exc
        except TimeoutError as exc:
            raise TTSError("TTS 合成超时") from exc

    def close(self) -> None:
        if not self._started:
            return
        self._closed = True
        self.interrupt()
        self._synthesis.shutdown(wait=False, cancel_futures=True)
        self._queue.put(None)
        if self._worker is not None:
            self._worker.join(timeout=5)
        self._started = False
        self._api_key = ""

    def _worker_loop(self) -> None:
        if self._provider in _HTTP_PROVIDERS:
            # Load the HTTP client in the existing worker before the first utterance.
            try:
                importlib.import_module("aiohttp")
            except ImportError as exc:
                self._log(self._ui(f"[tts] HTTP TTS 加载失败：{exc}", f"[tts] HTTP speech failed to load. {exc}"))
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                return
            first, tail = item.first, item.tail
            start_gate = item.start_gate
            with self._condition:
                if item.generation != self._generation:
                    self._pending -= 1
                    self._condition.notify_all()
                    self._queue.task_done()
                    continue
                self._cancel.clear()
                self._last_error = None
                self.failure_stage = ""
                self.playback = PlaybackProgress()
                self.first_audio_seconds = self.audio_seconds = self.submitted_seconds = 0.0
                self.tail_wait_ms = None
            started = time.monotonic()
            wav_path: Path | None = None
            tail_path: Path | None = None
            keep = keep_tail = False
            try:
                self._log(self._ui(f"[tts] 合成 lang={item.language} · {len(first) + len(tail)} 字",
                                   f"[tts] Synthesizing lang={item.language} · {len(first) + len(tail)} characters"))
                if item.audio is not None:
                    started, audio, ready = item.audio.result()
                    if self._cancel.is_set():
                        continue
                    wav_path, keep = self._save_audio(audio)
                else:
                    wav_path, keep = self._synthesize(first, language=item.language)
                    ready = time.monotonic()
                with self._condition:
                    if item.generation == self._generation:
                        self._timing = (item.queued_at, started, ready)
                        self.first_audio_seconds = self.audio_seconds
                        if self.cfg.early_sentence and self.first_audio_seconds:
                            # Seconds of synthesis per second of audio, excluding queue and playback waits.
                            self._synthesis_ratio = (ready - started) / self.first_audio_seconds
                if start_gate is not None and not self._cancel.is_set():
                    while not start_gate.wait(0.05):
                        if self._cancel.is_set() or self._closed:
                            break
                with self._condition:
                    if self._cancel.is_set() or self._closed:
                        continue
                    self._play_committed = True
                if tail:
                    tail_path, keep_tail = self._play_first(wav_path, tail, item.language)
                    if not self._cancel.is_set():
                        self._play(tail_path)
                else:
                    self._play(wav_path)
            except Exception as exc:
                with self._condition:
                    # Only the first failure of the current item owns its record.
                    if item.generation != self._generation or self.failure_stage:
                        continue
                    self._last_error = str(exc)
                    self.failure_stage = getattr(exc, "stage", "") or (
                        "playback" if wav_path is not None else "synthesis"
                    )
                self._log(self._ui(f"[tts] 失败：{exc}", f"[tts] Failed. {exc}"))
            finally:
                if self.playback.started is not None:
                    self.playback.ended = time.monotonic()
                self.playback_level = 0.0
                for path, save in ((wav_path, keep), (tail_path, keep_tail)):
                    self._discard_temporary(path, save)
                if not self._cancel.is_set() and not self._last_error:
                    elapsed = int((time.monotonic() - started) * 1000)
                    self._log(self._ui(
                        f"[tts] 完成 {elapsed}ms · 音频 {self.audio_seconds:.2f}s · 送往设备 {self.submitted_seconds:.2f}s",
                        f"[tts] Finished in {elapsed}ms · audio {self.audio_seconds:.2f}s · sent to device {self.submitted_seconds:.2f}s",
                    ))
                self._finish_item()
                self._queue.task_done()

    @staticmethod
    def _discard_temporary(path: Path | None, keep: bool) -> None:
        if path is not None and not keep:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass

    def _play_first(self, wav_path: Path, tail: str, language: str) -> tuple[Path, bool]:
        """Queue this tail before exposing playback to any following turn."""
        remaining = self._synthesis.submit(self._synthesize, tail, language=language)
        try:
            self._play(wav_path)
        except Exception:
            if not remaining.done():
                self._cancel.set()
                self._cancel_request(keep_next=True)
            if not remaining.cancel() and remaining.exception() is None:
                self._discard_temporary(*remaining.result())
            raise
        ended = time.monotonic()
        if self.playback.started is not None and not self._cancel.is_set() and not self._closed:
            self.playback.first_ended = ended
        self.playback_level = 0.
        try:
            return remaining.result()
        except Exception as exc:
            raise TTSError(f"后段合成失败：{exc}", stage=getattr(exc, "stage", "") or "synthesis") from exc
        finally:
            self.tail_wait_ms = round((time.monotonic() - ended) * 1000)

    def _synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
    ) -> tuple[Path, bool]:
        if self._provider == "sapi":
            return self._synthesize_sapi(text)
        if self._provider == "edge":
            return self._synthesize_edge(text)
        if self._provider == "gpt-sovits":
            return self._synthesize_gpt_sovits(
                text,
                language=language,
            )
        return self._synthesize_cloud(text)

    def _new_output_path(self) -> tuple[Path, bool]:
        keep = bool(self.cfg.keep_audio)
        output_dir = self.cfg.output_path
        output_dir.mkdir(parents=True, exist_ok=True)
        if keep:
            stem = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
            wav_path = output_dir / f"{stem}.wav"
        else:
            handle, name = tempfile.mkstemp(
                prefix="aiplayer-tts-",
                suffix=".wav",
                dir=output_dir,
            )
            os.close(handle)
            wav_path = Path(name)
            wav_path.unlink(missing_ok=True)
        return wav_path, keep

    def _synthesize_sapi(self, text: str) -> tuple[Path, bool]:
        wav_path, keep = self._new_output_path()

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".txt",
            delete=False,
            dir=self.cfg.output_path,
        ) as handle:
            handle.write(text)
            text_path = Path(handle.name)

        env = os.environ.copy()
        env.update(
            {
                "AIPLAYER_TTS_TEXT": str(text_path),
                "AIPLAYER_TTS_OUT": str(wav_path),
                "AIPLAYER_TTS_VOICE": self._selected_voice,
                "AIPLAYER_TTS_RATE": str(max(-10, min(10, int(self.cfg.rate)))),
                "AIPLAYER_TTS_VOLUME": str(
                    max(0, min(100, int(self.cfg.volume)))
                ),
            }
        )
        try:
            with self._proc_lock:
                if self._cancel.is_set():
                    return wav_path, keep
                self._proc = subprocess.Popen(
                    [
                        _powershell(),
                        "-NoLogo",
                        "-NoProfile",
                        "-NonInteractive",
                        "-Sta",
                        "-ExecutionPolicy",
                        "Bypass",
                        "-Command",
                        _SAPI_SCRIPT,
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    creationflags=_hidden_process_flags(),
                )
            proc = self._proc
            assert proc is not None
            try:
                _stdout, stderr = proc.communicate(timeout=self.cfg.wait_timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                _stdout, stderr = proc.communicate()
                raise TTSError("SAPI 合成超时")
        finally:
            with self._proc_lock:
                self._proc = None
            try:
                text_path.unlink(missing_ok=True)
            except OSError:
                pass

        if self._cancel.is_set():
            return wav_path, keep
        if proc.returncode != 0:
            detail = (stderr or "").strip()
            raise TTSError(f"SAPI 合成失败：{detail or proc.returncode}")
        self.audio_seconds += self._validate_wav(wav_path)
        return wav_path, keep

    def _synthesize_edge(self, text: str) -> tuple[Path, bool]:
        wav_path, keep = self._new_output_path()
        try:
            audio = self._edge_audio(text)
            if self._cancel.is_set():
                return wav_path, keep
            self._mp3_to_wav(audio, wav_path)
            self.audio_seconds += self._validate_wav(wav_path)
            return wav_path, keep
        except Exception:
            if not keep:
                wav_path.unlink(missing_ok=True)
            raise

    def _edge_audio(self, text: str) -> bytes:
        try:
            import edge_tts
        except ImportError as exc:
            raise TTSError("Edge TTS 未安装") from exc

        rate = max(-10, min(10, int(self.cfg.rate))) * 10
        volume = max(0, min(100, int(self.cfg.volume))) - 100
        timeout = max(1.0, float(self.cfg.timeout_s))

        async def collect() -> bytes:
            communicator = edge_tts.Communicate(
                text,
                self._selected_voice or _DEFAULT_EDGE_VOICE,
                rate=f"{rate:+d}%",
                volume=f"{volume:+d}%",
                connect_timeout=max(1, min(30, int(timeout))),
                receive_timeout=max(1, min(60, int(timeout))),
            )
            chunks: list[bytes] = []
            async for chunk in communicator.stream():
                if self._cancel.is_set():
                    break
                if chunk.get("type") == "audio":
                    chunks.append(chunk["data"])
            return b"".join(chunks)

        try:
            audio = self._run_request(collect)
        except Exception as exc:
            if self._cancel.is_set():
                raise TTSError("Edge TTS 请求已取消") from exc
            if isinstance(exc, TTSError):
                raise
            raise TTSError(f"Edge TTS 请求失败：{exc}") from exc
        if not audio:
            raise TTSError("Edge TTS 返回了空音频")
        return audio

    @staticmethod
    def _mp3_to_wav(audio: bytes, wav_path: Path) -> None:
        try:
            import av
        except ImportError as exc:
            raise TTSError("Edge TTS 音频转换缺少 PyAV") from exc

        chunks: list[bytes] = []
        try:
            with av.open(io.BytesIO(audio), mode="r") as container:
                stream = next(iter(container.streams.audio), None)
                if stream is None:
                    raise TTSError("Edge TTS 返回文件中没有音轨")
                resampler = av.AudioResampler(
                    format="s16",
                    layout="mono",
                    rate=24000,
                )
                for frame in container.decode(stream):
                    for output in resampler.resample(frame):
                        chunks.append(output.to_ndarray().tobytes())
                for output in resampler.resample(None):
                    chunks.append(output.to_ndarray().tobytes())
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"Edge TTS 音频转换失败：{exc}") from exc
        if not chunks:
            raise TTSError("Edge TTS 没有解码出音频")
        try:
            with wave.open(str(wav_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(24000)
                handle.writeframes(b"".join(chunks))
        except OSError as exc:
            raise TTSError(f"Edge TTS WAV 写入失败：{exc}") from exc

    def _synthesize_cloud(self, text: str) -> tuple[Path, bool]:
        return self._save_audio(self._openai_audio(text))

    def _synthesize_gpt_sovits(
        self,
        text: str,
        *,
        language: str | None = None,
    ) -> tuple[Path, bool]:
        return self._save_audio(self._gpt_sovits_audio(text, language=language))

    def _save_audio(self, audio: bytes) -> tuple[Path, bool]:
        wav_path, keep = self._new_output_path()
        try:
            if self._cancel.is_set():
                return wav_path, keep
            wav_path.write_bytes(audio)
            self.audio_seconds += self._validate_wav(wav_path)
            return wav_path, keep
        except Exception:
            if not keep:
                wav_path.unlink(missing_ok=True)
            raise

    def _default_model(self) -> str:
        return "gpt-4o-mini-tts"

    def _endpoint(self, suffix: str, default_base: str) -> str:
        base = self.cfg.base_url.strip() or default_base
        path = urllib.parse.urlsplit(base).path.rstrip("/")
        if path.endswith(suffix):
            return base
        return base.rstrip("/") + suffix

    def _openai_audio(self, text: str) -> bytes:
        endpoint = self._endpoint("/audio/speech", _DEFAULT_OPENAI_BASE)
        payload = {
            "model": self.cfg.model.strip() or self._default_model(),
            "voice": self._selected_voice,
            "input": text,
            "response_format": "wav",
        }
        status, content_type, body = self._post_json(endpoint, payload)
        if status < 200 or status >= 300:
            raise TTSError(self._http_error(status, body))
        if content_type.startswith("audio/") or body.startswith(b"RIFF"):
            return body
        raise TTSError(self._http_error(status, body, prefix="TTS 返回的不是音频"))

    def _gpt_sovits_audio(
        self,
        text: str,
        *,
        language: str | None = None,
        draft: int | None = None,
    ) -> bytes:
        endpoint = self._endpoint("/tts", _DEFAULT_GPT_SOVITS_BASE)
        text_language = (language or self._text_language).strip().lower()
        if text_language not in {"auto", "zh", "ja", "en"}:
            text_language = "auto"
        payload = {
            "text": text,
            "text_lang": text_language,
            "ref_audio_path": str(self.cfg.ref_audio_path.resolve()),
            "prompt_text": self.cfg.ref_text.strip(),
            "prompt_lang": (self.cfg.prompt_lang.strip() or "ja").lower(),
            "text_split_method": self.cfg.text_split_method.strip() or "cut5",
            "batch_size": max(1, min(16, int(self.cfg.batch_size))),
            "media_type": "wav",
            "streaming_mode": False,
            "speed_factor": max(0.5, min(2.0, float(self.cfg.speed_factor))),
            "top_k": max(1, int(self.cfg.top_k)),
            "top_p": max(0.0, min(1.0, float(self.cfg.top_p))),
            "temperature": max(0.01, float(self.cfg.temperature)),
            "seed": int(self.cfg.seed),
            "parallel_infer": True,
            "repetition_penalty": max(0.1, float(self.cfg.repetition_penalty)),
        }
        try:
            status, content_type, body = self._post_json(endpoint, payload, draft=draft)
        except TTSError as exc:
            raise TTSError(
                "GPT-SoVITS API 不可用；请先运行 GPTSoVITSAPI.bat。"
                f"原始错误：{exc}", stage=exc.stage,
            ) from exc
        if status < 200 or status >= 300:
            raise TTSError(self._http_error(status, body))
        if content_type.startswith("audio/") or body.startswith(b"RIFF"):
            return body
        raise TTSError(self._http_error(status, body, prefix="GPT-SoVITS 返回的不是音频"))

    def _post_json(
        self, url: str, payload: dict[str, object], *, draft: int | None = None,
    ) -> tuple[int, str, bytes]:
        import aiohttp

        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise TTSError(f"TTS 地址无效：{url!r}")

        async def post() -> tuple[int, str, bytes]:
            headers = {"Accept": "audio/wav, application/json"}
            if self._api_key:
                headers["Authorization"] = f"Bearer {self._api_key}"
            async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=None)) as session:
                waiting = False
                while True:
                    try:
                        response = await session.post(url, json=payload, allow_redirects=False)
                        self._startup_until = 0.
                        break
                    except aiohttp.ClientConnectorError as exc:
                        # A refused connection has not sent the request. Never
                        # replay a POST after a response, read error or timeout.
                        if not isinstance(exc.os_error, ConnectionRefusedError) or time.monotonic() >= self._startup_until:
                            raise TTSError(f"TTS 请求失败：{exc}", stage="connection") from exc
                        if not waiting:
                            self._log(self._ui("[tts] 本地语音服务正在启动，首句等待连接", "[tts] Waiting for the local speech service to start."))
                            waiting = True
                        await asyncio.sleep(.5)
                async with response:
                    audio = bytearray()
                    async for chunk in response.content.iter_chunked(65536):
                        if len(audio) + len(chunk) > _MAX_AUDIO_BYTES:
                            raise TTSError("TTS 响应超过 32 MiB")
                        audio.extend(chunk)
                    return response.status, response.content_type, bytes(audio)

        try:
            return self._run_request(post, draft=draft)
        except aiohttp.ClientError as exc:
            raise TTSError(f"TTS 请求失败：{exc}") from exc

    @staticmethod
    def _http_error(status: int, body: bytes, prefix: str = "TTS") -> str:
        detail = body.decode("utf-8", "replace")[:500].strip()
        try:
            result = json.loads(detail)
            if isinstance(result, dict):
                error = result.get("error") or result.get("message")
                if isinstance(error, dict):
                    detail = str(error.get("message") or error)
                elif error:
                    detail = str(error)
        except json.JSONDecodeError:
            pass
        return f"{prefix} HTTP {status}: {detail or '空响应'}"

    @staticmethod
    def _validate_wav(wav_path: Path) -> float:
        try:
            with wave.open(str(wav_path), "rb") as handle:
                channels = handle.getnchannels()
                sample_width = handle.getsampwidth()
                frame_rate = handle.getframerate()
                frames = handle.getnframes()
                if frames <= 0 or channels <= 0 or sample_width <= 0 or frame_rate <= 0:
                    raise TTSError("TTS 返回了空 WAV")
                duration = frames / frame_rate
                if duration < _MIN_AUDIO_SECONDS:
                    raise TTSError(f"TTS 返回的音频过短：{duration * 1000:.1f} ms")
                audio = handle.readframes(frames)
        except (OSError, wave.Error) as exc:
            raise TTSError("TTS 没有产出有效 WAV") from exc
        if len(audio) != frames * channels * sample_width:
            raise TTSError("TTS 返回的 WAV 音频不完整")
        if sample_width == 1:
            has_signal = any(sample != 128 for sample in audio)
        else:
            has_signal = any(audio)
        if not has_signal:
            raise TTSError("TTS 返回了全静音 WAV")
        return duration

    def _mark_playback_started(self) -> None:
        with self._condition:
            if self._cancel.is_set():
                return
            if self.cfg.playback:
                if self.playback.started is None:
                    self.playback.started = time.monotonic()
                elif self.playback.first_ended is not None:
                    self.playback.tail_started = time.monotonic()
            self._playback_started.set()
            self._condition.notify_all()

    def _play(self, wav_path: Path) -> None:
        if self._cancel.is_set():
            return
        if not self.cfg.playback:
            self._mark_playback_started()
            return
        if self.cfg.output_device.strip():
            self._play_to_device(wav_path)
            return
        if os.name != "nt":
            raise TTSError("音频播放仅支持 Windows")
        import winsound

        try:
            self._mark_playback_started()
            self.playback_level = .5
            winsound.PlaySound(str(wav_path), winsound.SND_FILENAME)
            if not self._cancel.is_set():
                # A second file may have finished synthesis during PlaySound.
                with wave.open(str(wav_path), "rb") as wav:
                    self.submitted_seconds += wav.getnframes() / wav.getframerate()
        except RuntimeError as exc:
            raise TTSError(f"WAV 播放失败：{exc}") from exc

    def _play_to_device(self, wav_path: Path) -> None:
        try:
            import numpy as np
            import soundcard as sc
        except ImportError as exc:
            raise TTSError(
                "按设备播放需要 numpy 和 soundcard"
            ) from exc
        wanted = self.cfg.output_device.strip().casefold()
        speaker = next(
            (
                item
                for item in sc.all_speakers()
                if wanted in item.name.casefold()
            ),
            None,
        )
        if speaker is None:
            raise TTSError(
                f"找不到播放设备：{self.cfg.output_device!r}"
            )
        if not self._playback_device_logged:
            self._playback_device_logged = True
            self._log(self._ui(f"[tts] 播放设备：{speaker.name}", f"[tts] Playback device: {speaker.name}"))
        try:
            with wave.open(str(wav_path), "rb") as handle:
                channels = handle.getnchannels()
                width = handle.getsampwidth()
                sample_rate = handle.getframerate()
                frames = handle.readframes(handle.getnframes())
            if width != 2:
                raise TTSError("按设备播放目前只支持 16-bit PCM WAV")
            audio = np.frombuffer(frames, dtype="<i2").astype(np.float32)
            audio = audio.reshape(-1, channels) / 32768.0
            block_frames = max(1, int(sample_rate * 0.08))
            with speaker.player(
                samplerate=sample_rate,
                channels=channels,
                blocksize=block_frames,
            ) as player:
                for offset in range(0, len(audio), block_frames):
                    if self._cancel.is_set() or self._closed:
                        break
                    block = audio[offset : offset + block_frames]
                    player.play(block)
                    self.submitted_seconds += len(block) / sample_rate
                    rms = float(np.sqrt(np.mean(block * block)))
                    self.playback_level = rms / (rms + .045)
                    if offset == 0:
                        self._mark_playback_started()
        except TTSError:
            raise
        except Exception as exc:
            raise TTSError(f"按设备播放失败：{exc}") from exc

    def _finish_item(self) -> None:
        with self._condition:
            if self._pending > 0:
                self._pending -= 1
            self._condition.notify_all()
