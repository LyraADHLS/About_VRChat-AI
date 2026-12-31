"""Windows per-process audio capture backed by the native helper."""

from __future__ import annotations

import os
import struct
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable

import psutil

from ..config import Language

__all__ = [
    "ProcessAudioError",
    "ProcessAudioFormat",
    "ProcessLoopbackSource",
    "find_vrchat_pid",
    "verify_vrchat_osc_target",
]


class ProcessAudioError(RuntimeError):
    """Per-process audio capture failed."""


@dataclass(frozen=True)
class ProcessAudioFormat:
    sample_rate: int
    channels: int
    bits_per_sample: int
    block_align: int
    is_float: bool


def find_vrchat_pid(
    profile: str, process_name: str = "VRChat.exe", *, allow_single_unprofiled: bool = False,
    language: Language = Language(),
) -> int:
    """Prefer the requested profile, with an optional single-client fallback."""
    wanted_profile = f"--profile={profile.strip()}"
    expected_name = process_name.strip().casefold()
    candidates: list[tuple[float, int]] = []
    clients: list[tuple[int, list[str]]] = []

    # On Windows, reading every process's command line can stall audio startup.
    for process in psutil.process_iter(attrs=("pid", "name")):
        try:
            info = process.info
            name = str(info.get("name") or "")
            if name.casefold() != expected_name:
                continue
            details = process.as_dict(attrs=("cmdline", "create_time"))
            arguments = [str(item) for item in (details.get("cmdline") or [])]
            clients.append((int(info["pid"]), arguments))
            if wanted_profile not in arguments:
                continue
            candidates.append(
                (float(details.get("create_time") or 0.0), int(info["pid"]))
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    if candidates:
        return max(candidates)[1]
    if allow_single_unprofiled and len(clients) == 1:
        pid, arguments = clients[0]
        if arguments and not any(arg == "--profile" or arg.startswith("--profile=") for arg in arguments):
            return pid
    raise ProcessAudioError(language.ui(f"没有找到带 {wanted_profile} 参数的 {process_name}",
                                        f"Could not find {process_name} with {wanted_profile}."))


def verify_vrchat_osc_target(
    host: str, port: int, profile: str, process_name: str, *, language: Language = Language(),
) -> str | None:
    """Reject a different game profile, diagnose unavailable or redirected local OSC."""
    if host not in {"127.0.0.1", "localhost"}:
        return
    ui = language.ui
    try:
        owners = {entry.pid for entry in psutil.net_connections(kind="udp4")
                  if entry.laddr and entry.laddr.port == port and entry.laddr.ip in {"0.0.0.0", "127.0.0.1"}}
    except (OSError, psutil.AccessDenied):
        return ui(f"无法核实本机 UDP {port} 的接收进程，未确认 OSC 连接。",
                  f"Could not verify which process is listening on UDP {port}.")
    if not owners:
        return ui(f"本机 UDP {port} 暂无接收进程。请用 AI 客户端开启 OSC 并核对端口，语音播放不代表动作或字幕已接通。",
                  f"Nothing is listening on UDP {port}. Enable OSC on the AI client and check its port. "
                  "Speech can work even when captions and motion are disconnected.")
    game_pids = {process.info["pid"] for process in psutil.process_iter(["pid", "name"])
                 if (process.info.get("name") or "").casefold() == process_name.casefold()}
    other = owners - game_pids
    owners &= game_pids
    if not owners:
        pids = ui("、", ", ").join(str(pid) for pid in other if pid is not None) or ui("未知", "unknown")
        return ui(f"本机 UDP {port} 的接收进程不是 {process_name}（PID {pids}）。若未配置中转，请检查端口占用。",
                  f"Another application (PID {pids}) is listening on UDP {port}. "
                  f"If you are not using a relay, check the port for {process_name}.")
    try:
        target = find_vrchat_pid(profile, process_name, allow_single_unprofiled=True)
    except ProcessAudioError:
        target = None
    if owners != {target}:
        raise ProcessAudioError(ui(
            f"本机 OSC {port} 正由其他 VRChat 客户端占用。请让 profile={profile} 使用 {port}，其余客户端使用不同端口。",
            f"Cannot confirm that profile {profile} owns OSC port {port}. Give each VRChat client its own port.",
        ))
    if other:
        return ui(f"本机 UDP {port} 有多个接收进程，无法确认 OSC 是否到达指定客户端。",
                  f"Several processes share UDP {port}. OSC delivery to the selected client is uncertain.")
    return None


class ProcessLoopbackSource:
    """Spawn the native helper and expose its framed PCM packets."""

    def __init__(
        self,
        helper_path: Path,
        pid: int,
        *,
        sample_rate: int | None = None,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        self.helper_path = helper_path
        self.pid = pid
        self.sample_rate = sample_rate
        self._log = logger or (lambda _message: None)
        self._process: subprocess.Popen[bytes] | None = None
        self._stderr_thread: threading.Thread | None = None

    def start(self) -> ProcessAudioFormat:
        if not self.helper_path.is_file():
            raise ProcessAudioError(
                f"进程音频捕获工具不存在：{self.helper_path}"
            )

        command = [str(self.helper_path), "--pid", str(self.pid), "--parent-pid", str(os.getpid())]
        if self.sample_rate is not None:
            rate = int(self.sample_rate)
            if rate < 8000 or rate > 192000:
                raise ProcessAudioError(f"进程音频采样率无效：{rate}")
            command.extend(["--sample-rate", str(rate)])

        self._process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert self._process.stdout is not None
        assert self._process.stderr is not None

        self._stderr_thread = threading.Thread(
            target=self._read_stderr,
            args=(self._process.stderr,),
            name="aiplayer-process-audio-stderr",
            daemon=True,
        )
        self._stderr_thread.start()

        header = self._read_exact(self._process.stdout, 16)
        if header[:4] != b"PAC1":
            self.close()
            raise ProcessAudioError("进程音频工具返回了无效数据头")
        sample_rate, channels, bits, block_align, is_float = struct.unpack(
            "<IHHHH", header[4:]
        )
        if sample_rate <= 0 or channels <= 0 or bits <= 0:
            self.close()
            raise ProcessAudioError("进程音频工具返回了无效格式")
        return ProcessAudioFormat(
            sample_rate=sample_rate,
            channels=channels,
            bits_per_sample=bits,
            block_align=block_align,
            is_float=bool(is_float),
        )

    def packets(self):
        process = self._process
        if process is None or process.stdout is None:
            raise ProcessAudioError("进程音频捕获尚未启动")

        stdout = process.stdout
        try:
            while True:
                size_bytes = stdout.read(4)
                if not size_bytes:
                    return
                if len(size_bytes) != 4:
                    raise ProcessAudioError("进程音频数据帧头不完整")
                size = struct.unpack("<I", size_bytes)[0]
                if size <= 0:
                    continue
                if size > 16 * 1024 * 1024:
                    raise ProcessAudioError(f"进程音频数据帧过大：{size}")
                yield self._read_exact(stdout, size)
        except OSError as exc:
            if self._process is not None and self._process.poll() is None:
                raise ProcessAudioError(f"读取进程音频失败：{exc}") from exc

    def close(self) -> None:
        process = self._process
        self._process = None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        for stream in (process.stdout, process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2)
            self._stderr_thread = None

    @staticmethod
    def _read_exact(stream: BinaryIO, size: int) -> bytes:
        chunks: list[bytes] = []
        remaining = size
        while remaining:
            chunk = stream.read(remaining)
            if not chunk:
                raise ProcessAudioError("进程音频流意外结束")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _read_stderr(self, stream: BinaryIO) -> None:
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", "replace").strip()
                if line:
                    self._log(f"[stt-process] {line}")
        except (OSError, ValueError):
            return
