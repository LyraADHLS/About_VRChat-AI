"""VRChat 客户端日志的增量读取与事件分类。

客户端日志提供进出房间、切换世界等事件。带有明确聊天标记的记录可以
进入语言输入。不同版本及本地日志源能提供的事件不同。

注意：不同 VRChat 版本的行格式会变。在你自己机器上先跑一次
    python tools/log_probe.py --raw
把真实的聊天行格式抄下来，再回来改下面的 PATTERNS。
"""

from __future__ import annotations

import asyncio
import codecs
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

from ..config import Perception

__all__ = ["LogEvent", "classify", "newest_log", "tail_events", "PATTERNS"]

HEADER_RE = re.compile(
    r"^(?P<ts>\d{4}\.\d{2}\.\d{2} \d{2}:\d{2}:\d{2})\s+(?P<level>\w+)\s*-\s+(?P<msg>.*)$"
)

# VRChat 在玩家名后面会跟一个用户 ID，例如 "Player (usr_0000...)"。
_PLAYER_ID_RE = re.compile(r"\s*\(usr_[0-9a-fA-F-]+\)\s*$")

# (事件类型, 正则)。data 里用命名的 group 取名。
# 只有带聊天标记的记录进入对话；普通方括号标签是游戏日志来源。
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("player_join", re.compile(r"OnPlayerJoined\s+(?P<name>.+?)\s*$")),
    ("player_leave", re.compile(r"OnPlayerLeft\s+(?P<name>.+?)\s*$")),
    ("avatar", re.compile(r"Switching\s+(?P<who>.+?)\s+to avatar\s+(?P<avatar>.+?)\s*$")),
    ("world", re.compile(r"(?:Entering world|Joining)\s+(?P<world>wrld_[0-9a-fA-F-]+)")),
    ("world_name", re.compile(r"Joining or Creating Room:\s*(?P<world_name>.+?)\s*$")),
    ("chat", re.compile(r"\[Chat\]\s*(?P<speaker>[^:\]]{1,64}?)\s*:\s*(?P<text>.+)$")),
    ("chat", re.compile(r"Chat message from\s+(?P<speaker>.+?)\s*:\s*(?P<text>.+)$")),
]


@dataclass
class LogEvent:
    kind: str
    raw: str
    ts: float = field(default_factory=time.monotonic)
    data: dict[str, str] = field(default_factory=dict)
    players: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        return self.data.get("text", "")

    @property
    def speaker(self) -> str:
        return self.data.get("speaker", "")

    def __str__(self) -> str:
        if self.kind == "chat":
            return f"[chat] {self.speaker}: {self.text}"
        if self.data:
            return f"[{self.kind}] " + " ".join(f"{k}={v}" for k, v in self.data.items())
        return f"[{self.kind}] {self.raw}"


def classify(line: str) -> LogEvent | None:
    """把一行日志切成结构化事件；认不出来返回 None。"""
    line = line.rstrip("\r\n")
    header = HEADER_RE.match(line)
    msg = header.group("msg") if header else line.strip()
    payload = msg.removeprefix("[Behaviour]").lstrip()
    if not msg:
        return None
    for kind, pattern in PATTERNS:
        hit = pattern.match(payload)
        if hit:
            data = {k: v for k, v in hit.groupdict().items() if v}
            if kind in ("player_join", "player_leave") and data.get("name"):
                data["name"] = _PLAYER_ID_RE.sub("", data["name"]).strip()
            return LogEvent(kind=kind, raw=msg, data=data)
    return None


def newest_log(log_dir: Path, profile: str | None = None) -> Path | None:
    if not log_dir.is_dir():
        return None
    # VRChat puts the session start timestamp in the filename. Writes by an older
    # client in a dual-client session must not switch the input back to its log.
    for path in sorted(log_dir.glob("output_log_*.txt"), reverse=True):
        if profile is None:
            return path
        try:
            with path.open("rb") as log:
                header = log.read(16384).decode("utf-8", "replace")
        except OSError:
            continue
        launch = re.search(r" -  Launching with args: (\d+)\s*$", header, re.M)
        if launch:
            count = int(launch[1])
            args = re.findall(r" -  Arg: ([^\r\n]*)\r?\n", header[launch.end():])
            if len(args) >= count:
                selected = next((arg.removeprefix("--profile=") for arg in args[:count] if arg.startswith("--profile=")), "0")
                if selected == profile:
                    return path
    return None


def _room_snapshot(handle, end: int) -> LogEvent | None:
    """Recover only room state from a bounded tail, up to the live cursor."""
    start = max(0, end - 2 * 1024 * 1024)
    handle.seek(start)
    lines = handle.read(end - start).decode("utf-8", errors="replace").splitlines()
    handle.seek(end)
    room = name = ""
    players = {}
    if start and lines:
        lines.pop(0)  # The bounded read can begin in the middle of a log line.
    for line in lines:
        if not any(token in line for token in ("Joining", "Entering world", "OnPlayerJoined", "OnPlayerLeft")):
            continue
        event = classify(line)
        if event is None:
            continue
        if event.kind == "world":
            room, name = event.data["world"], ""
            players.clear()
        elif event.kind == "world_name":
            if name and name != event.data["world_name"]:
                room = ""
                players.clear()
            name = event.data["world_name"]
        elif event.kind == "player_join":
            players[event.data["name"]] = None
        elif event.kind == "player_leave":
            players.pop(event.data["name"], None)
    if room or name:
        return LogEvent("room_snapshot", "", data={"world": room, "world_name": name}, players=tuple(players))
    return None


async def tail_events(cfg: Perception, include_raw: bool = False, *, profile: str | None = None) -> AsyncIterator[LogEvent]:
    """按行增量读取最新的 output_log，产出结构化事件。

    以二进制方式读取并用增量解码器处理 UTF-8，避免多字节字符被读缓冲切断。
    文件轮转（VRChat 换世界/重启会新建文件）时自动切到新文件。
    """
    log_dir = cfg.log_path
    handle = None
    current: Path | None = None
    path = newest_log(log_dir) if profile is None else await asyncio.to_thread(newest_log, log_dir, profile)
    skip_history = path if cfg.start_at_end else None
    rescan_at = time.monotonic() + 1
    poll = max(1, cfg.poll_ms) / 1000
    offset = 0
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    buffer = ""
    try:
        while True:
            now = time.monotonic()
            if now >= rescan_at:
                path = await asyncio.to_thread(newest_log, log_dir, profile)
                rescan_at = now + 1
            if path is None:
                await asyncio.sleep(max(0, rescan_at - now))
                continue

            need_reopen = handle is None or path != current
            if not need_reopen and handle is not None:
                try:
                    need_reopen = path.stat().st_size < offset
                except OSError:
                    need_reopen = True
            if need_reopen:
                try:
                    new_handle = path.open("rb")
                except (FileNotFoundError, PermissionError):
                    await asyncio.sleep(poll)
                    continue
                if handle is not None:
                    handle.close()
                handle = new_handle
                if path == skip_history:
                    end = handle.seek(0, 2)
                    snapshot = await asyncio.to_thread(_room_snapshot, handle, end)
                    if snapshot is not None:
                        yield snapshot
                elif current is not None and path.name < current.name:
                    handle.seek(0, 2)
                skip_history = None
                current = path
                offset = handle.tell()
                decoder = codecs.getincrementaldecoder("utf-8")("replace")
                buffer = ""

            chunk = handle.read(64 * 1024)
            if not chunk:
                await asyncio.sleep(poll)
                continue

            offset += len(chunk)
            *lines, buffer = (buffer + decoder.decode(chunk)).split("\n")
            for line in lines:
                event = classify(line)
                if event is not None:
                    yield event
                elif include_raw and line.strip():
                    yield LogEvent(kind="raw", raw=line.strip())
    finally:
        if handle is not None:
            handle.close()
