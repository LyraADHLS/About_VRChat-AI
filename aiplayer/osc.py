"""极简 OSC（UDP）实现 + VRChat 通道封装。

只用标准库：OSC 的编码格式非常简单，自己实现可以省掉一个依赖，
也方便看清楚每一条消息到底发了什么。
"""

from __future__ import annotations

import asyncio
import http.client
import json
import re
import socket
import struct
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from .config import Chatbox, Osc

__all__ = ["encode_message", "decode_message", "VRChatOSC"]


def _query_json(port: int, target: str) -> dict:
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=0.35)
    try:
        client.request("GET", target)
        response = client.getresponse()
        return json.load(response) if response.status == 200 else {}
    finally:
        client.close()


def motion_query_port(log_path: Path, send_port: int) -> int | None:
    with log_path.open("rb") as log:
        header = log.read(65536).decode("utf-8", "replace")
    advertised = re.findall(r"Advertising Service .+? of type OSCQuery on (\d+)", header)
    if advertised and 1 <= (port := int(advertised[-1])) <= 65535:
        if _query_json(port, "/?HOST_INFO").get("OSC_PORT") == send_port:
            return port
    return None


def query_avatar(port: int, log_dir: Path) -> tuple[str, str]:
    """Resolve only the active client's ID, never the last OSC file on disk."""
    node = _query_json(port, "/avatar/change")
    values = node.get("VALUE") if isinstance(node, dict) else None
    key = values[0] if isinstance(values, list) and values else None
    if not isinstance(key, str) or not re.fullmatch(
            r"avtr_[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", key, re.I):
        return "", ""
    for path in (log_dir / "OSC").glob(f"*/Avatars/{key}.json"):
        try:
            data = json.loads(path.read_text("utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("id") == key and isinstance(data.get("name"), str):
            name = " ".join(data["name"].split())[:96]
            if name:
                return key, name
    return key, ""


def query_motion_parameters(port: int, names: tuple[str, ...]) -> dict[str, float | bool]:
    if len(names) == 1:
        name = names[0]
        node = _query_json(port, "/avatar/parameters/" + quote(name, safe=""))
        values = node.get("VALUE")
        if values and isinstance(values[0], (bool, float, int)):
            return {name: values[0]}
    parameters = _query_json(port, "/avatar/parameters").get("CONTENTS", {})
    return {name: values[0] for name in names
            if (values := parameters.get(name, {}).get("VALUE")) and isinstance(values[0], (bool, float, int))}


def _pack_str(value: str) -> bytes:
    data = value.encode("utf-8") + b"\x00"
    return data + b"\x00" * ((4 - len(data) % 4) % 4)


def encode_message(address: str, *args: Any) -> bytes:
    """把 address + 参数编码成 OSC 消息（只支持 i/f/s/T/F）。"""
    tags = ","
    body = bytearray()
    for arg in args:
        if isinstance(arg, bool):
            tags += "T" if arg else "F"
        elif isinstance(arg, int):
            tags += "i"
            body += struct.pack(">i", int(arg))
        elif isinstance(arg, float):
            tags += "f"
            body += struct.pack(">f", float(arg))
        elif isinstance(arg, str):
            tags += "s"
            body += _pack_str(arg)
        else:
            raise TypeError(f"不支持的 OSC 参数类型: {type(arg)!r}")
    return _pack_str(address) + _pack_str(tags) + bytes(body)


def _read_str(data: bytes, offset: int) -> tuple[str, int]:
    end = data.index(b"\x00", offset)
    value = data[offset:end].decode("utf-8", "replace")
    offset = end + 1
    return value, offset + ((4 - offset % 4) % 4)


def decode_message(data: bytes) -> tuple[str, list[Any]]:
    """解码 OSC 消息，返回 (address, args)。"""
    address, offset = _read_str(data, 0)
    if offset >= len(data):
        return address, []
    tags, offset = _read_str(data, offset)
    args: list[Any] = []
    for tag in tags[1:]:
        if tag == "i":
            args.append(struct.unpack_from(">i", data, offset)[0])
            offset += 4
        elif tag == "f":
            args.append(round(struct.unpack_from(">f", data, offset)[0], 6))
            offset += 4
        elif tag == "d":
            args.append(struct.unpack_from(">d", data, offset)[0])
            offset += 8
        elif tag == "s":
            value, offset = _read_str(data, offset)
            args.append(value)
        elif tag == "T":
            args.append(True)
        elif tag == "F":
            args.append(False)
        else:
            break
    return address, args


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, str):
        return '"' + value.replace('"', "'") + '"'
    return str(value)


class VRChatOSC:
    """VRChat 的 OSC 出口。

    发出去的三类地址：
      /chatbox/input    头顶气泡（说话）
      /chatbox/typing   头顶"正在输入"提示（延迟遮挡的第一道防线）
      /avatar/parameters/<名字>  情绪、手势、自定义参数
      /input/<轴>       移动输入（默认关闭）
    """

    def __init__(
        self,
        osc: Osc,
        chatbox: Chatbox,
        dry_run: bool = False,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        self._cfg = osc
        self._chatbox_cfg = chatbox
        self._dry_run = dry_run
        self._log = logger or (lambda _msg: None)
        self._sock: socket.socket | None = None
        self._listen_transport: asyncio.DatagramTransport | None = None
        # Offline probes inspect full traces. A live session only needs a recent tail.
        self.sent: list[tuple[float, str, tuple[Any, ...]]] | deque[tuple[float, str, tuple[Any, ...]]] = (
            [] if dry_run else deque(maxlen=512)
        )
        if not dry_run:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.setblocking(False)

    @property
    def live(self) -> bool:
        return not self._dry_run

    # ---------------------------------------------------------------- 发送
    def send(self, address: str, *args: Any) -> bool:
        self.sent.append((time.monotonic(), address, args))
        if self._dry_run:
            self._log(f"OSC > {address} " + " ".join(_fmt(a) for a in args))
            return True
        assert self._sock is not None
        try:
            self._sock.sendto(encode_message(address, *args), (self._cfg.host, self._cfg.send_port))
        except OSError as exc:  # 端口没开 / 网卡异常不应该拖垮主循环
            self._log(f"[osc] 发送失败 {address}: {exc}")
            return False
        return True

    def set_param(self, name: str, value: Any) -> None:
        self.send(f"/avatar/parameters/{name}", value)

    def typing(self, on: bool) -> None:
        self.send("/chatbox/typing", bool(on))

    def chatbox(self, text: str, immediate: bool = True) -> bool:
        """推送气泡文字。超长时保留尾部（正在说的那部分最需要被看到）。"""
        cleaned = " ".join(text.replace("\r", " ").replace("\n", " ").split())
        if not cleaned:
            return False
        limit = max(8, self._chatbox_cfg.max_chars)
        if len(cleaned) > limit:
            cleaned = "…" + cleaned[-(limit - 1):]
        return self.send("/chatbox/input", cleaned, bool(immediate))

    def move(
        self,
        vertical: float = 0.0,
        horizontal: float = 0.0,
        look_horizontal: float = 0.0,
        look_vertical: float = 0.0,
        run: bool = False,
    ) -> None:
        self.send("/input/Vertical", float(vertical))
        self.send("/input/Horizontal", float(horizontal))
        self.send("/input/LookHorizontal", float(look_horizontal))
        self.send("/input/LookVertical", float(look_vertical))
        self.send("/input/Run", int(run))

    # ---------------------------------------------------------------- 接收
    async def listen(self, on_message: Callable[[str, list[Any]], None]) -> bool:
        """监听 VRChat 回传的参数。端口被占用时返回 False，不抛异常。"""
        if self._dry_run or not self._cfg.listen:
            return False
        loop = asyncio.get_running_loop()

        class _Protocol(asyncio.DatagramProtocol):
            def datagram_received(self, data: bytes, _addr: Any) -> None:
                try:
                    address, args = decode_message(data)
                except Exception:  # 脏包直接丢掉
                    return
                on_message(address, args)

        try:
            transport, _ = await loop.create_datagram_endpoint(
                _Protocol, local_addr=(self._cfg.host, self._cfg.recv_port)
            )
        except OSError as exc:
            self._log(f"[osc] 无法监听 {self._cfg.host}:{self._cfg.recv_port}（{exc}），仅发送")
            return False
        self._listen_transport = transport
        return True

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None
        if self._listen_transport is not None:
            self._listen_transport.close()
            self._listen_transport = None
