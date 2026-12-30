"""云 API 调用：只用标准库实现的流式 chat 客户端。

为什么自己写而不用 SDK：
- 零依赖，装好 Python 就能跑（骨架阶段最重要的是"立刻能跑起来"）。
- 连接复用、超时、中断这些跟延迟直接相关的东西，都得自己捏在手里。
- 想换成官方 SDK 时，只要保持 stream() / abort() / aclose() 三个方法就够。

协议：OpenAI 兼容的 POST {base_url}/chat/completions，stream=true（SSE）。
"""

from __future__ import annotations

import asyncio
import base64
import http.client
import json
import socket
import ssl
import threading
import urllib.parse
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from ..config import Llm

__all__ = [
    "LLMError",
    "OutputTruncated",
    "ChatClient",
    "DemoLLM",
    "ToolCall",
    "ToolCallRequest",
]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str = "{}"


@dataclass(frozen=True)
class ToolCallRequest:
    calls: tuple[ToolCall, ...]


class LLMError(RuntimeError):
    """模型侧的失败：网络、鉴权、超时、被中断。"""


class OutputTruncated(LLMError):
    """The provider exhausted its output budget, including any unfinished tool arguments."""


@dataclass
class _Stream:
    """A worker owns its transport until its last blocking read returns."""
    conn: http.client.HTTPConnection | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)

    def close(self) -> None:
        conn, self.conn = self.conn, None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass

    def finish_response(self, response: http.client.HTTPResponse) -> None:
        """[DONE] ends the SSE payload, not the HTTP response."""
        if response.isclosed():
            return
        sock = self.conn.sock if self.conn else None
        if sock is None or response.will_close or self.cancelled.is_set():
            response.close()
            return
        # Consume the blank line and final HTTP chunk before another POST.
        # A missing terminator should cost us the socket, never the reply.
        try:
            timeout = sock.gettimeout()
            sock.settimeout(.25)
            response.read(1024)
            sock.settimeout(timeout)
            if response.isclosed():
                return
        except (OSError, http.client.HTTPException):
            pass
        self.close()

    def abort(self) -> None:
        self.cancelled.set()
        conn = self.conn
        sock = conn.sock if conn else None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class ChatClient:
    def __init__(self, cfg: Llm, logger: Callable[[str], None] | None = None) -> None:
        self._cfg = cfg
        self._log = logger or (lambda _m: None)
        self._stream = _Stream()
        self._pump: asyncio.Task[None] | None = None
        self._retiring: asyncio.Task[None] | None = None

    # ------------------------------------------------------------ 连接管理
    def _ensure_conn(self, stream: _Stream) -> http.client.HTTPConnection:
        if stream.conn is not None:
            return stream.conn
        parsed = urllib.parse.urlsplit(self._cfg.base_url)
        scheme = parsed.scheme or "https"
        host = parsed.hostname or "api.deepseek.com"
        port = parsed.port or (443 if scheme == "https" else 80)
        if scheme == "https":
            stream.conn = http.client.HTTPSConnection(
                host, port, timeout=self._cfg.timeout_s, context=ssl.create_default_context()
            )
        else:
            stream.conn = http.client.HTTPConnection(host, port, timeout=self._cfg.timeout_s)
        return stream.conn

    def _path(self) -> str:
        parsed = urllib.parse.urlsplit(self._cfg.base_url)
        return (parsed.path.rstrip("/") or "") + "/chat/completions"

    def abort(self) -> None:
        """让正在跑的请求尽快停下（消费者已经不要这段回复时用）。"""
        self._stream.abort()

    def choose_model(self, user_text: str) -> str:
        """和 DemoLLM 保持同一接口，运行时不需要区分真假大脑。"""
        return self._cfg.choose_model(user_text)

    async def caption_photo(self, jpeg: bytes, prompt: str, question: str, detail: str) -> str:
        """Use the configured vision model without sharing the live dialogue stream."""
        client = ChatClient(replace(self._cfg, temperature=0.0, max_tokens=240, thinking=False), self._log)
        try:
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": question},
                    {"type": "image_url", "image_url": {
                        "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
                        "detail": detail.strip() or "original",
                    }},
                ]},
            ]
            model = self._cfg.vision_model.strip() or "deepseek-flash"
            return "".join([chunk async for chunk in client.stream(messages, model)]).strip()
        finally:
            await client.aclose()

    # ------------------------------------------------------------ 阻塞实现
    def _stream_events_blocking(
        self,
        messages: list[dict[str, Any]],
        model: str,
        tools: list[dict[str, Any]] | None = None,
        stream: _Stream | None = None,
    ) -> Iterator[str | ToolCallRequest]:
        stream = stream or self._stream
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "temperature": self._cfg.temperature,
            "max_tokens": self._cfg.max_tokens,
            "thinking": {
                "type": "enabled" if self._cfg.thinking else "disabled"
            },
        }
        if self._cfg.thinking:
            payload["reasoning_effort"] = "high"
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Connection": "keep-alive",
            "Authorization": f"Bearer {self._cfg.api_key or ''}",
        }

        last_error: Exception | None = None
        delivered = False
        for attempt in (1, 2):  # 断开的连接重试一次就够了
            if stream.cancelled.is_set():
                return
            conn = self._ensure_conn(stream)
            try:
                conn.request("POST", self._path(), body=body, headers=headers)
                if stream.cancelled.is_set():
                    return
                resp = conn.getresponse()
                if resp.status != 200:
                    detail = resp.read().decode("utf-8", "replace")[:400]
                    if tools and 400 <= resp.status < 500:
                        self._log(
                            "[llm] 原生工具调用不可用，"
                            f"回退文本协议：HTTP {resp.status}"
                        )
                        stream.close()
                        yield from self._stream_events_blocking(
                            messages,
                            model,
                            None,
                            stream,
                        )
                        return
                    raise LLMError(f"HTTP {resp.status}: {detail}")
                for event in self._parse_sse_events(resp, stream):
                    # The caller can already have acted on a control line or
                    # spoken a sentence. A fresh POST cannot resume this stream.
                    delivered = True
                    yield event
                stream.finish_response(resp)
                return
            except LLMError:
                stream.close()
                raise
            except Exception as exc:  # 连接被服务端悄悄关掉之类
                last_error = exc
                stream.close()
                if delivered or isinstance(exc, http.client.ResponseNotReady) or stream.cancelled.is_set() or attempt == 2:
                    break
        raise LLMError(f"请求失败: {last_error}")

    def _stream_blocking(
        self,
        messages: list[dict[str, Any]],
        model: str,
    ) -> Iterator[str]:
        for event in self._stream_events_blocking(messages, model):
            if isinstance(event, str):
                yield event

    def _parse_sse_events(
        self,
        resp: Any,
        stream: _Stream | None = None,
    ) -> Iterator[str | ToolCallRequest]:
        stream = stream or self._stream
        tool_calls: dict[int, dict[str, str]] = {}
        truncated = False
        for raw in resp:
            if stream.cancelled.is_set():
                return
            line = raw.decode("utf-8", "replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("error"):
                raise LLMError(str(obj["error"])[:400])
            choices = obj.get("choices") or []
            if not choices:
                continue
            if choices[0].get("finish_reason") == "length":
                truncated = True
            delta = choices[0].get("delta") or {}
            piece = delta.get("content")
            if piece:
                yield piece
            for item in delta.get("tool_calls") or []:
                if not isinstance(item, dict):
                    continue
                try:
                    index = int(item.get("index", 0))
                except (TypeError, ValueError):
                    index = 0
                current = tool_calls.setdefault(
                    index,
                    {"id": "", "name": "", "arguments": ""},
                )
                call_id = item.get("id")
                if call_id:
                    current["id"] = str(call_id)
                function = item.get("function") or {}
                if isinstance(function, dict):
                    name = function.get("name")
                    if name:
                        current["name"] = str(name)
                    arguments = function.get("arguments")
                    if arguments:
                        current["arguments"] += str(arguments)
        if truncated:
            raise OutputTruncated("模型输出达到长度上限，已丢弃未完成的内容")
        calls = tuple(
            ToolCall(
                id=value["id"] or f"call_{index}",
                name=value["name"],
                arguments=value["arguments"] or "{}",
            )
            for index, value in sorted(tool_calls.items())
            if value["name"]
        )
        if calls:
            yield ToolCallRequest(calls)

    def _parse_sse(self, resp: Any) -> Iterator[str]:
        for event in self._parse_sse_events(resp):
            if isinstance(event, str):
                yield event

    # ------------------------------------------------------------ 异步接口
    async def _stream_async(
        self,
        messages: list[dict[str, Any]],
        model: str | None,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[str | ToolCallRequest]:
        if self._cfg.api_key is None:
            raise LLMError(
                "没有找到 API key。请把它填进项目根目录的 secret.toml（已加入 .gitignore，不会上传），"
                f"或设置环境变量 {self._cfg.api_key_env}；想先跑通链路可以加 --demo。"
            )
        if self._pump is not None and not self._pump.done():
            self.abort()
            # Windows can keep a blocking read alive after shutdown. Allow
            # one retiring worker, never share its socket with the new turn.
            if self._retiring is not None and not self._retiring.done():
                await asyncio.wait((self._retiring, self._pump), return_when=asyncio.FIRST_COMPLETED)
        previous = self._stream
        if self._pump is not None and not self._pump.done():
            self._retiring = self._pump
            self._retiring.add_done_callback(lambda _: previous.close())
            stream = _Stream()
        else:
            if previous.cancelled.is_set():
                previous.close()
            stream = _Stream(previous.conn)
            previous.conn = None
        self._stream = stream
        queue: asyncio.Queue[Any] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        sentinel = object()
        box: dict[str, BaseException] = {}
        chosen = model or self._cfg.model_main

        def pump() -> None:
            try:
                for chunk in self._stream_events_blocking(
                    messages,
                    chosen,
                    tools,
                    stream,
                ):
                    if stream.cancelled.is_set():
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
            except BaseException as exc:  # noqa: BLE001 - 原样带回主线程
                box["error"] = exc
            finally:
                if stream.cancelled.is_set():
                    stream.close()
                if not loop.is_closed():
                    loop.call_soon_threadsafe(queue.put_nowait, sentinel)

        worker = self._pump = asyncio.create_task(asyncio.to_thread(pump))
        completed = False
        try:
            while True:
                item = await queue.get()
                if item is sentinel:
                    await asyncio.shield(worker)
                    completed = True
                    break
                if stream.cancelled.is_set():
                    return
                yield item
            if not stream.cancelled.is_set() and "error" in box:
                raise box["error"]
        finally:
            if not completed:
                stream.abort()

    async def stream(
        self, messages: list[dict[str, Any]], model: str | None = None
    ) -> AsyncIterator[str]:
        """流式产出 token 片段。第一个片段到达的时间就是 TTFT。"""
        async for event in self._stream_async(messages, model):
            if isinstance(event, str):
                yield event

    async def stream_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        model: str | None = None,
    ) -> AsyncIterator[str | ToolCallRequest]:
        async for event in self._stream_async(messages, model, tools):
            yield event

    async def aclose(self) -> None:
        self.abort()
        workers = [w for w in (self._retiring, self._pump) if w is not None and not w.done()]
        if workers:
            await asyncio.wait(workers, timeout=3)
        self._stream.close()


DEMO_TTFT_MS = 700
DEMO_PER_TOKEN_MS = 45


def _demo_reply(user_text: str, language: str = "zh") -> str:
    text = user_text.strip()
    extra = ""
    english = language == "en"
    if any(k in text for k in ("?", "？", "吗", "呢", "怎么", "为什么")):
        emotion = "thinking"
        body = "Hmm, let me take another look." if english else "嗯……这个我还真没想过。你让我再看一眼。"
        extra = " thinking=on"
    elif any(k in text.lower() for k in ("你好", "hi", "hello", "嗨", "在吗")):
        emotion = "happy"
        body = "Hey, you're here! I was looking at that light." if english else "哦，你来了。我刚在看那边那个灯。"
    elif any(k in text for k in ("走", "来", "这边", "跟我")):
        emotion = "neutral"
        body = "Sure, I'll follow you." if english else "行，我跟着你。别跑太快，我腿短。"
    else:
        emotion = "neutral"
        body = "Go ahead, I'm listening." if english else "听到了。你先说，我在听。"
    return f"<<action=none emotion={emotion}{extra}>>\n{body}"


class DemoLLM:
    """假大脑：不需要 API key，用可控的延迟把整条链路跑通。

    它的延迟是故意叠加的：TTFT 700ms + 每 token 45ms，正好用来观察
    分句 flush 和首字可见时间这些指标。
    """

    def __init__(
        self,
        ttft_ms: int = DEMO_TTFT_MS,
        per_token_ms: int = DEMO_PER_TOKEN_MS,
        logger: Callable[[str], None] | None = None,
        language: str = "zh",
    ) -> None:
        self._language = language
        self._ttft = ttft_ms / 1000
        self._per_token = per_token_ms / 1000
        self._log = logger or (lambda _m: None)
        self._aborted = False

    def abort(self) -> None:
        self._aborted = True

    async def aclose(self) -> None:
        return None

    def choose_model(self, user_text: str) -> str:
        return "demo"

    async def stream(
        self, messages: list[dict[str, Any]], model: str | None = None
    ) -> AsyncIterator[str]:
        self._aborted = False
        user_text = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                content = message.get("content", "")
                if isinstance(content, list):
                    user_text = " ".join(
                        str(part.get("text", ""))
                        for part in content
                        if isinstance(part, dict)
                    )
                else:
                    user_text = str(content)
                break
        if messages and "你是语音翻译器" in messages[0].get("content", ""):
            reply = "こんにちは。デモ用の日本語音声です。"
            await asyncio.sleep(self._ttft)
            yield reply
            return
        reply = _demo_reply(user_text, self._language)
        await asyncio.sleep(self._ttft)
        for index in range(0, len(reply), 3):
            if self._aborted:
                return
            yield reply[index : index + 3]
            await asyncio.sleep(self._per_token)
