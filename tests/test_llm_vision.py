"""Tests for direct DeepSeek-compatible image messages."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from aiplayer.brain.llm import ChatClient, LLMError, OutputTruncated, ToolCallRequest
from aiplayer.config import Llm


class StreamRetryTests(unittest.TestCase):
    def test_length_limit_never_commits_partial_tool_arguments(self):
        client = ChatClient(Llm())
        events = client._parse_sse_events([
            b'data: {"choices":[{"delta":{"content":"draft"}}]}',
            b'data: {"choices":[{"delta":{"tool_calls":[{"function":{"name":"look_scene"}}]},"finish_reason":"length"}]}',
            b'data: {"choices":[]}',
            b'data: [DONE]',
        ])
        self.assertEqual(next(events), "draft")
        with self.assertRaises(OutputTruncated):
            next(events)

    def test_disconnect_can_only_retry_before_the_first_event(self) -> None:
        for partial in (False, True):
            with self.subTest(partial=partial):
                client = ChatClient(Llm())
                def interrupted():
                    if partial:
                        yield "等我一下，"
                    raise ConnectionResetError("dropped")

                with patch.object(client, "_ensure_conn") as connect, patch.object(
                    client, "_parse_sse_events", side_effect=[interrupted(), iter(["完整回复。"])]
                ):
                    connect.return_value.getresponse.return_value.status = 200
                    stream = client._stream_events_blocking([], "offline")
                    if partial:
                        self.assertEqual(next(stream), "等我一下，")
                        with self.assertRaises(LLMError):
                            next(stream)
                        self.assertEqual(connect.call_count, 1)
                    else:
                        self.assertEqual(list(stream), ["完整回复。"])
                        self.assertEqual(connect.call_count, 2)


class _StreamHandler(BaseHTTPRequestHandler):
    request: dict[str, object] | None = None

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        length = int(self.headers.get("Content-Length", "0"))
        type(self).request = json.loads(self.rfile.read(length))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunks = [
            {"choices": [{"delta": {"content": "看到了。"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
        for chunk in chunks:
            self.wfile.write(
                ("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode(
                    "utf-8"
                )
            )
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, format: str, *args: object) -> None:
        return


class _ToolStreamHandler(_StreamHandler):
    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        length = int(self.headers.get("Content-Length", "0"))
        type(self).request = json.loads(self.rfile.read(length))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunks = [
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_look",
                                    "function": {
                                        "name": "look_scene",
                                        "arguments": "",
                                    },
                                }
                            ]
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": "{}"},
                                }
                            ]
                        }
                    }
                ]
            },
        ]
        for chunk in chunks:
            self.wfile.write(
                ("data: " + json.dumps(chunk) + "\n\n").encode("utf-8")
            )
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class LlmVisionTests(unittest.TestCase):
    def test_photo_caption_uses_only_selected_bytes_and_does_not_own_the_dialogue(self):
        waiting, release = threading.Event(), threading.Event()
        requests = {}

        class PhotoServer(_StreamHandler):
            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests[data["model"]] = data
                if data["model"] == "camera":
                    waiting.set()
                    release.wait(5)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')

        server = ThreadingHTTPServer(("127.0.0.1", 0), PhotoServer)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        async def run():
            client = ChatClient(Llm(base_url=f"http://127.0.0.1:{server.server_port}", vision_model="camera",
                                    api_key_env="AIPLAYER_TEST_LLM_KEY", thinking=True))
            photo = asyncio.create_task(client.caption_photo(b"abc", "你在写图注", "给这张照片配描述", "high"))
            try:
                self.assertTrue(await asyncio.to_thread(waiting.wait, 3))
                messages = [{"role": "user", "content": "普通对话"}]
                self.assertEqual([x async for x in client.stream(messages, "chat")], ["ok"])
                self.assertFalse(photo.done())
            finally:
                release.set()
                await client.aclose()
            self.assertEqual(await photo, "ok")

        try:
            with patch.dict(os.environ, {"AIPLAYER_TEST_LLM_KEY": "offline"}):
                asyncio.run(asyncio.wait_for(run(), 8))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
        caption = requests["camera"]
        self.assertEqual(len(caption["messages"]), 2)
        self.assertEqual(caption["messages"][1]["content"][1]["image_url"],
                         {"url": "data:image/jpeg;base64,YWJj", "detail": "high"})
        self.assertNotIn("普通对话", str(caption))
        self.assertNotIn("tools", caption)
        self.assertEqual(caption["thinking"]["type"], "disabled")
        self.assertEqual(requests["chat"]["thinking"]["type"], "enabled")
        self.assertNotIn("image_url", str(requests["chat"]))

    def test_done_does_not_leave_an_unread_response_or_duplicate_the_next_post(self):
        requests = []
        release = threading.Event()

        class PersistentServer(_StreamHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                name = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["model"]
                requests.append((name, self.client_address))
                data = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                if name == "length":
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    self.wfile.write(b"%X\r\n" % len(data) + data + b"\r\n")
                    if name == "missing_end":
                        release.wait(5)
                        return
                    self.wfile.write(b"0\r\n\r\n")

        models = ["length", "chunked", "missing_end", "fresh"]

        async def scenario(url):
            llm = ChatClient(Llm(base_url=url, api_key_env="AIPLAYER_TEST_LLM_KEY"))
            try:
                async with asyncio.timeout(3):
                    for name in models:
                        self.assertEqual([s async for s in llm.stream([], name)], ["ok"])
                self.assertEqual([name for name, _ in requests], models)
                self.assertEqual(len({addr for _, addr in requests[:3]}), 1)
                self.assertNotEqual(requests[-1][1], requests[0][1])
            finally:
                release.set()
                await llm.aclose()

        with ThreadingHTTPServer(("127.0.0.1", 0), PersistentServer) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.dict(os.environ, {"AIPLAYER_TEST_LLM_KEY": "test"}):
                    asyncio.run(scenario("http://127.0.0.1:%d" % server.server_port))
            finally:
                server.shutdown()
                thread.join(timeout=2)

    def test_cancelled_stream_does_not_hold_next_request_behind_a_silent_server(self):
        entered = threading.Event()
        release = threading.Event()

        class SlowServer(_StreamHandler):
            def do_POST(self):
                if not entered.is_set():
                    self.rfile.read(int(self.headers["Content-Length"]))
                    entered.set()
                    release.wait(6)
                    return
                super().do_POST()

        async def scenario(url):
            llm = ChatClient(Llm(base_url=url, api_key_env="AIPLAYER_TEST_LLM_KEY"))
            first = asyncio.create_task(anext(llm.stream([], "unsolicited")))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                first.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await first
                async with asyncio.timeout(2):
                    self.assertEqual([part async for part in llm.stream([], "player")], ["看到了。"])
            finally:
                release.set()
                await llm.aclose()

        with ThreadingHTTPServer(("127.0.0.1", 0), SlowServer) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with patch.dict(os.environ, {"AIPLAYER_TEST_LLM_KEY": "test"}):
                    asyncio.run(scenario("http://127.0.0.1:%d" % server.server_port))
            finally:
                server.shutdown()
                thread.join(timeout=2)

    def test_closing_tool_stream_does_not_abort_its_successor(self):
        llm = ChatClient(Llm(api_key_env="AIPLAYER_TEST_LLM_KEY"))
        def reply(messages, model, tools, stream):
            yield "first"
            yield "next"

        async def scenario():
            first = llm._stream_async([], "first")
            second = llm._stream_async([], "second")
            try:
                await anext(first)
                await anext(second)
                await first.aclose()
                self.assertEqual(await anext(second), "next")
            finally:
                await second.aclose()
                await llm.aclose()

        with patch.dict(os.environ, {"AIPLAYER_TEST_LLM_KEY": "test"}), patch.object(llm, "_stream_events_blocking", reply):
            asyncio.run(scenario())

    def test_chat_client_streams_with_image_content(self) -> None:
        _StreamHandler.request = None
        server = ThreadingHTTPServer(("127.0.0.1", 0), _StreamHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            llm = ChatClient(
                Llm(
                    base_url=f"http://{host}:{port}",
                    api_key_env="AIPLAYER_TEST_LLM_KEY",
                )
            )

            async def collect() -> list[str]:
                chunks: list[str] = []
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "你看到了什么？"},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": "data:image/jpeg;base64,AAAA",
                                    "detail": "original",
                                },
                            },
                        ],
                    }
                ]
                async for chunk in llm.stream(messages, "deepseek-flash"):
                    chunks.append(chunk)
                await llm.aclose()
                return chunks

            with patch.dict(
                os.environ,
                {"AIPLAYER_TEST_LLM_KEY": "test-key"},
            ):
                chunks = asyncio.run(collect())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        self.assertEqual(chunks, ["看到了。"])
        assert _StreamHandler.request is not None
        self.assertEqual(_StreamHandler.request["model"], "deepseek-flash")
        self.assertEqual(
            _StreamHandler.request["thinking"],
            {"type": "disabled"},
        )
        content = _StreamHandler.request["messages"][0]["content"]
        self.assertEqual(content[0]["type"], "text")
        self.assertEqual(content[1]["type"], "image_url")
        self.assertEqual(content[1]["image_url"]["detail"], "original")

    def test_chat_client_parses_native_tool_calls(self) -> None:
        _ToolStreamHandler.request = None
        server = ThreadingHTTPServer(("127.0.0.1", 0), _ToolStreamHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            llm = ChatClient(
                Llm(
                    base_url=f"http://{host}:{port}",
                    api_key_env="AIPLAYER_TEST_LLM_KEY",
                )
            )

            async def collect():
                events = []
                async for event in llm.stream_with_tools(
                    [{"role": "user", "content": "看画面"}],
                    [
                        {
                            "type": "function",
                            "function": {
                                "name": "look_scene",
                                "parameters": {"type": "object"},
                            },
                        }
                    ],
                    llm.choose_model("看画面"),
                ):
                    events.append(event)
                await llm.aclose()
                return events

            with patch.dict(
                os.environ,
                {"AIPLAYER_TEST_LLM_KEY": "test-key"},
            ):
                events = asyncio.run(collect())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        self.assertEqual(len(events), 1)
        self.assertIsInstance(events[0], ToolCallRequest)
        request = events[0]
        assert isinstance(request, ToolCallRequest)
        self.assertEqual(request.calls[0].name, "look_scene")
        self.assertEqual(request.calls[0].arguments, "{}")
        assert _ToolStreamHandler.request is not None
        self.assertEqual(_ToolStreamHandler.request["model"], "deepseek-flash")
        self.assertEqual(
            _ToolStreamHandler.request["tool_choice"],
            "auto",
        )


if __name__ == "__main__":
    unittest.main()
