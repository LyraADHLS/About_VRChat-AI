"""Offline tests for on-demand VRChat visual perception."""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import textwrap
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

from aiplayer.brain.llm import ToolCall, ToolCallRequest
from aiplayer.config import Vision, load_config
from aiplayer.latency import LatencyLog
from aiplayer.osc import VRChatOSC
from aiplayer.perception.vision import (
    VisionError,
    VisionPerception,
    WindowCapture,
    WindowInfo,
)
from aiplayer.runtime import Input, Player

ROOT = Path(__file__).resolve().parents[1]


def _jpeg_bytes(color: tuple[int, int, int] = (40, 90, 160)) -> bytes:
    image = Image.new("RGB", (96, 54), color)
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=90)
    return output.getvalue()


class _VisionHandler(BaseHTTPRequestHandler):
    requests: list[dict[str, object]] = []
    content = (
        "```json\n"
        '{"summary":"室内休息区，右侧有一名蓝衣玩家。",'
        '"people":[{"id":"Person-1","position":"右侧",'
        '"appearance":"蓝色衣服","action":"正在挥手",'
        '"speaking_likely":false}],'
        '"visible_text":"","uncertainty":["无法确认名字"]}\n'
        "```"
    )

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length)
        type(self).requests.append(
            {
                "path": self.path,
                "json": json.loads(body.decode("utf-8")),
            }
        )
        response = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": type(self).content,
                        }
                    }
                ]
            },
            ensure_ascii=False,
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)

    def log_message(self, format: str, *args: object) -> None:
        return


class _FakeCapture:
    def __init__(self) -> None:
        self.calls = 0

    def find_window(self, pid: int) -> WindowInfo:
        return WindowInfo(
            hwnd=123,
            pid=pid,
            title="VRChat",
            left=0,
            top=0,
            width=1280,
            height=720,
        )

    def capture_jpeg(self, _window: WindowInfo) -> bytes:
        self.calls += 1
        return _jpeg_bytes()


class _FakeVision:
    def __init__(self, result: str = "", error: str = "") -> None:
        self.result = result
        self.error = error
        self.questions: list[str] = []

    def observe(self, question: str) -> str:
        self.questions.append(question)
        if self.error:
            raise VisionError(self.error)
        return self.result


class _DirectVision:
    def __init__(self) -> None:
        self.calls = 0

    def capture_image(self) -> bytes:
        self.calls += 1
        return _jpeg_bytes()


class _CapturingLlm:
    def __init__(self) -> None:
        self.messages: list[list[dict[str, str]]] = []
        self.models: list[str] = []
        self.calls = 0

    def choose_model(self, _text: str) -> str:
        return "fake"

    async def stream(self, messages, model=None):
        self.calls += 1
        self.messages.append(messages)
        self.models.append(str(model or ""))
        if self.calls == 1:
            yield "<<emotion=unchanged look=scene>>\n"
            return
        yield "<<action=none emotion=neutral>>\n<<speech=ja>>\n見えているよ。\n<<display=zh>>\n我看到了。"

    def abort(self) -> None:
        return

    async def aclose(self) -> None:
        return


class _NativeVisionLlm(_CapturingLlm):
    def __init__(self) -> None:
        super().__init__()
        self.tool_requests = 0

    async def stream_with_tools(self, messages, tools, model=None):
        self.tool_requests += 1
        self.calls += 1
        self.messages.append(messages)
        self.models.append(str(model or ""))
        yield ToolCallRequest(
            (ToolCall(id="call_look", name="look_scene"),)
        )

    async def stream(self, messages, model=None):
        self.calls += 1
        self.messages.append(messages)
        self.models.append(str(model or ""))
        yield "<<action=none emotion=neutral>>\n<<speech=ja>>\n見えたよ。\n<<display=zh>>\n我看到了。"


class _ToolCapableNoLookLlm(_CapturingLlm):
    async def stream_with_tools(self, messages, tools, model=None):
        self.calls += 1
        self.messages.append(messages)
        self.models.append(str(model or ""))
        yield "<<action=none emotion=unchanged>>\n我看看，但这次不需要调用视觉。"


class VisionTests(unittest.TestCase):
    def test_describe_image_sends_image_and_parses_people(self) -> None:
        _VisionHandler.requests = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), _VisionHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        temp = ROOT / f".vision-test-{os.getpid()}"
        temp.mkdir(exist_ok=True)
        try:
            image_path = temp / "scene.jpg"
            image_path.write_bytes(_jpeg_bytes())
            host, port = server.server_address
            cfg = Vision(
                enabled=True,
                base_url=f"http://{host}:{port}/v1",
                model="qwen-test",
                max_width=1600,
            )
            result = VisionPerception(cfg).describe_image(
                image_path,
                "右边的人在做什么？",
            )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            shutil.rmtree(temp, ignore_errors=True)

        self.assertIn("Person-1", result)
        self.assertIn("正在挥手", result)
        self.assertIn("无法确认名字", result)
        request = _VisionHandler.requests[0]
        self.assertEqual(request["path"], "/v1/chat/completions")
        payload = request["json"]
        self.assertEqual(payload["model"], "qwen-test")
        content = payload["messages"][1]["content"]
        self.assertEqual(content[0]["type"], "text")
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(
            content[1]["image_url"]["url"].startswith(
                "data:image/jpeg;base64,"
            )
        )

    def test_observation_cache_avoids_duplicate_capture(self) -> None:
        _VisionHandler.requests = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), _VisionHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        temp = ROOT / f".vision-cache-{os.getpid()}"
        temp.mkdir(exist_ok=True)
        try:
            host, port = server.server_address
            capture = _FakeCapture()
            cfg = Vision(
                enabled=True,
                base_url=f"http://{host}:{port}/v1",
                cache_s=30,
                output_dir=str(temp),
            )
            vision = VisionPerception(cfg, capture=capture)
            first = vision.observe("你看到了什么？", pid=99)
            second = vision.observe("看到几个人？", pid=99)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            shutil.rmtree(temp, ignore_errors=True)

        self.assertEqual(first, second)
        self.assertEqual(capture.calls, 1)
        self.assertEqual(len(_VisionHandler.requests), 1)

    def test_each_capture_gets_new_id_and_overwrites_latest_image(self) -> None:
        temp = ROOT / f".vision-latest-{os.getpid()}"
        temp.mkdir(exist_ok=True)
        try:
            capture = _FakeCapture()
            vision = VisionPerception(
                Vision(
                    enabled=True,
                    output_dir=str(temp),
                    save_latest=True,
                ),
                capture=capture,
            )
            first = vision.capture_image(pid=99)
            first_id = vision.last_capture_id
            first_sha = vision.last_capture_sha256
            second = vision.capture_image(pid=99)
            second_id = vision.last_capture_id
            second_sha = vision.last_capture_sha256
            latest = temp / "latest.jpg"

            self.assertNotEqual(first_id, second_id)
            self.assertEqual(first_sha, second_sha)
            self.assertEqual(first, second)
            self.assertTrue(latest.is_file())
            self.assertEqual(latest.read_bytes(), second)
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_black_window_is_rejected(self) -> None:
        capture = WindowCapture(Vision())
        image = Image.new("RGB", (100, 60), (0, 0, 0))
        with self.assertRaisesRegex(VisionError, "全黑"):
            capture._encode_image(image)

    def test_runtime_injects_observation_and_failure_guard(self) -> None:
        temp = ROOT / f".vision-runtime-{os.getpid()}"
        temp.mkdir(exist_ok=True)
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [language]
                    display = "zh"
                    speech = "ja"

                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = false

                    [vision]
                    mode = "local"

                    [memory]
                    enabled = false

                    [latency]
                    merge_window_ms = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _CapturingLlm()
            vision = _FakeVision("画面：右侧蓝衣玩家正在挥手。")
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                llm,
                vision=vision,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            asyncio.run(player._run_turn([Input("你看到了什么？", "Kai")]))
            rendered = "\n".join(
                item["content"] for item in llm.messages[-1]
            )
            self.assertIn("右侧蓝衣玩家正在挥手", rendered)
            self.assertEqual(len(vision.questions), 1)
            self.assertIn("你看到了什么？", vision.questions[0])

            llm.calls = 0
            player.vision = _FakeVision(error="模型未启动")
            asyncio.run(player._run_turn([Input("画面里是谁？", "Kai")]))
            rendered = "\n".join(
                item["content"] for item in llm.messages[-1]
            )
            self.assertIn("不要声称自己看见了画面", rendered)
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_runtime_sends_pixels_directly_to_visual_main_model(self) -> None:
        temp = ROOT / f".vision-direct-{os.getpid()}"
        temp.mkdir(exist_ok=True)
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [language]
                    display = "zh"
                    speech = "ja"

                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = false

                    [vision]
                    mode = "direct"
                    detail = "original"

                    [llm]
                    vision_model = "deepseek-flash"

                    [memory]
                    enabled = false

                    [latency]
                    merge_window_ms = 0
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _CapturingLlm()
            vision = _DirectVision()
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                llm,
                vision=vision,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            player.memory.add("历史：刚才有人穿红衣服。", "AI：我记得。")
            asyncio.run(player._run_turn([Input("你看到了什么？", "Kai")]))

            self.assertEqual(vision.calls, 1)
            self.assertEqual(llm.models[-1], "deepseek-flash")
            system_message = llm.messages[-1][0]
            self.assertEqual(system_message["role"], "system")
            self.assertIn("look_scene", system_message["content"])
            self.assertIn("look=scene", system_message["content"])
            final_text = "\n".join(
                str(item.get("content") or "")
                for item in llm.messages[-1]
            )
            self.assertIn("刚才有人穿红衣服", final_text)
            content = llm.messages[-1][-1]["content"]
            self.assertIsInstance(content, list)
            self.assertEqual(content[0]["type"], "text")
            self.assertIn("如与本图冲突，一律以本图为准", content[0]["text"])
            self.assertIn("此前对话里关于人物、颜色、动作", content[0]["text"])
            self.assertEqual(content[1]["type"], "image_url")
            self.assertEqual(content[1]["image_url"]["detail"], "original")
            self.assertTrue(
                content[1]["image_url"]["url"].startswith(
                    "data:image/jpeg;base64,"
                )
            )
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_visual_words_do_not_force_ai_to_capture(self) -> None:
        temp = ROOT / f".vision-no-look-{os.getpid()}"
        temp.mkdir(exist_ok=True)
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = false

                    [vision]
                    enabled = true
                    mode = "direct"

                    [memory]
                    enabled = false
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _ToolCapableNoLookLlm()
            vision = _DirectVision()
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                llm,
                vision=vision,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )

            asyncio.run(
                player._run_turn(
                    [Input("我看看右边那个人。", "Kai")]
                )
            )

            self.assertEqual(vision.calls, 0)
            self.assertEqual(llm.calls, 1)
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def test_runtime_executes_native_look_scene_tool(self) -> None:
        temp = ROOT / f".vision-native-tool-{os.getpid()}"
        temp.mkdir(exist_ok=True)
        try:
            config_path = temp / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = false

                    [vision]
                    enabled = true
                    mode = "direct"

                    [llm]
                    vision_model = "deepseek-flash"

                    [memory]
                    enabled = false
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            llm = _NativeVisionLlm()
            vision = _DirectVision()
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                llm,
                vision=vision,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )

            asyncio.run(player._run_turn([Input("看看画面", "Kai")]))

            self.assertEqual(llm.tool_requests, 1)
            self.assertEqual(vision.calls, 1)
            self.assertIsInstance(
                llm.messages[-1][-1]["content"],
                list,
            )
        finally:
            shutil.rmtree(temp, ignore_errors=True)

if __name__ == "__main__":
    unittest.main()
