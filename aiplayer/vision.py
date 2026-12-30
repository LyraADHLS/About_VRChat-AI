"""On-demand capture and perception of the AI's VRChat window."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import ssl
import subprocess
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

try:
    from PIL import Image, ImageStat
except ImportError:
    Image = ImageStat = None

from .config import Vision
from .process_audio import ProcessAudioError, find_vrchat_pid

__all__ = [
    "VisionError",
    "WindowInfo",
    "WindowCapture",
    "VisionObservation",
    "VisionPerception",
]

_MAX_RESPONSE_BYTES = 4 * 1024 * 1024


class VisionError(RuntimeError):
    """Window capture or visual inference failed."""


def portrait_region(jpeg: bytes, region: str) -> bytes:
    """Keep only the operator-selected rectangle. Never fall back to a full frame."""
    if Image is None:
        raise VisionError("保存外观需要 Pillow")
    try:
        left, top, right, bottom = map(int, region.split(","))
    except ValueError as exc:
        raise ValueError("请指定截图中的左,上,右,下四个像素坐标") from exc
    with Image.open(io.BytesIO(jpeg)) as source:
        if not (0 <= left < right <= source.width and 0 <= top < bottom <= source.height):
            raise ValueError(f"选区超出截图范围 {source.width}×{source.height}")
        portrait = source.crop((left, top, right, bottom)).convert("RGB")
        portrait.thumbnail((768, 768))
        output = io.BytesIO()
        portrait.save(output, format="JPEG", quality=94)
        return output.getvalue()


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    pid: int
    title: str
    left: int
    top: int
    width: int
    height: int


@dataclass(frozen=True)
class PersonObservation:
    person_id: str
    position: str = ""
    appearance: str = ""
    action: str = ""
    speaking_likely: bool | None = None


@dataclass(frozen=True)
class VisionObservation:
    summary: str
    people: tuple[PersonObservation, ...] = ()
    visible_text: str = ""
    uncertainty: tuple[str, ...] = ()
    captured_at: float = field(default_factory=time.monotonic)

    def render(self) -> str:
        lines = [self.summary.strip() or "画面中没有可靠的可描述内容。"]
        if self.people:
            lines.append("可见人物：")
            for person in self.people:
                facts = [
                    value
                    for value in (
                        person.position,
                        person.appearance,
                        person.action,
                    )
                    if value
                ]
                if person.speaking_likely is True:
                    facts.append("可能正在说话")
                elif person.speaking_likely is False:
                    facts.append("看起来没有在说话")
                detail = "；".join(facts) or "信息不明确"
                lines.append(f"- {person.person_id}：{detail}")
        if self.visible_text:
            lines.append(f"可见文字：{self.visible_text}")
        if self.uncertainty:
            lines.append("不确定：" + "；".join(self.uncertainty))
        return "\n".join(lines)


class WindowCapture:
    """Capture one HWND with WGC, FFmpeg and PrintWindow fallbacks."""

    def __init__(
        self,
        cfg: Vision,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        if Image is None:
            raise VisionError("视觉需要 Pillow，请先安装 requirements-vision.txt")
        self.cfg = cfg
        self._log = logger or (lambda _message: None)

    def find_window(self, pid: int) -> WindowInfo:
        if os.name != "nt":
            raise VisionError("窗口捕获目前只支持 Windows")

        try:
            import win32gui
            import win32process
        except ImportError:
            pass
        else:
            candidates: list[WindowInfo] = []

            def collect(hwnd: int, _param: object) -> bool:
                try:
                    _thread, process_id = win32process.GetWindowThreadProcessId(
                        hwnd
                    )
                    if process_id != pid or not win32gui.IsWindowVisible(hwnd):
                        return True
                    left, top, right, bottom = win32gui.GetWindowRect(hwnd)
                    width = int(right - left)
                    height = int(bottom - top)
                    if width < 64 or height < 64:
                        return True
                    candidates.append(
                        WindowInfo(
                            hwnd=int(hwnd),
                            pid=pid,
                            title=win32gui.GetWindowText(hwnd),
                            left=int(left),
                            top=int(top),
                            width=width,
                            height=height,
                        )
                    )
                except Exception:
                    pass
                return True

            try:
                win32gui.EnumWindows(collect, None)
            except Exception as exc:
                self._log(
                    "[vision] pywin32 窗口枚举失败，改用 ctypes："
                    f"{type(exc).__name__}: {exc}"
                )
            else:
                if candidates:
                    return max(
                        candidates,
                        key=lambda item: item.width * item.height,
                    )

        user32 = ctypes.windll.user32
        candidates: list[WindowInfo] = []
        callback_errors: list[str] = []

        class Rect(ctypes.Structure):
            _fields_ = [
                ("left", ctypes.c_long),
                ("top", ctypes.c_long),
                ("right", ctypes.c_long),
                ("bottom", ctypes.c_long),
            ]

        callback_type = ctypes.WINFUNCTYPE(
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
        )
        user32.EnumWindows.argtypes = [callback_type, ctypes.c_void_p]
        user32.EnumWindows.restype = ctypes.c_int
        user32.GetWindowThreadProcessId.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_ulong),
        ]
        user32.GetWindowThreadProcessId.restype = ctypes.c_ulong
        user32.IsWindowVisible.argtypes = [ctypes.c_void_p]
        user32.IsWindowVisible.restype = ctypes.c_int
        user32.GetWindowRect.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(Rect),
        ]
        user32.GetWindowRect.restype = ctypes.c_bool
        user32.GetWindowTextLengthW.argtypes = [ctypes.c_void_p]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [
            ctypes.c_void_p,
            ctypes.c_wchar_p,
            ctypes.c_int,
        ]
        user32.GetWindowTextW.restype = ctypes.c_int
        def callback(hwnd: int, _param: int) -> bool:
            try:
                process_id = ctypes.c_ulong()
                user32.GetWindowThreadProcessId(
                    ctypes.c_void_p(hwnd), ctypes.byref(process_id)
                )
                if int(process_id.value) != pid or not user32.IsWindowVisible(
                    ctypes.c_void_p(hwnd)
                ):
                    return True

                rect = Rect()
                if not user32.GetWindowRect(
                    ctypes.c_void_p(hwnd), ctypes.byref(rect)
                ):
                    return True
                width = int(rect.right - rect.left)
                height = int(rect.bottom - rect.top)
                if width < 64 or height < 64:
                    return True

                title = ""
                title_length = user32.GetWindowTextLengthW(
                    ctypes.c_void_p(hwnd)
                )
                buffer = ctypes.create_unicode_buffer(max(1, title_length + 1))
                user32.GetWindowTextW(
                    ctypes.c_void_p(hwnd),
                    ctypes.cast(buffer, ctypes.c_wchar_p),
                    len(buffer),
                )
                title = buffer.value
                candidates.append(
                    WindowInfo(
                        hwnd=int(hwnd),
                        pid=pid,
                        title=title,
                        left=int(rect.left),
                        top=int(rect.top),
                        width=width,
                        height=height,
                    )
                )
            except Exception as exc:
                callback_errors.append(f"{type(exc).__name__}: {exc}")
            return True

        if not user32.EnumWindows(callback_type(callback), 0):
            raise VisionError("枚举 Windows 窗口失败")
        if not candidates:
            detail = callback_errors[-1] if callback_errors else ""
            suffix = f"（{detail}）" if detail else ""
            raise VisionError(f"PID {pid} 没有可捕获的顶层窗口{suffix}")
        return max(candidates, key=lambda item: item.width * item.height)

    def capture_jpeg(self, window: WindowInfo) -> bytes:
        try:
            return self._capture_with_wgc(window)
        except VisionError as exc:
            self._log(f"[vision] Windows Graphics Capture 失败：{exc}")

        try:
            ffmpeg = self._ffmpeg()
            command = [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "gdigrab",
                "-framerate",
                "1",
                "-draw_mouse",
                "0",
                "-i",
                f"hwnd={window.hwnd}",
                "-frames:v",
                "1",
                "-c:v",
                "mjpeg",
                "-q:v",
                "2",
                "-f",
                "image2pipe",
                "pipe:1",
            ]
            result = subprocess.run(
                command,
                capture_output=True,
                timeout=max(3.0, float(self.cfg.timeout_s)),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode == 0 and result.stdout.startswith(b"\xff\xd8"):
                payload = self._prepare_image(result.stdout)
                self._log("[vision] 捕获方式：FFmpeg gdigrab")
                return payload
            stderr = result.stderr.decode("utf-8", "replace").strip()
            self._log(
                "[vision] FFmpeg 窗口捕获失败，尝试 PrintWindow："
                + (stderr[-300:] or str(result.returncode))
            )
        except (OSError, subprocess.SubprocessError, VisionError) as exc:
            self._log(f"[vision] FFmpeg 窗口捕获失败，尝试 PrintWindow：{exc}")
        return self._capture_with_printwindow(window)

    def _capture_with_wgc(self, window: WindowInfo) -> bytes:
        """Capture one HWND through Windows Graphics Capture."""
        try:
            from windows_capture import WindowsCapture
        except ImportError as exc:
            raise VisionError("windows-capture 未安装") from exc

        ready = threading.Event()
        holder: dict[str, Image.Image | str] = {}

        capture = WindowsCapture(
            cursor_capture=False,
            draw_border=False,
            minimum_update_interval=0,
            window_hwnd=window.hwnd,
        )

        @capture.event
        def on_frame_arrived(frame, capture_control) -> None:
            try:
                bgr = frame.convert_to_bgr().frame_buffer.copy()
                holder["image"] = Image.fromarray(bgr[:, :, ::-1])
            except Exception as exc:
                holder["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                ready.set()
                capture_control.stop()

        @capture.event
        def on_closed() -> None:
            ready.set()

        control = capture.start_free_threaded()
        try:
            if not ready.wait(timeout=min(8.0, self.cfg.timeout_s)):
                raise VisionError("Windows Graphics Capture 超时")
        finally:
            control.stop()

        if "error" in holder:
            raise VisionError(str(holder["error"]))
        image = holder.get("image")
        if not isinstance(image, Image.Image):
            raise VisionError("Windows Graphics Capture 没有返回画面")
        payload = self._encode_image(image)
        self._log("[vision] 捕获方式：Windows Graphics Capture")
        return payload

    def _capture_with_printwindow(self, window: WindowInfo) -> bytes:
        """Ask DWM to render the target window into a bitmap, even when covered."""
        try:
            import win32gui
            import win32ui

            window_dc = win32gui.GetWindowDC(window.hwnd)
            source_dc = win32ui.CreateDCFromHandle(window_dc)
            memory_dc = source_dc.CreateCompatibleDC()
            bitmap = win32ui.CreateBitmap()
            try:
                bitmap.CreateCompatibleBitmap(
                    source_dc, window.width, window.height
                )
                memory_dc.SelectObject(bitmap)
                result = ctypes.windll.user32.PrintWindow(
                    ctypes.c_void_p(window.hwnd),
                    ctypes.c_void_p(memory_dc.GetSafeHdc()),
                    2,  # PW_RENDERFULLCONTENT
                )
                info = bitmap.GetInfo()
                raw = bitmap.GetBitmapBits(True)
                image = Image.frombuffer(
                    "RGB",
                    (int(info["bmWidth"]), int(info["bmHeight"])),
                    raw,
                    "raw",
                    "BGRX",
                    0,
                    1,
                ).copy()
                if not result:
                    raise VisionError(
                        f"PrintWindow 返回失败码 {int(result)}"
                    )
                payload = self._encode_image(image)
                self._log("[vision] 捕获方式：PrintWindow")
                return payload
            finally:
                try:
                    win32gui.DeleteObject(bitmap.GetHandle())
                except Exception:
                    pass
                try:
                    memory_dc.DeleteDC()
                except Exception:
                    pass
                try:
                    source_dc.DeleteDC()
                except Exception:
                    pass
                try:
                    win32gui.ReleaseDC(window.hwnd, window_dc)
                except Exception:
                    pass
        except VisionError as exc:
            raise VisionError(f"PrintWindow 返回无效画面：{exc}") from exc
        except Exception as exc:
            raise VisionError(f"PrintWindow 失败：{exc}") from exc

    def _prepare_image(self, payload: bytes) -> bytes:
        try:
            image = Image.open(io.BytesIO(payload)).convert("RGB")
        except Exception as exc:
            raise VisionError(f"窗口截图不是有效图片：{exc}") from exc
        return self._encode_image(image)

    def _encode_image(self, image: Image.Image) -> bytes:
        width, height = image.size
        if width <= 0 or height <= 0:
            raise VisionError("窗口截图为空")
        gray = image.convert("L")
        stats = ImageStat.Stat(gray)
        if stats.extrema[0][1] < 8 and stats.stddev[0] < 1.0:
            raise VisionError("窗口截图接近全黑")

        max_width = max(320, int(self.cfg.max_width))
        if width > max_width:
            height = max(1, round(height * max_width / width))
            image = image.resize((max_width, height), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=92, optimize=True)
        return output.getvalue()

    def _ffmpeg(self) -> str:
        configured = self.cfg.ffmpeg.strip()
        if configured:
            path = Path(os.path.expandvars(os.path.expanduser(configured)))
            if path.is_file():
                return str(path)
            raise VisionError(f"配置的 FFmpeg 不存在：{path}")
        found = shutil.which("ffmpeg")
        if found:
            return found
        try:
            import imageio_ffmpeg

            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception as exc:
            raise VisionError("找不到 FFmpeg，无法捕获窗口") from exc


class VisionPerception:
    """Capture on demand, ask an OpenAI-compatible VLM, and cache the observation."""

    def __init__(
        self,
        cfg: Vision,
        logger: Callable[[str], None] | None = None,
        *,
        capture: WindowCapture | None = None,
    ) -> None:
        self.cfg = cfg
        self._log = logger or (lambda _message: None)
        self._capture = capture or WindowCapture(cfg, self._log)
        self._cache: VisionObservation | None = None
        self._cache_until = 0.0
        self._lock = threading.Lock()
        self._capture_sequence = 0
        self._last_capture_id = ""
        self._last_capture_sha256 = ""
        self._last_capture_at = ""
        self._last_capture_path: Path | None = None
        self._scene = 0
        self.last_frame: tuple[bytes, str] | None = None

    def reset_view(self) -> None:
        """Invalidate local observations without waiting for a slow vision request."""
        self._scene += 1
        self.last_frame = None
        self._cache = None
        self._cache_until = 0.0

    @property
    def last_capture_id(self) -> str:
        return self._last_capture_id

    @property
    def last_capture_sha256(self) -> str:
        return self._last_capture_sha256

    @property
    def last_capture_at(self) -> str:
        return self._last_capture_at

    @property
    def last_capture_path(self) -> Path | None:
        return self._last_capture_path

    def observe(
        self,
        question: str,
        *,
        pid: int | None = None,
    ) -> str:
        with self._lock:
            now = time.monotonic()
            if self._cache is not None and now < self._cache_until:
                return self._cache.render()
            scene = self._scene
            image = self._capture_window(pid)
            sequence = self._capture_sequence
        # An explicit photo can arrive while the local model is still looking.
        # Serialize window access, not the potentially long model request.
        observation = self._describe(image, question)
        with self._lock:
            if scene != self._scene:
                raise VisionError("观察期间切换了场景")
            if sequence == self._capture_sequence:
                self._cache = observation
                self.last_frame = (image, self._last_capture_at)
                self._cache_until = now + max(0.0, float(self.cfg.cache_s))
            return observation.render()

    def capture_image(self, *, pid: int | None = None) -> bytes:
        """Capture pixels for direct multimodal reasoning."""
        with self._lock:
            self._cache = None
            self.last_frame = None
            return self._capture_window(pid)

    def _capture_window(self, pid: int | None) -> bytes:
        try:
            target_pid = pid or find_vrchat_pid(
                self.cfg.process_profile, self.cfg.process_name,
                allow_single_unprofiled=True,
            )
        except ProcessAudioError as exc:
            raise VisionError(str(exc)) from exc
        window = self._capture.find_window(target_pid)
        image = self._capture.capture_jpeg(window)
        self._capture_sequence += 1
        self._last_capture_at = time.strftime(
            "%Y-%m-%d %H:%M:%S",
            time.localtime(),
        ) + f".{int(time.time() * 1000) % 1000:03d}"
        self._last_capture_id = (
            f"{time.strftime('%Y%m%d-%H%M%S')}-"
            f"{self._capture_sequence:06d}"
        )
        self._last_capture_sha256 = hashlib.sha256(image).hexdigest()
        self._last_capture_path = None
        if self.cfg.save_latest:
            self._last_capture_path = self._save_latest_image(image)
        if self.cfg.keep_images:
            path = self._save_debug_image(image)
            self._log(f"[vision] 保存截图：{path}")
        self._log(
            f"[vision] 捕获 pid={window.pid} title={window.title!r} "
            f"original={window.width}x{window.height} "
            f"capture_id={self._last_capture_id} "
            f"sha256={self._last_capture_sha256[:16]}"
        )
        if self._last_capture_path is not None:
            self._log(f"[vision] 最新截图：{self._last_capture_path}")
        return image

    def describe_image(self, image_path: Path, question: str) -> str:
        try:
            image = Image.open(image_path).convert("RGB")
            image_bytes = self._encode_source_image(image)
        except OSError as exc:
            raise VisionError(f"无法读取测试图片：{image_path}") from exc
        observation = self._describe(image_bytes, question)
        self._cache = observation
        self._cache_until = time.monotonic() + max(0.0, self.cfg.cache_s)
        return observation.render()

    def describe_photo(self, image: bytes, question: str) -> str:
        """An old photo must never become a cached observation of the room."""
        return self._describe(image, "这是历史照片，请依据拍摄时的画面回答。" + question).render()

    def caption_photo(self, image: bytes, prompt: str, question: str) -> str:
        """Ask for a short caption without requesting a live scene report or OCR."""
        return self._request(image, question, system=prompt)

    def _describe(self, image: bytes, question: str) -> VisionObservation:
        content = self._request(image, question)
        return self._parse_observation(content)

    def _request(self, image: bytes, question: str, *, system: str = "") -> str:
        endpoint = _endpoint(self.cfg.base_url, "/chat/completions")
        parsed = urllib.parse.urlsplit(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise VisionError(f"视觉接口地址无效：{endpoint!r}")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        connection_class: type[http.client.HTTPConnection]
        if parsed.scheme == "https":
            connection_class = http.client.HTTPSConnection
            connection = connection_class(
                parsed.hostname,
                port,
                timeout=self.cfg.timeout_s,
                context=ssl.create_default_context(),
            )
        else:
            connection_class = http.client.HTTPConnection
            connection = connection_class(
                parsed.hostname,
                port,
                timeout=self.cfg.timeout_s,
            )
        encoded = base64.b64encode(image).decode("ascii")
        payload = {
            "model": self.cfg.model,
            "stream": False,
            "temperature": 0,
            "max_tokens": max(64, int(self.cfg.max_tokens)),
            "messages": [
                {
                    "role": "system",
                    "content": system or (
                        "你是 VRChat AI 的视觉感知模块。只报告图片中明确可见的事实。"
                        "返回纯 JSON，格式为："
                        '{"summary":"中文整体描述",'
                        '"people":[{"id":"Person-1","position":"左/中/右/画面外",'
                        '"appearance":"外观","action":"动作",'
                        '"speaking_likely":false}],'
                        '"visible_text":"图片中清晰可读的文字",'
                        '"uncertainty":["无法确定的事实"]}。'
                        "人物只使用 Person-1、Person-2 这样的临时编号。"
                        "people 只填写真实玩家或角色；菜单图标、招牌、海报上的图案"
                        "不算人物。没有真实人物时 people 必须返回空数组 []。"
                        "没有明确信息时使用空字符串或空数组，绝不能把格式示例、"
                        "字段说明或占位词当成画面内容。"
                        "不要猜名字、关系、情绪或说话者身份。"
                        "看不清时写进 uncertainty，不要编造。"
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": question if system else (
                                "请观察这张 AI 自己看到的 VRChat 画面。"
                                f"\n当前问题：{question.strip() or '画面里有什么？'}"
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64," + encoded
                            },
                        },
                    ],
                },
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        key, _source = self.cfg.key_and_source()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        path = urllib.parse.urlunsplit(
            ("", "", parsed.path or "/", parsed.query, "")
        )
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            connection.request("POST", path, body=body, headers=headers)
            response = connection.getresponse()
            raw = response.read(_MAX_RESPONSE_BYTES + 1)
        except (OSError, http.client.HTTPException) as exc:
            raise VisionError(f"视觉模型请求失败：{exc}") from exc
        finally:
            try:
                connection.close()
            except OSError:
                pass
        if len(raw) > _MAX_RESPONSE_BYTES:
            raise VisionError("视觉模型响应过大")
        if not 200 <= response.status < 300:
            detail = raw.decode("utf-8", "replace")[:500]
            raise VisionError(f"视觉模型 HTTP {response.status}: {detail}")
        try:
            data = json.loads(raw.decode("utf-8"))
            message = data["choices"][0]["message"]
            content = message.get("content", "")
        except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError) as exc:
            raise VisionError("视觉模型返回格式无效") from exc
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict)
            )
        text = str(content).strip()
        if not text:
            raise VisionError("视觉模型返回了空内容")
        return text

    @staticmethod
    def _parse_observation(text: str) -> VisionObservation:
        stripped = text.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
            stripped = re.sub(r"\s*```$", "", stripped)
        match = re.search(r"\{.*\}", stripped, re.S)
        if match:
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                people: list[PersonObservation] = []
                raw_people = payload.get("people")
                if isinstance(raw_people, list):
                    for index, item in enumerate(raw_people[:8], start=1):
                        if not isinstance(item, dict):
                            continue
                        speaking = item.get("speaking_likely")
                        person = PersonObservation(
                            person_id=str(
                                item.get("id") or f"Person-{index}"
                            )[:24],
                            position=_clean_field(item.get("position")),
                            appearance=_clean_field(item.get("appearance")),
                            action=_clean_field(item.get("action")),
                            speaking_likely=(
                                speaking if isinstance(speaking, bool) else None
                            ),
                        )
                        if (
                            person.position
                            or person.appearance
                            or person.action
                            or person.speaking_likely is not None
                        ):
                            people.append(person)
                uncertainty = payload.get("uncertainty")
                return VisionObservation(
                    summary=_clean(payload.get("summary")) or "画面已捕获。",
                    people=tuple(people),
                    visible_text=_clean_field(payload.get("visible_text")),
                    uncertainty=tuple(
                        _clean_field(item)
                        for item in uncertainty[:6]
                        if _clean_field(item)
                    )
                    if isinstance(uncertainty, list)
                    else (),
                )
        normalized = " ".join(stripped.split())
        if not normalized:
            raise VisionError("视觉模型没有给出可解析的描述")
        return VisionObservation(summary=normalized[:1200])

    def _save_debug_image(self, image: bytes) -> Path:
        output = self.cfg.output_path
        output.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
        path = output / f"vision-{stem}.jpg"
        path.write_bytes(image)
        return path

    def _save_latest_image(self, image: bytes) -> Path:
        output = self.cfg.output_path
        output.mkdir(parents=True, exist_ok=True)
        path = output / "latest.jpg"
        path.write_bytes(image)
        return path

    def _encode_source_image(self, image: Image.Image) -> bytes:
        max_width = max(320, int(self.cfg.max_width))
        width, height = image.size
        if width > max_width:
            height = max(1, round(height * max_width / width))
            image = image.resize((max_width, height), Image.Resampling.LANCZOS)
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=92, optimize=True)
        return output.getvalue()


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).replace("\r", " ").replace("\n", " ").split())[
        :500
    ]


def _clean_field(value: Any) -> str:
    text = _clean(value)
    placeholders = {
        "左/中/右/画面外",
        "外观",
        "动作",
        "无法确定的事实",
        "string",
        "...",
    }
    return "" if text in placeholders else text


def _endpoint(base: str, suffix: str) -> str:
    value = base.strip().rstrip("/")
    parsed = urllib.parse.urlsplit(value)
    if parsed.path.rstrip("/").endswith(suffix):
        return value
    return value + suffix
