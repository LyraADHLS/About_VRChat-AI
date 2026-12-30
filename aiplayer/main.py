"""命令行入口。

    python -m aiplayer --demo --dry-run      # 不需要 key，不连 VRChat，先看链路
    python -m aiplayer --probe               # 检查配置和日志路径
    python -m aiplayer                       # 真跑：连 VRChat + 调云 API
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import dataclasses
import os
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path

from .audio_monitor import ProcessPlaybackMonitor
from .brain import ChatClient, DemoLLM, LLMError
from .config import load_config
from .logtail import newest_log
from .osc import VRChatOSC
from .process_audio import ProcessAudioError, verify_vrchat_osc_target
from .runtime import Player
from .tts import TTSError, TtsOutput, list_sapi_voices
from .vision import VisionPerception, VisionError


def _setup_console() -> None:
    """Windows 控制台默认不是 UTF-8，不改这里中文日志会变成乱码。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _console_line() -> asyncio.Future[str]:
    """A blocked console read must not keep asyncio's default executor alive on exit."""
    line: Future[str] = Future()

    def read() -> None:
        if not line.set_running_or_notify_cancel():
            return
        try:
            line.set_result(sys.stdin.readline())
        except Exception as exc:
            line.set_exception(exc)

    threading.Thread(target=read, name="console-read", daemon=True).start()
    return asyncio.wrap_future(line)


async def _chat_input(player: Player, log: Callable[[str], None]) -> None:
    while True:
        print("你：", end="", flush=True)
        line = await _console_line()
        if not line:
            return
        text = line.strip()
        if not text:
            continue
        if text.casefold() in {"/quit", "/exit", "quit", "exit", "退出"}:
            return
        if text.split(maxsplit=1)[0].casefold() == "/speaker":
            log("[speaker] " + await asyncio.to_thread(player.speaker_command, text))
        elif text.split(maxsplit=1)[0].casefold() == "/photo":
            log("[photo] " + await player.photo_command(text))
        elif sys.stdin.isatty():
            player.feed(text, speaker="你")
        else:
            await player.respond(text, speaker="你")


@contextmanager
def _record_windows_console_close(player: Player):
    if sys.platform != "win32" or player.cfg.safety.dry_run or not player.memory.available:
        yield
        return

    import ctypes
    from ctypes import wintypes

    handler_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
    set_handler = ctypes.WinDLL("kernel32").SetConsoleCtrlHandler
    set_handler.argtypes = (handler_type, wintypes.BOOL)
    set_handler.restype = wintypes.BOOL

    @handler_type
    def on_console_event(event: int) -> bool:
        if event == 2:  # CTRL_CLOSE_EVENT
            player.memory.stop_runtime_from_console(time.time())
        return False  # Let Windows continue closing the console.

    registered = set_handler(on_console_event, True)
    try:
        yield
    finally:
        if registered:
            set_handler(on_console_event, False)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="aiplayer", description="VRChat AI 玩家骨架")
    parser.add_argument("--config", default=None, help="配置文件路径，默认先找 config.local.toml，再找 config.toml")
    parser.add_argument("--avatar-profile", help="本次启动使用的 Avatar 配置，相对路径以配置文件目录为准")
    parser.add_argument("--demo", action="store_true", help="模拟对话，不读取或写入长期记忆，不调用反思模型")
    parser.add_argument("--dry-run", action="store_true", help="只打印 OSC，不真的发给 VRChat")
    parser.add_argument("--say", action="append", default=[], help="启动后注入一句输入，可重复")
    parser.add_argument("--exit-after-turns", type=int, default=None, help="跑完 N 个回合就退出")
    parser.add_argument("--exit-after-seconds", type=float, default=None, help="跑 N 秒就退出")
    parser.add_argument("--probe", action="store_true", help="只检查配置和日志路径，不启动")
    parser.add_argument("--tts-test", metavar="TEXT", help="只合成并播放一句测试语音")
    parser.add_argument("--list-tts-voices", action="store_true", help="列出系统 SAPI 音色")
    parser.add_argument(
        "--tts-provider",
        choices=(
            "sapi",
            "edge",
            "gpt-sovits",
            "openai",
            "openai-compatible",
            "openai_compatible",
        ),
        help="本次运行临时覆盖 TTS provider",
    )
    parser.add_argument("--tts-voice", metavar="VOICE", help="本次运行临时覆盖 TTS 音色")
    parser.add_argument(
        "--display-lang",
        choices=("zh", "ja", "en"),
        help="本次运行临时覆盖聊天气泡语言",
    )
    parser.add_argument(
        "--speech-lang",
        choices=("zh", "ja", "en"),
        help="本次运行临时覆盖语音语言",
    )
    parser.add_argument("--chat", action="store_true", help="在控制台持续输入文字并对话")
    parser.add_argument("--game-events", action="store_true", help="控制台聊天时也接收所选 VRChat 客户端的现场事件")
    parser.add_argument("--no-tts", action="store_true", help="本次运行关闭语音输出")
    parser.add_argument("--stt", action="store_true", help="强制开启 VRChat 语音输入")
    parser.add_argument("--no-stt", action="store_true", help="本次运行关闭语音输入")
    parser.add_argument("--no-vision", action="store_true", help="本次运行关闭按需视觉")
    parser.add_argument(
        "--vision-test",
        nargs="?",
        const="",
        metavar="IMAGE",
        help="测试本地视觉模型；可指定图片，留空则捕获 VRChat 窗口",
    )
    parser.add_argument(
        "--vision-question",
        default="请描述画面里的人物、动作和明显物体。",
        help="配合 --vision-test 的视觉问题",
    )
    parser.add_argument(
        "--vision-backend",
        choices=("deepseek", "local"),
        default="deepseek",
        help="--vision-test 使用主模型视觉或本地 Qwen",
    )
    parser.add_argument(
        "--vision-pid",
        type=int,
        default=None,
        help="测试窗口捕获时指定 Windows PID",
    )
    parser.add_argument("--quiet", action="store_true", help="少打日志")
    parser.add_argument("--verbose-actions", action="store_true", help="显示身体动作和空闲判断的详细日志")
    parser.add_argument(
        "--local-tts",
        action="store_true",
        help="play TTS on the local default speaker instead of the virtual cable",
    )
    parser.add_argument(
        "--local-tts-device",
        default=None,
        help="optional local speaker name; empty uses the Windows default",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    _setup_console()
    args = parse_args(argv)
    avatar_profile = args.avatar_profile
    if args.config is None and avatar_profile is None:
        avatar_profile = os.environ.get("BAI_VRCHAT_AVATAR_PROFILE")
    cfg = load_config(args.config, avatar_profile=avatar_profile)
    if args.demo:
        # Reflection uses its own model client. Keep simulated turns out of
        # the real archive, including when the normal config enables memory.
        cfg = dataclasses.replace(cfg, memory=dataclasses.replace(cfg.memory, enabled=False))
    if args.display_lang or args.speech_lang:
        cfg = dataclasses.replace(
            cfg,
            language=dataclasses.replace(
                cfg.language,
                display=args.display_lang or cfg.language.display,
                speech=args.speech_lang or cfg.language.speech,
            ),
        )
    if args.dry_run:
        cfg = dataclasses.replace(cfg, safety=dataclasses.replace(cfg.safety, dry_run=True))
    if args.no_tts:
        cfg = dataclasses.replace(cfg, tts=dataclasses.replace(cfg.tts, enabled=False))
    if args.no_stt or args.stt or cfg.safety.dry_run:
        cfg = dataclasses.replace(
            cfg,
            stt=dataclasses.replace(cfg.stt, enabled=args.stt and not args.no_stt),
        )
    if args.no_vision:
        cfg = dataclasses.replace(
            cfg,
            vision=dataclasses.replace(cfg.vision, enabled=False),
        )
    if args.tts_provider or args.tts_voice:
        cfg = dataclasses.replace(
            cfg,
            tts=dataclasses.replace(
                cfg.tts,
                provider=args.tts_provider or cfg.tts.provider,
                voice=args.tts_voice if args.tts_voice is not None else cfg.tts.voice,
            ),
        )
    if args.chat:
        cfg = dataclasses.replace(
            cfg,
            chatbox=dataclasses.replace(cfg.chatbox, display_ms=0),
        )
    if args.local_tts:
        cfg = dataclasses.replace(
            cfg,
            tts=dataclasses.replace(
                cfg.tts,
                output_device=args.local_tts_device or "",
            ),
            audio_monitor=dataclasses.replace(
                cfg.audio_monitor,
                enabled=False,
            ),
        )

    def log(message: str) -> None:
        if not args.quiet:
            if not args.verbose_actions and message.startswith(
                (
                    "[attention]",
                    "[action] requested=",
                    "[action] view_path ",
                    "[action] 当前活动接近尾段",
                    "[action] 身体反馈触发",
                    "[action] 已连续复查",
                )
            ):
                return
            if args.chat and message.startswith(
                (
                    "OSC >",
                    "[action] 补全",
                    "[perception]",
                    "[turn]",
                    "[tts] provider",
                    "[tts] 合成",
                    "[tts] 完成",
                )
            ):
                return
            print(message, flush=True)

    if args.list_tts_voices:
        try:
            voices = list_sapi_voices()
        except TTSError as exc:
            log(str(exc))
            return 1
        if not voices:
            log("[tts] 没有可用 SAPI 音色")
            return 1
        for item in voices:
            log(
                f"{item.get('name', '')} | {item.get('culture', '')} "
                f"| {item.get('gender', '')}"
            )
        return 0

    if args.vision_test is not None:
        test_cfg = dataclasses.replace(
            cfg,
            vision=dataclasses.replace(cfg.vision, enabled=True),
        )
        vision = VisionPerception(test_cfg.vision, log)
        try:
            if args.vision_backend == "local":
                if args.vision_test:
                    result = vision.describe_image(
                        Path(args.vision_test),
                        args.vision_question,
                    )
                else:
                    result = vision.observe(
                        args.vision_question,
                        pid=args.vision_pid,
                    )
            else:
                if args.vision_test:
                    image_path = Path(args.vision_test)
                    try:
                        image = image_path.read_bytes()
                    except OSError as exc:
                        raise VisionError(
                            f"无法读取测试图片：{image_path}"
                        ) from exc
                else:
                    image = vision.capture_image(pid=args.vision_pid)
                test_llm = ChatClient(test_cfg.llm, log)
                messages: list[dict[str, object]] = [
                    {
                        "role": "system",
                        "content": (
                            "直接观察用户附带的 VRChat 截图并回答。"
                            "只报告图片中明确可见的事实，不猜测名字或身份。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": args.vision_question},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": (
                                        "data:image/jpeg;base64,"
                                        + base64.b64encode(image).decode("ascii")
                                    ),
                                    "detail": test_cfg.vision.detail,
                                },
                            },
                        ],
                    },
                ]

                async def direct_vision() -> str:
                    chunks: list[str] = []
                    async for chunk in test_llm.stream(
                        messages,
                        test_cfg.llm.vision_model,
                    ):
                        chunks.append(chunk)
                    await test_llm.aclose()
                    return "".join(chunks).strip()

                result = asyncio.run(direct_vision())
        except (VisionError, LLMError) as exc:
            log(f"[vision] 测试失败：{exc}")
            return 1
        print(result, flush=True)
        return 0

    if args.tts_test is not None:
        test_cfg = dataclasses.replace(
            cfg,
            tts=dataclasses.replace(cfg.tts, enabled=True),
        )
        output = TtsOutput(test_cfg.tts, log)
        if not output.start():
            return 1
        output.set_text_language(test_cfg.language.speech)
        output.enqueue(args.tts_test)
        ok = output.wait_idle(test_cfg.tts.wait_timeout_s)
        error = output.last_error
        output.close()
        if not ok:
            log("[tts] 测试超时")
            return 1
        if error:
            log(f"[tts] 测试失败：{error}")
            return 1
        return 0

    log_file = newest_log(cfg.perception.log_path, None if cfg.safety.dry_run else cfg.stt.process_profile)
    log(f"[config] 来源：{cfg.source or '内置默认值'}")
    avatar = cfg.avatar
    left = len(avatar.body_axes.get("left_fingers", ()))
    right = len(avatar.body_axes.get("right_fingers", ()))
    log(f"[config] Avatar：{Path(avatar.profile_file).name or '默认'} · 手指左 {left} 轴 / 右 {right} 轴"
        f" · 手臂标定{'已加载' if avatar.arm_model else '未加载'}"
        f" · 手指标定{'已加载' if avatar.finger_model else '未加载'}")
    if avatar.arm_model:
        log(f"[config] {avatar.arm_model.reach_summary}")
    log(
        f"[config] 日志目录：{cfg.perception.log_path}"
        f" → {log_file.name if log_file else '（没有找到 output_log_*.txt）'}"
    )
    log(
        f"[config] OSC：发送 {cfg.osc.host}:{cfg.osc.send_port}"
        f"{'（dry-run，不真发）' if cfg.safety.dry_run else ''}"
        f" · 听觉注意力：角色自主判断 · 角色名：{cfg.identity.name}"
    )
    log(
        f"[config] TTS：{'开启' if cfg.tts.enabled else '关闭'}"
        f" · provider={cfg.tts.provider} · voice={cfg.tts.voice or '系统默认'}"
    )
    log(
        f"[config] STT：{'开启' if cfg.stt.enabled else '关闭'}"
        f" · model={cfg.stt.model}"
        f" · language={cfg.stt.language or 'auto'}"
    )
    log(
        f"[config] 语言：显示={cfg.language.display}"
        f" · 语音={cfg.language.speech}"
        f" · 逐轮切换={'开启' if cfg.language.allow_runtime_switch else '关闭'}"
    )
    log(
        f"[config] 视觉：{'开启' if cfg.vision.enabled else '关闭'}"
        f" · mode={cfg.vision.mode}"
        + (
            f" · model={cfg.llm.vision_model}"
            f" · endpoint={cfg.llm.base_url}"
            if cfg.vision.mode.strip().lower() == "direct"
            else f" · local_model={cfg.vision.model}"
            f" · endpoint={cfg.vision.base_url}"
        )
    )
    log(
        "[config] 注意力：环境声音全部进入角色上下文"
    )
    tts_ready = True
    provider = cfg.tts.provider.strip().lower()
    if provider in {"openai-compatible", "openai_compatible"}:
        provider = "openai"
    if cfg.tts.enabled and provider in {"openai"}:
        if not cfg.tts.voice.strip():
            log("[config] 云端 TTS 缺少 voice，请填写服务商账号下的音色 ID")
            tts_ready = False
        _tts_key, tts_source = cfg.tts.key_and_source()
        if _tts_key is None:
            log(
                "[config] 云端 TTS 缺少密钥；请设置 "
                f"{cfg.tts.api_key_env or provider.upper() + '_API_KEY'}，"
                "或在 secret.toml 填写 tts_api_key"
            )
            tts_ready = False
        else:
            log(f"[config] 云端 TTS 密钥来源：{tts_source}")
    elif cfg.tts.enabled and provider == "gpt-sovits":
        if not cfg.tts.ref_audio.strip():
            log("[config] GPT-SoVITS 缺少 ref_audio")
            tts_ready = False
        elif not cfg.tts.ref_audio_path.is_file():
            log(f"[config] GPT-SoVITS 参考音频不存在：{cfg.tts.ref_audio_path}")
            tts_ready = False
        if not cfg.tts.ref_text.strip():
            log("[config] GPT-SoVITS 缺少 ref_text")
            tts_ready = False
    if args.probe:
        return 0 if log_file and tts_ready else 1
    if not cfg.safety.dry_run and cfg.stt.capture_mode in {"auto", "process"}:
        try:
            warning = verify_vrchat_osc_target(cfg.osc.host, cfg.osc.send_port, cfg.stt.process_profile, cfg.stt.process_name)
            if warning:
                log(f"[osc] {warning}")
        except ProcessAudioError as exc:
            log(f"[osc] {exc}")
            return 1
    if not args.demo:
        _key, source = cfg.llm.key_and_source()
        if _key is None:
            log(
                "[config] 警告：没找到密钥。把它填进 secret.toml（已加入 .gitignore，"
                f"不会上传），或设置环境变量 {cfg.llm.api_key_env}"
            )
            log("[config] 想先跑通链路：python -m aiplayer --demo --dry-run")
        else:
            log(f"[config] 密钥来源：{source}")

    llm = DemoLLM(logger=log) if args.demo else ChatClient(cfg.llm, log)
    body_llm = (
        ChatClient(cfg.llm, log)
        if not args.demo and _key is not None and cfg.attention.body_review_seconds > 0 else None
    )
    osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=cfg.safety.dry_run, logger=log)
    tts = TtsOutput(cfg.tts, log)
    tts.start()
    vision = VisionPerception(cfg.vision, log) if cfg.vision.enabled else None
    audio_monitor = ProcessPlaybackMonitor(
        cfg.audio_monitor,
        cfg.stt.process_helper_path,
        process_name=cfg.stt.process_name,
        logger=log,
    )
    audio_monitor.start()

    def show_reply(text: str) -> None:
        print(f"{cfg.identity.name}：{text}", flush=True)

    player = Player(
        cfg,
        osc,
        llm,
        tts=tts,
        vision=vision,
        body_llm=body_llm,
        game_session=not cfg.safety.dry_run or args.game_events or cfg.stt.enabled
        or (tts is not None and not args.local_tts),
        on_speech=show_reply if args.chat else None,
        logger=log,
    )

    async def _run() -> None:
        for text in args.say:
            player.feed(text)
        if not args.chat:
            await player.run(
                exit_after_turns=args.exit_after_turns,
                exit_after_seconds=args.exit_after_seconds,
            )
            return

        print(
            f"{cfg.identity.name} 已就绪。直接输入开始聊天，/quit 退出。",
            flush=True,
        )
        turn_task = asyncio.create_task(
            player.run(
                exit_after_turns=args.exit_after_turns,
                exit_after_seconds=args.exit_after_seconds,
                perception_enabled=args.game_events,
            ),
            name="console-turns",
        )
        input_task = asyncio.create_task(_chat_input(player, log), name="console-input")
        tasks = (turn_task, input_task)
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for task in tasks:
                if not task.cancelled():
                    task.result()

    try:
        with _record_windows_console_close(player):
            asyncio.run(_run())
    except KeyboardInterrupt:
        log("[runtime] 收到 Ctrl+C，退出")
    finally:
        audio_monitor.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
