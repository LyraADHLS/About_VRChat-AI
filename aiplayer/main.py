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

from .brain import ChatClient, DemoLLM, LLMError
from .config import Language, load_config
from .osc import VRChatOSC
from .perception.audio_monitor import ProcessPlaybackMonitor
from .perception.logtail import newest_log
from .perception.process_audio import ProcessAudioError, verify_vrchat_osc_target
from .perception.vision import VisionPerception, VisionError
from .runtime import Player
from .speech.tts import TTSError, TtsOutput, list_sapi_voices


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
    ui = player.cfg.language.ui
    while True:
        print(ui("你：", "You> "), end="", flush=True)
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
    # The English shortcuts set a process-local default. Explicit flags still win.
    default = "en" if os.environ.get("VRC_AI_LANG") == "en" else None
    preview = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    preview.add_argument("--display-lang", default=default)
    display, _ = preview.parse_known_args(argv)
    ui = Language(display=display.display_lang or "zh").ui
    parser = argparse.ArgumentParser(prog="aiplayer", description=ui("VRChat AI 玩家骨架", "VRChat AI player"))
    parser.add_argument("--config", default=None, help=ui("配置文件路径，默认先找 config.local.toml，再找 config.toml", "Config path. Defaults to config.local.toml, then config.toml."))
    parser.add_argument("--avatar-profile", help=ui("本次启动使用的 Avatar 配置，相对路径以配置文件目录为准", "Avatar profile relative to the config file."))
    parser.add_argument("--demo", action="store_true", help=ui("模拟对话，不读取或写入长期记忆，不调用反思模型", "Use scripted replies and disable long-term memory."))
    parser.add_argument("--dry-run", action="store_true", help=ui("只打印 OSC，不真的发给 VRChat", "Log OSC messages without sending them."))
    parser.add_argument("--say", action="append", default=[], help=ui("启动后注入一句输入，可重复", "Queue a message at startup. May be repeated."))
    parser.add_argument("--exit-after-turns", type=int, default=None, help=ui("跑完 N 个回合就退出", "Exit after N turns."))
    parser.add_argument("--exit-after-seconds", type=float, default=None, help=ui("跑 N 秒就退出", "Exit after N seconds."))
    parser.add_argument("--probe", action="store_true", help=ui("只检查配置和日志路径，不启动", "Check settings and the client log path, then exit."))
    parser.add_argument("--tts-test", metavar="TEXT", help=ui("只合成并播放一句测试语音", "Synthesize one test line and exit."))
    parser.add_argument("--list-tts-voices", action="store_true", help=ui("列出系统 SAPI 音色", "List installed Windows SAPI voices."))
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
        help=ui("本次运行临时覆盖 TTS provider", "Override the speech provider for this run."),
    )
    parser.add_argument("--tts-voice", metavar="VOICE", help=ui("本次运行临时覆盖 TTS 音色", "Override the voice for this run."))
    parser.add_argument(
        "--display-lang",
        default=default,
        choices=("zh", "ja", "en"),
        help=ui("本次运行临时覆盖聊天气泡语言", "Set chatbox language and console language for this run."),
    )
    parser.add_argument(
        "--speech-lang",
        default=default,
        choices=("zh", "ja", "en"),
        help=ui("本次运行临时覆盖语音语言", "Set spoken language for this run."),
    )
    parser.add_argument("--chat", action="store_true", help=ui("在控制台持续输入文字并对话", "Chat from the terminal."))
    parser.add_argument("--game-events", action="store_true", help=ui("控制台聊天时也接收所选 VRChat 客户端的现场事件", "Also read game events during terminal chat."))
    parser.add_argument("--no-tts", action="store_true", help=ui("本次运行关闭语音输出", "Disable speech output."))
    parser.add_argument("--stt", action="store_true", help=ui("强制开启 VRChat 语音输入", "Enable VRChat speech recognition."))
    parser.add_argument("--no-stt", action="store_true", help=ui("本次运行关闭语音输入", "Disable speech recognition."))
    parser.add_argument("--no-vision", action="store_true", help=ui("本次运行关闭按需视觉", "Disable on-demand vision."))
    parser.add_argument(
        "--vision-test",
        nargs="?",
        const="",
        metavar="IMAGE",
        help=ui("测试本地视觉模型；可指定图片，留空则捕获 VRChat 窗口", "Test vision on a file or capture the VRChat window."),
    )
    parser.add_argument(
        "--vision-question",
        default=None,
        help=ui("配合 --vision-test 的视觉问题", "Question to use with --vision-test."),
    )
    parser.add_argument(
        "--vision-backend",
        choices=("deepseek", "local"),
        default="deepseek",
        help=ui("--vision-test 使用主模型视觉或本地 Qwen", "Vision backend for --vision-test."),
    )
    parser.add_argument(
        "--vision-pid",
        type=int,
        default=None,
        help=ui("测试窗口捕获时指定 Windows PID", "Windows process ID for capture tests."),
    )
    parser.add_argument("--quiet", action="store_true", help=ui("少打日志", "Reduce console output."))
    parser.add_argument("--verbose-actions", action="store_true", help=ui("显示身体动作和空闲判断的详细日志", "Show motion and idle decisions."))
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
    ui = cfg.language.ui
    if args.vision_question is None:
        args.vision_question = ui("请描述画面里的人物、动作和明显物体。", "Describe visible people, actions and objects in the scene.")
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
                    "[tts] Synthesizing ",
                    "[tts] Finished in ",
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
            log(ui("[tts] 没有可用 SAPI 音色", "[tts] No SAPI voices installed."))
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
                            ui("无法读取测试图片：", "Cannot open test image: ") + str(image_path)
                        ) from exc
                else:
                    image = vision.capture_image(pid=args.vision_pid)
                test_llm = ChatClient(test_cfg.llm, log)
                messages: list[dict[str, object]] = [
                    {
                        "role": "system",
                        "content": (
                            ui("直接观察用户附带的 VRChat 截图并回答。", "Answer in English based on the VRChat screenshot. ")
                            + ui("只报告图片中明确可见的事实，不猜测名字或身份。", "Only report visible facts. Do not infer names or identities.")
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
            log(ui("[vision] 测试失败：", "[vision] Test failed: ") + str(exc))
            return 1
        print(result, flush=True)
        return 0

    if args.tts_test is not None:
        test_cfg = dataclasses.replace(
            cfg,
            tts=dataclasses.replace(cfg.tts, enabled=True),
        )
        output = TtsOutput(test_cfg.tts, log, language=test_cfg.language)
        if not output.start():
            return 1
        output.set_text_language(test_cfg.language.speech)
        output.enqueue(args.tts_test)
        ok = output.wait_idle(test_cfg.tts.wait_timeout_s)
        error = output.last_error
        output.close()
        if not ok:
            log(ui("[tts] 测试超时", "[tts] Test timed out."))
            return 1
        if error:
            log(ui("[tts] 测试失败：", "[tts] Test failed: ") + str(error))
            return 1
        return 0

    log_file = newest_log(cfg.perception.log_path, None if cfg.safety.dry_run else cfg.stt.process_profile)

    def setting(label: str, value: object) -> None:
        log(f"[config] {label}{ui('：', ': ')}{value}")

    def state(enabled: bool) -> str:
        return ui("开启", "on") if enabled else ui("关闭", "off")

    def calibration(model: object) -> str:
        return ui("已加载", "loaded") if model else ui("未加载", "missing")

    setting(ui("来源", "Config"), cfg.source or ui("内置默认值", "built-in defaults"))
    avatar = cfg.avatar
    left = len(avatar.body_axes.get("left_fingers", ()))
    right = len(avatar.body_axes.get("right_fingers", ()))
    setting("Avatar", (Path(avatar.profile_file).name or ui("默认", "default"))
            + ui(f" · 手指左 {left} 轴 / 右 {right} 轴", f" · finger axes L {left} / R {right}")
            + ui(" · 手臂标定", " · arm calibration ") + calibration(avatar.arm_model)
            + ui(" · 手指标定", " · finger calibration ") + calibration(avatar.finger_model))
    if avatar.arm_model:
        log(f"[config] {avatar.arm_model.reach_summary}")
    setting(ui("日志目录", "Game logs"), f"{cfg.perception.log_path} → "
            + (log_file.name if log_file else ui("（没有找到 output_log_*.txt）", "no output_log_*.txt found")))
    setting("OSC", ui("发送 ", "target ") + f"{cfg.osc.host}:{cfg.osc.send_port}"
            + (ui("（dry-run，不真发）", " (dry run)") if cfg.safety.dry_run else "")
            + ui(" · 听觉注意力：角色自主判断 · 角色名：", " · Character: ") + cfg.identity.name)
    setting("TTS", state(cfg.tts.enabled) + f" · provider={cfg.tts.provider} · voice="
            + (cfg.tts.voice or ui("自动", "automatic")))
    setting("STT", state(cfg.stt.enabled) + f" · model={cfg.stt.model} · language={cfg.stt.language or 'auto'}")
    setting(ui("语言", "Language"), ui("显示=", "display=") + cfg.language.display
            + ui(" · 语音=", " · speech=") + cfg.language.speech
            + ui(" · 逐轮切换=", " · switching=") + state(cfg.language.allow_runtime_switch))
    direct = cfg.vision.mode.strip().lower() == "direct"
    model = cfg.llm.vision_model if direct else cfg.vision.model
    endpoint = cfg.llm.base_url if direct else cfg.vision.base_url
    setting(ui("视觉", "Vision"), state(cfg.vision.enabled)
            + f" · mode={cfg.vision.mode} · model={model} · endpoint={endpoint}")
    setting(ui("注意力", "Attention"), ui("环境声音全部进入角色上下文", "The AI decides when to respond to room audio."))
    tts_ready = True
    provider = cfg.tts.provider.strip().lower()
    if provider in {"openai-compatible", "openai_compatible"}:
        provider = "openai"
    if cfg.tts.enabled and provider in {"openai"}:
        if not cfg.tts.voice.strip():
            log(ui("[config] 云端 TTS 缺少 voice，请填写服务商账号下的音色 ID", "[config] Set voice to your speech provider’s voice ID."))
            tts_ready = False
        _tts_key, tts_source = cfg.tts.key_and_source()
        if _tts_key is None:
            log(ui("[config] 云端 TTS 缺少密钥，请在 secret.toml 填写 tts_api_key 或设置 ",
                   "[config] Missing TTS key. Set tts_api_key in secret.toml or set ")
                + (cfg.tts.api_key_env or provider.upper() + "_API_KEY"))
            tts_ready = False
        else:
            setting(ui("云端 TTS 密钥来源", "TTS key source"), tts_source)
    elif cfg.tts.enabled and provider == "gpt-sovits":
        if not cfg.tts.ref_audio.strip():
            log(ui("[config] GPT-SoVITS 缺少 ref_audio", "[config] GPT-SoVITS requires ref_audio."))
            tts_ready = False
        elif not cfg.tts.ref_audio_path.is_file():
            setting(ui("GPT-SoVITS 参考音频不存在", "GPT-SoVITS reference file missing"), cfg.tts.ref_audio_path)
            tts_ready = False
        if not cfg.tts.ref_text.strip():
            log(ui("[config] GPT-SoVITS 缺少 ref_text", "[config] GPT-SoVITS requires ref_text."))
            tts_ready = False
    if args.probe:
        return 0 if log_file and tts_ready else 1
    if not cfg.safety.dry_run and cfg.stt.capture_mode in {"auto", "process"}:
        try:
            warning = verify_vrchat_osc_target(cfg.osc.host, cfg.osc.send_port, cfg.stt.process_profile,
                                               cfg.stt.process_name, language=cfg.language)
            if warning:
                log(f"[osc] {warning}")
        except ProcessAudioError as exc:
            log(f"[osc] {exc}")
            return 1
    if not args.demo:
        _key, source = cfg.llm.key_and_source()
        if _key is None:
            log(ui("[config] 警告：没找到密钥。请填写 secret.toml 或设置环境变量 ",
                   "[config] Missing API key. Set Your_key in secret.toml or set the environment variable ")
                + cfg.llm.api_key_env)
            log(ui("[config] 想先跑通链路：", "[config] Try ") + "python -m aiplayer --demo --dry-run --local-tts --no-tts")
        else:
            setting(ui("密钥来源", "Key source"), source)

    llm = DemoLLM(logger=log, language=cfg.language.display) if args.demo else ChatClient(cfg.llm, log)
    body_llm = (
        ChatClient(cfg.llm, log)
        if not args.demo and _key is not None and cfg.attention.body_review_seconds > 0 else None
    )
    osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=cfg.safety.dry_run, logger=log)
    tts = TtsOutput(cfg.tts, log, language=cfg.language)
    tts.start()
    vision = VisionPerception(cfg.vision, log) if cfg.vision.enabled else None
    audio_monitor = ProcessPlaybackMonitor(
        cfg.audio_monitor,
        cfg.stt.process_helper_path,
        process_name=cfg.stt.process_name,
        logger=log,
        language=cfg.language,
    )
    audio_monitor.start()

    def show_reply(text: str) -> None:
        print(cfg.identity.name + ui("：", ": ") + text, flush=True)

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
            ui(f"{cfg.identity.name} 已就绪。直接输入开始聊天，/quit 退出。",
               f"{cfg.identity.name} is ready. Type a message or /quit to exit."),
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
        log(ui("[runtime] 收到 Ctrl+C，退出", "[runtime] Stopping after Ctrl+C"))
    finally:
        audio_monitor.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
