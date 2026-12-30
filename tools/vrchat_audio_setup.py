"""Launch separate desktop clients with their own microphone selections."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aiplayer.config import load_config

_PREFS = r"Software\VRChat\VRChat"
_DESKTOP_MIC = "VRC_INPUT_MIC_DEVICE_NAME_Desktop_h"
_PROFILE = re.compile(r"\bArg: --profile=(\d+)\b")
_MIC = re.compile(r"\bStart Microphone: (.+)$")


def microphones(path: Path) -> tuple[str, str]:
    profile = mic = ""
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if not profile and (match := _PROFILE.search(line)):
                profile = match[1]
            if match := _MIC.search(line):
                mic = match[1].strip()
    return profile, mic


def wait_for_mic(log_dir: Path, previous: set[Path], profile: str, device: str) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        for log in sorted(set(log_dir.glob("output_log_*.txt")) - previous, reverse=True):
            logged_profile, mic = microphones(log)
            if logged_profile != profile or not mic:
                continue
            if mic.casefold() != device.casefold():
                raise RuntimeError(f"profile={profile} 打开了 {mic}，预期为 {device}")
            print(f"[audio] profile={profile} 麦克风已确认：{mic}", flush=True)
            return
        time.sleep(.5)
    raise RuntimeError(f"profile={profile} 未确认麦克风。检查客户端是否停在登录或加载界面。")


def launch_clients(executable: Path, log_dir: Path, roles: list[tuple[str, str, int, int]]) -> None:
    import psutil
    import winreg

    if executable.name.casefold() == "vrchat.exe":
        executable = executable.with_name("launch.exe")
    if not executable.is_file() or executable.name.casefold() != "launch.exe":
        raise RuntimeError("请选择已安装 VRChat 的 launch.exe")
    if any((p.info.get("name") or "").casefold() == "vrchat.exe" for p in psutil.process_iter(["name"])):
        raise RuntimeError("已有 VRChat 客户端在运行。关闭后再用双开入口，运行中的麦克风由各客户端控制。")
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _PREFS, 0, winreg.KEY_QUERY_VALUE | winreg.KEY_SET_VALUE) as key:
        matches = [winreg.EnumValue(key, index) for index in range(winreg.QueryInfoKey(key)[1])]
        settings = [(name, value, kind) for name, value, kind in matches if name.startswith(_DESKTOP_MIC)]
        if len(settings) != 1 or settings[0][2] != winreg.REG_BINARY:
            raise RuntimeError("没找到 VRChat 已保存的桌面麦克风设置。请先在游戏里选择一次麦克风。")
        name, previous_value, kind = settings[0]
        staged = previous_value
        try:
            for profile, device, receive, send in roles:
                previous_logs = set(log_dir.glob("output_log_*.txt"))
                staged = device.encode("utf-8") + b"\x00"
                winreg.SetValueEx(key, name, 0, kind, staged)
                subprocess.Popen([
                    str(executable), "--no-vr", "--skip-registry-install", f"--profile={profile}",
                    f"--osc={receive}:127.0.0.1:{send}",
                ], cwd=executable.parent)
                wait_for_mic(log_dir, previous_logs, profile, device)
        except (OSError, RuntimeError, KeyboardInterrupt):
            if winreg.QueryValueEx(key, name)[0] == staged:
                winreg.SetValueEx(key, name, 0, kind, previous_value)
            raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--player-mic", help="Use this physical device instead of the Windows default microphone")
    args = parser.parse_args()
    try:
        import soundcard

        cfg = load_config()
        if cfg.stt.process_profile == cfg.audio_monitor.process_profile:
            raise RuntimeError("AI 和玩家需要两个不同的 VRChat profile")
        if not cfg.tts.output_device.casefold().startswith("voicemeeter input"):
            raise RuntimeError("双开入口按 Voicemeeter Input → B1 路由。请先检查语音输出配置。")
        microphones = soundcard.all_microphones(include_loopback=False)
        ai = next((item for item in microphones if "voicemeeter out b1" in item.name.casefold()), None)
        player = (next((item for item in microphones if args.player_mic.casefold() in item.name.casefold()), None)
                  if args.player_mic else soundcard.default_microphone())
        if ai is None or player is None or any(label in player.name.casefold() for label in ("voicemeeter", "vb-audio")):
            raise RuntimeError("需要有效的 Voicemeeter B1 和实体麦克风。")
        spare_port = max(cfg.osc.send_port, cfg.osc.recv_port) + 1
        if spare_port >= 65535:
            raise RuntimeError("OSC 需要两组不同的本机端口")
        launch_clients(args.executable.resolve(), cfg.perception.log_path, [
            (cfg.stt.process_profile, ai.name, cfg.osc.send_port, cfg.osc.recv_port),
            (cfg.audio_monitor.process_profile, player.name, spare_port, spare_port + 1),
        ])
    except (ImportError, OSError, RuntimeError) as exc:
        print(f"[audio] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
