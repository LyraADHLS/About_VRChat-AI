"""端到端冒烟测试：不需要 VRChat、不需要 API key、不需要联网。

做法：造一个假的 output_log（进世界 + 有人进房 + 有人喊她），
让程序以 --demo --dry-run 跑一个回合，然后检查送出去的 OSC 序列，
并打印这一回合的延迟报告。

    python tests/smoke.py
"""

from __future__ import annotations

import subprocess
import sys
import shutil
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FAKE_LOG = [
    "2026.10.16 21:00:00 Log        -  [Behaviour] Entering world "
    "wrld_ab12cd34-1111-2222-3333-444455556666",
    "2026.10.16 21:00:01 Log        -  [Behaviour] OnPlayerJoined Kai",
    "2026.10.16 21:00:05 Log        -  [Chat] Kai: AI 你在吗？",
]


def build_scenario(work: Path) -> Path:
    log_dir = work / "gamelog"
    log_dir.mkdir()
    (log_dir / "output_log_2026-10-16.txt").write_text(
        "\n".join(FAKE_LOG) + "\n", encoding="utf-8"
    )
    config = work / "config.toml"
    config.write_text(
        textwrap.dedent(
            f"""
            [identity]
            name = "AI"

            [perception]
            log_dir = "{log_dir.as_posix()}"
            poll_ms = 20
            start_at_end = false

            [osc]
            host = "127.0.0.1"
            send_port = 19000
            recv_port = 19001
            listen = false

            [chatbox]
            display_ms = 200
            flush_min_chars = 6
            flush_min_interval_ms = 100

            [tts]
            enabled = false

            [memory]
            enabled = false

            [latency]
            merge_window_ms = 150
            latency_log = "{(work / 'latency.jsonl').as_posix()}"

            [avatar]
            thinking_param = "Thinking"
            emotion_params = {{ neutral = "EmoNeutral", thinking = "EmoThinking" }}
            gesture_params = {{ wave = "GestureWave" }}

            [safety]
            dry_run = true
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )
    return config


def main() -> int:
    work = ROOT / ".smoke"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        config = build_scenario(work)
        command = [
            sys.executable,
            "-m",
            "aiplayer",
            "--config",
            str(config),
            "--demo",
            "--no-vision",
            "--exit-after-turns",
            "1",
        ]
        proc = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
        )
        out = proc.stdout or ""
    finally:
        shutil.rmtree(work, ignore_errors=True)

    typing_on = out.find("OSC > /chatbox/typing True")
    first_bubble = out.find("OSC > /chatbox/input")
    checks = [
        ("进程正常退出", proc.returncode == 0),
        ("从日志里听到了那句话", "[heard] Kai: AI 你在吗？" in out),
        ("头顶出现了正在输入", typing_on >= 0),
        ("正在输入出现在第一句气泡之前", 0 <= typing_on < first_bubble),
        ("气泡里说出来了", first_bubble >= 0),
        ("情绪参数发出去了", "/avatar/parameters/EmoThinking" in out),
        ("AI 请求了思考参数", "/avatar/parameters/Thinking True" in out),
        ("最后关掉了正在输入", "OSC > /chatbox/typing False" in out),
        ("有延迟报告", "首字可见" in out),
    ]

    print("=" * 62)
    print("冒烟测试：假日志 -> 感知 -> 假大脑 -> OSC")
    print("=" * 62)
    failed = 0
    for name, ok in checks:
        print(f"[{'OK  ' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    print("-" * 62)
    for line in out.splitlines():
        if line.startswith(("[turn]", "[runtime]", "[heard]")):
            print(line)
    print("=" * 62)
    if failed:
        print(f"{failed} 项不通过，完整输出：")
        print(out)
        if proc.stderr:
            print("--- stderr ---")
            print(proc.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
