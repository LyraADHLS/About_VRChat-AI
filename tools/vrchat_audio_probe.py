"""Verify separate process audio streams for the player and AI clients."""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aiplayer.config import load_config
from aiplayer.perception.process_audio import (
    ProcessAudioError,
    ProcessLoopbackSource,
    find_vrchat_pid,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--player-pid", type=int, default=None)
    parser.add_argument("--ai-pid", type=int, default=None)
    parser.add_argument("--player-sample-rate", type=int, default=44100)
    parser.add_argument("--ai-sample-rate", type=int, default=16000)
    # Keep existing diagnostic scripts working with the original option names.
    parser.add_argument("--lyra-pid", dest="player_pid", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--lyra-sample-rate", dest="player_sample_rate", type=int, help=argparse.SUPPRESS)
    return parser.parse_args()


def monitor(
    label: str,
    pid: int,
    sample_rate: int,
    helper: Path,
    seconds: float,
    result: dict[str, tuple[float, float]],
) -> None:
    source = ProcessLoopbackSource(helper, pid, sample_rate=sample_rate)
    try:
        source.start()
        print(
            f"[{label}] 开始监听 pid={pid} rate={sample_rate}",
            flush=True,
        )
        started = time.monotonic()
        next_report = started + 1.0
        chunks: list[np.ndarray] = []
        best_rms = 0.0
        best_peak = 0.0
        for packet in source.packets():
            audio = np.frombuffer(packet, dtype="<i2").astype(np.float32)
            audio /= 32768.0
            chunks.append(audio)
            now = time.monotonic()
            if now < next_report:
                if now - started >= seconds:
                    break
                continue

            block = np.concatenate(chunks) if chunks else np.empty(0)
            rms = float(np.sqrt(np.mean(block * block))) if block.size else 0.0
            peak = float(np.max(np.abs(block))) if block.size else 0.0
            best_rms = max(best_rms, rms)
            best_peak = max(best_peak, peak)
            print(
                f"[{label}] t={now - started:4.1f}s "
                f"rms={rms:.5f} peak={peak:.5f}",
                flush=True,
            )
            chunks = []
            next_report += 1.0
            if now - started >= seconds:
                break
        result[label] = (best_rms, best_peak)
    except (OSError, ProcessAudioError) as exc:
        print(f"[{label}] 捕获失败：{exc}", flush=True)
        result[label] = (-1.0, -1.0)
    finally:
        source.close()


def main() -> int:
    args = parse_args()
    cfg = load_config()
    helper = cfg.stt.process_helper_path
    try:
        player_pid = args.player_pid or find_vrchat_pid(
            cfg.audio_monitor.process_profile,
            cfg.stt.process_name,
        )
        ai_pid = args.ai_pid or find_vrchat_pid(
            cfg.stt.process_profile,
            cfg.stt.process_name,
        )
    except ProcessAudioError as exc:
        print(f"无法找到 VRChat 进程：{exc}", flush=True)
        return 1

    print(f"Player pid={player_pid}  AI pid={ai_pid}", flush=True)
    result: dict[str, tuple[float, float]] = {}
    threads = [
        threading.Thread(
            target=monitor,
            args=(
                "Player",
                player_pid,
                args.player_sample_rate,
                helper,
                args.seconds,
                result,
            ),
            daemon=True,
        ),
        threading.Thread(
            target=monitor,
            args=(
                "AI",
                ai_pid,
                args.ai_sample_rate,
                helper,
                args.seconds,
                result,
            ),
            daemon=True,
        ),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=max(2.0, args.seconds + 8.0))

    print("结果：", flush=True)
    for label in ("Player", "AI"):
        rms, peak = result.get(label, (-1.0, -1.0))
        print(f"{label}: best_rms={rms:.5f} best_peak={peak:.5f}", flush=True)
    return 0 if all(result.get(label, (-1.0, 0.0))[1] > 0.001 for label in ("Player", "AI")) else 2


if __name__ == "__main__":
    raise SystemExit(main())
