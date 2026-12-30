"""Smoke-test the native Windows per-process audio capture helper."""

from __future__ import annotations

import argparse
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HELPER = (
    ROOT
    / "tools"
    / "ProcessAudioCapture"
    / "publish"
    / "process-audio-capture.exe"
)

PLAYER = r"""
import sys
import numpy as np
import soundcard as sc

wanted = sys.argv[1]
speaker = (
    next(item for item in sc.all_speakers() if wanted.casefold() in item.name.casefold())
    if wanted
    else sc.default_speaker()
)
rate = 48000
seconds = 20
t = np.arange(rate * seconds, dtype=np.float32) / rate
tone = (0.08 * np.sin(2 * np.pi * 440 * t)).reshape(-1, 1)
speaker.play(tone, samplerate=rate)
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--helper", type=Path, default=DEFAULT_HELPER)
    parser.add_argument("--device", default="", help="tone playback device")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--seconds", type=float, default=4.0)
    return parser.parse_args()


def read_capture(path: Path) -> tuple[tuple[int, int, int, int, int] | None, np.ndarray]:
    data = path.read_bytes()
    if len(data) < 16 or data[:4] != b"PAC1":
        return None, np.empty(0, dtype=np.float32)
    rate, channels, bits, block_align, is_float = struct.unpack(
        "<IHHHH", data[4:16]
    )
    offset = 16
    chunks: list[bytes] = []
    while offset + 4 <= len(data):
        size = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        if size <= 0 or offset + size > len(data):
            break
        chunks.append(data[offset : offset + size])
        offset += size

    payload = b"".join(chunks)
    if is_float and bits == 32:
        samples = np.frombuffer(payload, dtype="<f4")
    elif not is_float and bits == 16:
        samples = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
    else:
        samples = np.empty(0, dtype=np.float32)
    if channels > 1 and samples.size:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return (rate, channels, bits, block_align, is_float), samples


def main() -> int:
    args = parse_args()
    helper = args.helper.resolve()
    if not helper.is_file():
        raise SystemExit(f"helper not found: {helper}")

    with tempfile.TemporaryDirectory(prefix="process-audio-probe-") as temp:
        work = Path(temp)
        capture_path = work / "capture.pac"
        player_stderr = work / "player.err"
        helper_stderr = work / "helper.err"

        with (
            capture_path.open("wb") as capture_file,
            player_stderr.open("wb") as player_error,
            helper_stderr.open("wb") as helper_error,
        ):
            player = subprocess.Popen(
                [sys.executable, "-c", PLAYER, args.device],
                stdout=subprocess.DEVNULL,
                stderr=player_error,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                time.sleep(0.5)
                helper_process = subprocess.Popen(
                    [
                        str(helper),
                        "--pid",
                        str(player.pid),
                        "--sample-rate",
                        str(args.sample_rate),
                    ],
                    stdout=capture_file,
                    stderr=helper_error,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                time.sleep(max(1.0, args.seconds))
            finally:
                if "helper_process" in locals() and helper_process.poll() is None:
                    helper_process.terminate()
                    try:
                        helper_process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        helper_process.kill()
                if player.poll() is None:
                    player.terminate()
                    try:
                        player.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        player.kill()

        header, samples = read_capture(capture_path)
        helper_log = helper_stderr.read_text(encoding="utf-8", errors="replace")
        player_log = player_stderr.read_text(encoding="utf-8", errors="replace")
        rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        print(f"helper={helper}")
        print(f"device={args.device or sc_default_description()}")
        print(f"header={header}")
        print(f"samples={samples.size} rms={rms:.6f} peak={peak:.6f}")
        if helper_log:
            print("--- helper stderr ---")
            print(helper_log.strip())
        if player_log:
            print("--- player stderr ---")
            print(player_log.strip())
        return 0 if header is not None and rms > 0.0001 else 1


def sc_default_description() -> str:
    import soundcard as sc

    return sc.default_speaker().name


if __name__ == "__main__":
    raise SystemExit(main())
