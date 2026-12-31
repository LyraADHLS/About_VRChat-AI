"""End-to-end probe for process-loopback capture into SenseVoice."""

from __future__ import annotations

import argparse
import dataclasses
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aiplayer.config import load_config
from aiplayer.speech.stt import SttListener


PLAYER = r"""
import sys
import wave
import numpy as np
import soundcard as sc

device = sys.argv[1]
path = sys.argv[2]
speaker = next(x for x in sc.all_speakers() if device.casefold() in x.name.casefold())
with wave.open(path, "rb") as handle:
    channels = handle.getnchannels()
    rate = handle.getframerate()
    width = handle.getsampwidth()
    frames = handle.readframes(handle.getnframes())
if width != 2:
    raise RuntimeError("probe WAV must be 16-bit PCM")
audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
audio = audio.reshape(-1, channels)
while True:
    speaker.play(audio, samplerate=rate)
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", default="Voicemeeter AUX Input")
    parser.add_argument(
        "--wav",
        type=Path,
        default=None,
        help="defaults to the configured GPT-SoVITS reference WAV",
    )
    parser.add_argument("--seconds", type=float, default=20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base = load_config(args.config)
    probe_wav = args.wav or base.tts.ref_audio_path
    if not probe_wav.is_file():
        raise SystemExit(f"probe WAV not found: {probe_wav}")
    stt = dataclasses.replace(
        base.stt,
        capture_mode="process",
        process_name="python.exe",
        process_profile="1",
        language=base.stt.language,
        model=base.stt.model,
        vad_threshold=0.005,
        silence_ms=800,
        keep_audio=False,
    )
    cfg = dataclasses.replace(base, stt=stt)

    player = subprocess.Popen(
        [sys.executable, "-c", PLAYER, args.device, str(probe_wav), "--profile=1"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    heard: list[tuple[str, str]] = []
    event = threading.Event()

    def on_text(text, language, speaker) -> None:
        heard.append((text, language))
        label = speaker.name if speaker else cfg.stt.speaker_label
        print(f"[{label} · {language or 'auto'}] {text}", flush=True)
        event.set()

    listener = SttListener(
        cfg.stt,
        output_dir=cfg.tts.output_path / "stt",
        logger=lambda message: print(message, flush=True),
    )
    try:
        time.sleep(0.5)
        if not listener.start(on_text):
            print("STT did not start")
            return 1
        event.wait(max(3.0, args.seconds))
        return 0 if heard else 1
    finally:
        listener.stop()
        player.terminate()
        try:
            player.wait(timeout=3)
        except subprocess.TimeoutExpired:
            player.kill()
        if player.stderr is not None:
            error = player.stderr.read().decode("utf-8", "replace").strip()
            if error:
                print("player stderr:", error)


if __name__ == "__main__":
    raise SystemExit(main())
