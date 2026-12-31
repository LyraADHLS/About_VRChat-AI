"""Capture VRChat playback and print local SenseVoice transcripts."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from aiplayer.config import load_config  # noqa: E402
from aiplayer.speech.stt import SttListener  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="VRChat 语音识别探针")
    parser.add_argument("--config", default=None)
    parser.add_argument("--seconds", type=float, default=60)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cfg = load_config(args.config)

    def on_text(text, language, speaker) -> None:
        label = speaker.name if speaker else cfg.stt.speaker_label
        print(f"[{label} · {language or 'auto'}] {text}", flush=True)

    listener = SttListener(
        cfg.stt,
        output_dir=cfg.tts.output_path / "stt",
        logger=lambda message: print(message, flush=True),
    )
    if not listener.start(on_text):
        print("STT 未启用")
        return 1
    try:
        time.sleep(max(1.0, args.seconds))
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
