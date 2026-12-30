"""Download and extract the sherpa-onnx SenseVoice int8 model."""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    f"asr-models/{MODEL_NAME}.tar.bz2"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=ROOT / ".local" / "stt",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    models_dir = args.models_dir.resolve()
    model_dir = models_dir / MODEL_NAME
    model_file = model_dir / "model.int8.onnx"
    tokens_file = model_dir / "tokens.txt"
    if model_file.is_file() and tokens_file.is_file() and not args.force:
        print(f"SenseVoice model ready: {model_dir}")
        return 0

    models_dir.mkdir(parents=True, exist_ok=True)
    archive = models_dir / f"{MODEL_NAME}.tar.bz2"
    partial = archive.with_suffix(archive.suffix + ".part")
    print(f"Downloading SenseVoice int8 (~155 MiB): {MODEL_URL}")
    request = urllib.request.Request(
        MODEL_URL,
        headers={"User-Agent": "About-VRChat-AI setup"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        total = int(response.headers.get("Content-Length") or 0)
        received = 0
        with partial.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                output.write(chunk)
                received += len(chunk)
                if total:
                    print(
                        f"\r{received / 1024**2:7.1f} / "
                        f"{total / 1024**2:.1f} MiB "
                        f"{received * 100 / total:5.1f}%",
                        end="",
                        flush=True,
                    )
    print()
    partial.replace(archive)

    print(f"Extracting to: {models_dir}")
    with tarfile.open(archive, "r:bz2") as package:
        package.extractall(models_dir, filter="data")
    archive.unlink(missing_ok=True)

    if not model_file.is_file() or not tokens_file.is_file():
        print("SenseVoice setup failed: expected model files are missing")
        return 1
    print(f"SenseVoice model ready: {model_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
