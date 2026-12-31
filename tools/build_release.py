"""Build a local Windows dual-client preview. No Git writes or network publishing."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tomllib
import warnings
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "tools/ProcessAudioCapture"
OUTPUT = ROOT / "release"
HELPER = "process-audio-capture.exe"


def package_files() -> dict[str, Path]:
    # Never recurse into a user's local folders, even for the release preview.
    names = {
        "LICENSE", "config.toml", "secret.example.toml", "README.md", "README.en.md", "settings/core.toml",
        "tools/tts_infer_cpu_v2.yaml", "presets/Voicemeeter-Banana-Dual.xml",
        "settings/README.md", "memory/README.md", "tests/smoke.py", "tools/multipart_download.py",
        "AI.bat", "AI-EN.bat", "VRChat.bat", "VRChat-EN.bat", "Setup_STT.bat", "Setup_Vision.bat",
        "GPTSoVITS.bat", "GPTSoVITSAPI.bat", "Vision.bat",
        "requirements-stt.txt", "requirements-tts.txt", "requirements-edge.txt",
        "requirements-vision.txt", "tools/setup_sensevoice.py", "tools/vrchat_audio_setup.py",
        "aiplayer/motion_request.py", "aiplayer/turning.py", "aiplayer/arm_kinematics.py", "aiplayer/finger_kinematics.py",
        "aiplayer/photos.py", "aiplayer/scene_match.py", "aiplayer/action_plan.py", "aiplayer/trajectory.py",
        "aiplayer/pose_presets.py", "aiplayer/locomotion.py", "aiplayer/body_feedback.py",
        "aiplayer/voice_activity.py", "aiplayer/conversation.py", "aiplayer/reply.py", "aiplayer/playback.py",
        "aiplayer/brain/dialogue.py", "aiplayer/brain/motion.py", "aiplayer/brain/memory.py",
        "aiplayer/brain/memory_edit.py", "aiplayer/brain/reflection.py",
        "tools/calibrate_arms.py", "tools/MeasureArms.cs", "tools/MeasureFingers.cs", "tools/ArmHandoff.cs",
        "tools/ObserverMotion.cs", "tools/StanceHandoff.cs",
    }
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    for name in tracked:
        path = Path(name)
        if not name or name == "docs/releasing.md" or path.is_absolute() or ".." in path.parts:
            continue
        if path.parts[0] in {"aiplayer", "plugins", "avatar_profiles", "docs"} and path.suffix in {".md", ".py", ".toml"}:
            names.add(name)
        if path.parent == Path("tools") and name.endswith(("_probe.py", "memory_admin.py")):
            names.add(name)
    files = {name: ROOT / name for name in sorted(names)}
    for name, path in files.items():
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Missing or linked release file: {name}")
    untracked = sorted(names.difference(tracked))
    if untracked:
        warnings.warn("Preview includes files missing from Git: " + ", ".join(untracked), stacklevel=2)
    for name, path in files.items():
        if name.endswith(".bat"):
            for reference in re.findall(r"tools[\\/][\w-]+\.py", path.read_text(encoding="utf-8")):
                if Path(reference).as_posix() not in files:
                    raise ValueError(f"{name} requires {reference}")
    config = tomllib.loads(files["config.toml"].read_text(encoding="utf-8"))
    tts = config["tts"]
    if tts["provider"] != "sapi" or tts["ref_audio"] or tts["ref_text"]:
        raise ValueError("Restore the public system voice configuration first")
    if tomllib.loads(files["secret.example.toml"].read_text(encoding="utf-8")) != {"Your_key": ""}:
        raise ValueError("The example key must be empty")
    return files


def add_voice(files: dict[str, Path], voice: str, language: str) -> str:
    """Only include the selected reference pair. Never import config.local.toml."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", voice):
        raise ValueError("Expected a single voice profile name")
    folder = f"voice_profiles/{voice}"
    for suffix in ("wav", "txt"):
        name = f"{folder}/reference.{suffix}"
        path = ROOT / name
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Missing or linked voice file: {name}")
        files[name] = path
    transcript = files[f"{folder}/reference.txt"].read_text(encoding="utf-8-sig").strip()
    if not transcript:
        raise ValueError("Empty reference transcript")
    updates = {
        "language": {"speech": language, "allow_runtime_switch": True},
        "tts": {"provider": "gpt-sovits", "voice": voice, "text_lang": language,
                "prompt_lang": language, "ref_audio": f"{folder}/reference.wav", "ref_text": transcript},
    }
    lines = files["config.toml"].read_text(encoding="utf-8").splitlines()
    section = ""
    for i, line in enumerate(lines):
        if line.startswith("["):
            section = line.strip("[] ")
        key = line.partition("=")[0].strip()
        if key in updates.get(section, {}):
            lines[i] = f"{key} = {json.dumps(updates[section][key], ensure_ascii=False)}"
    result = "\n".join(lines) + "\n"
    data = tomllib.loads(result)
    if any(data[s][k] != v for s, fields in updates.items() for k, v in fields.items()):
        raise ValueError("Incomplete voice configuration")
    return result


def build_helper(files: dict[str, Path]) -> None:
    build = OUTPUT / "build-win-x64"
    subprocess.run([
        "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
        str(ROOT / "tools/build_process_audio.ps1"), "-OutputDirectory", str(build),
    ], check=True, cwd=ROOT)
    exe = build / HELPER
    probe = subprocess.run([exe], capture_output=True, timeout=15)
    if probe.returncode != 2 or b"--pid" not in probe.stderr:
        raise RuntimeError("Audio helper did not respond to the offline startup check")
    files[f"tools/ProcessAudioCapture/publish/{HELPER}"] = exe
    deps = PROJECT / "bin/Release/net10.0-windows/win-x64/process-audio-capture.deps.json"
    libraries = json.loads(deps.read_bytes())["libraries"]
    runtime = "Microsoft.NETCore.App.Runtime.win-x64"
    version, = [item.split("/")[1] for item in libraries if item.startswith(f"runtimepack.{runtime}/")]
    for name in ("LICENSE.TXT", "THIRD-PARTY-NOTICES.TXT"):
        files[f"notices/dotnet/{name}"] = PROJECT / ".nuget" / runtime.lower() / version / name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="Local package label, for example preview.1")
    parser.add_argument("--voice", help="Include only this voice_profiles folder's reference pair")
    parser.add_argument("--language", choices=("zh", "ja", "en"), help="Language of the reference and speech")
    args = parser.parse_args()
    if bool(args.voice) != bool(args.language):
        parser.error("Specify --voice and --language together")
    version = args.version
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", version):
        parser.error("Use a simple version label")
    files = package_files()
    config = add_voice(files, args.voice, args.language) if args.voice else None
    variant = f"-{args.voice}" if args.voice else ""
    archive = OUTPUT / f"VRC-AI-{version}{variant}-windows-x64-dual.zip"
    if archive.exists():
        parser.error(f"{archive.name} already exists. Choose a new label.")
    build_helper(files)
    with ZipFile(archive, "x", ZIP_DEFLATED) as package:
        for name, path in files.items():
            if name == "config.toml" and config:
                package.writestr("VRC-AI/config.toml", config)
            else:
                package.write(path, "VRC-AI/" + name)
    with archive.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    print(f"{archive.name}  {len(files)} files  SHA256 {digest}")


if __name__ == "__main__":
    main()
