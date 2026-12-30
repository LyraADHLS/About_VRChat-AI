from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tools import vrchat_audio_setup


@pytest.mark.parametrize("second_mic", ["Physical Mic", "Voicemeeter Out B1"])
def test_dual_launch_stages_separate_mics_and_checks_client_logs(tmp_path, second_mic):
    (tmp_path / "launch.exe").touch()
    key_name = vrchat_audio_setup._DESKTOP_MIC + "123"
    original = b"Original Mic\x00"
    current = original
    launches = []
    winreg = MagicMock(REG_BINARY=3, KEY_QUERY_VALUE=1, KEY_SET_VALUE=2)
    winreg.QueryInfoKey.return_value = (0, 1, 0)
    winreg.EnumValue.return_value = (key_name, original, winreg.REG_BINARY)
    winreg.QueryValueEx.side_effect = lambda *_: (current, winreg.REG_BINARY)

    def write_value(_key, name, _reserved, _kind, value):
        nonlocal current
        assert name == key_name
        current = value

    def start_client(argv, cwd):
        profile = argv[3].split("=", 1)[1]
        launches.append((Path(argv[0]), cwd, argv[4], current))
        logged_mic = current.rstrip(b"\x00").decode() if profile == "0" else second_mic
        (tmp_path / f"output_log_{profile}.txt").write_text(
            f"Arg: --profile={profile}\nStart Microphone: {logged_mic}\n", encoding="utf-8",
        )

    winreg.SetValueEx.side_effect = write_value
    roles = [("0", "Voicemeeter Out B1", 9000, 9001), ("1", "Physical Mic", 9002, 9003)]
    with (
        patch.dict("sys.modules", {"winreg": winreg, "psutil": SimpleNamespace(process_iter=lambda _: [])}),
        patch.object(vrchat_audio_setup.subprocess, "Popen", side_effect=start_client),
    ):
        if second_mic == "Physical Mic":
            vrchat_audio_setup.launch_clients(tmp_path / "VRChat.exe", tmp_path, roles)
            assert current == b"Physical Mic\x00"
        else:
            with pytest.raises(RuntimeError, match="profile=1"):
                vrchat_audio_setup.launch_clients(tmp_path / "VRChat.exe", tmp_path, roles)
            assert current == original

    assert launches == [
        (tmp_path / "launch.exe", tmp_path, "--osc=9000:127.0.0.1:9001", b"Voicemeeter Out B1\x00"),
        (tmp_path / "launch.exe", tmp_path, "--osc=9002:127.0.0.1:9003", b"Physical Mic\x00"),
    ]
