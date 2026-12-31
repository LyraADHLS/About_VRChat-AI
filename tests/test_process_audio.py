"""Tests for selecting the VRChat process used by the native audio helper."""

from __future__ import annotations

import os
import struct
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiplayer.config import Language
from aiplayer.perception.process_audio import (
    ProcessAudioError,
    ProcessLoopbackSource,
    find_vrchat_pid,
    verify_vrchat_osc_target,
)


class _Process:
    def __init__(self, pid: int, name: str, cmdline: list[str], created: float):
        self.info = {
            "pid": pid,
            "name": name,
            "cmdline": cmdline,
            "create_time": created,
        }

    def as_dict(self, attrs):
        if self.info["name"].lower() != "vrchat.exe":
            raise AssertionError("Unexpected request for an unrelated command line")
        return {key: self.info[key] for key in attrs}


class ProcessAudioTests(unittest.TestCase):
    def test_capture_follows_the_player_lifetime_not_the_game(self) -> None:
        with patch("aiplayer.perception.process_audio.subprocess.Popen") as spawn:
            helper = spawn.return_value
            helper.stdout = BytesIO(struct.pack("<4sIHHHH", b"PAC1", 16000, 2, 16, 4, 0))
            helper.stderr = BytesIO()
            helper.poll.return_value = 0
            source = ProcessLoopbackSource(Path(__file__), 123, sample_rate=16000)
            self.addCleanup(source.close)
            self.assertEqual(source.start().sample_rate, 16000)
            args = spawn.call_args.args[0]
            self.assertEqual(args[args.index("--pid") + 1], "123")
            self.assertEqual(args[args.index("--parent-pid") + 1], str(os.getpid()))

    def test_selects_newest_matching_profile(self) -> None:
        processes = [
            _Process(10, "VRChat.exe", ["VRChat.exe", "--profile=1"], 10),
            _Process(20, "VRChat.exe", ["VRChat.exe", "--profile=1"], 20),
            _Process(30, "VRChat.exe", ["VRChat.exe", "--profile=0"], 30),
            _Process(40, "other.exe", ["other.exe", "--profile=1"], 40),
        ]
        with patch("aiplayer.perception.process_audio.psutil.process_iter", return_value=processes):
            self.assertEqual(find_vrchat_pid("1"), 20)

    def test_raises_when_profile_is_missing(self) -> None:
        processes = [
            _Process(10, "VRChat.exe", ["VRChat.exe", "--profile=0"], 10),
        ]
        with patch("aiplayer.perception.process_audio.psutil.process_iter", return_value=processes):
            with self.assertRaises(ProcessAudioError):
                find_vrchat_pid("1")

    def test_single_unprofiled_fallback_keeps_two_clients_unambiguous(self) -> None:
        solo = _Process(10, "VRChat.exe", ["VRChat.exe"], 10)
        other = _Process(20, "VRChat.exe", ["VRChat.exe", "--profile=1"], 20)
        with patch("aiplayer.perception.process_audio.psutil.process_iter", return_value=[solo]):
            self.assertEqual(find_vrchat_pid("0", allow_single_unprofiled=True), 10)
            with self.assertRaises(ProcessAudioError):
                find_vrchat_pid("0")
        for clients in ([solo, other], [other]):
            with patch("aiplayer.perception.process_audio.psutil.process_iter", return_value=clients):
                with self.assertRaises(ProcessAudioError):
                    find_vrchat_pid("0", allow_single_unprofiled=True)

    def test_rejects_invalid_process_sample_rate(self) -> None:
        source = ProcessLoopbackSource(
            Path(__file__),
            1,
            sample_rate=4000,
        )
        with self.assertRaisesRegex(ProcessAudioError, "采样率无效"):
            source.start()

    def test_local_osc_port_must_belong_to_the_selected_game(self) -> None:
        clients = [
            _Process(10, "VRChat.exe", ["VRChat.exe", "--profile=0"], 10),
            _Process(20, "VRChat.exe", ["VRChat.exe", "--profile=1"], 20),
        ]
        with patch("aiplayer.perception.process_audio.psutil.process_iter", return_value=clients), \
                patch("aiplayer.perception.process_audio.psutil.net_connections") as connections:
            connections.return_value = [SimpleNamespace(pid=20, laddr=SimpleNamespace(ip="0.0.0.0", port=9000))]
            with self.assertRaisesRegex(ProcessAudioError, "profile=0"):
                verify_vrchat_osc_target("127.0.0.1", 9000, "0", "VRChat.exe")
            english = Language(display="en")
            with self.assertRaisesRegex(ProcessAudioError, "profile 0.*9000"):
                verify_vrchat_osc_target("127.0.0.1", 9000, "0", "VRChat.exe", language=english)
            self.assertIn("Enable OSC", verify_vrchat_osc_target(
                "127.0.0.1", 9002, "0", "VRChat.exe", language=english))
            self.assertIsNone(verify_vrchat_osc_target("127.0.0.1", 9000, "1", "VRChat.exe"))
            self.assertIn("暂无接收", verify_vrchat_osc_target("127.0.0.1", 9002, "0", "VRChat.exe"))
            connections.return_value = [SimpleNamespace(pid=77, laddr=SimpleNamespace(ip="127.0.0.1", port=9000))]
            self.assertIn("PID 77", verify_vrchat_osc_target("127.0.0.1", 9000, "0", "VRChat.exe"))
            self.assertIsNone(verify_vrchat_osc_target("192.0.2.1", 9000, "0", "VRChat.exe"))


if __name__ == "__main__":
    unittest.main()
