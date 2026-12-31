"""Tests for forwarding the player’s VRChat process to the headphones."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from aiplayer.config import AudioMonitor
from aiplayer.perception.audio_monitor import ProcessPlaybackMonitor, decode_process_packet
from aiplayer.perception.process_audio import ProcessAudioError, ProcessAudioFormat


class _FakeSource:
    def __init__(self, packets: list[bytes]) -> None:
        self._packets = packets

    def packets(self):
        yield from self._packets


class _FakePlayer:
    def __init__(self, blocks: list[np.ndarray]) -> None:
        self._blocks = blocks

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        return None

    def play(self, audio: np.ndarray) -> None:
        self._blocks.append(audio.copy())


class _FakeSpeaker:
    def __init__(self, name: str = "Star Y360") -> None:
        self.name = name
        self.blocks: list[np.ndarray] = []

    def player(self, **_kwargs):
        return _FakePlayer(self.blocks)


class AudioMonitorTests(unittest.TestCase):
    def _format(self) -> ProcessAudioFormat:
        return ProcessAudioFormat(
            sample_rate=8000,
            channels=2,
            bits_per_sample=16,
            block_align=4,
            is_float=False,
        )

    def test_decodes_interleaved_pcm_into_float_channels(self) -> None:
        packet = np.array([0, 16384, -32768, 8192], dtype="<i2").tobytes()
        decoded = decode_process_packet(packet, self._format(), np)

        self.assertEqual(decoded.shape, (2, 2))
        np.testing.assert_allclose(
            decoded,
            np.array([[0.0, 0.5], [-1.0, 0.25]], dtype=np.float32),
        )

    def test_rejects_packet_with_partial_sample(self) -> None:
        packet = np.array([0, 1, 2], dtype="<i2").tobytes()
        with self.assertRaises(ProcessAudioError):
            decode_process_packet(packet, self._format(), np)

    def test_streams_in_target_sized_blocks(self) -> None:
        audio_format = self._format()
        first = np.arange(400, dtype="<i2").tobytes()
        second = np.arange(400, 800, dtype="<i2").tobytes()
        speaker = _FakeSpeaker()
        monitor = ProcessPlaybackMonitor(
            AudioMonitor(enabled=True, buffer_ms=20),
            Path("unused.exe"),
        )

        monitor._play_packets(
            _FakeSource([first, second]),
            speaker,
            audio_format,
            np,
        )

        self.assertEqual([len(block) for block in speaker.blocks], [160, 160, 80])
        self.assertTrue(
            all(block.shape[1] == audio_format.channels for block in speaker.blocks)
        )

    def test_disabled_monitor_does_not_start(self) -> None:
        monitor = ProcessPlaybackMonitor(
            AudioMonitor(enabled=False),
            Path("missing.exe"),
        )
        self.assertFalse(monitor.start())

    def test_blank_device_follows_current_default_output(self) -> None:
        speaker = _FakeSpeaker("Star Y360")
        fake_sc = type(
            "FakeSoundCard",
            (),
            {
                "default_speaker": staticmethod(lambda: speaker),
                "all_speakers": staticmethod(lambda: [speaker]),
            },
        )
        monitor = ProcessPlaybackMonitor(
            AudioMonitor(enabled=True, device=""),
            Path("unused.exe"),
        )
        self.assertIs(monitor._resolve_speaker(fake_sc), speaker)

    def test_monitor_refuses_virtual_default_to_prevent_loop(self) -> None:
        speaker = _FakeSpeaker("Voicemeeter AUX Input")
        fake_sc = type(
            "FakeSoundCard",
            (),
            {
                "default_speaker": staticmethod(lambda: speaker),
                "all_speakers": staticmethod(lambda: [speaker]),
            },
        )
        monitor = ProcessPlaybackMonitor(
            AudioMonitor(enabled=True, device=""),
            Path("unused.exe"),
        )
        with self.assertRaisesRegex(ProcessAudioError, "回放环路"):
            monitor._resolve_speaker(fake_sc)

    def test_aux_default_uses_the_only_physical_playback_device(self) -> None:
        aux = _FakeSpeaker("Voicemeeter AUX Input")
        realtek = _FakeSpeaker("Realtek")
        fake_sc = type("FakeSoundCard", (), {
            "default_speaker": staticmethod(lambda: aux),
            "all_speakers": staticmethod(lambda: [aux, realtek]),
        })
        monitor = ProcessPlaybackMonitor(AudioMonitor(enabled=True), Path("unused.exe"))
        self.assertIs(monitor._resolve_speaker(fake_sc), realtek)


if __name__ == "__main__":
    unittest.main()
