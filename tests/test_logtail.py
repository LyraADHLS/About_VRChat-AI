import asyncio
import tempfile
import unittest
from pathlib import Path

from aiplayer.config import Perception
from aiplayer.perception.logtail import classify, newest_log, tail_events


class LogInputTests(unittest.IsolatedAsyncioTestCase):
    def test_profile_selection_ignores_other_clients_and_incomplete_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = [root / f"output_log_{n}.txt" for n in range(3)]
            launch = "Debug -  Launching with args: 2\nDebug -  Arg: VRChat.exe\n"
            files[0].write_text(launch + "Debug -  Arg: --profile=0\n")
            files[1].write_text(launch + "Debug -  Arg: --profile=1\n")
            files[2].write_text(launch)
            self.assertEqual(newest_log(root, "0"), files[0])
            self.assertEqual(newest_log(root, "1"), files[1])

    def test_only_explicit_chat_records_become_speech(self):
        header = "2026.12.01 16:35:03 Debug      -  "
        for line in (
            "[Behaviour] HUD initialized",
            "[API] [183, 400, Get] Abandoning request",
            "stack frame [0x00000] at SomeMethod",
            "[Engine] recorded text: [Chat] Kai: hello",
        ):
            with self.subTest(line=line):
                self.assertIsNone(classify(header + line))
        for line in ("[Chat] Kai: OnPlayerJoined Bo", "[Behaviour] Chat message from Kai: OnPlayerJoined Bo"):
            event = classify(header + line)
            self.assertEqual((event.kind, event.speaker, event.text), ("chat", "Kai", "OnPlayerJoined Bo"))

    async def test_starting_in_an_existing_world_restores_only_the_active_room(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory, "output_log_01.txt")
            log.write_text(
                "[Behaviour] Joining wrld_11:old\nOnPlayerJoined Before\n"
                "[Behaviour] Joining wrld_22:new\nJoining or Creating Room: 海边\n"
                "OnPlayerJoined Kai (usr_abcd)\nOnPlayerJoined Lee\nOnPlayerLeft Lee\n"
                "[Chat] Kai: 旧消息\n[Chat] Kai: OnPlayerJoined False\n",
                encoding="utf-8")
            stream = tail_events(Perception(log_dir=directory, poll_ms=5, start_at_end=True))
            try:
                snapshot = await asyncio.wait_for(anext(stream), 1)
                self.assertEqual(snapshot.kind, "room_snapshot")
                self.assertEqual(snapshot.data, {"world": "wrld_22", "world_name": "海边"})
                self.assertEqual(snapshot.players, ("Kai",))
                self.assertNotIn("旧消息", str(snapshot))
                with log.open("a", encoding="utf-8") as handle:
                    handle.write("[Chat] Kai: 只读这一条\n")
                self.assertEqual((await asyncio.wait_for(anext(stream), 1)).text, "只读这一条")
            finally:
                await stream.aclose()

    async def test_rotation_reads_new_session_from_start_without_replaying_history(self):
        with tempfile.TemporaryDirectory() as directory:
            older = Path(directory, "output_log_2026-12-01_09-00-00.txt")
            older.write_text("[Chat] Kai: old\n", encoding="utf-8")
            stream = tail_events(Perception(log_dir=directory, poll_ms=5, start_at_end=True))
            try:
                pending = asyncio.create_task(anext(stream))
                await asyncio.sleep(0)
                with older.open("a", encoding="utf-8") as handle:
                    handle.write("[Chat] Kai: current\n")
                self.assertEqual((await asyncio.wait_for(pending, 2)).text, "current")
                newer = Path(directory, "output_log_2026-12-01_10-00-00.txt")
                newer.write_text("[Chat] Kai: new session\n", encoding="utf-8")
                older.touch()
                self.assertEqual(newest_log(Path(directory)), newer)
                self.assertEqual((await asyncio.wait_for(anext(stream), 2)).text, "new session")
            finally:
                await stream.aclose()

    async def test_listener_started_before_game_reads_first_events(self):
        with tempfile.TemporaryDirectory() as directory:
            stream = tail_events(Perception(log_dir=directory, poll_ms=5, start_at_end=True))
            try:
                pending = asyncio.create_task(anext(stream))
                await asyncio.sleep(0)
                Path(directory, "output_log_2026-12-01.txt").write_text(
                    "[Behaviour] Joining or Creating Room: Home\n", encoding="utf-8"
                )
                self.assertEqual((await asyncio.wait_for(pending, 2)).data, {"world_name": "Home"})
            finally:
                await stream.aclose()
