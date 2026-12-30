"""The console and dialogue loop share a lifetime, even with an open stdin."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ConsoleTests(unittest.TestCase):
    def run_chat(self, *args, fail=False, line=None):
        program = "from aiplayer.main import main, Player\n"
        if fail:
            program += (
                "async def fail_turns(self):\n"
                "    raise TimeoutError('dialogue-loop-error')\n"
                "Player._turns = fail_turns\n"
            )
        program += "raise SystemExit(main())"
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "test.toml"
            config.write_text(
                '[osc]\nlisten=false\n[perception]\nlog_dir="."\n'
                '[audio_monitor]\nenabled=false\n[memory]\nenabled=true\n'
                f'db_path="{config.with_suffix(".sqlite3").as_posix()}"\n'
                '[chatbox]\ndisplay_ms=0\n[latency]\nlatency_log="test.jsonl"\n',
                encoding="utf-8",
            )
            cmd = [sys.executable, "-B", "-X", "utf8", "-c", program, "--config", str(config),
                   "--demo", "--chat", "--dry-run", "--no-stt", "--no-tts", "--no-vision", *args]
            with subprocess.Popen(cmd, cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as child:
                if line:
                    child.stdin.write((line + "\n").encode("utf-8"))
                    child.stdin.flush()
                try:
                    code = child.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    child.kill()
                    self.fail("chat was still blocked on stdin")
                self.assertFalse(config.with_suffix(".sqlite3").exists(), "--demo opened the real archive")
                return code, child.stdout.read().decode("utf-8", errors="replace")

    def test_timeout_can_finish_while_stdin_is_open(self):
        code, output = self.run_chat("--exit-after-seconds", "0.15")
        self.assertEqual(code, 0, output)

    def test_turn_error_is_visible_even_when_input_waits_for_a_reply(self):
        code, output = self.run_chat(fail=True, line="你好")
        self.assertNotEqual(code, 0, output)
        self.assertIn("dialogue-loop-error", output)

    def test_chat_input_can_finish_the_conversation(self):
        code, output = self.run_chat(line="/quit")
        self.assertEqual(code, 0, output)
