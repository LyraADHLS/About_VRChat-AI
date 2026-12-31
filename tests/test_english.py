"""Language selection, speaker output and console help without a live client."""

import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from aiplayer.brain import build_system
from aiplayer.brain.llm import _demo_reply
from aiplayer.config import Avatar, Language, Tts
from aiplayer.main import parse_args
from aiplayer.speech.tts import TtsOutput


class EnglishModeTests(unittest.TestCase):
    def test_shortcut_is_scoped_and_explicit_languages_win(self):
        with patch.dict(os.environ, {"VRC_AI_LANG": ""}):
            args = parse_args([])
            self.assertEqual((args.display_lang, args.speech_lang), (None, None))
        with patch.dict(os.environ, {"VRC_AI_LANG": "en"}):
            args = parse_args([])
            self.assertEqual((args.display_lang, args.speech_lang), ("en", "en"))
            args = parse_args(["--display-lang", "zh", "--speech-lang", "ja"])
            self.assertEqual((args.display_lang, args.speech_lang), ("zh", "ja"))
            output = io.StringIO()
            with redirect_stdout(output), self.assertRaises(SystemExit) as exit_code:
                parse_args(["--help"])
            self.assertEqual(exit_code.exception.code, 0)
            self.assertIn("Chat from the terminal", output.getvalue())

    def test_visible_english_keeps_separate_speech_and_the_persona(self):
        prompt = build_system("A curious character.", Avatar(), False, display_language="en",
                              speech_language="ja", separate_speech=True)
        for expected in ("A curious character.", "English", "<<display=en>>", "<<speech=ja>>"):
            self.assertIn(expected, prompt)
        self.assertIn("Hey,", _demo_reply("Hello!", "en"))
        self.assertIn("你来了", _demo_reply("你好"))

    def test_windows_voice_selection_follows_speech_and_respects_manual_choice(self):
        voices = [{"name": "First", "culture": "zh-CN"}, {"name": "Second", "culture": "en-GB"}]
        for display, speech, configured, installed, expected in (
            ("en", "en", "", voices, "Second"),
            ("zh", "en", "missing", voices, "Second"),
            ("en", "en", "First", voices, "First"),
            ("en", "zh", "", voices, ""),
            ("en", "en", "", voices[:1], None),
        ):
            with self.subTest(display=display, speech=speech, configured=configured):
                log = []
                tts = TtsOutput(Tts(enabled=True, voice=configured, playback=False), log.append,
                                language=Language(display=display, speech=speech))
                try:
                    with patch("aiplayer.speech.tts.os.name", "nt"), patch("aiplayer.speech.tts.list_sapi_voices", return_value=installed):
                        self.assertEqual(tts.start(), expected is not None)
                    if expected is None:
                        self.assertFalse(tts.started)
                        self.assertIn("Captions remain available", " ".join(log))
                    else:
                        self.assertIn("voice=" + (expected or "system default"), " ".join(log))
                finally:
                    tts.close()
