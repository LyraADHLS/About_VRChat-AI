from __future__ import annotations

import contextlib
import tempfile
import unittest
from pathlib import Path

from aiplayer.brain.prompt import load_persona
from aiplayer.config import AudioMonitor, Identity, Language, Stt, load_config


class IdentityConfigTests(unittest.TestCase):
    def test_persona_uses_configured_name_even_without_a_style_file(self) -> None:
        identity = Identity(name="Rin", aliases=("OldHandle",))
        with tempfile.TemporaryDirectory() as work:
            for path in (None, Path(work) / "absent.md"):
                persona = load_persona(path, identity=identity)
                self.assertIn("你的名字是 Rin。", persona)
                self.assertNotIn("OldHandle", persona)
                self.assertNotIn("你是 AI。", persona)
        self.assertIn("你的名字是 AI。", load_persona())

    def test_public_config_has_no_private_alias(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(root / "config.toml")
        self.assertEqual(cfg.identity.name, "AI")
        self.assertEqual(cfg.identity.aliases, ())

    def test_local_config_is_optional_and_explicit_path_wins(self) -> None:
        with tempfile.TemporaryDirectory() as work, contextlib.chdir(work):
            Path("config.toml").write_text('[identity]\nname="Public"', encoding="utf-8")
            self.assertEqual(load_config().identity.name, "Public")
            self.assertEqual(load_config().identity.aliases, ())
            Path("config.local.toml").write_text('[identity]\nname="Local"', encoding="utf-8")
            self.assertEqual(load_config().identity.name, "Local")
            self.assertEqual(load_config("config.toml").identity.name, "Public")

    def test_audio_attention_is_decided_by_ai_without_name_gate(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(root / "config.toml")
        self.assertEqual(cfg.attention.mode, "sense")

    def test_default_tts_uses_voicemeeter_input(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(root / "config.toml")
        self.assertEqual(cfg.tts.output_device, "Voicemeeter Input")

    def test_public_voice_works_without_reference_files(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(root / "config.toml")
        self.assertEqual(cfg.tts.provider, "sapi")
        self.assertEqual((cfg.tts.voice, cfg.tts.ref_audio, cfg.tts.ref_text), ("", "", ""))
        self.assertEqual(cfg.language.speech, "zh")
        self.assertFalse(cfg.vision.enabled)

    def test_stt_uses_sensevoice_multilingual_settings(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(root / "config.toml")
        self.assertEqual(cfg.stt.language, "")
        self.assertTrue(cfg.stt.simplify_chinese)
        self.assertTrue(cfg.stt.use_itn)
        from tools.setup_sensevoice import MODEL_NAME
        model_dir = Path(".local/stt") / MODEL_NAME
        self.assertEqual(cfg.stt.model_path, model_dir / "model.int8.onnx")
        self.assertEqual(cfg.stt.tokens_path, model_dir / "tokens.txt")
        self.assertFalse(cfg.stt.keep_audio)
        self.assertFalse(cfg.stt.speaker_model)
        self.assertEqual(cfg.stt.silence_ms, 1500)

    def test_dual_clients_use_separate_profiles(self) -> None:
        root = Path(__file__).resolve().parents[1]
        cfg = load_config(root / "config.toml")
        self.assertTrue(cfg.audio_monitor.enabled)
        self.assertEqual((cfg.stt.process_profile, cfg.audio_monitor.process_profile), ("0", "1"))
        self.assertEqual(cfg.audio_monitor.device, "")

    def test_builtin_profile_and_speech_defaults_match_runtime(self) -> None:
        self.assertEqual(Stt().process_profile, "0")
        self.assertEqual(AudioMonitor().process_profile, "1")
        self.assertEqual(Language().display, "zh")
        self.assertEqual(Language().speech, "ja")


if __name__ == "__main__":
    unittest.main()
