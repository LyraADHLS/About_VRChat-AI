from __future__ import annotations

import os
import shutil
import textwrap
import unittest
from pathlib import Path

from aiplayer.config import Avatar, load_config

ROOT = Path(__file__).resolve().parents[1]


class AvatarProfileTests(unittest.TestCase):
    def test_default_profile_is_loaded_from_project_config(self) -> None:
        cfg = load_config(ROOT / "config.toml")

        self.assertEqual(cfg.avatar.profile_name, "VRChat Desktop")
        self.assertEqual(cfg.avatar.thinking_param, "")
        self.assertEqual(cfg.avatar.emotion_params, {})
        self.assertEqual(cfg.avatar.gesture_params, {})
        self.assertFalse(cfg.avatar.capabilities["fingers"])

    def test_custom_profile_overrides_avatar_mapping(self) -> None:
        work = ROOT / f".avatar-profile-test-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        (work / "profiles").mkdir(parents=True)
        try:
            config_path = work / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [avatar]
                    profile_file = "profiles/my_avatar.toml"
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            (work / "profiles" / "my_avatar.toml").write_text(
                textwrap.dedent(
                    """
                    schema_version = 1
                    name = "my_avatar"

                    [parameters]
                    thinking = "IsThinking"
                    head_horizontal = "LookX"
                    head_vertical = "LookY"
                    neck_horizontal = "NeckYaw"
                    neck_vertical = "NeckPitch"

                    [skeleton]
                    head = "CustomHead"
                    hips = "CustomHips"

                    [capabilities]
                    head = true
                    torso = true
                    arms = true
                    fingers = false
                    face = false

                    [emotions]
                    neutral = "FaceNeutral"
                    happy = "FaceHappy"

                    [gestures]
                    wave = "DoWave"

                    [motion]
                    tick_ms = 16.667
                    ramp_ms = 90
                    support_per_drop = [-0.45, 0.4, 0.9, 0.2]
                    support_entry = [0.04, 0.0, 0.05, 0.04, 0.1]
                    support_bend = [0.10, -0.01, 0.26, 0.2, 0.29]

                    [arm_axes.right]
                    lift = "ArmLift"
                    bend = "ArmBend"
                    wrist = "ArmWrist"
                    reach = "ArmReach"

                    [body_axes]
                    right_shoulder = ["Shoulder"]
                    left_ear = ["OldLeftEar"]
                    right_ear = ["OldRightEar"]
                    tail = ["TailYaw", "TailLift"]
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )

            cfg = load_config(config_path)
            self.assertEqual(cfg.avatar.profile_name, "my_avatar")
            self.assertEqual(cfg.avatar.thinking_param, "IsThinking")
            self.assertEqual(cfg.avatar.head_horizontal_param, "LookX")
            self.assertTrue(cfg.avatar.has_neck_control)
            self.assertEqual(cfg.avatar.neck_horizontal_param, "NeckYaw")
            self.assertEqual(cfg.avatar.neck_vertical_param, "NeckPitch")
            self.assertEqual(cfg.avatar.body_axes, {"right_shoulder": ("Shoulder",)})
            self.assertEqual(cfg.avatar.skeleton["head"], "CustomHead")
            self.assertTrue(cfg.avatar.capabilities["torso"])
            self.assertEqual(cfg.avatar.emotion_params["happy"], "FaceHappy")
            self.assertEqual(cfg.avatar.gesture_params["wave"], "DoWave")
            self.assertEqual(cfg.avatar.right_arm_axes, ("ArmLift", "ArmBend", "ArmWrist", "ArmReach"))
            self.assertEqual(cfg.avatar.motion_tick_ms, 16.667)
            self.assertEqual(cfg.avatar.motion_ramp_ms, 90)
            self.assertEqual(cfg.avatar.support_bend, (.1, -.01, .26, .2, .29))
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_motion_interval_is_finite_and_capped_at_120_updates_per_second(self) -> None:
        self.assertAlmostEqual(Avatar(motion_tick_ms=8.33).motion_tick_ms, 1000 / 120)
        for invalid in (float('inf'), float('nan'), True):
            with self.assertRaisesRegex(ValueError, "tick_ms"):
                Avatar(motion_tick_ms=invalid)

    def test_avatar_parameter_names_are_validated(self) -> None:
        work = ROOT / f".avatar-profile-invalid-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        try:
            config_path = work / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    """
                    [avatar]
                    profile_file = "invalid.toml"
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            (work / "invalid.toml").write_text(
                textwrap.dedent(
                    """
                    [parameters]
                    thinking = "Thinking"

                    [emotions]
                    happy = "表情-开心"
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "Avatar parameter names",
            ):
                load_config(config_path)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
