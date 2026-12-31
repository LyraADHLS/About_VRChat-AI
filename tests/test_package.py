"""Offline checks for scripts that run before optional providers are installed."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_existing_script_imports_share_the_runtime_types():
    from aiplayer.action import ActionPlan, DispatchReceipt, Dispatcher, Guard, parse_body_decision, parse_control_line
    from aiplayer.brain import Memory
    from aiplayer.brain.prompt import Memory as PromptMemory
    from aiplayer.config import Avatar
    from aiplayer.memory.recall import Memory as ConversationMemory
    from aiplayer.motion import controller, plan, profile

    assert Dispatcher is controller.Dispatcher
    assert DispatchReceipt is controller.DispatchReceipt
    assert Guard is plan.Guard
    assert ActionPlan is plan.ActionPlan
    assert parse_body_decision is plan.parse_body_decision
    assert parse_control_line is plan.parse_control_line
    assert Avatar is profile.Avatar
    assert Memory is PromptMemory is ConversationMemory


def test_speech_setup_can_start_from_outside_the_repo(tmp_path):
    subprocess.run(
        [sys.executable, "-I", "-S", str(ROOT / "tools/setup_sensevoice.py"), "--help"],
        cwd=tmp_path, check=True, timeout=10,
    )


def test_offline_memory_and_motion_need_only_the_standard_library():
    subprocess.run(
        [sys.executable, "-E", "-S", "-c",
         "from aiplayer.action import Dispatcher; from aiplayer.memory.photos import PhotoAlbum"],
        cwd=ROOT, check=True, timeout=10,
    )
