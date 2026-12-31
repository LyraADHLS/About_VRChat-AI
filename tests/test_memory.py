"""Tests for the persistent memory archive and read-only settings library."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
import tempfile
import textwrap
import time
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiplayer.brain.llm import ToolCall, ToolCallRequest
from aiplayer.brain.prompt import build_messages, build_system, load_settings, search_settings
from aiplayer.brain.reflection import parse_summary_payload, summarize_batch
from aiplayer.config import Avatar, Identity, Language, MemoryConfig, load_config
from aiplayer.latency import LatencyLog, TurnTrace
from aiplayer.memory.edit import MemoryEditor
from aiplayer.memory.recall import Memory
from aiplayer.memory.store import MemoryStore, MemoryTurn
from aiplayer.motion.plan import parse_control_line
from aiplayer.osc import VRChatOSC
from aiplayer.runtime import Input, Player
from aiplayer.speech.speakers import SpeakerLabel

ROOT = Path(__file__).resolve().parents[1]


class _FakeRuntimeLlm:
    def choose_model(self, _user_text: str) -> str:
        return "fake"

    async def stream(self, _messages, _model=None):
        if False:
            yield ""

    async def aclose(self) -> None:
        return


class MemoryTests(unittest.TestCase):
    def test_edit_requires_a_unique_target_matching_the_request(self):
        store = MemoryStore(Path(":memory:"))
        memory = Memory(store=store)
        self.addCleanup(memory.close)
        editor = MemoryEditor(memory, True, lambda _: None)
        store.remember("用户称呼", "Kai", confidence=0.7)
        store.remember("朋友MIKA", "MIKA 是 Kai 的朋友，显示名为 Mika_Old。")
        wrong = parse_control_line("<<memory=correct memory_id=1 memory_confidence=0.2>>")

        def rejected(text, plan, query=""):
            request = editor.begin([Input(text, "Kai")])
            request.query = query
            trace = TurnTrace(1, text)
            self.assertTrue(editor.try_write(request, plan, trace))
            self.assertIn("memory_write_rejected", trace.marks)
            self.assertFalse(request.receipt)

        for text in ("第一条 fact 的置信度改为 1", "那条改成 0.8", "把编号 2 调到 0.8"):
            rejected(text, wrong)
        rejected("把关于 MIKA 的那条记忆改一下，显示名现在叫 Mika_New。", wrong, "MIKA")
        rejected("把别人的名字改成 Kai。", wrong, "Kai")
        store.remember("另一位MIKA", "同名的另一位玩家")
        rejected("忘掉 MIKA 那条", parse_control_line("<<memory=forget memory_id=2>>"), "MIKA")
        self.assertAlmostEqual(store.get_fact_by_id(1)["confidence"], 0.7)
        self.assertTrue(store.get_fact_by_id(2)["active"])

    def test_only_local_text_can_authorize_an_edit_and_joining_a_room_revokes_it(self):
        store = MemoryStore(Path(":memory:"))
        memory = Memory(store=store)
        self.addCleanup(memory.close)
        editor = MemoryEditor(memory, True, lambda _: None)
        store.remember("用户称呼", "Kai")
        text = "忘掉 #1"
        local = Input(text, "Kai")
        remote = Input(text, "Kai", source="chat")

        def blocked(request):
            trace = TurnTrace(1, text)
            plan = parse_control_line("<<memory=forget memory_id=1>>")
            editor.try_write(request, plan, trace)
            self.assertIn("private_memory_blocked", trace.marks)
            self.assertNotIn("memory_write_confirmed", trace.marks)
            self.assertFalse(plan.memory or request.receipt)
            self.assertTrue(store.get_fact_by_id(1)["active"])

        for inputs in ([], [remote], [local, remote], [replace(local, source="stt")], [replace(local, photo_id=1)]):
            blocked(editor.begin(inputs))
        queued = editor.begin([local])
        self.assertTrue(queued.editable)
        memory.enter_room()
        blocked(queued)
        blocked(editor.begin([local]))

    def test_runtime_archive_distinguishes_shutdown_from_last_seen(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "archive.sqlite3"
            first = MemoryStore(path)
            try:
                self.assertIsNone(first.start_runtime(100.0))
                first.mark_runtime(130.0)
                first.stop_runtime_from_console(150.0)
                first.mark_runtime(151.0)
            finally:
                first.close()

            second = MemoryStore(path)
            try:
                previous = second.start_runtime(200.0)
                self.assertEqual((previous.started_at, previous.last_seen_at, previous.stopped_at),
                                 (100.0, 150.0, 150.0))
                second.mark_runtime(260.0)
            finally:
                second.close()

            third = MemoryStore(path)
            try:
                previous = third.start_runtime(310.0)
                self.assertEqual((previous.started_at, previous.last_seen_at, previous.stopped_at),
                                 (200.0, 260.0, None))
            finally:
                third.close()

    def test_keyword_search_can_find_turns_and_summaries_older_than_5000(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / "archive.sqlite3")
            try:
                store.add_turn("蓝色信封", "收好了")
                store.add_summary(1, 1, "蓝色信封")
                with store._db:
                    store._db.executemany(
                        "INSERT INTO turns(episode_id, session_id, user_text, assistant_text, created_at) "
                        "VALUES (?, 'session', '无关内容', '', 1)", ((str(i),) for i in range(5001)),
                    )
                    store._db.executemany(
                        "INSERT INTO summaries(start_turn_id, end_turn_id, text, created_at) VALUES (?, ?, '无关内容', 1)",
                        ((i, i) for i in range(2, 5003)),
                    )
                self.assertEqual([t.id for t in store.recall("信封")], [1])
                self.assertEqual([s.id for s in store.recall_summaries("信封")], [1])
            finally:
                store.close()

    def test_auto_context_and_startup_pack_include_long_term_memory(self) -> None:
        work = ROOT / f".memory-auto-context-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        try:
            store = MemoryStore(work / "player.sqlite3")
            store.add_turn(
                "上次我们一起看了蓝色花朵",
                "我记得那片蓝色花朵。",
            )
            store.remember(
                "用户称呼",
                "UserA",
                source="test",
                confidence=1.0,
                locked=True,
            )
            store.add_summary(
                1,
                1,
                "我在蓝花旁和 UserA 安静地聊过。",
            )
            self.assertTrue(
                store.upsert_thread(
                    "蓝色花朵",
                    "蓝花的约定",
                    "下次再一起看那片蓝花。",
                    last_turn_id=1,
                )
            )
            memory = Memory(max_turns=1, store=store)

            auto = memory.auto_context(
                "你还记得蓝色花朵吗？",
                speakers={"UserA"},
                world="所在世界：花园",
            )
            startup = memory.startup_pack()

            self.assertIn("本轮自动记忆", auto)
            self.assertIn("用户称呼: UserA", auto)
            self.assertIn("未完成话题", auto)
            self.assertIn("蓝花", auto)
            self.assertIn("启动恢复记忆", startup)
            self.assertIn("UserA", startup)
            self.assertIn("蓝花", startup)
            memory.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_related_facts_use_current_records_and_complete_names(self) -> None:
        store = MemoryStore(Path(":memory:"))
        self.addCleanup(store.close)
        store.remember("用户称呼", "Kai", locked=True)
        store.remember("朋友Mika", "Kai 和 Rin 认识的朋友，昵称 Mika_42。")
        store.remember("朋友小夏", "小夏的名字来自夏天。")
        store.remember("朋友Mikael", "另一位玩家。")
        memory = Memory(store=store)

        def related(text):
            core, matches = memory.turn_context(text, ignore=("Rin", "AI"))
            self.assertIn("用户称呼: Kai", core)
            self.assertNotIn("朋友Mika", core)
            self.assertNotIn("用户称呼", matches)
            return matches

        for query in ("mIkA呢", "Mika_42", "Rin，记得 Mika 吗", "编号 2"):
            self.assertIn("朋友Mika:", related(query))
            self.assertNotIn("朋友Mikael", related(query))
        self.assertIn("朋友小夏", related("你还记得小夏吗？"))
        self.assertIn("朋友小夏", related("小夏呢"))
        for query in ("", "你知道我的名字吗", "Kai 和 Rin", "叫AI吗？", "ika", "42", "你好"):
            self.assertEqual(related(query), "", query)
        self.assertIn("朋友Mika:", memory.auto_context("Mika呢"))
        self.assertTrue(store.remember("朋友Mika", "住在海边。"))
        self.assertIn("住在海边", related("Mika呢"))
        self.assertEqual(related("Mika_42"), "")
        self.assertTrue(store.forget_fact("朋友Mika"))
        self.assertEqual(related("Mika呢"), "")
        self.assertEqual(related("#2"), "")

    def test_related_facts_are_bounded_without_partial_records(self) -> None:
        store = MemoryStore(Path(":memory:"))
        self.addCleanup(store.close)
        for index in range(5):
            store.remember(f"约定 {index}", "周末见面。")
        store.remember("约定", "很长" * 1000)
        self.assertEqual(Memory(store=store).turn_context("约定")[1].count("fact_id="), 3)
        short = Memory(store=store, recall_chars=110).turn_context("约定")[1]
        self.assertLessEqual(len(short), 110)
        self.assertTrue(short.endswith("周末见面。"))
        self.assertEqual(Memory(store=store, recall_chars=0).turn_context("约定")[1], "")
        self.assertEqual(Memory().turn_context("约定"), ("", ""))

    def test_explicit_lookup_distinguishes_overlapping_handles(self) -> None:
        store = MemoryStore(Path(":memory:"))
        self.addCleanup(store.close)
        for index, handle in enumerate(("Kai", "Akai", "Kai_42"), start=1):
            store.remember(f"朋友{handle}", "一起玩。")
            store.add_turn(f"{handle}呢？", "来了。")
            store.add_summary(index, index, f"见到{handle}了。")
            store.upsert_thread(handle, f"邀请{handle}", "去花园。", last_turn_id=index)
        self.assertEqual([f["key"] for f in store.search_facts("KAI呢")], ["朋友Kai"])
        self.assertEqual([t.id for t in store.recall("kai")], [1])
        self.assertEqual([s.id for s in store.recall_summaries("Kai")], [1])
        self.assertEqual([t["thread_key"] for t in store.search_threads("kai")], ["Kai"])
        self.assertEqual([t.id for t in store.recall("kai_42")], [3])

    def test_episode_ids_allow_precise_soft_forget(self) -> None:
        work = ROOT / f".episode-memory-test-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        try:
            store = MemoryStore(work / "player.sqlite3")
            first_id = store.add_turn(
                "第一段时间提到了苹果",
                "第一次回应苹果",
            )
            second_id = store.add_turn(
                "第二段时间也提到了苹果",
                "第二次回应苹果",
            )
            episodes = store.list_episodes()
            self.assertEqual(len(episodes), 2)
            self.assertNotEqual(
                episodes[0].episode_id,
                episodes[1].episode_id,
            )
            first = store.get_episode(
                next(
                    turn.episode_id
                    for turn in episodes
                    if turn.id == first_id
                )
            )
            second = store.get_episode(
                next(
                    turn.episode_id
                    for turn in episodes
                    if turn.id == second_id
                )
            )
            assert first is not None
            assert second is not None

            self.assertTrue(store.forget_episode(first.episode_id))
            self.assertFalse(store.forget_episode(first.episode_id))
            self.assertEqual(
                [turn.id for turn in store.recent(10)],
                [second_id],
            )
            recalled = store.recall("苹果")
            self.assertEqual([turn.id for turn in recalled], [second_id])
            self.assertEqual(
                [turn.id for turn in store.all_turns()],
                [second_id],
            )
            self.assertEqual(len(store.all_turns(include_inactive=True)), 2)
            forgotten = store.get_episode(first.episode_id)
            assert forgotten is not None
            self.assertEqual(forgotten.active, 0)

            self.assertTrue(store.restore_episode(first.episode_id))
            self.assertFalse(store.restore_episode(first.episode_id))
            self.assertEqual(len(store.recent(10)), 2)
            store.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_existing_turns_are_migrated_with_episode_ids(self) -> None:
        work = ROOT / f".episode-migration-test-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        try:
            db_path = work / "player.sqlite3"
            db = sqlite3.connect(db_path)
            db.execute(
                """
                CREATE TABLE turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            db.execute(
                """
                INSERT INTO turns(
                    session_id, user_text, assistant_text, created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                ("legacy", "旧经历", "旧回复", time.time()),
            )
            db.commit()
            db.close()

            store = MemoryStore(db_path)
            turns = store.all_turns(include_inactive=True)
            self.assertEqual(len(turns), 1)
            self.assertEqual(turns[0].episode_id, "turn-1")
            self.assertEqual(turns[0].active, 1)
            store.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_render_can_limit_stale_visual_context(self) -> None:
        memory = Memory(max_turns=10)
        for index in range(6):
            memory.add(f"user-{index}", f"assistant-{index}")
        rendered = memory.render(limit=2)
        self.assertEqual(len(rendered), 4)
        self.assertEqual(rendered[0]["content"], "user-4")
        self.assertEqual(rendered[-1]["content"], "assistant-5")

    def test_dialogue_history_keeps_older_context_without_replaying_every_reply(self) -> None:
        memory = Memory(max_turns=100)
        for i in range(100):
            memory.add(f"问题 {i}", f"回复 {i}" if i % 2 else "")
        messages = build_messages("角色", memory, "", "新的问题")
        self.assertEqual([m["content"] for m in messages if m["role"] == "assistant"],
                         ["回复 95", "回复 97", "回复 99"])
        self.assertTrue(all(m["content"].strip() for m in messages))
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("问题 0", messages[1]["content"])
        self.assertIn("回复 93", messages[1]["content"])
        self.assertNotIn("问题 94", messages[1]["content"])
        self.assertEqual(messages[-1], {"role": "user", "content": "新的问题"})
        self.assertEqual(memory.dialogue_messages(0), [])
        self.assertEqual(memory.dialogue_messages(1), memory.render(limit=1))
        self.assertEqual(len(memory), 100)

    def test_persistent_recent_turns_and_relevant_recall(self) -> None:
        work = ROOT / f".memory-test-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        try:
            db_path = work / "player.sqlite3"
            store = MemoryStore(db_path)
            store.add_turn("你：你叫什么名字", "AI：我叫 AI。")
            store.add_turn("你：我喜欢西瓜", "AI：我记住你喜欢西瓜了。")
            store.add_turn("你：今天天气不错", "AI：是呀。")
            store.add_turn("你：我们继续聊", "AI：好。")
            store.remember(
                "用户称呼（名字、我叫什么）",
                "UserA",
                source="user statement",
                confidence=0.95,
            )
            store.close()

            reopened = MemoryStore(db_path)
            memory = Memory(
                max_turns=2,
                store=reopened,
                recall_turns=2,
                recall_chars=2000,
                reflection_soft_turns=4,
            )
            self.assertEqual(len(memory), 2)

            context = memory.recall_context("你还喜欢西瓜吗")
            self.assertIn("我喜欢西瓜", context)
            name_context = memory.recall_context("我叫什么名字")
            self.assertIn("用户称呼（名字、我叫什么）: UserA", name_context)
            memory.add("你：继续聊吧", "AI：好。")
            cached_context = memory.recall_context("你还喜欢西瓜吗")
            self.assertEqual(cached_context, context)
            self.assertGreaterEqual(memory.cache_stats["misses"], 1)

            batch = memory.summary_batch()
            self.assertEqual(len(batch), 4)
            self.assertEqual(
                memory.summary_batch(),
                batch,
                "an incomplete summary batch must not be created",
            )
            memory.save_summary(
                batch[0].id,
                batch[-1].id,
                "用户 UserA 介绍了自己的名字，并提到喜欢西瓜。",
            )
            self.assertEqual(memory.summary_batch(), [])
            summary_context = memory.recall_context("还聊过西瓜吗")
            self.assertIn("相关情节摘要", summary_context)
            self.assertIn("喜欢西瓜", summary_context)
            self.assertEqual(reopened.stats()["turns"], 5)

            messages = build_messages(
                "system",
                memory,
                "",
                "你还喜欢西瓜吗",
                lookup_result=context,
            )
            self.assertTrue(
                any("旧记忆" in item["content"] for item in messages)
            )
            memory.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_ai_can_revise_and_soft_forget_without_rewriting_turns(self) -> None:
        work = ROOT / f".belief-edit-test-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        try:
            store = MemoryStore(work / "player.sqlite3")
            store.add_turn("用户原话", "AI 的原回复")
            store.remember(
                "用户身份说法",
                "用户说玩家也是 AI",
                source="turns:1-1",
                confidence=0.7,
                kind="reflection",
            )
            memory = Memory(max_turns=10, store=store)

            changed, message = memory.apply_belief_action(
                "correct",
                "用户身份说法",
                value="这可能只是用户当时的角色扮演",
                confidence=0.35,
                basis="用户后来主动澄清",
            )
            self.assertTrue(changed, message)
            fact = store.get_fact("用户身份说法")
            assert fact is not None
            self.assertEqual(
                fact["value"],
                "这可能只是用户当时的角色扮演",
            )
            self.assertAlmostEqual(float(fact["confidence"]), 0.35)
            self.assertEqual(fact["source"], "bai:autonomous")
            versions = store.list_fact_versions("用户身份说法")
            self.assertEqual(versions[0]["action"], "correct")
            self.assertEqual(
                versions[0]["old_value"],
                "用户说玩家也是 AI",
            )

            changed, message = memory.apply_belief_action(
                "forget",
                "用户身份说法",
                basis="不再把旧说法当作当前事实",
            )
            self.assertTrue(changed, message)
            self.assertEqual(store.list_facts(), [])
            forgotten = store.list_facts(include_inactive=True)
            self.assertEqual(int(forgotten[0]["active"]), 0)
            self.assertEqual(
                len(store.all_turns()),
                1,
                "raw experience must remain unchanged",
            )
            memory.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_fact_id_rejects_a_conflicting_key(self) -> None:
        work = ROOT / f".fact-id-edit-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        try:
            store = MemoryStore(work / "player.sqlite3")
            store.remember(
                "朋友名字",
                "Alice",
                source="test",
                confidence=0.8,
            )
            fact = store.get_fact("朋友名字")
            assert fact is not None
            memory = Memory(max_turns=4, store=store)

            changed, message = memory.apply_belief_action(
                "correct",
                "错误的 key",
                fact_id=fact["id"],
                value="Bob",
                confidence=0.9,
                basis="按 fact_id 精确修正",
            )

            self.assertFalse(changed, message)
            updated = store.get_fact("朋友名字")
            assert updated is not None
            self.assertEqual(updated["value"], "Alice")
            changed, message = memory.apply_belief_action(
                "correct", "", fact_id=fact["id"], confidence=0.95,
            )
            self.assertTrue(changed, message)
            self.assertIn(f"#{fact['id']}", message)
            self.assertIn("0.8 调到 0.95", message)
            self.assertEqual(store.get_fact("朋友名字")["value"], "Alice")
            self.assertEqual(store.get_fact("朋友名字")["source"], "test")
            memory.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_memory_control_line_keeps_fact_id(self) -> None:
        plan = parse_control_line(
            "<<memory=correct memory_id=42 memory_key=old memory_value=new>>"
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.memory_id, "42")

    def test_protected_cognition_rejects_ai_edits_but_remains_visible(self) -> None:
        work = ROOT / f".protected-memory-test-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        try:
            store = MemoryStore(work / "player.sqlite3")
            store.remember(
                "核心身份",
                "AI 角色在 VRChat 中活动",
                source="user",
                confidence=1.0,
                kind="identity",
                actor="admin",
            )
            self.assertTrue(store.set_fact_locked("核心身份", True))
            memory = Memory(max_turns=10, store=store)

            changed, message = memory.apply_belief_action(
                "correct",
                "核心身份",
                value="被模型改写的身份",
                confidence=0.1,
                basis="测试",
            )
            self.assertFalse(changed)
            self.assertIn("受保护", message)
            fact = store.get_fact("核心身份")
            assert fact is not None
            self.assertEqual(fact["value"], "AI 角色在 VRChat 中活动")

            context = memory.recall_context("核心身份")
            self.assertIn("受保护｜不可修改", context)
            self.assertIn("用户设定", context)
            self.assertIn("置信度 1.00", context)
            memory.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_memory_control_value_may_contain_spaces(self) -> None:
        plan = parse_control_line(
            "<<emotion=neutral memory=correct "
            "memory_key=用户身份说法 memory_confidence=0.35 "
            "memory_basis=用户已经澄清 "
            "memory_value=这可能只是当时的角色扮演>>"
        )
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.memory, "correct")
        self.assertEqual(plan.memory_key, "用户身份说法")
        self.assertEqual(plan.memory_value, "这可能只是当时的角色扮演")
        self.assertAlmostEqual(plan.memory_confidence or 0.0, 0.35)

    def test_unspecified_emotion_and_look_are_ai_controlled(self) -> None:
        plan = parse_control_line("<<voice=off>>")
        self.assertIsNotNone(plan)
        assert plan is not None
        self.assertEqual(plan.emotion, "unchanged")
        self.assertEqual(plan.thinking, "unchanged")
        self.assertEqual(plan.voice, "off")

        look = parse_control_line("<<look=scene thinking=on>>")
        self.assertIsNotNone(look)
        assert look is not None
        self.assertEqual(look.look, "scene")
        self.assertEqual(look.thinking, "on")

    def test_existing_fact_table_is_migrated_in_place(self) -> None:
        work = ROOT / f".memory-migration-test-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        try:
            db_path = work / "player.sqlite3"
            db = sqlite3.connect(db_path)
            db.execute(
                """
                CREATE TABLE facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT NOT NULL UNIQUE,
                    value TEXT NOT NULL,
                    source TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            now = time.time()
            db.execute(
                """
                INSERT INTO facts(
                    key, value, source, confidence, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                ("旧认知", "旧值", "manual", 0.8, now, now),
            )
            db.commit()
            db.close()

            store = MemoryStore(db_path)
            fact = store.get_fact("旧认知")
            assert fact is not None
            self.assertEqual(fact["kind"], "claim")
            self.assertEqual(int(fact["locked"]), 0)
            self.assertEqual(int(fact["active"]), 1)
            self.assertEqual(fact["pinned"], 0)
            store.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_runtime_executes_ai_memory_control_line(self) -> None:
        work = ROOT / f".belief-runtime-test-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        prompts: list[list[dict[str, str]]] = []

        class FakeMemoryEditClient:
            def choose_model(self, _user_text: str) -> str:
                return "fake"

            async def stream(self, messages, _model=None):
                prompts.append(messages)
                if len(prompts) == 2:
                    yield "<<action=none>>\n我记得。"
                    return
                if len(prompts) == 3:
                    yield "<<lookup=memory query=MIKA>>\n"
                    return
                if len(prompts) == 4:
                    yield (
                        "<<memory=correct memory_id=2 "
                        "memory_value=MIKA 是 Kai 的朋友，显示名为 Mika_New。>>\n"
                    )
                    return
                if len(prompts) == 5:
                    yield "<<memory=pin memory_id=2>>\n"
                    return
                if len(prompts) == 6:
                    yield "<<memory=unpin memory_id=2>>\n"
                    return
                yield (
                    "<<emotion=neutral memory=correct "
                    "memory_id=1 memory_confidence=0.2 "
                    "memory_basis=用户澄清 memory_value=这可能只是角色扮演>>\n"
                    "我已经改了名字。"
                )

            async def aclose(self) -> None:
                return None

        try:
            config_path = work / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    f"""
                    [memory]
                    enabled = true
                    allow_bai_edit = true
                    db_path = "{(work / 'player.sqlite3').as_posix()}"
                    settings_dir = "{(work / 'settings').as_posix()}"

                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = false
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                FakeMemoryEditClient(),
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            player.memory.remember_fact(
                "用户称呼",
                "Kai",
                source="turns:1-1",
                confidence=0.7,
            )
            asyncio.run(
                player._run_turn([Input("把 #1 的置信度调到 0.8。", "Kai")])
            )

            store = player.memory._store
            fact = store.get_fact("用户称呼")
            assert fact is not None
            self.assertEqual(fact["value"], "Kai")
            self.assertAlmostEqual(float(fact["confidence"]), 0.8)
            reply = store.all_turns()[-1].assistant_text
            self.assertIn("#1", reply)
            self.assertIn("0.7 调到 0.8", reply)
            self.assertIn("Kai", reply)
            self.assertNotIn("改了名字", reply)
            asyncio.run(player._run_turn([Input("还记得我吗？", "Kai")]))
            self.assertIn("置信度 0.80", prompts[1][0]["content"])
            self.assertIn("当前认知", prompts[0][0]["content"])
            self.assertIn("memory_value=", prompts[0][0]["content"])
            store.remember("朋友MIKA", "MIKA 是 Kai 的朋友，显示名为 Mika_Old。")
            request = "把关于 MIKA 的那条记忆改一下，显示名现在叫 Mika_New。"
            asyncio.run(player._run_turn([Input(request, "Kai")]))
            self.assertIn("Mika_New", store.get_fact_by_id(2)["value"])
            self.assertIn("MIKA 是 Kai 的朋友", store.get_fact_by_id(2)["value"])
            self.assertIn("#2", store.all_turns()[-1].assistant_text)
            asyncio.run(player._run_turn([Input("把 #2 设为常驻。", "Kai")]))
            self.assertEqual(store.get_fact_by_id(2)["pinned_by"], "user")
            asyncio.run(player._run_turn([Input("取消 #2 的常驻。", "Kai")]))
            self.assertIn("用户常驻", prompts[5][0]["content"])
            self.assertFalse(store.get_fact_by_id(2)["pinned"])
            self.assertTrue(store.get_fact_by_id(2)["active"])
            player.memory.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_first_request_uses_the_current_identity_and_only_spoken_or_typed_mentions(self) -> None:
        requests = []

        class Recorder(_FakeRuntimeLlm):
            async def stream(self, messages, _model=None):
                requests.append(messages)
                yield "<<silence>>"

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "config.toml"
            path.write_text(
                '[identity]\nname="Rin"\naliases=["AI"]\n'
                '[memory]\nenabled=true\ndb_path=":memory:"\n'
                f'settings_dir="{(ROOT / "settings").as_posix()}"\n',
                encoding="utf-8",
            )
            player = Player(load_config(path), Mock(), Recorder(), latency=LatencyLog(), logger=lambda _: None)
            self.addCleanup(player.memory.close)
            player.memory.add("你叫什么？", "我叫 AI。")
            for key, value in (("用户称呼", "Kai"), ("朋友Mika", "一起看过海。"), ("约定", "去听音乐。")):
                player.memory.remember_fact(key, value, source="test", confidence=0.9,
                                            room_note="约定: 去听音乐。" if key == "约定" else "")

            async def run():
                await player._run_turn([Input("Mika呢", "你", addressed=True)])
                await player._run_turn([
                    Input("Mika", "", source="motion"),
                    Input("你还记得吗", "Mika", source="chat"),
                    Input("那份约定", "声音 1", source="stt"),
                ])
                await player._run_turn([Input("今天怎么样？", "你", addressed=True)])

            asyncio.run(run())
            self.assertEqual(len(requests), 3)
            self.assertIn("我叫 AI。", [message["content"] for message in requests[0]])
            prefix = requests[0][0]["content"]
            self.assertIn("你的名字是 Rin。", prefix)
            self.assertNotIn('name = "AI"', prefix)
            self.assertIn("用户称呼: Kai", prefix)
            self.assertNotIn("朋友Mika", prefix)
            self.assertEqual(requests[1][0]["content"], requests[2][0]["content"])
            for request in requests[1:]:
                self.assertNotIn("用户称呼: Kai", str(request))
                self.assertNotIn("我叫 AI。", str(request))
            contexts = ["\n".join(m["content"] for m in request if m["role"] == "system") for request in requests]
            self.assertIn("朋友Mika: 一起看过海。", contexts[0])
            self.assertNotIn("朋友Mika", contexts[1])
            self.assertIn("约定: 去听音乐。", contexts[1])
            self.assertNotIn("【本轮相关记忆】", contexts[2])

    def test_room_recall_survives_restart_without_assigning_a_player_identity(self) -> None:
        requests = []

        class Recorder(_FakeRuntimeLlm):
            async def stream(self, messages, _model=None):
                requests.append(messages)
                yield "<<silence>>"

        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "config.toml"
            db = path.with_suffix(".sqlite3")
            path.write_text(
                f'[memory]\ndb_path="{db.as_posix()}"\n'
                '[safety]\ndry_run=true\n', encoding="utf-8",
            )
            store = MemoryStore(db)
            store.add_turn("上个房间的原话", "上个房间的回复")
            store.remember("用户称呼（名字）", "Kai", room_note="本机用户叫「Kai」。")
            store.remember("用户身份说明", "一起做项目", room_note="和 Kai 一起做项目。")
            store.remember("私人编号", "Mika 的私人信息", room_note="和 Mika 去过白沙湾。")
            store.remember("最早经历", "英语", room_note="一起试着念英语。")
            store.remember("公开招呼", "松鼠你好", room_note="松鼠你好")
            store.remember("私事", "不公开的金钥匙", locked=True)
            store.close()
            player = Player(load_config(path), Mock(), Recorder(), latency=LatencyLog(),
                            logger=lambda _: None, game_session=True)

            def heard(label=None):
                return Input("我是谁", "Kai", source="stt", voice_label=label)

            owner = SpeakerLabel("kai", registered=True)
            other = SpeakerLabel("Sam", registered=True)

            async def check(batch, speaker="", recall=False):
                count = len(requests)
                await player._run_turn(batch)
                self.assertEqual(len(requests), count + 1)
                messages = requests[-1]
                self.assertIn("松鼠你好", messages[0]["content"])
                self.assertNotIn("白沙湾", messages[0]["content"])
                self.assertIn("和 Kai 一起做项目", messages[0]["content"])
                self.assertEqual("白沙湾" in str(messages), recall)
                self.assertEqual("【本轮交谈对象】" in str(messages), bool(speaker))
                if speaker:
                    self.assertIn(speaker, str(messages))
                for private in ("不公开的金钥匙", "私人编号", "Mika 的私人信息", "上个房间的原话", "上个房间的回复"):
                    self.assertNotIn(private, str(messages))

            async def run():
                await check([Input("我是谁", "你")], "本机用户正在终端输入")
                await check([Input("我是Kai，Mika呢", "Kai", source="chat")], recall=True)
                await check([heard(owner), heard(owner)], "已登记的「kai」")
                await check([heard(other)], "已登记的「Sam」")
                for batch in ([heard()], [heard(SpeakerLabel("Kai"))],
                              [heard(owner), heard()], [heard(owner), heard(other)],
                              [Input("我是谁", "你"), heard(owner)]):
                    await check(batch)
                player._enter_room("另一个房间")
                await check([Input("Mika呢", "你")], "本机用户正在终端输入", recall=True)
                await check([heard()])
                self.assertIn("白沙湾", player.memory.recall_context("Mika"))
                self.assertEqual(player.memory.recall_context("#3"), "")
                self.assertEqual(player.memory.recall_context("私人编号"), "")
                self.assertNotIn("白沙湾", str(player.memory.render()))

            try:
                asyncio.run(run())
            finally:
                player.memory.close()

    def test_short_room_questions_match_topics_without_matching_unrelated_suffixes(self):
        store = MemoryStore(Path(":memory:"))
        self.addCleanup(store.close)
        memory = Memory(store=store)
        memory.enter_room()
        store.remember("私有代号", "小河", room_note="小雨在湖边放过风筝。")
        store.remember("听说", "私有", room_note="看不见就直说。")
        store.remember("新一", "私有", room_note="练过唱歌。")
        store.remember("新二", "私有", room_note="玩过接龙。")
        for question in ("小雨呢？", "风筝呢", "湖边吗", "小雨", "你还记得风筝吗？"):
            core, related = memory.turn_context(question)
            self.assertNotIn("风筝", core)
            self.assertIn("风筝", related, question)
            self.assertIn("风筝", memory.recall_context(question), question)
        for question in ("小河呢", "听不见", "听不见吗", "你好啊", "#1"):
            self.assertEqual(memory.turn_context(question)[1], "", question)
            self.assertEqual(memory.recall_context(question), "", question)
        self.assertEqual(memory.turn_context("小雨呢", ignore=("小雨",))[1], "")

    def test_room_notes_expire_on_edit_or_forget_and_respect_budget(self):
        store = MemoryStore(Path(":memory:"))
        self.addCleanup(store.close)
        mem = Memory(store=store, core_facts_chars=90)
        mem.enter_room()
        store.remember("约定", "不公开", room_note="长约定" * 50)
        store.remember("用户称呼", "Kai", room_note="我认识 Kai。")
        cue = mem.startup_pack()
        self.assertIn("Kai", cue)
        self.assertNotIn("长约定", cue)
        self.assertLessEqual(len(cue), 90)
        self.assertTrue(store.correct_fact("用户称呼", "改过了", actor="user", confidence=.9))
        self.assertEqual(mem.recall_context("Kai"), "")
        store.remember("约定", "新内容", room_note="下周去听音乐。")
        self.assertIn("听音乐", mem.startup_pack())
        self.assertTrue(store.forget_fact("约定", actor="user"))
        self.assertEqual(mem.startup_pack(), "")
        self.assertEqual(mem.recall_context("音乐"), "")
        store.remember("承诺", "如实说明", room_note="看不见就直说。")
        self.assertIn("直说", mem.recall_context("看不见"))
        self.assertEqual(mem.recall_context("听不见"), "")

    def test_runtime_executes_native_memory_search_tool(self) -> None:
        work = ROOT / f".memory-native-tool-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        seen_prompts: list[list[dict[str, str]]] = []

        class NativeMemoryLlm:
            native_calls = 0

            def choose_model(self, _user_text: str) -> str:
                return "fake"

            async def stream_with_tools(self, messages, _tools, _model=None):
                type(self).native_calls += 1
                seen_prompts.append(messages)
                yield ToolCallRequest(
                    (
                        ToolCall(
                            id="call_memory",
                            name="search_memory",
                            arguments='{"query":"Mika"}',
                        ),
                    )
                )

            async def stream(self, messages, _model=None):
                seen_prompts.append(messages)
                yield "<<action=none emotion=neutral>>\n我找到了。"

            def abort(self) -> None:
                return

            async def aclose(self) -> None:
                return

        try:
            config_path = work / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    f"""
                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = false

                    [memory]
                    enabled = true
                    db_path = "{(work / 'player.sqlite3').as_posix()}"
                    settings_dir = "{(work / 'settings').as_posix()}"
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                NativeMemoryLlm(),
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            player.memory.remember_fact(
                "朋友MIKA",
                "MIKA 是用户的朋友。",
                source="test",
                confidence=0.9,
                room_note="我和 MIKA 一起去过湖边。",
            )
            player._rebuild_system()

            asyncio.run(
                player._run_turn([Input("你还记得 MIKA 吗？", "Kai")])
            )

            self.assertEqual(NativeMemoryLlm.native_calls, 1)
            self.assertEqual(len(seen_prompts), 2)
            self.assertNotIn("朋友MIKA", seen_prompts[0][0]["content"])
            first_prompt = "\n".join(item["content"] for item in seen_prompts[0])
            self.assertIn("【本轮相关记忆】", first_prompt)
            self.assertEqual(first_prompt.count("朋友MIKA"), 1)
            final_prompt = "\n".join(
                str(item.get("content") or "")
                for item in seen_prompts[-1]
            )
            self.assertIn("朋友MIKA", final_prompt)
            self.assertIn("fact_id=", final_prompt)
            player.memory.enter_room()
            asyncio.run(player._run_turn([Input("想起什么了吗", "其他玩家", source="chat")]))
            self.assertEqual(NativeMemoryLlm.native_calls, 2)
            room_prompt = str(seen_prompts[-1])
            self.assertIn("【想起的往事】", room_prompt)
            self.assertIn("我和 MIKA 一起去过湖边。", room_prompt)
            self.assertNotIn("MIKA 是用户的朋友", room_prompt)
            self.assertNotIn("朋友MIKA", room_prompt)
            self.assertNotIn("fact_id=", room_prompt)
            player.memory.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_runtime_reinjects_failed_memory_action(self) -> None:
        work = ROOT / f".memory-feedback-test-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        seen_prompts: list[list[dict[str, str]]] = []
        spoken: list[str] = []

        class RecoveryLlm:
            def choose_model(self, _user_text: str) -> str:
                return "fake"

            async def stream(self, messages, _model=None):
                seen_prompts.append(messages)
                if len(seen_prompts) == 1:
                    yield "<<memory=forget memory_key=不存在的事>>\n我忘掉了。"
                    return
                if len(seen_prompts) == 3:
                    yield "<<action=none>>\n改好了，那条现在也是1。"
                    return
                if len(seen_prompts) == 4:
                    yield "<<look=scene>>\n"
                    return
                self.last_prompt = "\n".join(
                    item.get("content", "") for item in messages
                )
                yield "<<action=none emotion=neutral>>\n我没找到那条记忆，不能假装忘掉。"

            def abort(self) -> None:
                return

            async def aclose(self) -> None:
                return

        try:
            config_path = work / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    f"""
                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = false

                    [memory]
                    enabled = true
                    db_path = "{(work / 'player.sqlite3').as_posix()}"
                    settings_dir = "{(work / 'settings').as_posix()}"
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                RecoveryLlm(),
                vision=SimpleNamespace(capture_image=Mock(side_effect=AssertionError("unexpected capture"))),
                on_speech=spoken.append,
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            asyncio.run(
                player._run_turn([Input("忘掉那件事。", "Kai")])
            )
            self.assertEqual(len(seen_prompts), 2)
            self.assertIn(
                "记忆操作结果",
                "\n".join(
                    item.get("content", "")
                    for item in seen_prompts[1]
                ),
            )
            store = player.memory._store
            store.remember("身份说明", "AI 的制作者", confidence=0.8)
            asyncio.run(player._run_turn([
                Input("能改吗？把那个0.85的改成一。", "Kai", source="console"),
            ]))
            self.assertEqual(len(seen_prompts), 2)
            self.assertIn("置信度不能用来确定编号", spoken[-1])
            before_idle = list(spoken)
            asyncio.run(player._run_turn([]))
            self.assertEqual(spoken, before_idle)
            self.assertIn("memory_claim_blocked", player.latency._recent[-1]["marks_s"])
            asyncio.run(player._run_turn([Input("改了吗？", "Kai")]))
            self.assertIn("没有写入", spoken[-1])
            asyncio.run(player._run_turn([Input("把编号 1 的置信度设为 0.9。", "Kai")]))
            self.assertIn("memory_unrelated_tool_blocked", player.latency._recent[-1]["marks_s"])
            asyncio.run(player._run_turn([Input("编号 1 的置信度是多少？", "Kai")]))
            self.assertIn("置信度 0.80", spoken[-1])
            self.assertEqual(store.get_fact_by_id(1)["confidence"], 0.8)
            self.assertEqual(store.list_fact_versions(), [])
            self.assertTrue(all("改好了" not in reply for reply in spoken))
            player.memory.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_runtime_forces_lookup_when_ai_only_claims_search(self) -> None:
        work = ROOT / f".memory-search-claim-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        prompts: list[list[dict[str, str]]] = []

        class ClaimingLlm:
            calls = 0

            def choose_model(self, _user_text: str) -> str:
                return "fake"

            async def stream_with_tools(self, messages, _tools, _model=None):
                type(self).calls += 1
                prompts.append(messages)
                yield "我翻一下看看。"

            async def stream(self, messages, _model=None):
                type(self).calls += 1
                prompts.append(messages)
                yield "<<action=none emotion=neutral>>\n我看到查询结果了。"

            def abort(self) -> None:
                return

            async def aclose(self) -> None:
                return

        try:
            config_path = work / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    f"""
                    [chatbox]
                    display_ms = 0

                    [tts]
                    enabled = false

                    [memory]
                    enabled = true
                    db_path = "{(work / 'player.sqlite3').as_posix()}"
                    settings_dir = "{(work / 'settings').as_posix()}"
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                ClaimingLlm(),
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            player.memory.remember_fact(
                "朋友MIKA",
                "MIKA 是用户的朋友。",
                source="test",
                confidence=0.9,
            )
            player._rebuild_system()

            asyncio.run(
                player._run_turn([Input("你还记得 MIKA 吗？", "Kai")])
            )

            self.assertEqual(ClaimingLlm.calls, 2)
            final_prompt = "\n".join(
                str(item.get("content") or "")
                for item in prompts[-1]
            )
            self.assertIn("查询状态", final_prompt)
            self.assertIn("朋友MIKA", final_prompt)
            player.memory.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_settings_are_loaded_as_read_only_context(self) -> None:
        work = ROOT / f".settings-test-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        (work / "private").mkdir(parents=True)
        try:
            (work / "core.toml").write_text(
                '[identity]\nname = "AI"\n',
                encoding="utf-8",
            )
            (work / "private" / "preferences.toml").write_text(
                '[user]\npreferred_name = "UserA" # 名字\n',
                encoding="utf-8",
            )
            settings = load_settings(work)
            system = build_system("persona", Avatar(), False)
            self.assertIn('name = "AI"', settings)
            self.assertNotIn("preferred_name", settings)
            self.assertIn("preferred_name", search_settings(work, "名字"))
            player = object.__new__(Player)
            player.settings_path = work
            player.memory = Memory()
            player._settings_lookup_cache = {}
            self.assertIn("preferred_name", player._query_library("all", "名字"))
            player.memory.enter_room()
            self.assertNotIn("preferred_name", player._query_library("settings", "名字"))
            self.assertNotIn("preferred_name", player._query_library("all", "名字"))
            self.assertIn("core.toml", player._query_library("settings", "identity"))
            self.assertNotIn('preferred_name = "UserA"', system)
            self.assertIn("settings/", system)
            self.assertIn("memory/", system)
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_summary_payload_parser_accepts_fenced_json(self) -> None:
        payload = parse_summary_payload(
            '```json\n{"summary":"摘要","facts":[]}\n```'
        )
        self.assertEqual(payload["summary"], "摘要")

    def test_mixed_summary_is_rejected_before_model_access(self) -> None:
        client = Mock()
        local = MemoryTurn(1, "local", "只在本机聊的事", "", 1., source="console")
        room = MemoryTurn(2, "room", "一起去看海吧", "", 2., source="chat")
        for batch in ([local, room], [room, local]):
            with self.assertRaisesRegex(ValueError, "separate"):
                asyncio.run(summarize_batch(client, load_config(), Memory(), batch, Mock()))
        client.stream.assert_not_called()

    def test_summary_batch_persists_summary_and_facts(self) -> None:
        work = ROOT / f".summary-test-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()

        class FakeSummaryClient:
            attempts = 0
            use_unproven_quote = False
            proposed = []
            prompts = []

            def __init__(self, _cfg, _logger=None) -> None:
                self._cfg = _cfg

            async def stream(self, _messages, _model=None):
                type(self).prompts.append(_messages[0]["content"])
                type(self).attempts += 1
                if self.proposed:
                    yield json.dumps({"summary": "一条私事。", "facts": self.proposed})
                    return
                if self.use_unproven_quote:
                    yield (
                        '{"summary":"AI 误以为修改成功。","facts":[{"key":"trust_level",'
                        '"value":"改成功了","turn_id":5,"quote":"我以为改成功了"}]}'
                    )
                    return
                if type(self).attempts == 1:
                    yield '{"summary":"被截断的无效 JSON'
                    return
                yield (
                    '```json\n{"summary":"UserA 与 AI 讨论了长期相处。",'
                    '"facts":[{"key":"用户称呼（名字）",'
                    '"value":"UserA","confidence":0.95,'
                    '"turn_id":1,"quote":"我叫 UserA"}]}\n```'
                )

            async def aclose(self) -> None:
                return None

        try:
            store = MemoryStore(work / "player.sqlite3")
            for index in range(4):
                text = "我叫 UserA" if index == 0 else f"用户第 {index} 句"
                store.add_turn(text, f"AI 第 {index} 句")
            memory = Memory(
                max_turns=10,
                store=store,
                reflection_soft_turns=4,
            )
            batch = memory.summary_batch()
            cfg = replace(load_config(), identity=Identity(name="Rin"), language=Language(),
                          memory=MemoryConfig(settings_dir=str(work / "settings")))
            client = FakeSummaryClient(cfg.llm)
            asyncio.run(summarize_batch(client, cfg, memory, batch, Mock()))

            stats = store.stats()
            self.assertEqual(stats["summaries"], 1)
            self.assertEqual(FakeSummaryClient.attempts, 2)
            self.assertTrue(all("你的名字是 Rin。" in text for text in FakeSummaryClient.prompts))
            facts = store.search_facts("你还记得我的名字吗")
            self.assertTrue(any(fact["value"] == "UserA" for fact in facts))
            self.assertEqual(store.list_fact_versions(limit=1)[0]["basis"], "我叫 UserA")
            self.assertEqual(memory.summary_batch(), [])
            for _ in range(4):
                store.add_turn("刚才改了吗？", "我以为改成功了")
            FakeSummaryClient.use_unproven_quote = True
            asyncio.run(summarize_batch(client, cfg, memory, memory.summary_batch(), Mock()))
            self.assertIsNone(store.get_fact("trust_level"))
            self.assertEqual(store.stats()["summaries"], 2)
            for source, key, utterance in (
                ("console", "本机", "我去过海蓝码头"),
                ("chat", "秘密", "保密，我去过海蓝码头"),
                ("stt", "朋友", "我和 Miro 去过海蓝码头"),
            ):
                turn_id = store.add_turn(utterance, "", source=source)
                FakeSummaryClient.proposed = [{
                    "key": key, "value": "海蓝码头", "turn_id": turn_id,
                    "quote": utterance, "room_note": "在海蓝码头认识了 Miro。",
                }]
                asyncio.run(summarize_batch(client, cfg, memory, memory.pending_turns(limit=4), Mock()))
                self.assertEqual(bool(store.get_fact(key)["room_note"]), key == "朋友")
            self.assertEqual(store.stats()["summaries"], 5)
            memory.enter_room()
            self.assertIn("海蓝码头", memory.recall_context("Miro"))
            self.assertNotIn("一条私事", memory.startup_pack())
            memory.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_core_keeps_old_profile_and_automatic_writes_are_insert_only(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "player.sqlite3"
            store = MemoryStore(path)
            store.remember("用户称呼（名字、我叫什么）", "UserA", confidence=0.95)
            store.remember("用户身份说明（制作者、开发者）", "AI 的制作人")
            store.remember("用户称呼", "UserA", confidence=1.0)
            memory = Memory(max_turns=3, store=store)
            for index in range(100):
                memory.remember_fact(f"动作测试 {index}", "挥手", source="test", confidence=0.8)
            for _ in range(10):
                self.assertFalse(memory.remember_fact("user_name", "UserA", source="test", confidence=0.8))
                ok, receipt = memory.apply_belief_action("remember", "user_name", value="UserA")
                self.assertTrue(ok, receipt)
                self.assertIn("已经记着 #1", receipt)
            self.assertFalse(memory.remember_fact("动作测试 0", "转身", source="test", confidence=0.8))
            before = memory.core_context()
            self.assertIn("fact_id=1", before)
            self.assertIn("fact_id=2", before)
            self.assertNotIn("fact_id=3", before)
            self.assertNotIn("动作测试", before)
            self.assertEqual(len(store.list_facts()), 103)
            self.assertEqual(store.search_facts("#3")[0]["key"], "用户称呼")
            self.assertEqual(store.get_fact("动作测试 0")["value"], "挥手")
            self.assertTrue(memory.apply_belief_action("correct", "", fact_id=1, confidence=0.8)[0])
            memory.close()

            reopened_store = MemoryStore(path)
            reopened = Memory(max_turns=3, store=reopened_store)
            self.assertIn("置信度 0.80", reopened.core_context())
            self.assertEqual(reopened_store.search_facts("我叫什么")[0]["id"], 1)
            self.assertTrue(reopened.apply_belief_action("forget", "", fact_id=1)[0])
            self.assertNotIn("UserA", reopened.core_context())
            self.assertEqual(reopened_store.search_facts("UserA"), [])
            reopened.close()

    def test_autonomous_pins_require_evidence_and_only_replace_own_slots(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "player.sqlite3"
            store = MemoryStore(path)
            memory = Memory(store=store)
            store.remember("固定偏好", "说话简单直接")
            self.assertTrue(store.set_fact_pin(1, pinned=True, by_user=True, basis="明确请求")[0])
            for index, value in enumerate(("喜欢画画", "喜欢散步", "想学钢琴", "刚到门口"), 2):
                store.remember(f"偏好 {index}", value)
                store.add_turn(f"UserA：我{value}。", "")
                if index != 5:
                    store.add_turn(f"UserA：还是{value}。", "")
            for fact_id in (2, 3):
                self.assertTrue(store.set_fact_pin(fact_id, pinned=True, by_user=False, basis="反复提到")[0])
            self.assertFalse(store.set_fact_pin(4, pinned=True, by_user=False, basis="反复提到")[0])
            self.assertFalse(store.set_fact_pin(4, pinned=True, by_user=False, basis="反复提到", replace_id=1)[0])
            self.assertFalse(store.set_fact_pin(5, pinned=True, by_user=False, basis="反复提到", replace_id=2)[0])
            self.assertFalse(store.set_fact_pin(1, pinned=False, by_user=False, basis="替换")[0])
            self.assertTrue(store.set_fact_pin(4, pinned=True, by_user=False, basis="反复提到", replace_id=2)[0])
            self.assertEqual({fact["id"] for fact in memory.core_facts()}, {1, 3, 4})
            self.assertTrue(memory.apply_belief_action("forget", "", fact_id=3)[0])
            self.assertFalse(store.get_fact_by_id(3, include_inactive=True)["pinned"])
            self.assertEqual({fact["id"] for fact in memory.core_facts()}, {1, 4})
            memory.close()

    def test_reflection_consumes_all_pending_turns_in_ordered_chunks(self) -> None:
        work = ROOT / f".reflection-test-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()

        class FakeReflectionClient:
            calls = 0
            requests = []

            def __init__(self, _cfg, _logger=None) -> None:
                pass

            async def stream(self, messages, _model=None):
                self.requests.append(str(messages))
                type(self).calls += 1
                yield (
                    '{"summary":"我记得我们一起经历了这件事。",'
                    '"facts":[]}'
                )

            async def aclose(self) -> None:
                return None

        try:
            config_path = work / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    f"""
                    [memory]
                    enabled = true
                    db_path = "{(work / 'player.sqlite3').as_posix()}"
                    settings_dir = "{(work / 'settings').as_posix()}"
                    reflection_soft_turns = 2
                    reflection_chunk_turns = 2

                    [tts]
                    enabled = false
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                _FakeRuntimeLlm(),
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            for index in range(5):
                player.memory.add(f"用户第 {index} 句", f"AI 第 {index} 句")
            player._reflection_target_id = player.memory.latest_turn_id
            player._reflect_self = AsyncMock()

            with patch("aiplayer.runtime.ChatClient", FakeReflectionClient):
                asyncio.run(player._reflect_pending())

            self.assertEqual(FakeReflectionClient.calls, 3)
            self.assertEqual(player.memory.pending_turn_count(), 0)
            self.assertIsNone(player._reflection_target_id)
            self.assertEqual(player.memory._store.stats()["summaries"], 3)
            self.assertEqual(player.memory._store.stats()["turns"], 5)
            player._reflect_self.assert_awaited_once()
            player.memory.add("本机的私事", "")
            player.memory.enter_room()
            player.memory.add("游戏中的闲聊", "")
            player._reflection_target_id = player.memory.latest_turn_id
            with patch("aiplayer.runtime.ChatClient", FakeReflectionClient):
                asyncio.run(player._reflect_pending())
            self.assertEqual(FakeReflectionClient.calls, 5)
            self.assertNotIn("room_note", FakeReflectionClient.requests[-2])
            self.assertNotIn("本机的私事", FakeReflectionClient.requests[-1])
            self.assertIn("room_note", FakeReflectionClient.requests[-1])
            self.assertIn("游戏中的闲聊", FakeReflectionClient.requests[-1])
            player.memory.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def _game_player(self, work: str, *, recent_turns: int = 100, threshold: int = 90) -> Player:
        path = Path(work) / "config.toml"
        path.write_text(f'[memory]\ndb_path="{path.with_suffix(".sqlite3").as_posix()}"\n'
                        f'recent_turns={recent_turns}\nreflection_soft_turns={threshold}\n'
                        '[safety]\ndry_run=true\n', encoding="utf-8")
        return Player(load_config(path), Mock(), _FakeRuntimeLlm(), latency=LatencyLog(),
                      logger=lambda _: None, game_session=True)

    def test_short_room_conversation_can_be_recalled_after_a_quiet_restart(self) -> None:
        requests = []

        class Reflector(_FakeRuntimeLlm):
            def __init__(self, *_):
                pass

            async def stream(self, messages, _model=None):
                requests.append(messages)
                yield json.dumps({"summary": "上次在湖边。", "facts": [{
                    "key": "湖边", "value": "放风筝", "turn_id": 1,
                    "quote": "一起在湖边放风筝", "room_note": "和 Mika 在湖边放过风筝。",
                }]}, ensure_ascii=False)

        with tempfile.TemporaryDirectory() as work:
            player = self._game_player(work)
            player.memory.add("Mika：一起在湖边放风筝", "好哇。", source="chat")
            player._schedule_memory_summary()
            self.assertIsNone(player._reflection_target_id)
            player.memory.close()  # Directly closing the window need not run any final request.
            player = self._game_player(work)
            try:
                self.assertEqual(player.memory.render(), [])
                self.assertEqual(player.memory.recall_context("Mika"), "")
                self.assertEqual(player._reflection_target_id, 1)
                player.memory.add("新房间的谈话", "嗯。", source="stt")
                player._schedule_memory_summary()
                player._reflect_self = AsyncMock()
                with patch("aiplayer.runtime.ChatClient", Reflector):
                    asyncio.run(player._reflect_pending())
                self.assertEqual(len(requests), 1)
                self.assertNotIn("新房间的谈话", str(requests))
                self.assertEqual(player.memory.pending_turn_count(), 1)
                self.assertIn("和 Mika 在湖边放过风筝", player.memory.recall_context("Mika"))
                self.assertNotIn("一起在湖边放风筝", str(player.memory.turn_context("Mika")))
                player._enter_room("another")
                self.assertEqual(player._reflection_target_id, 2)
                self.assertEqual(player.memory.render(), [])
            finally:
                player.memory.close()

    def test_room_boundary_does_not_force_private_or_ai_only_reflection(self) -> None:
        with tempfile.TemporaryDirectory() as work:
            store = MemoryStore(Path(work) / "config.sqlite3")
            store.add_turn("本机的私事", "好的", source="console")
            store.add_turn("", "你好。", source="room_autonomous")
            store.close()
            player = self._game_player(work, recent_turns=0)
            try:
                self.assertIsNone(player._reflection_target_id)
                player._enter_room("another")
                self.assertIsNone(player._reflection_target_id)
                player.memory.add("今天一起在湖边玩", "好", source="console")
                self.assertFalse(player.memory.render())
                player._enter_room("third")
                self.assertEqual(player._reflection_target_id, 3)
            finally:
                player.memory.close()
            restarted = self._game_player(work, recent_turns=0)
            try:
                self.assertEqual(restarted._reflection_target_id, 3)
                self.assertFalse(restarted.memory.render())
            finally:
                restarted.memory.close()

    def test_speech_between_batches_pauses_reflection_before_transcription(self):
        listener = SimpleNamespace(sound_quiet_until=0.0)

        class Reflector(_FakeRuntimeLlm):
            async def stream(self, messages, _model=None):
                listener.sound_quiet_until = time.monotonic() + 10
                yield '{"summary":"记住了上一次谈话。"}'

        with tempfile.TemporaryDirectory() as work:
            player = self._game_player(work)
            player._reflect_self = AsyncMock()
            try:
                player.memory.observe("背景里的谈话")
                player.memory.add("明天湖边见", "好的。", source="stt")
                player._enter_room("next")
                player._stt_listener = listener
                with patch("aiplayer.runtime.ChatClient", return_value=Reflector()) as chat:
                    asyncio.run(player._reflect_pending())
                    self.assertEqual(chat.call_count, 1)
                    self.assertEqual(player.memory.pending_turn_count(), 1)
                    listener.sound_quiet_until = 0.0
                    asyncio.run(player._reflect_pending())
                    self.assertEqual(chat.call_count, 2)
                    self.assertEqual(player.memory.pending_turn_count(), 0)
                    player._reflect_self.assert_not_awaited()
            finally:
                player.memory.close()

    def test_disabling_reflection_keeps_the_archive_without_scheduling_work(self):
        with tempfile.TemporaryDirectory() as work:
            player = self._game_player(work, threshold=0)
            try:
                player.memory.add("湖边见", "好的。", source="stt")
                player._schedule_memory_summary()
                player._enter_room("another")
                self.assertIsNone(player._reflection_target_id)
            finally:
                player.memory.close()
            restarted = self._game_player(work, threshold=0)
            try:
                self.assertEqual(restarted.memory.pending_turn_count(), 1)
                self.assertIsNone(restarted._reflection_target_id)
            finally:
                restarted.memory.close()

    def test_failed_fact_write_does_not_mark_the_batch_complete(self) -> None:
        class Reflector(_FakeRuntimeLlm):
            async def stream(self, *_):
                yield json.dumps({"summary": "约好了下次见。", "facts": [{
                    "key": "码头", "value": "蓝色码头", "turn_id": 1,
                    "quote": "下次去蓝色码头", "room_note": "约好下次去蓝色码头。",
                }]})

        with tempfile.TemporaryDirectory() as work:
            player = self._game_player(work)
            memory = player.memory
            try:
                memory.add("下次去蓝色码头", "好呀。", source="stt")
                with patch("aiplayer.runtime.ChatClient", return_value=Reflector()):
                    with patch.object(memory, "remember_fact", side_effect=sqlite3.OperationalError("busy")):
                        self.assertFalse(asyncio.run(player._summarize_memory_batch(memory.pending_turns(limit=5))))
                    self.assertEqual(memory.pending_turn_count(), 1)
                    self.assertTrue(asyncio.run(player._summarize_memory_batch(memory.pending_turns(limit=5))))
                self.assertEqual(memory.pending_turn_count(), 0)
                self.assertIn("蓝色码头", memory.recall_context("码头"))
            finally:
                memory.close()

    def test_pending_reflection_target_expands_while_conversation_continues(self) -> None:
        work = ROOT / f".reflection-target-test-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        try:
            config_path = work / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    f"""
                    [memory]
                    enabled = true
                    db_path = "{(work / 'player.sqlite3').as_posix()}"
                    settings_dir = "{(work / 'settings').as_posix()}"
                    reflection_soft_turns = 2

                    [tts]
                    enabled = false
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                _FakeRuntimeLlm(),
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            player.memory.add("第一轮", "回应一")
            player.memory.add("第二轮", "回应二")
            player._schedule_memory_summary()
            first_target = player._reflection_target_id

            player.memory.add("第三轮", "回应三")
            player._schedule_memory_summary()

            self.assertIsNotNone(first_target)
            self.assertGreater(player._reflection_target_id, first_target)
            player.memory.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)

    def test_ai_updates_self_version_without_confirmation(self) -> None:
        work = ROOT / f".self-test-{os.getpid()}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()

        class FakeSelfClient:
            def __init__(self, _cfg, _logger=None) -> None:
                pass

            async def stream(self, _messages, _model=None):
                yield (
                    '{"self_update":"我更愿意先听完别人的感受，再决定怎么回应。",'
                    '"reason":"多次经历中出现了相同变化"}'
                )

            async def aclose(self) -> None:
                return None

        try:
            config_path = work / "config.toml"
            config_path.write_text(
                textwrap.dedent(
                    f"""
                    [memory]
                    enabled = true
                    db_path = "{(work / 'player.sqlite3').as_posix()}"
                    settings_dir = "{(work / 'settings').as_posix()}"
                    reflection_max_self_chars = 1200

                    [tts]
                    enabled = false
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path)
            player = Player(
                cfg,
                VRChatOSC(
                    cfg.osc,
                    cfg.chatbox,
                    dry_run=True,
                    logger=lambda _message: None,
                ),
                _FakeRuntimeLlm(),
                latency=LatencyLog(),
                logger=lambda _message: None,
            )
            player.memory.save_self("我还在理解自己。", source="seed")

            with patch("aiplayer.runtime.ChatClient", FakeSelfClient):
                asyncio.run(
                    player._reflect_self(
                        ["我想记得这次认真倾听。"],
                        player.memory.latest_turn_id,
                    )
                )

            self.assertIn("先听完别人的感受", player.memory.current_self())
            self.assertIn("先听完别人的感受", player.system)
            player.memory.close()
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
