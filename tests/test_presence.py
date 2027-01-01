import asyncio
import time
import tempfile
from dataclasses import replace
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiplayer.brain.llm import LLMError
from aiplayer.brain.motion_request import MotionRequest, preserve_turn_units
from aiplayer.brain.presence import AttentionFocus, Presence
from aiplayer.brain.prompt import coordinated_pose_instructions
from aiplayer.config import Avatar, load_config
from aiplayer.latency import LatencyLog, TurnTrace
from aiplayer.motion.contact import ContactTarget
from aiplayer.motion.controller import DispatchReceipt
from aiplayer.motion.plan import parse_control_line
from aiplayer.motion.posture import BalanceGoal
from aiplayer.osc import VRChatOSC
from aiplayer.perception.logtail import LogEvent
from aiplayer.runtime import Input, Player, State
from aiplayer.speech.speakers import SpeakerLabel


def record_pose(player, detail, *, requested=False):
    trace = TurnTrace(turn_id=1, user_text="抬手" if requested else "")
    receipt = DispatchReceipt(requested=("pose_path",), dispatched=("pose_path",), details=(f"pose_path={detail}",))
    trace.record_action(receipt, {"pose_path"}, [])
    player.motion_history.record(trace)


class ScriptedLlm:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.messages = []

    def choose_model(self, text):
        return "offline"

    async def stream(self, messages, model=None):
        self.messages.append(messages)
        yield next(self.replies)

    async def aclose(self):
        pass


class PresenceTests(unittest.IsolatedAsyncioTestCase):
    def test_listening_posture_relaxes_without_forgetting_the_topic(self):
        p = Presence(0)
        p.focus = AttentionFocus("listen", "等你讲完", 1.)
        p.update(1.5, audio_active=False, busy=False, last_heard=1.)
        self.assertTrue(p.listening)
        p.update(8., audio_active=False, busy=False, last_heard=1.)
        self.assertFalse(p.listening)
        self.assertEqual(p.focus.subject, "等你讲完")
        p.update(9., audio_active=True, busy=False, last_heard=1.)
        self.assertTrue(p.listening)

    async def test_quiet_body_retains_the_reply_but_not_a_previous_request(self):
        player = self.player("<<action=none>>\n刚才那件事让我笑了。")
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(["<<silence>>"] * 3)
        player.feed("再说一次那个铁路笑话")
        await player._run_turn([player.inputs.get_nowait()])
        feedback = Input("休息", "", source="motion", quiet_body_review=True)

        async def context():
            await player._run_motion_turn([feedback], background=True)
            return "\n".join(m["content"] for m in player._body_llm.messages[-1])

        first = await context()
        self.assertIn("刚才那件事让我笑了", first)
        self.assertNotIn("铁路笑话", first)
        player.conversation.last_spoke_at -= 60
        self.assertNotIn("刚才那件事让我笑了", await context())
        player.conversation.last_spoke_at = time.monotonic()
        player.memory.add("", "这个话题不要自问自答")
        self.assertNotIn("不要自问自答", await context())

    async def test_motion_answer_is_not_a_new_task_for_the_body(self):
        player = self.player("好，挥给你看。",
                             "<<pose_path=650:right_arm:0.6:0.4/350:right_arm:0.62:0.7/"
                             "370:right_arm:0.6:0.4/release>>\n看这边。",
                             "刚才挥了，没看清吗？", "我更喜欢草地。",
                             avatar=Avatar(right_arm_axes=("Lift", "Bend", "Wrist")))
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(["<<silence>>"] * 5)
        player._on_stt_transcript("能挥挥手吗？", "zh")
        await player._run_turn([player.inputs.get_nowait()])
        report = player.latency._recent[-1]
        self.assertIn("missing_action_retry", report["marks_s"])
        self.assertEqual([a["dispatched"] for a in report["actions"]], [["pose_path"]])
        self.assertEqual(len(player.llm.messages), 2)

        async def review():
            await player._run_motion_turn([Input("休息后活动", "", source="motion", quiet_body_review=True)],
                                          background=True)
            return [m["content"] for m in player._body_llm.messages[-1] if m["role"] == "assistant"]

        for _ in range(3):
            self.assertEqual(await review(), [])
        player.feed("你挥手了吗？")
        await player._run_turn([player.inputs.get_nowait()])
        self.assertEqual(await review(), [])
        player.feed("你喜欢沙滩还是草地？")
        await player._run_turn([player.inputs.get_nowait()])
        self.assertEqual(await review(), ["我更喜欢草地。"])

    def test_wave_distinguishes_other_gestures_and_the_requested_side(self):
        avatar = Avatar(gesture_params={"wave": "Wave", "nod": "Nod"})
        request = MotionRequest.parse(["能挥挥手吗？"])
        preset = parse_control_line("<<gesture=wave>>")
        self.assertEqual(request.review(preset, avatar), (True, False))
        self.assertEqual(request.review(parse_control_line("<<gesture=nod>>"), avatar), (False, True))
        self.assertNotIn("gesture", request.hint(Avatar()))
        self.assertIn("gesture=wave", request.hint(avatar))
        right = parse_control_line("<<right_arm=500:.6:.4:0/350:.6:.7:0/350:.6:.4:0>>")
        for text, ok in (("用右手挥一挥。", True), ("用左手挥挥", False), ("双手挥挥", False)):
            sided = MotionRequest.parse([text])
            self.assertTrue(sided.waves)
            self.assertEqual(sided.review(right, avatar), (ok, not ok))
            self.assertEqual(sided.review(preset, avatar), (False, True))

    async def test_user_pose_gets_its_own_rest_interval_before_the_next_idle_choice(self):
        player = self.player("<<silence pose_path=450:right_arm:0.6:0.3:0/release>>",
                             avatar=Avatar(right_arm_axes=("Lift", "Bend", "Wrist")))
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(["<<silence>>"])
        player.motion.last_review_at = time.monotonic() - 90
        player.motion.request("上个活动的空闲机会", quiet=True)
        player.feed("请抬起右手")
        await player._run_turn([player.inputs.get_nowait()])
        self.assertIsNone(player.motion.feedback)
        self.assertGreater(player.motion.reserved_until, time.monotonic())
        async with asyncio.timeout(3):
            while player.dispatcher.finite_motion_active:
                await asyncio.sleep(.01)
        now = time.monotonic()
        player.motion.review_if_idle(now, player.cfg.attention.body_review_seconds)
        self.assertIsNone(player.motion.feedback)
        player.motion.review_if_idle(now + 90, player.cfg.attention.body_review_seconds)
        self.assertTrue(player.motion.feedback.quiet_body_review)

    async def test_release_closes_the_activity_and_supersedes_an_old_settlement(self):
        wave = "activity=肩旁挥手 pose_path=450:right_arm:.6:.3:0/350:right_arm:.6:.6/350:right_arm:.6:.3/release"
        player = self.player(f"<<silence {wave}>>", f"<<focus=act:挥手 {wave}>>\n嗨。",
                             avatar=Avatar(right_arm_axes=("Lift", "Bend", "Wrist")))
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(())
        listening = AttentionFocus("listen", "故事的结尾", time.monotonic())
        player.presence.focus = listening
        player.presence.activity = AttentionFocus("act", "摸耳朵", time.monotonic())
        player._on_motion_settled("上一段动作")
        player.feed("请挥挥手")
        await player._run_turn([player.inputs.get_nowait()])
        self.assertIsNone(player.motion.feedback)
        self.assertIsNone(player.presence.activity)
        self.assertIs(player.presence.focus, listening)
        self.assertTrue(player.dispatcher.finite_motion_active)
        player.feed("再挥挥手")
        await player._run_turn([player.inputs.get_nowait()])
        self.assertIsNone(player.presence.activity)
        self.assertIsNone(player.presence.focus)
        self.assertEqual(player.presence.speech_review.kind, "review")

    async def test_body_followup_does_not_replay_a_dispatched_request_or_push_the_camera_down(self):
        avatar = Avatar(neck_horizontal_param="Yaw", neck_vertical_param="Pitch")
        player = self.player("<<silence move=back:normal:300>>", allow_move=True, avatar=avatar)
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(["<<silence head=down:soft:700>>", "<<silence head=down:soft:600>>"])
        player.feed("然后下转。")
        await player._run_turn([player.inputs.get_nowait()])
        for _ in range(2):
            await player._run_motion_turn([Input("动作收尾", "", source="motion")], background=True)
            self.assertNotIn("然后下转", str(player._body_llm.messages[-1]))
            self.assertEqual(player.latency._recent[-1]["actions"][0]["dispatched"], ["neck"])
        await asyncio.wait_for(player.dispatcher._motion_task, 2.)
        self.assertTrue(any(addr == "/avatar/parameters/Pitch" and args[0] < 0
                            for _, addr, args in player.osc.sent))
        self.assertFalse(any(addr == "/input/LookVertical" and args[0] for _, addr, args in player.osc.sent))

    async def test_body_keeps_yaw_and_gaze_in_paths_but_only_dialogue_can_tilt_camera(self):
        player = self.player("<<silence head=down:soft:150>>", avatar=Avatar(capabilities={"gaze": True}))
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(["<<silence motion_path=head:left-down:normal:170/"
                                         "head:up:soft:130/gaze:down:soft:160>>"])
        await player._run_motion_turn([Input("环视", "", source="motion")], background=True)
        await asyncio.wait_for(player.dispatcher._motion_task, 2.)
        self.assertTrue(any(addr == "/input/LookHorizontal" and args[0] < 0 for _, addr, args in player.osc.sent))
        self.assertFalse(any(addr == "/input/LookVertical" and args[0] for _, addr, args in player.osc.sent))
        player.feed("把镜头往下看")
        await player._run_turn([player.inputs.get_nowait()])
        await asyncio.wait_for(player.dispatcher._motion_task, 2.)
        self.assertTrue(any(addr == "/input/LookVertical" and args[0] < 0 for _, addr, args in player.osc.sent))

    async def test_angle_format_is_repaired_before_dispatch_and_only_used_once(self):
        player = self.player("<<action=none>>\n我试一下。")
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(["<<silence head=right:180deg:900>>", "<<silence head=right:180deg>>",
                                         "<<silence>>"])
        player.feed("替我转半圈")
        await player._run_turn([player.inputs.get_nowait()])
        feedback = Input("准备动作", "", source="motion")
        player.dispatcher.note_avatar_parameter("AngularY", 0.)
        await player._run_motion_turn([feedback], background=True)
        self.assertTrue(player.dispatcher.tracking_turn)
        self.assertIn("body_format_retry", player.latency._recent[-1]["marks_s"])
        self.assertEqual(player.latency._recent[-1]["actions"], [
            {"dispatched": ["view"], "details": ["head=right:180deg"], "blocked": {}}])
        self.assertIn("替我转半圈", str(player._body_llm.messages[0]))
        await player._run_motion_turn([feedback], background=True)
        self.assertNotIn("替我转半圈", str(player._body_llm.messages[-1]))

    async def test_queued_motion_request_waits_for_its_own_dialogue_turn(self):
        player = self.player("<<action=none>>\n在的。", "<<silence>>", "<<silence>>")
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm([])
        player.feed("你在吗？")
        self.assertIsNone(player.motion.waiting_for)
        player.feed("请向左转80度")
        player.feed("双手合十")
        first, second, third = [player.inputs.get_nowait() for _ in range(3)]
        second.ts = third.ts
        player._on_osc("/avatar/change", ["avtr_new"])
        self.assertIs(player.motion.waiting_for, third)
        await player._run_turn([first])
        await player._run_turn([second])
        self.assertIs(player.motion.waiting_for, third)
        await player._run_turn([third])
        self.assertIsNone(player.motion.waiting_for)

    async def test_avatar_change_discards_inflight_pose_and_replans_without_losing_partner(self):
        player = self.player("<<action=none>>\n我在听。")
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player._run_turn([Input("在吗？", "甲", source="chat", addressed=True)])
        record_pose(player, "旧模型上的动作", requested=True)
        self.assertIn("旧模型上的动作", player.motion_history.for_dialogue())
        replanned = asyncio.Event()

        class ChangingAvatar(ScriptedLlm):
            async def stream(self, messages, model=None):
                self.messages.append(messages)
                if len(self.messages) == 1:
                    player._on_osc("/avatar/change", ["avtr_new"])
                    yield "<<silence head=left:normal:150>>"
                else:
                    replanned.set()
                    yield "<<silence>>"

        player._body_llm = ChangingAvatar(())
        player.cfg = replace(player.cfg, attention=replace(player.cfg.attention, body_review_seconds=1))
        body = asyncio.create_task(player._body_loop())
        try:
            await asyncio.wait_for(replanned.wait(), 2)
            self.assertIn("Avatar 已切换", str(player._body_llm.messages[1]))
            self.assertFalse(any(addr == "/input/LookHorizontal" and args[0] for _, addr, args in player.osc.sent))
            self.assertEqual(player.motion_history.for_dialogue(), "")
            self.assertEqual(player.motion_history.last_request(time.monotonic()), "")
            self.assertEqual(player.conversation.last_partner, ("chat", "甲"))
        finally:
            body.cancel()
            await asyncio.gather(body, return_exceptions=True)

    async def test_pending_pose_survives_hearing_a_request_until_dialogue_commits(self):
        player = self.player("<<silence>>", "<<gaze=left:soft:150>>\n好，不过我现在不想动。",
                             "<<silence pose_path=500:right_arm:0.6:0.2:0/release>>",
                             avatar=Avatar(right_arm_axes=("Lift", "Bend", "Wrist"), capabilities={"gaze": True}))
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(("<<silence pose_path=600:right_arm:0.25:0.3:0/hold:2100>>",
                                        "<<silence pose_path=500:right_arm:0.4:0.2:0/release>>"))
        await player._run_motion_turn([Input("休息后活动", "", source="motion")], background=True)
        handoff = player.dispatcher._pose_handoff
        self.assertIsNotNone(handoff)
        player.dispatcher._advance_pose_handoff(handoff.end - 1)
        player._on_stt_transcript("能挥挥手吗？", "zh")
        ambient = player.inputs.get_nowait()
        self.assertIsNone(player.motion.waiting_for)
        self.assertTrue(player.dispatcher.can_continue_pose(handoff.started))
        await player._run_turn([ambient])
        player.feed("你能挥手吗？")
        loop = asyncio.create_task(player._body_loop())
        try:
            async with asyncio.timeout(1):
                while not handoff.following:
                    await asyncio.sleep(.01)
            await player._run_turn([player.inputs.get_nowait()])
            self.assertEqual(len(player.llm.messages), 2)
            self.assertIs(player.dispatcher._pose_handoff, handoff)
            self.assertEqual(player.latency._recent[-1]["actions"][0]["dispatched"], ["gaze"])
            self.assertIn("requested_motion_not_sent", player.latency._recent[-1]["marks_s"])
            player.feed("请抬起右手")
            await player._run_turn([player.inputs.get_nowait()])
            self.assertIsNone(player.dispatcher._pose_handoff)
            self.assertEqual(player.latency._recent[-1]["actions"][0]["dispatched"], ["pose_path"])
        finally:
            loop.cancel()
            await asyncio.gather(loop, return_exceptions=True)

    async def test_only_empty_visual_output_is_retried_without_another_capture(self):
        for output, count in (("<<speech=ja>>\n<<display=zh>>", 3), ("<<silence>>", 2),
                              ("<<silence head=left:soft:160>>", 2)):
            with self.subTest(output=output):
                player = self.player("<<look=scene>>", output, "<<action=none>>\n我看到了。")
                self.addAsyncCleanup(player.dispatcher.aclose)
                player.cfg = replace(player.cfg, vision=replace(player.cfg.vision, mode="direct"))
                seen = []
                player.vision = SimpleNamespace(capture_image=lambda: seen.append(True) or b"fake")
                player.feed("你看到了吗？")
                await player._run_turn([player.inputs.get_nowait()])
                self.assertEqual(len(seen), 1)
                self.assertEqual(len(player.llm.messages), count)
                marks = player.latency._recent[-1]["marks_s"]
                self.assertEqual("vision_decision_retry" in marks, count == 3)
                self.assertEqual("first_visible" in marks, count == 3)

    async def test_question_does_not_inherit_background_motion_instructions(self):
        player = self.player("<<action=none>>\n我在看风景。")
        self.addAsyncCleanup(player.dispatcher.aclose)
        record_pose(player, "先前的自主动作")
        record_pose(player, "玩家要求的动作", requested=True)
        record_pose(player, "最近的自主动作")
        player.feed("你在干嘛呀？")
        await player._run_turn([Input("想自然收住就写 <<silence>>。", "", source="motion"),
                                player.inputs.get_nowait()])
        context = player.llm.messages[-1][-2]["content"]
        self.assertNotIn("想自然收住", context)
        self.assertNotIn("先前的自主动作", context)
        self.assertIn("玩家要求的动作", context)
        self.assertIn("最近的自主动作", context)
        self.assertIn("动作不能代替回答", context)

    async def test_body_topic_does_not_replace_a_new_player_turn(self):
        player = self.player("<<action=none>>\n我在听。")
        self.addAsyncCleanup(player.dispatcher.aclose)

        class SlowBody(ScriptedLlm):
            async def stream(self, messages, model=None):
                player.feed("有件事想跟你说。")
                yield "<<silence focus=consider:刚才的书>>"

        player._body_llm = SlowBody(())
        await player._run_motion_turn([Input("自由活动", "", source="motion")], background=True)
        self.assertIsNone(player.presence.focus)
        await player._run_turn([player.inputs.get_nowait()])
        self.assertNotIn("刚才的书", player.llm.messages[0][-2]["content"])
        self.assertEqual(player.memory.render()[-1]["content"], "我在听。")

    async def test_quiet_review_keeps_its_own_exchange_through_a_bystander_and_an_arrival(self):
        player = self.player("我也想去看看。", "<<silence>>",
                             "<<silence focus=consider:那条河的夜景>>", "<<say=on>>\n那我们带盏灯吧。")
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._handle_event(LogEvent("player_join", "", data={"name": "甲"}))
        await player._run_turn([Input("河边的小路夜里很暗。", "甲", source="chat")])
        await player._run_turn([Input("你们的饮料到了。", "乙", source="chat")])
        player._handle_event(LogEvent("player_join", "", data={"name": "丙"}))
        for expected in ("review", "consider"):
            focus = player.presence.opportunity(time.monotonic() + 5, 1)
            self.assertEqual((focus.kind, focus.partner), (expected, ("chat", "甲")))
            await player._run_turn([Input("", "", source="presence", speech_focus=focus)])
            messages = player.llm.messages[-1]
            anchored = [m for m in messages if "【刚才聊到这里，供回忆】" in m["content"]]
            self.assertEqual(anchored, [{"role": "user", "content": "【刚才聊到这里，供回忆】\n甲：河边的小路夜里很暗。"}])
            self.assertEqual(str(messages).count("河边的小路夜里很暗。"), 1)
            self.assertEqual(messages[-1]["role"], "system")
            self.assertIn("来源标签为「甲」", messages[-1]["content"])
        self.assertIsNone(player.presence.opportunity(time.monotonic() + 100, 1))
        self.assertNotIn("供回忆", str(player.memory.render()))
        self.assertEqual(player.conversation.last_partner, ("chat", "甲"))

    async def test_body_thought_inherits_conversation_and_expires_when_partner_leaves(self):
        for leave_during_planning in (True, False):
            with self.subTest(leave_during_planning=leave_during_planning):
                player = self.player("那条小路景色真好。")
                self.addAsyncCleanup(player.dispatcher.aclose)
                player._handle_event(LogEvent("player_join", "", data={"name": "甲"}))
                await player._run_turn([Input("我走过河边那条路。", "甲", source="chat")])
                departure = LogEvent("player_leave", "", data={"name": "甲"})

                class Planner(ScriptedLlm):
                    async def stream(self, messages, model=None):
                        if leave_during_planning:
                            player._handle_event(departure)
                        yield "<<silence focus=consider:河边的景色>>"

                player._body_llm = Planner([])
                await player._run_motion_turn([Input("休息", "", source="motion", quiet_body_review=True)],
                                              background=True)
                if not leave_during_planning:
                    self.assertEqual(player.presence.focus.partner, ("chat", "甲"))
                    self.assertEqual(player.presence.focus.topic_turn, player.presence.speech_review.topic_turn)
                    player._handle_event(departure)
                self.assertIsNone(player.presence.focus)
                self.assertIsNone(player.presence.opportunity(time.monotonic() + 60, 1))

    async def test_topic_survives_expired_motion_without_replaying_it(self):
        player = self.player("<<say=on>>\n你上次提的那本书读完了吗？")
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(("<<silence focus=consider:上次那本书 head=left:soft:800>>",))
        await player._run_motion_turn([Input("续接", "", source="motion", pose_continuation=1.0)], background=True)
        opportunity = player.presence.opportunity(time.monotonic() + 3, 1)
        self.assertIsNotNone(opportunity)
        await player._run_turn([Input("", "", source="presence", speech_focus=opportunity)])
        context = player.llm.messages[-1][-1]["content"]
        self.assertIn("上次那本书", context)
        self.assertFalse(any(address.startswith("/input/") for _, address, _ in player.osc.sent))
        self.assertEqual(player.memory.render(), [{"role": "assistant", "content": "你上次提的那本书读完了吗？"}])
        self.assertIsNone(player.presence.opportunity(time.monotonic() + 10, 1))

    def player(self, *replies, allow_move=False, avatar=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.toml"
            path.write_text(
                "[memory]\nenabled=false\n[chatbox]\ndisplay_ms=0\n"
                "[stt]\nenabled=false\n"
                "[latency]\nmerge_window_ms=0\n[attention]\nidle_check_seconds=1\n"
                f"[safety]\nallow_move={str(allow_move).lower()}\n",
                encoding="utf-8",
            )
            cfg = load_config(path)
        if avatar is not None:
            cfg = replace(cfg, avatar=avatar)
        osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
        self.addCleanup(osc.close)
        return Player(cfg, osc, ScriptedLlm(replies), latency=LatencyLog(), logger=lambda _: None)

    async def test_body_can_raise_a_topic_and_silence_does_not_repeat_the_opportunity(self):
        player = self.player("<<action=none say=on>>\n你说那条小路通到哪里？")
        player._body_llm = ScriptedLlm(("<<silence focus=consider:小路通到哪>>\n我正在转身。",))
        player.cfg = replace(player.cfg, attention=replace(player.cfg.attention, body_review_seconds=1))
        await player.run(exit_after_seconds=2.3, perception_enabled=False)
        self.assertEqual(len(player.llm.messages), 1)
        self.assertEqual(len(player._body_llm.messages), 1)
        messages = player.llm.messages[-1]
        self.assertFalse(any(m["role"] == "user" for m in messages))
        self.assertIn("小路通到哪", messages[-1]["content"])
        self.assertEqual(player.memory.render(), [{"role": "assistant", "content": "你说那条小路通到哪里？"}])

    async def test_body_topic_can_be_spoken_while_the_action_continues(self):
        player = self.player("<<action=none>>\n<<speech=zh>>那边的小路通到哪里？\n<<display=zh>>那边的小路通到哪里？")
        player.cfg = replace(player.cfg, attention=replace(player.cfg.attention, idle_check_seconds=.2))
        player._body_llm = ScriptedLlm(("<<silence head=left:normal:1000 focus=consider:那条小路>>",))
        spoken = []
        player._on_speech = lambda text: spoken.append((text, player.dispatcher.finite_motion_active))
        running = asyncio.create_task(player.run(perception_enabled=False))
        try:
            async with asyncio.timeout(2.5):
                while not player.presence.focus:
                    await asyncio.sleep(.02)
                while not spoken:
                    await asyncio.sleep(.02)
            self.assertEqual(spoken, [("那边的小路通到哪里？", True)])
            self.assertEqual(len(player.llm.messages), 1)
        finally:
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)

    async def test_quiet_start_offers_one_dialogue_decision_during_motion(self):
        player = self.player("<<silence>>")
        player.cfg = replace(player.cfg, attention=replace(player.cfg.attention, idle_check_seconds=.2))
        player._body_llm = ScriptedLlm(("<<silence head=left:normal:1500>>",))
        with patch.object(player, "_perception", new=AsyncMock()):
            await player.run(exit_after_seconds=.85, perception_enabled=True)
        self.assertEqual(len(player.llm.messages), 1)
        self.assertIn("刚上线", player.llm.messages[0][-1]["content"])
        self.assertEqual(len(player._body_llm.messages), 1)
        marks = player.latency._recent[-1]["marks_s"]
        self.assertIn("presence_opportunity", marks)
        self.assertIn("silence", marks)

    async def test_stt_speaker_labels_follow_each_line_to_the_model_and_memory(self):
        player = self.player("<<silence>>")
        player._on_stt_transcript("我回来了", "zh", SpeakerLabel("示例好友"))
        player._on_stt_transcript("我在门口", "zh", SpeakerLabel("声音 1", "test"))
        await player._run_turn([player.inputs.get_nowait(), player.inputs.get_nowait()])
        expected = "示例好友：我回来了\n声音 1（会话 test）：我在门口"
        self.assertEqual(player.llm.messages[0][-1]["content"], expected)
        self.assertIn({"role": "user", "content": expected}, player.memory.render())

    async def test_continuing_conversation_without_assigning_identity_or_permissions(self):
        player = self.player("你想从哪段开始？", *["<<silence>>"] * 6)
        self.addAsyncCleanup(player.dispatcher.aclose)
        voice = SpeakerLabel("声音 2", "session", 2)
        other = SpeakerLabel("声音 2", "another", 2)

        async def hear(text, label, seconds=None):
            player._on_stt_transcript(text, "zh", label)
            item = player.inputs.get_nowait()
            self.assertFalse(item.addressed)
            if seconds is not None:
                item.ts = player.conversation.last_spoke_at + seconds
            await player._run_turn([item])
            return player.llm.messages[-1][-2]["content"]

        await hear("开头还没想好。", voice)
        self.assertIn("同一来源", await hear("那你先来。", voice, 2))
        self.assertIn("说话人未确认", await hear("就刚刚那段。", None, 3))
        self.assertIn("开口前", await hear("我还有一句。", voice, -1))
        self.assertNotIn("同一来源", await hear("你们继续。", other, 3))
        self.assertNotIn("同一来源", await hear("之前说到哪？", voice, 65))
        player._handle_event(LogEvent("world", "", data={"world": "next"}))
        self.assertIsNone(player.conversation.last_spoke_at)
        self.assertNotIn("同一来源", await hear("到了。", voice))
        self.assertIsNone(player.conversation.speaker_question)

    async def test_unidentified_followup_reaches_dialogue_without_old_motion_recap(self):
        player = self.player("你觉得是哪里慢？", "等我开口太久了。", "<<silence>>")
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(())
        record_pose(player, "上轮转身的详细参数", requested=True)
        for text in ("有点慢。", "说的是声音，不是刚才的动作。", "刚才转身了吗？"):
            player._on_stt_transcript(text, "zh")
            await player._run_turn([player.inputs.get_nowait()])
        exchange = player.llm.messages[1]
        self.assertEqual(exchange[-1]["content"], "环境音频：说的是声音，不是刚才的动作。")
        self.assertIn("说话人未确认", exchange[-2]["content"])
        self.assertNotIn("上轮转身的详细参数", exchange[-2]["content"])
        self.assertIn("上轮转身的详细参数", player.llm.messages[2][-2]["content"])
        self.assertIsNone(player.conversation.speaker_question)

    async def test_mixed_batch_marks_only_the_utterances_received_before_speaking(self):
        player = self.player("那就出发吧。", "<<silence>>")
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player._run_turn([Input("出发吗？", "甲", source="stt")])
        then = player.conversation.last_spoke_at
        await player._run_turn([
            Input("我想先买水。", "甲", source="stt", ts=then - .8),
            Input("还有我。", "乙", source="chat", ts=then - .2, addressed=True),
            Input("一起走吧。", "甲", source="stt", ts=then + .5),
        ])
        context = player.llm.messages[-1][-2]["content"]
        self.assertIn("第1、2条在你上次开口前", context)
        self.assertNotIn("同一来源", context)
        self.assertEqual(player.llm.messages[-1][-1]["content"], "甲：我想先买水。\n乙：还有我。\n甲：一起走吧。")

    async def test_recovered_yaw_uses_the_same_units_as_a_header_without_tts(self):
        player = self.player("试试看。\n<<motion_path=head:left:0.6:900>>", avatar=Avatar(angular_y_scale=1.))
        self.addAsyncCleanup(player.dispatcher.aclose)
        player.dispatcher.note_avatar_parameter("AngularY", 0.)
        await player._run_turn([Input("请向左转90度", "环境音频", source="stt")])
        self.assertTrue(player.dispatcher.tracking_turn)
        self.assertIn("head=left:90deg", player.latency._recent[-1]["actions"][0]["details"])

    async def test_motion_manual_on_demand_only_for_ordinary_dialogue(self):
        player = self.player("<<lookup=body>>", "我打算摆个夸张点的。", "<<silence>>")
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(())
        record_pose(player, "刚派发的一次姿势", requested=True)
        for text in ("你会怎么给这张照片摆造型？", "你蹲下试试"):
            player._on_stt_transcript(text, "zh")
            await player._run_turn([player.inputs.get_nowait()])
        first, expanded, direct = player.llm.messages
        self.assertIn("<<lookup=body>>", first[0]["content"])
        self.assertNotIn("【身体能力边界】", str(first))
        self.assertNotIn("刚派发的一次姿势", str(first))
        self.assertIn("【身体能力边界】", str(expanded))
        self.assertIn("刚派发的一次姿势", str(expanded))
        self.assertEqual(first[-1], expanded[-1])
        self.assertIn("【身体能力边界】", direct[0]["content"])
        self.assertIn("body_context_requested", player.latency._recent[-2]["marks_s"])
        self.assertEqual(player.latency._recent[-2]["actions"], [])

    async def test_spoken_question_reaches_ai_without_forcing_a_reply(self):
        player = self.player("<<silence>>")
        player._on_stt_transcript("啊，听到讲话吗？", "zh")
        heard = player.inputs.get_nowait()
        self.assertFalse(heard.addressed)
        self.assertEqual(heard.speaker, player.cfg.stt.speaker_label)
        await player._run_turn([heard])
        self.assertIn("啊，听到讲话吗？", player.llm.messages[0][-1]["content"])
        self.assertIn("silence", player.latency._recent[-1]["marks_s"])
        self.assertFalse(any(addr == "/chatbox/input" for _, addr, _ in player.osc.sent))

    async def test_foreground_release_discards_queued_motion_but_keeps_the_current_path(self):
        avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"))
        player = self.player(avatar=avatar)
        player._body_llm = ScriptedLlm(())
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player.dispatcher.apply(parse_control_line(
            "<<activity=抬手看看 pose_path=500:right_arm:0.45:0.25:0/hold:2200>>"
        ), offer_pose_continuation=True)
        handoff = player.dispatcher._pose_handoff
        assert handoff is not None
        player.dispatcher._advance_pose_handoff(handoff.end - 1)
        following = parse_control_line("<<pose_path=600:right_arm:0.6:0.25:0/hold>>").pose_path
        self.assertEqual(player.dispatcher.queue_pose_continuation(handoff.started, following), "")
        player.feed("收势")
        self.assertIsNone(player.dispatcher._pose_handoff)
        self.assertEqual(player.dispatcher._pose_paths["right"][0], handoff.started)

    async def test_game_speech_is_processed_while_timed_motion_continues(self):
        avatar = Avatar(right_arm_axes=("TestLift", "TestBend", "TestWrist"))
        player = self.player("<<silence>>", avatar=avatar)
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player.dispatcher.apply(parse_control_line("<<silence right_arm=1600:0.2:0:0/hold>>"))
        started = player.dispatcher._pose_paths["right"][0]
        player._on_stt_transcript("AI，听我说。", "zh")
        heard = player.inputs.get_nowait()
        await player._run_turn([heard])
        self.assertIn("AI，听我说。", player.llm.messages[0][-1]["content"])
        self.assertTrue(player.dispatcher.finite_motion_active)
        self.assertEqual(player.dispatcher._pose_paths["right"][0], started)

    async def test_pose_continuation_can_finish_while_direct_dialogue_is_pending(self):
        entered, release = asyncio.Event(), asyncio.Event()

        class SlowContinuation(ScriptedLlm):
            async def stream(self, messages, model=None):
                entered.set()
                await release.wait()
                yield "<<silence pose_path=600:right_arm:0.6:0.25:0/hold>>"

        player = self.player("<<action=none>>\n这里挺安静的。",
                             avatar=Avatar(right_arm_axes=("Lift", "Bend", "Wrist")))
        player._body_llm = SlowContinuation(())
        await player.dispatcher.apply(parse_control_line(
            "<<activity=抬手看看 pose_path=600:right_arm:0.45:0.25:0/hold:2400>>"
        ), offer_pose_continuation=True)
        handoff = player.dispatcher._pose_handoff
        assert handoff is not None
        player.dispatcher._advance_pose_handoff(handoff.end - 1)
        body = asyncio.create_task(player._body_loop())
        try:
            await asyncio.wait_for(entered.wait(), 1)
            player.feed("你觉得这个地方怎么样？")
            release.set()
            async with asyncio.timeout(1):
                while not handoff.following:
                    await asyncio.sleep(.01)
            self.assertEqual(len(player.llm.messages), 0)
            await player._run_turn([player.inputs.get_nowait()])
            self.assertIs(player.dispatcher._pose_handoff, handoff)
            self.assertEqual(len(player.llm.messages), 1)
        finally:
            body.cancel()
            await asyncio.gather(body, return_exceptions=True)
            await player.dispatcher.aclose()

    async def test_idle_plan_does_not_start_while_deciding_a_spoken_motion_request(self):
        class SlowPlan(ScriptedLlm):
            def __init__(self, *replies):
                super().__init__(replies)
                self.started = asyncio.Event()
                self.release = asyncio.Event()

            async def stream(self, messages, model=None):
                self.started.set()
                await self.release.wait()
                yield next(self.replies)

        player = self.player(avatar=Avatar(right_arm_axes=("Lift", "Bend", "Wrist")))
        self.addAsyncCleanup(player.dispatcher.aclose)
        swing = "<<silence pose_path=500:right_arm:.6:.3:0/350:right_arm:.6:.65/350:right_arm:.6:.3/release>>"
        player.llm = SlowPlan(swing)
        player._body_llm = SlowPlan("<<silence pose_path=1100:right_arm:.3:.2:0/hold>>")
        review = Input("自由活动", "", source="motion", quiet_body_review=True)
        background = asyncio.create_task(player._run_motion_turn([review], background=True))
        await asyncio.wait_for(player._body_llm.started.wait(), 1)
        player._on_stt_transcript("能挥挥手吗？", "zh")
        turn = asyncio.create_task(player._run_turn([player.inputs.get_nowait()]))
        try:
            await asyncio.wait_for(player.llm.started.wait(), 1)
            player._body_llm.release.set()
            await asyncio.wait_for(background, 1)
            self.assertFalse(player.dispatcher.finite_motion_active)
        finally:
            player.llm.release.set()
            await asyncio.wait_for(turn, 1)
        self.assertTrue(player.dispatcher.finite_motion_active)
        self.assertIsNone(player.motion.waiting_for)

    async def test_slow_first_body_decision_survives_chat_without_duplicate_idle_review(self):
        entered, release = asyncio.Event(), asyncio.Event()

        class SlowBody(ScriptedLlm):
            async def stream(self, messages, model=None):
                self.messages.append(messages)
                entered.set()
                await release.wait()
                yield "<<silence pose_path=600:right_arm:0.45:0.3:0/hold:400>>"

        player = self.player(avatar=Avatar(right_arm_axes=("Lift", "Bend", "Wrist")))
        player._body_llm = SlowBody(())
        body = asyncio.create_task(player._body_loop())
        await asyncio.wait_for(entered.wait(), 1)
        player.motion.last_review_at = time.monotonic() - 120
        presence = asyncio.create_task(player._presence_loop())
        try:
            await asyncio.sleep(.1)
            self.assertIsNone(player.motion.feedback)
            player.feed("你觉得这里的音乐怎么样？")
            release.set()
            async with asyncio.timeout(1):
                while not any(addr.endswith("/Lift") and args[0] > .05 for _, addr, args in player.osc.sent):
                    await asyncio.sleep(.01)
            self.assertEqual(len(player._body_llm.messages), 1)
            self.assertEqual(player.inputs.get_nowait().text, "你觉得这里的音乐怎么样？")
        finally:
            body.cancel()
            presence.cancel()
            await asyncio.gather(body, presence, return_exceptions=True)
            await player.dispatcher.aclose()

    async def test_requested_reply_waits_for_gesture_reset(self):
        player = self.player("<<silence gesture=wave>>", avatar=Avatar(gesture_params={"wave": "Wave"}))
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player._run_turn([Input("挥手，做完再说", "你", addressed=True)])
        packets = [(addr, args[0]) for _, addr, args in player.osc.sent]
        caption = next(i for i, (addr, _) in enumerate(packets) if addr == "/chatbox/input")
        self.assertLess(packets.index(("/avatar/parameters/Wave", False)), caption)

    async def test_dialogue_about_movement_keeps_its_text_without_dispatching(self):
        reply = "以前人多的时候，我后退一步，再让别人过去。"
        player = self.player(
            f"<<action=none>>\n{reply}", allow_move=True,
        )
        self.addAsyncCleanup(player.dispatcher.aclose)
        spoken = []
        player._on_speech = spoken.append
        player.feed("以前人多的时候，你一般怎么让别人先走？")
        await player._run_turn([player.inputs.get_nowait()])
        self.assertEqual(len(player.llm.messages), 1)
        self.assertEqual(player.latency._recent[-1]["actions"], [])
        self.assertEqual(spoken, [reply])

    async def test_asking_about_a_finished_pose_does_not_replay_it(self):
        avatar = Avatar(torso_horizontal_param="Twist", torso_vertical_param="Lean", capabilities={"torso": True})
        player = self.player("<<torso=lean_in:0.6:1000>>\n发出过指令，画面结果还未确认。", avatar=avatar)
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player._run_turn([Input("弯腰了吗？", "你")])
        report = player.latency._recent[-1]
        self.assertFalse(report["actions"])
        self.assertIn("motion_result_question_no_repeat", report["marks_s"])
        self.assertTrue(any(addr == "/chatbox/input" for _, addr, _ in player.osc.sent))

    async def test_single_agreed_turn_preserves_the_requested_units(self):
        for prompt, control, target in (
            ("OK左转90度。", "motion_path=head:left:0.6:900", "left:90deg"),
            ("请向右转80°", "view_path=right:normal:700", "right:80deg"),
            ("转身180度", "head=left:0.7:1000", "left:180deg"),
        ):
            with self.subTest(control=control):
                player = self.player(f"<<silence {control}>>", avatar=Avatar(angular_y_scale=1.))
                self.addAsyncCleanup(player.dispatcher.aclose)
                player.dispatcher.note_avatar_parameter("AngularY", 0.)
                await player._run_turn([Input(prompt, "环境音频", source="stt")])
                report = player.latency._recent[-1]
                self.assertEqual(report["actions"], [
                    {"dispatched": ["view"], "details": ["head=" + target], "blocked": {}}])
                self.assertTrue(player.dispatcher.tracking_turn)
                self.assertEqual(len(player.llm.messages), 1)

    async def test_wrong_angle_or_side_does_not_move_before_correction(self):
        for first in ("right:90deg", "left:45deg", "up:normal"):
            with self.subTest(first=first):
                player = self.player(f"<<silence head={first}>>", "<<silence head=left:90deg>>",
                                     avatar=Avatar(angular_y_scale=1.))
                self.addAsyncCleanup(player.dispatcher.aclose)
                player.dispatcher.note_avatar_parameter("AngularY", 0.)
                await player._run_turn([Input("向左转90度", "玩家", addressed=True)])
                report = player.latency._recent[-1]
                self.assertIn("missing_action_retry", report["marks_s"])
                action, = report["actions"]
                self.assertEqual(action["details"], ["head=left:90deg"])

    async def test_angle_request_cannot_invent_a_turn_or_replace_a_sequence(self):
        player = self.player("<<silence>>", avatar=Avatar(angular_y_scale=1.))
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player._run_turn([Input("向左转90度", "环境音频", source="stt")])
        self.assertFalse(player.dispatcher.tracking_turn)
        self.assertFalse(player.latency._recent[-1]["actions"])
        for text, pulse in (
            ("别向左转90度", "head=left:normal"),
            ("向左转90度了吗？", "head=left:normal"),
            ("左转90度再右转60度", "head=left:normal"),
            ("向左转90度", "head=right:normal"),
            ("向左转90度", "head=left:30deg"),
            ("左转90度", "motion_path=head:left:0.5:500/move:forward:0.6:800"),
            ("左转90度", "motion_path=move:left:0.5:500"),
        ):
            with self.subTest(text=text, pulse=pulse):
                plan = parse_control_line("<<" + pulse + ">>")
                self.assertIsNotNone(plan)
                self.assertIs(preserve_turn_units(plan, text, player.cfg.avatar), plan)

    async def test_checking_hand_or_turn_result_is_not_a_new_request(self):
        for question in ("刚才手合上了吗？", "双手合十了吗", "向左转了八十度吗", "你转到90度了吗？",
                         "你后退了吗？", "刚才后退了几步？"):
            with self.subTest(question=question):
                player = self.player("<<head=left:normal>>\n我只能估计。")
                self.addAsyncCleanup(player.dispatcher.aclose)
                player._body_llm = ScriptedLlm([])
                player.feed(question)
                self.assertIsNone(player.motion.waiting_for)
                await player._run_turn([player.inputs.get_nowait()])
                report = player.latency._recent[-1]
                self.assertIn("motion_result_question_no_repeat", report["marks_s"])
                self.assertFalse(report["actions"])

    async def test_dialogue_action_uses_the_configured_body_channels(self):
        avatar = Avatar(
            torso_horizontal_param="Twist", torso_vertical_param="Lean", capabilities={"torso": True},
            body_axes={"left_leg": ("LThigh", "LKnee", "LAnkle"), "right_leg": ("RThigh", "RKnee", "RAnkle"),
                       "pelvis": ("PelvisSide", "PelvisForward", "PelvisDrop")},
        )
        player = self.player(
            "<<silence pose_path=500:pelvis:0:0:0.35+left_leg:0.2:0.4:0+right_leg:0.2:0.4:0/hold:500>>",
            avatar=avatar,
        )
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player._run_turn([Input("蹲下试试", "你")])
        self.assertEqual(len(player.llm.messages), 1)
        self.assertEqual(len(player.latency._recent[-1]["actions"]), 1)
        self.assertEqual(player.latency._recent[-1]["actions"][0]["dispatched"], ["pose_path"])
        self.assertFalse(any(addr == "/chatbox/input" for _, addr, _ in player.osc.sent))

    async def test_player_input_does_not_wait_for_memory_reflection_to_clean_up(self):
        player = self.player("<<action=none>>\n我在。")
        player.cfg = replace(player.cfg, stt=replace(player.cfg.stt, enabled=False),
                             memory=replace(player.cfg.memory, reflection_idle_s=0))
        player._reflection_target_id = 1
        player._stt_listener = SimpleNamespace(sound_quiet_until=time.monotonic() + 60)
        started = asyncio.Event()
        cancelling = asyncio.Event()
        allow_cleanup = asyncio.Event()

        async def suspended_reflection():
            started.set()
            try:
                await asyncio.Future()
            finally:
                cancelling.set()
                await allow_cleanup.wait()

        player._reflect_pending = suspended_reflection
        run = asyncio.create_task(player.run(exit_after_turns=1, perception_enabled=False))
        try:
            async with asyncio.timeout(2):
                while not player.presence.audio_active:
                    await asyncio.sleep(.01)
            self.assertIsNone(player._reflection_task)
            player._stt_listener = None
            await asyncio.wait_for(started.wait(), 2)
            await asyncio.wait_for(player.respond("我回来了。"), 2)
            self.assertTrue(cancelling.is_set())
            self.assertFalse(run.done())
            self.assertIn("我回来了。", player.llm.messages[0][-1]["content"])
        finally:
            allow_cleanup.set()
            if not player.llm.messages:
                run.cancel()
            await asyncio.wait_for(run, 2)

    async def test_new_input_includes_elapsed_time(self):
        player = self.player("<<silence>>")
        player._exit_after_turns = 1
        player.feed("回来了")
        await player._turns()
        messages = player.llm.messages[0]
        self.assertIn("距最近收到玩家", messages[-2]["content"])
        self.assertIn("回来了", messages[-1]["content"])

    async def test_restart_gives_dialogue_the_last_run_times(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.toml"
            archive = config.with_name("runtime.sqlite3")
            config.write_text(f'[memory]\ndb_path="{archive.as_posix()}"\n', encoding="utf-8")
            cfg = load_config(config)
            for expected in ("暂无上次运行的启动或关闭记录", "上次记录的关闭"):
                osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True)
                llm = ScriptedLlm(("<<silence>>",))
                player = Player(cfg, osc, llm, latency=LatencyLog(), logger=lambda _: None)
                player.feed("你什么时候启动的？")
                await player.run(exit_after_turns=1, perception_enabled=False)
                state = llm.messages[0][-2]["content"]
                self.assertIn("本次启动：", state)
                self.assertIn("已运行约", state)
                self.assertIn(expected, state)
            self.assertIn("上次记录的启动：", state)

    def test_quiet_without_a_topic_or_with_opportunities_disabled_stays_local(self):
        presence = Presence(0)
        presence.update(50, audio_active=False, busy=False, last_heard=None)
        self.assertIsNone(presence.opportunity(50, 90))
        presence.focus = AttentionFocus("consider", "还想聊一个话题", 1)
        self.assertIsNone(presence.opportunity(50, 0))

    async def test_unstarted_speech_decision_retries_once_after_quiet(self):
        class Unavailable(ScriptedLlm):
            async def stream(self, messages, model=None):
                raise LLMError("offline")
                yield

        player = self.player()
        player.llm = Unavailable(())
        now = time.monotonic()
        player.presence.review_after_quiet("雨停了吗", now)
        for attempt in range(2):
            focus = player.presence.opportunity(now + 2, 1)
            self.assertIsNotNone(focus)
            await player._run_turn([Input("", "", source="presence", speech_focus=focus)])
            self.assertIsNone(player.presence.opportunity(time.monotonic(), 1))
        self.assertIsNone(player.presence.opportunity(now + 20, 1))
        self.assertEqual(player.memory.render(), [])

    async def test_scene_can_prompt_one_speech_decision_while_body_is_active(self):
        player = self.player("<<action=none say=on>>\n要去那边看看吗？",
                             avatar=Avatar(right_arm_axes=("Lift", "Bend", "Wrist")))
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player.dispatcher.apply(parse_control_line("<<right_arm=1000:0.6:0.4:0/hold:5000>>"))
        player._handle_event(LogEvent("player_join", "", data={"name": "来访者"}))
        now = time.monotonic() + 2
        self.assertTrue(player.dispatcher.finite_motion_active)
        player.presence.update(now, audio_active=True, busy=False, last_heard=None)
        self.assertIsNone(player.presence.opportunity(now, 1))
        player.presence.update(now + 2, audio_active=False, busy=False, last_heard=None)
        focus = player.presence.opportunity(now + 2, 1)
        self.assertIsNotNone(focus)
        await player._run_turn([Input("", "", source="presence", speech_focus=focus)])
        self.assertIn("来访者", player.llm.messages[-1][-1]["content"])
        self.assertEqual(player.memory.render()[-1]["content"], "要去那边看看吗？")
        self.assertTrue(player.dispatcher.finite_motion_active)
        self.assertIsNone(player.presence.opportunity(now + 5, 1))

    async def test_action_promise_without_controls_is_retried_before_delivery(self):
        avatar = Avatar(
            left_arm_axes=("LeftLift", "LeftBend", "LeftWrist"),
            right_arm_axes=("RightLift", "RightBend", "RightWrist"),
            body_sensors={"LeftContact": "左掌接近胸前", "RightContact": "右掌接近胸前"},
            contact_targets={
                "left": ContactTarget("LeftContact", "left", (0.4, 0.6, 0.0), 1),
                "right": ContactTarget("RightContact", "right", (0.4, 0.6, 0.0), 1),
            },
        )
        player = self.player("<<action=none>>\n我试试，双手贴胸五秒。",
                             "<<silence contact=left+right:5000>>", avatar=avatar)
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player._run_turn([Input("能做到双手贴着胸前五秒吗", "你", addressed=True)])
        trace = player.latency._recent[-1]
        self.assertIn("missing_action_retry", trace["marks_s"])
        self.assertEqual(trace["actions"][-1]["dispatched"], ["contact"])
        self.assertEqual(player.dispatcher._contact.hold_s, 5)
        self.assertFalse(any(message["role"] == "assistant" and message["content"]
                             for message in player.memory.render()))

    async def test_raise_hand_narration_without_a_command_is_retried(self):
        player = self.player("<<action=none>>\n举右手。\n举到头侧了。",
                             "<<silence pose_path=800:right_arm:0.7:0.2:0/hold:600>>",
                             avatar=Avatar(right_arm_axes=("Lift", "Bend", "Wrist")))
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player._run_turn([Input("举起手来", "你", addressed=True)])
        trace = player.latency._recent[-1]
        self.assertIn("missing_action_retry", trace["marks_s"])
        self.assertEqual(trace["actions"][-1]["dispatched"], ["pose_path"])
        self.assertFalse(any(item["role"] == "assistant" and item["content"] for item in player.memory.render()))

    async def test_spoken_request_after_a_preface_and_screenshot_gets_one_actual_pose(self):
        avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"))
        example = coordinated_pose_instructions(avatar).split("<<silence pose_path=", 1)[1].split(">>", 1)[0]
        player = self.player(
            "<<look=scene>>", "行啊，我招手给你看。这样行不行？",
            f"<<pose_path={example}>>\n看这边。", avatar=avatar,
        )
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(())
        player.cfg = replace(player.cfg, vision=replace(player.cfg.vision, mode="direct"))
        captures = []
        player.vision = SimpleNamespace(capture_image=lambda: captures.append(True) or b"fake")
        player._on_stt_transcript("这样子就挺好的，你能挥挥手吗？", "zh")
        item = player.inputs.get_nowait()
        self.assertFalse(item.addressed)
        self.assertIsNone(player.motion.waiting_for)
        await player._run_turn([item])
        report = player.latency._recent[-1]
        self.assertIsNone(player.motion.waiting_for)
        self.assertEqual(len(captures), 1)
        self.assertEqual(len(player.llm.messages), 3)
        self.assertIn("【身体能力边界】", player.llm.messages[0][0]["content"])
        self.assertIn("missing_action_retry", report["marks_s"])
        self.assertEqual([a["dispatched"] for a in report["actions"]], [["pose_path"]])
        self.assertIn("right_arm", report["actions"][0]["targets"])
        self.assertEqual([args[0] for _, addr, args in player.osc.sent if addr == "/chatbox/input"], ["看这边。"])
        async with asyncio.timeout(3):
            while player.dispatcher.finite_motion_active:
                await asyncio.sleep(.02)
        lift = [args[0] for _, addr, args in player.osc.sent if addr.endswith("/Lift")]
        bend = [args[0] for _, addr, args in player.osc.sent if addr.endswith("/Bend")]
        self.assertGreater(max(lift), .5)
        self.assertGreater(max(bend), .65)
        self.assertLess(bend[-1], max(bend) - .1)

    async def test_mode_alone_cannot_substitute_for_a_pose_and_followup_cannot_replay_it(self):
        player = self.player(
            "<<idle=active>>\n好啊，我来。", "我这就挥手。",
            "<<head=left:normal:250>>\n刚才没能动起来。", "再试一次？",
        )
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(("<<silence head=left:soft:200>>",))
        player._on_stt_transcript("你可以招手吗？", "zh")
        await player._run_turn([player.inputs.get_nowait()])
        report = player.latency._recent[-1]
        self.assertIn("missing_action_unconfirmed", report["marks_s"])
        self.assertEqual([args[0] for _, addr, args in player.osc.sent if addr == "/chatbox/input"],
                         ["这次动作指令没能发出去。"])
        await player._run_motion_turn([Input("休息之后", "", source="motion")], background=True)
        player.feed("你刚才挥手了吗？")
        self.assertIsNone(player.motion.waiting_for)
        await player._run_turn([player.inputs.get_nowait()])
        self.assertIn("motion_result_question_no_repeat", player.latency._recent[-1]["marks_s"])
        self.assertEqual(player.latency._recent[-1]["actions"], [])
        self.assertIn("没有派发动作", player.llm.messages[-1][-2]["content"])
        player._on_stt_transcript("我没看到。", "zh")
        await player._run_turn([player.inputs.get_nowait()])
        self.assertIn("上次对话动作记录", player.llm.messages[-1][-2]["content"])
        self.assertIn("没有派发动作", player.llm.messages[-1][-2]["content"])
        self.assertNotIn("head=left:0.3", player.llm.messages[-1][-2]["content"])

    async def test_only_matching_sides_and_order_can_be_sent_after_one_correction(self):
        avatar = Avatar(
            left_arm_axes=("La", "Lb", "Lc"), right_arm_axes=("Ra", "Rb", "Rc"),
            torso_horizontal_param="Twist", torso_vertical_param="Lean", capabilities={"torso": True},
            body_axes={"left_leg": ("Lt", "Lk", "Ls"), "right_leg": ("Rt", "Rk", "Rs"),
                       "pelvis": ("Px", "Py", "Pz")},
        )
        left = "left_arm:0.7:0.2:0"
        right = "right_arm:0.7:0.2:0"
        legs = "pelvis:0:0:0.35+left_leg:0.2:0.4:0+right_leg:0.2:0.4:0"
        bend = "torso:0:0.4"
        for request, incorrect, correct in (
            ("请抬起右手", left, right),
            ("双手合十", left, left + "+" + right),
            ("先蹲下再弯腰", "pelvis:0:0:0.35/500:" + bend, legs + "/500:" + bend),
            ("先蹲下再弯腰", legs, legs + "/500:" + bend),
            ("请先蹲下然后弯腰", bend + "/500:" + legs, legs + "/500:" + bend),
            ("蹲下后弯腰", legs + "+" + bend, legs + "/500:" + bend),
        ):
            with self.subTest(request=request):
                player = self.player(f"<<silence pose_path=500:{incorrect}/hold:600>>",
                                     f"<<silence pose_path=500:{correct}/hold:600>>", avatar=avatar)
                self.addAsyncCleanup(player.dispatcher.aclose)
                await player._run_turn([Input(request, "玩家", addressed=True)])
                report = player.latency._recent[-1]
                self.assertEqual(len(player.llm.messages), 2)
                self.assertIn("missing_action_retry", report["marks_s"])
                self.assertNotIn("requested_motion_not_sent", report["marks_s"])
                self.assertNotIn("requested_motion_partial", report["marks_s"])
                action, = report["actions"]
                self.assertEqual(action["dispatched"], ["pose_path"])
                if "蹲下" in request:
                    self.assertIn("left_leg", action["steps"][0])
                    self.assertIn("torso", action["steps"][1])
                else:
                    self.assertIn("right_arm", action["targets"])

    async def test_second_wrong_arm_never_moves_or_leaves_a_successful_receipt(self):
        avatar = Avatar(left_arm_axes=("Lift", "Bend", "Wrist"))
        bad = "<<pose_path=600:left_arm:0.6:0.45:0/release>>\n好。"
        player = self.player(bad, bad, avatar=avatar)
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player._run_turn([Input("请举右手", "玩家", addressed=True)])
        trace = player.latency._recent[-1]
        self.assertEqual(len(player.llm.messages), 2)
        self.assertIn("requested_motion_not_sent", trace["marks_s"])
        self.assertEqual(trace["actions"], [])
        self.assertEqual([a[0] for _, addr, a in player.osc.sent if addr == "/chatbox/input"],
                         ["这次动作指令没能发出去。"])

    async def test_motion_cue_does_not_force_ambient_speech_or_override_refusal(self):
        player = self.player("<<silence>>", "我先不动。", "以前啊，有时会。", "下次给你看。")
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(())
        for text, request in (("你能抬一下手吗？", True), ("聊得挺好，可以弯弯腰吗？", True),
                              ("以前见面你会挥手吗？", False), ("能挥挥手吗？", True)):
            player._on_stt_transcript(text, "zh")
            await player._run_turn([player.inputs.get_nowait()])
            self.assertEqual("motion_request" in player.latency._recent[-1]["marks_s"], request)
            self.assertFalse(player.latency._recent[-1]["actions"])
            self.assertNotIn("missing_action_retry", player.latency._recent[-1]["marks_s"])
        self.assertEqual(len(player.llm.messages), 4)

    async def test_standing_still_blocks_pose_and_success_claim_until_player_resumes(self):
        player = self.player("<<pose_path=800:left_arm:0.7:0.2:0/release>>\n我已经挥手了。",
                             avatar=Avatar(left_arm_axes=("Lift", "Bend", "Wrist")))
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player.dispatcher.apply(parse_control_line("<<idle=still>>"))
        player._on_stt_transcript("你能挥挥手吗？", "zh")
        await player._run_turn([player.inputs.get_nowait()])
        report = player.latency._recent[-1]
        self.assertEqual(report["actions"][-1]["blocked"]["pose_path"], "standing_still")
        self.assertFalse(player.dispatcher.autonomous_motion_enabled)
        self.assertEqual([args[0] for _, addr, args in player.osc.sent if addr == "/chatbox/input"],
                         ["这次动作指令没能发出去。"])
        self.assertEqual(len(player.llm.messages), 1)

    async def test_action_promise_requires_the_requested_joint_even_in_a_combined_path(self):
        avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"), capabilities={"gaze": True, "torso": True},
                        torso_horizontal_param="Turn", torso_vertical_param="Lean")
        for unrelated in ("gaze=left:soft:200", "pose_path=500:torso:0.3:0.2/release"):
            with self.subTest(unrelated=unrelated):
                player = self.player(f"<<{unrelated}>>\n我已经挥手了。",
                                     "<<gaze=right:soft:200 pose_path=600:right_arm:0.6:0.45:0/release>>\n看这边。",
                                     avatar=avatar)
                self.addAsyncCleanup(player.dispatcher.aclose)
                await player._run_turn([Input("能挥手吗？", "玩家")])
                report = player.latency._recent[-1]
                self.assertEqual(len(player.llm.messages), 2)
                self.assertEqual(len(report["actions"]), 1)
                self.assertEqual(set(report["actions"][0]["targets"]), {"gaze", "pose_path", "right_arm"})
                self.assertNotIn("requested_motion_not_sent", report["marks_s"])
                self.assertEqual([args[0] for _, addr, args in player.osc.sent if addr == "/chatbox/input"],
                                 ["看这边。"])

    async def test_missing_and_invalid_motion_share_one_retry(self):
        missing = "行啊，我招手给你看。"
        invalid = "<<gesture=wave>>\n我已经挥手了。"
        for replies in ((missing, invalid), (invalid, missing), (missing, "<<gaze=left:soft:150>>\n" + missing)):
            with self.subTest(replies=replies):
                player = self.player(*replies, avatar=Avatar(capabilities={"gaze": True}))
                self.addAsyncCleanup(player.dispatcher.aclose)
                await player._run_turn([Input("你能挥挥手吗？", "玩家")])
                report = player.latency._recent[-1]
                self.assertEqual(len(player.llm.messages), 2)
                self.assertEqual(len({"arm_format_retry", "missing_action_retry"} & report["marks_s"].keys()), 1)
                self.assertFalse(any(a["dispatched"] for a in report["actions"]))
                self.assertIn("requested_motion_not_sent", report["marks_s"])
                self.assertEqual([args[0] for _, addr, args in player.osc.sent if addr == "/chatbox/input"],
                                 ["这次动作指令没能发出去。"])

    async def test_unsupported_preset_is_repaired_before_speaking_and_only_runs_once(self):
        player = self.player("<<gesture=wave>>\n好，我来。",
                             "<<pose_path=800:left_arm:0.7:0.2:0/hold:600>>\n看这边。",
                             avatar=Avatar(left_arm_axes=("Lift", "Bend", "Wrist")))
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._on_stt_transcript("能不能举起左手？", "zh")
        await player._run_turn([player.inputs.get_nowait()])
        report = player.latency._recent[-1]
        self.assertIn("arm_format_retry", report["marks_s"])
        self.assertEqual([a["dispatched"] for a in report["actions"]], [["pose_path"]])
        self.assertEqual(len(player.llm.messages), 2)

    async def test_background_rest_cannot_lock_future_motion_or_change_dialogue_mode(self):
        player = self.player("<<silence idle=still>>", "我现在站定了。", "<<silence idle=active>>")
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm((
            "<<silence idle=still head=left:soft:250>>", "<<silence idle=free>>",
            "<<silence head=right:normal:300>>",
        ))
        feedback = Input("稍后再决定", "", source="motion", quiet_body_review=True)
        for _ in range(2):
            self.assertFalse(await player._run_motion_turn([feedback], background=True))
            self.assertTrue(player.dispatcher.autonomous_motion_enabled)
            self.assertFalse(player.latency._recent[-1]["actions"])
            self.assertIn("body_mode_preserved", player.latency._recent[-1]["marks_s"])
        self.assertTrue(await player._run_motion_turn([feedback], background=True))
        self.assertEqual(player.latency._recent[-1]["actions"][0]["dispatched"], ["view"])
        player.feed("先别动")
        await player._run_turn([player.inputs.get_nowait()])
        self.assertFalse(player.dispatcher.autonomous_motion_enabled)
        player._on_stt_transcript("现在是什么状态？", "zh")
        await player._run_turn([player.inputs.get_nowait()])
        self.assertIn("站定开关：开启", player.llm.messages[-1][-2]["content"])
        self.assertNotIn("【身体能力边界】", player.llm.messages[-1][0]["content"])
        player._on_stt_transcript("好，恢复自主活动吧。", "zh")
        await player._run_turn([player.inputs.get_nowait()])
        self.assertIn("motion_request", player.latency._recent[-1]["marks_s"])
        self.assertTrue(player.dispatcher.autonomous_motion_enabled)

    async def test_body_can_initiate_motion_while_dialogue_is_speaking_only_in_active_mode(self):
        player = self.player(avatar=Avatar(right_arm_axes=("TestLift", "TestBend", "TestWrist")))
        body_llm = ScriptedLlm(("<<silence pose_path=420:right_arm:0.55:0.4:0/hold:250>>",))
        player._body_llm = body_llm
        player.state = State.SPEAKING
        player.presence.focus = AttentionFocus("listen", "对方还在说话", time.monotonic())
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player.dispatcher.apply(parse_control_line("<<idle=still>>"))
        presence = asyncio.create_task(player._presence_loop())
        try:
            player.motion.last_review_at = time.monotonic() - 90
            await asyncio.sleep(.08)
            self.assertIsNone(player.motion.feedback)
            await player.dispatcher.apply(parse_control_line("<<idle=active>>"))
            async with asyncio.timeout(.5):
                while player.motion.feedback is None:
                    await asyncio.sleep(.01)
            self.assertIn("身体歇了一段时间", player.motion.feedback.text)
            self.assertTrue(player.presence.listening)
            self.assertTrue(await player._run_motion_turn([player.motion.feedback], background=True))
            async with asyncio.timeout(.6):
                while not any(addr.endswith("/TestLift") and args[0] > .2 for _, addr, args in player.osc.sent):
                    await asyncio.sleep(.02)
            self.assertTrue(player.inputs.empty())
            self.assertEqual(player.llm.messages, [])
            self.assertEqual(player.state, State.SPEAKING)
            self.assertFalse(any(addr == "/chatbox/input" for _, addr, _ in player.osc.sent))
        finally:
            presence.cancel()
            await asyncio.gather(presence, return_exceptions=True)

    async def test_open_request_can_resume_autonomy_after_standing_still(self):
        player = self.player("<<silence idle=active>>")
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player.dispatcher.apply(parse_control_line("<<idle=still>>"))
        player.feed("动起来吧")
        await player._run_turn([player.inputs.get_nowait()])
        self.assertTrue(player.dispatcher.autonomous_motion_enabled)
        self.assertEqual(len(player.llm.messages), 1)

    async def test_autonomous_body_repairs_an_invalid_torso_path_before_dispatch(self):
        avatar = Avatar(torso_horizontal_param="Twist", torso_vertical_param="Lean", capabilities={"torso": True})
        player = self.player(avatar=avatar)
        player._body_llm = ScriptedLlm((
            "<<silence torso=1200:forward/hold:1000>>",
            "<<silence pose_path=1200:torso:0:0.5/hold:1000>>",
        ))
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player._run_motion_turn([Input("自己活动时想舒展一下", "", source="motion")], background=True)
        trace = player.latency._recent[-1]
        self.assertIn("body_pose_format_retry", trace["marks_s"])
        self.assertEqual(trace["actions"][0]["dispatched"], ["pose_path"])
        self.assertEqual(trace["actions"][0]["blocked"], {})

    async def test_autonomous_body_repairs_axes_missing_from_avatar_profile(self):
        avatar = Avatar(left_arm_axes=("Lift", "Bend", "Wrist"))
        player = self.player(avatar=avatar)
        player._body_llm = ScriptedLlm((
            "<<silence pose_path=800:left_arm:0.5:0.3:0:0.1/hold>>",
            "<<silence pose_path=800:left_arm:0.5/hold>>",
        ))
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player._run_motion_turn([Input("抬手", "", source="motion")], background=True)
        trace = player.latency._recent[-1]
        self.assertIn("body_pose_format_retry", trace["marks_s"])
        self.assertIn("unavailable_pose_axes:left_arm", trace["body_retry_reason"])
        self.assertEqual(trace["actions"][0]["dispatched"], ["pose_path"])
        self.assertEqual(trace["actions"][0]["blocked"], {})

    async def test_new_activity_keeps_live_joint_feedback_and_drops_old_keyframes(self):
        player = self.player(avatar=Avatar(right_arm_axes=("Lift", "Bend", "Wrist")))
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm(("<<silence>>", "<<silence>>"))
        previous = "pose_path=1200:right_arm:0.04:0.1:0.03/hold:1800"
        record_pose(player, previous.removeprefix("pose_path="))
        player.dispatcher.note_avatar_parameter("Lift", .23)
        for fresh in (True, False):
            feedback = Input("身体状态", "", source="motion", quiet_body_review=fresh)
            await player._run_motion_turn([feedback], background=True)
            state = player._body_llm.messages[-1][-1]["content"]
            self.assertIn("right_arm Avatar 参数回读", state)
            self.assertIn("0.23", state)
            self.assertEqual(previous in state, not fresh)

    async def test_quiet_body_keeps_unchanged_balance_without_a_second_request(self):
        avatar = Avatar(right_arm_axes=("TestLift", "TestBend", "TestWrist"))
        player = self.player("<<silence activity=演示转身 head=left:normal:100>>", avatar=avatar)
        body_llm = ScriptedLlm((
            "<<silence balance=0:0.55>>",
            "<<silence pose_path=600:right_arm:0.35:0.4:0/hold:700>>",
        ))
        player._body_llm = body_llm
        self.addAsyncCleanup(player.dispatcher.aclose)
        player.dispatcher.start_posture_control()
        player.feed("转身180度")
        await player._run_turn([player.inputs.get_nowait()])
        async with asyncio.timeout(1):
            while player.dispatcher.finite_motion_active:
                await asyncio.sleep(.02)
        decision = Input("现场安静了一段时间。", "", source="motion", quiet_body_review=True)
        self.assertFalse(await player._run_motion_turn([decision], background=True))
        self.assertEqual(len(body_llm.messages), 1)
        self.assertFalse(player.latency._recent[-1]["actions"])
        context = "\n".join(message["content"] for message in body_llm.messages[0])
        self.assertNotIn("转身180度", context)
        self.assertNotIn("演示转身", context)
        self.assertTrue(await player._run_motion_turn([decision], background=True))
        self.assertEqual(player.latency._recent[-1]["actions"][0]["dispatched"], ["pose_path"])
        self.assertEqual(len(player.llm.messages), 1)

    async def test_unnamed_autonomous_pose_continues_from_its_endpoint_without_player_input(self):
        avatar = Avatar(right_arm_axes=("TestLift", "TestBend", "TestWrist"))
        player = self.player(avatar=avatar)
        player._body_llm = ScriptedLlm((
            "<<silence pose_path=right_arm:0.45:0.3:0/hold:1950>>",
            "<<silence pose_path=500:right_arm:0.45:0.3:0/hold:1950>>",
            "<<silence pose_path=600:right_arm:0.32:keep:0.25/hold>>",
        ))
        body = asyncio.create_task(player._body_loop())
        try:
            async with asyncio.timeout(5):
                while not player.dispatcher._pose_handoff or not player.dispatcher._pose_handoff.following:
                    await asyncio.sleep(.02)
                handoff = player.dispatcher._pose_handoff
                self.assertLess(time.monotonic(), handoff.end)
                self.assertIn("pose_continuation_queued", player.latency._recent[-1]["marks_s"])
                while player.dispatcher._pose_paths["right"][0] == handoff.started:
                    await asyncio.sleep(.02)
                _, start, _ = player.dispatcher._pose_paths["right"]
                self.assertEqual(start, (0.45, 0.3, 0))
            self.assertEqual(len(player._body_llm.messages), 3)
            self.assertIn("body_pose_format_retry", player.latency._recent[-2]["marks_s"])
            self.assertEqual(player.llm.messages, [])
            self.assertFalse(any(address == "/chatbox/input" for _, address, _ in player.osc.sent))
        finally:
            body.cancel()
            await asyncio.gather(body, return_exceptions=True)
            await player.dispatcher.aclose()

    async def test_autonomous_pose_can_choose_the_stance_it_returns_to(self):
        avatar = Avatar(body_axes={"pelvis": ("Side", "Forward", "Drop")})
        player = self.player(avatar=avatar)
        player.dispatcher.start_posture_control()
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._body_llm = ScriptedLlm((
            "<<silence pose_path=650:pelvis:-0.45:0:0/hold:2100>>",
            "<<silence activity=换到另一侧承重 balance=0.55:0>>",
        ))
        decision = Input("准备活动。", "", source="motion", quiet_body_review=True)
        self.assertTrue(await player._run_motion_turn([decision], background=True))
        handoff = player.dispatcher._pose_handoff
        assert handoff is not None
        player.dispatcher._advance_pose_handoff(handoff.end - 1)
        self.assertTrue(await player._run_motion_turn([player.motion.feedback], background=True))
        self.assertTrue(player.dispatcher.has_balance_goal(BalanceGoal(bias=.55)))
        self.assertIs(player.dispatcher._pose_handoff, handoff)
        player.dispatcher._advance_pose_paths(handoff.end - .03)
        self.assertEqual(player.dispatcher._pose_start("pelvis")[0], -.45)
        for frame in range(90):
            now = handoff.end + frame * .033
            player.dispatcher._advance_pose_paths(now)
            player.dispatcher._advance_balance(now, .033)
        self.assertAlmostEqual(player.dispatcher._pose_start("pelvis")[0], .396, delta=.02)
        self.assertFalse(player.llm.messages)

    async def test_last_body_review_can_recover_once_without_counting_failure_as_rest(self):
        player = self.player(avatar=Avatar(right_arm_axes=("Lift", "Bend", "Wrist")))
        self.addAsyncCleanup(player.dispatcher.aclose)
        invalid = "<<silence pose_path=700:right_arm:0.3:0.2:0+0.05>>"
        player._body_llm = ScriptedLlm((invalid, invalid, "<<silence>>"))
        player.cfg = replace(player.cfg, attention=replace(player.cfg.attention, body_review_seconds=1))
        await player.dispatcher.apply(parse_control_line(
            "<<pose_path=600:right_arm:0.55:0.25:0/hold:2100>>"
        ), offer_pose_continuation=True)
        handoff = player.dispatcher._pose_handoff
        player.motion.reviews_left = 1
        player.dispatcher._advance_pose_handoff(handoff.end - 1)
        body = asyncio.create_task(player._body_loop())
        try:
            async with asyncio.timeout(2):
                while len(player._body_llm.messages) < 2:
                    await asyncio.sleep(.01)
            self.assertEqual(player.motion.rest_count, 0)
            self.assertEqual(player.motion.reviews_left, 1)
            self.assertIsNone(player.motion.feedback.pose_continuation)
            async with asyncio.timeout(2):
                while not player.motion.rest_count:
                    await asyncio.sleep(.01)
            self.assertEqual(len(player._body_llm.messages), 3)
            self.assertEqual(player.motion.reviews_left, 0)
            self.assertIsNone(player.motion.feedback)
        finally:
            body.cancel()
            await asyncio.gather(body, return_exceptions=True)

    async def test_invalid_pose_continuation_returns_smoothly_and_allows_a_fresh_decision(self):
        avatar = Avatar(right_arm_axes=("Lift", "Bend", "Wrist"))
        player = self.player(avatar=avatar)
        invalid = "<<silence pose_path=700:right_arm:0.3:0.2:0+0.05>>"
        player._body_llm = ScriptedLlm((
            "<<silence pose_path=600:right_arm:0.55:0.25:0/hold:2100>>",
            invalid, invalid,
            "<<silence pose_path=900:right_arm:0.3:0.2:0/hold:400>>",
        ))
        self.addAsyncCleanup(player.dispatcher.aclose)
        start = Input("自由活动", "", source="motion")
        self.assertTrue(await player._run_motion_turn([start], background=True))
        handoff = player.dispatcher._pose_handoff
        assert handoff is not None
        player.dispatcher._advance_pose_handoff(handoff.end - 1)
        feedback = player.motion.feedback
        assert feedback is not None
        player.motion.feedback = None  # The body loop consumes the request before planning.
        self.assertFalse(await player._run_motion_turn([feedback], background=True))
        self.assertIn("Unknown pose channel: 0.05", player.latency._recent[-1]["actions"][0]["blocked"]["pose_path"])
        recovery = player.motion.feedback
        assert recovery is not None
        self.assertIsNone(recovery.pose_continuation)

        duration = handoff.release_end - handoff.end
        samples = []
        for index in range(17):
            now = handoff.end + duration * index / 16
            player.dispatcher._advance_pose_handoff(now)
            player.dispatcher._advance_pose_paths(now)
            samples.append(player.dispatcher._pose_start("right")[0])
        self.assertAlmostEqual(samples[0], .55)
        self.assertAlmostEqual(samples[-1], 0)
        self.assertTrue(all(0 <= before - after < .06 for before, after in zip(samples, samples[1:])))
        self.assertTrue(await player._run_motion_turn([recovery], background=True))
        _, start_pose, _ = player.dispatcher._pose_paths["right"]
        self.assertEqual(start_pose, (0.0, 0.0, 0.0))

    async def test_short_autonomous_pose_or_explicit_release_finishes_locally(self):
        avatar = Avatar(right_arm_axes=("TestLift", "TestBend", "TestWrist"))
        for tail in ("hold:400", "hold:2400/release"):
            with self.subTest(tail=tail):
                player = self.player(avatar=avatar)
                body_llm = ScriptedLlm((f"<<silence pose_path=600:right_arm:0.45:0.3:0/{tail}>>",))
                player._body_llm = body_llm
                self.addAsyncCleanup(player.dispatcher.aclose)

                decision = Input("现场安静了一段时间。", "", source="motion", quiet_body_review=True)
                self.assertTrue(await player._run_motion_turn([decision], background=True))
                self.assertIsNone(player.dispatcher._pose_handoff)
                started = player.dispatcher._pose_paths["right"][0]
                player.dispatcher._advance_pose_paths(started + 4)
                self.assertEqual(player.dispatcher._pose_start("right"), (0.0, 0.0, 0.0))
                self.assertIsNone(player.motion.feedback)
                self.assertEqual(len(body_llm.messages), 1)

    async def test_quiet_choice_backs_off_and_drops_finished_activity(self):
        player = self.player()
        player._body_llm = ScriptedLlm(("<<silence>>",))
        player.presence.activity = AttentionFocus("act", "已经做完的活动", time.monotonic())
        player.presence.focus = player.presence.activity
        player.motion.request("现有动作结束", quiet=True)
        body = asyncio.create_task(player._body_loop())
        try:
            async with asyncio.timeout(1):
                while not player.motion.rest_count:
                    await asyncio.sleep(.02)
            self.assertIsNone(player.presence.activity)
            self.assertIsNone(player.presence.focus)
            player.motion.last_review_at = player.presence.quiet_since = time.monotonic() - 15
            presence = asyncio.create_task(player._presence_loop())
            try:
                await asyncio.sleep(.08)
                self.assertEqual(len(player._body_llm.messages), 1)
                self.assertIsNone(player.motion.feedback)
            finally:
                presence.cancel()
                await asyncio.gather(presence, return_exceptions=True)
        finally:
            body.cancel()
            await asyncio.gather(body, return_exceptions=True)
            await player.dispatcher.aclose()

    async def test_constant_contact_is_refreshed_by_motion_feedback(self):
        avatar = Avatar(
            left_arm_axes=("Lift", "Bend", "Wrist"), body_sensors={"Chest": "left"},
            contact_targets={"chest": ContactTarget("Chest", "left", (0.0, 0.0, 0.0), 0)},
        )
        player = self.player(avatar=avatar)
        self.addAsyncCleanup(player.dispatcher.aclose)
        player._on_osc("/avatar/parameters/Chest", [.85])
        await player.dispatcher.apply(parse_control_line("<<silence contact=chest:650>>"))
        self.assertIsNone(player.dispatcher._contact.reached_at)
        with (
            patch("aiplayer.runtime.newest_log", return_value=Path("VRChat.log")),
            patch("aiplayer.runtime.motion_query_port", return_value=9002),
            patch("aiplayer.runtime.query_motion_parameters", return_value={"Chest": .85}) as query,
        ):
            task = asyncio.create_task(player._motion_feedback())
            try:
                async with asyncio.timeout(2):
                    while player.dispatcher._contact is not None:
                        await asyncio.sleep(.02)
                self.assertIn("保持 0.65 秒", player.dispatcher.body_state_text())
                self.assertGreater(query.call_count, 1)
                self.assertIn("Chest", query.call_args_list[0].args[1])
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_contact_slip_reaches_osc_without_dialogue_or_another_body_request(self):
        avatar = Avatar(right_arm_axes=("TestLift", "TestBend", "TestWrist"),
                        body_sensors={"TestHip": "手腕靠近胯"},
                        contact_targets={"hip": ContactTarget("TestHip", "right", (0.0, 0.0, 0.0), 0)})
        player = self.player("<<silence idle=still>>", avatar=avatar)
        player._body_llm = ScriptedLlm(("<<silence contact=hip activity=手靠着胯>>",))
        task = asyncio.create_task(player.run(perception_enabled=False))
        reading_address = "/avatar/parameters/TestHip"
        lift_address = "/avatar/parameters/TestLift"
        try:
            async with asyncio.timeout(4):
                while "接触目标 hip" not in player.dispatcher.body_state_text():
                    await asyncio.sleep(0.02)
                player._on_osc(reading_address, [1.0])
                await asyncio.sleep(0.18)
                lift = 0.0
                while lift < 0.075:
                    packets = [args[0] for _, address, args in player.osc.sent if address == lift_address]
                    lift = packets[-1] if packets else 0.0
                    player._on_osc(reading_address, [max(0.0, 1 - abs(lift - 0.09) * 10)])
                    await asyncio.sleep(0.02)
                self.assertEqual(len(player._body_llm.messages), 1)
                self.assertEqual(len(player.llm.messages), 0)
                self.assertIn("接近强度", player.dispatcher.body_state_text())
                await player.respond("先别动")
                self.assertNotIn("接触目标 hip", player.dispatcher.body_state_text())
                player._on_osc(reading_address, [0.0])
                await asyncio.wait_for(player.dispatcher._motion_task, 1.5)
                lifted = [args[0] for _, addr, args in player.osc.sent if addr == lift_address]
                self.assertEqual(lifted[-1], 0.0)
        finally:
            task.cancel()
            await task

    async def test_view_continuation_obeys_body_budget_and_dialogue_still_runs(self):
        player = self.player("<<silence>>")
        player.cfg = replace(player.cfg, latency=replace(player.cfg.latency, max_merge_inputs=1))
        player._motion_followups = 3
        player._exit_after_turns = 1
        player.dispatcher.can_continue_view = lambda generation: generation == 1
        player._on_view_continue(1)
        player.feed("我回来了")
        await asyncio.wait_for(player._turns(), 1)
        messages, = player.llm.messages
        self.assertIn("我回来了", messages[-1]["content"])
        self.assertEqual(player._motion_followups, 0)

    async def test_inputs_collected_while_speaking_respect_batch_limit_and_order(self):
        player = self.player()
        player.cfg = replace(player.cfg, latency=replace(player.cfg.latency, max_merge_inputs=2))
        player._exit_after_turns = 4
        seen = []

        async def collect(batch, *, overlap_playback):
            self.assertTrue(overlap_playback)
            seen.append([item.text for item in batch])
            player.turns_done += 1
            if player.turns_done == 1:
                for n in range(1, 7):
                    player.feed(str(n))

        player._run_turn = collect
        player.feed("0")
        await asyncio.wait_for(player._turns(), 1)
        self.assertEqual(seen, [["0"], ["1", "2"], ["3", "4"], ["5", "6"]])

    async def test_listen_waits_through_pauses_then_yields_once_to_an_actual_answer(self):
        player = self.player("<<silence focus=listen:等你说完>>", "<<silence>>",
                             "<<focus=listen:等你说完>>\n嗯，我听着。", "没想到是这样。", "<<silence>>")
        self.addAsyncCleanup(player.dispatcher.aclose)
        for line in ("我跟你说个故事。", "等下，让我想想。", "你还在听吗？"):
            player.feed(line)
            await player._run_turn([player.inputs.get_nowait()])
            self.assertIsNone(player.presence.opportunity(time.monotonic() + 50, 1))
            self.assertEqual(player.presence.focus.kind, "listen")
        player.feed("结果它就是那片叶子。")
        await player._run_turn([player.inputs.get_nowait()])
        self.assertIsNone(player.presence.focus)
        gap = player.presence.opportunity(time.monotonic() + 2, 1)
        self.assertEqual(gap.partner, ("console", "控制台"))
        await player._run_turn([Input("", "", source="presence", speech_focus=gap)])
        self.assertIsNone(player.presence.opportunity(time.monotonic() + 100, 1))

    async def test_spoken_followup_preserves_the_topic_owner_and_consumes_generic_review(self):
        player = self.player("<<focus=consider:海边那棵树>>\n我也去过那里。",
                             "<<say=on>>\n你还记得那棵树吗？", "那就下次一起去。")
        self.addAsyncCleanup(player.dispatcher.aclose)
        speaker = SpeakerLabel("声音 1", "here", 1)
        player._on_stt_transcript("我前几天去了海边。", "zh", speaker)
        await player._run_turn([player.inputs.get_nowait()])
        gap = player.presence.opportunity(time.monotonic() + 3, 1)
        self.assertEqual(gap.kind, "consider")
        self.assertIsNone(player.presence.speech_review)
        await player._run_turn([Input("", "", source="presence", speech_focus=gap)])
        self.assertIsNone(player.presence.opportunity(time.monotonic() + 100, 1))
        player._on_stt_transcript("当然记得。", "zh", speaker)
        await player._run_turn([player.inputs.get_nowait()])
        self.assertIn("同一来源", player.llm.messages[-1][-2]["content"])

    async def test_quiet_review_can_save_one_thought_but_cannot_chain_itself(self):
        for last in ("<<say=on>>\n一起去看海吧。", "<<silence focus=consider:再约一次>>"):
            with self.subTest(last=last):
                player = self.player("<<silence focus=consider:想去看海>>", last)
                self.addAsyncCleanup(player.dispatcher.aclose)
                player._handle_event(LogEvent("player_join", "", data={"name": "甲"}))
                review = player.presence.opportunity(time.monotonic() + 2, 1)
                await player._run_turn([Input("", "", source="presence", speech_focus=review)])
                self.assertFalse(player.memory.render())
                self.assertIsNone(player.presence.opportunity(time.monotonic(), 1))
                player._handle_event(LogEvent("player_join", "", data={"name": "乙"}))
                thought = player.presence.opportunity(time.monotonic() + 2, 1)
                self.assertEqual((thought.kind, thought.subject, thought.partner),
                                 ("consider", "想去看海", ("chat", "甲")))
                await player._run_turn([Input("", "", source="presence", speech_focus=thought)])
                self.assertIsNone(player.presence.opportunity(time.monotonic() + 90, 1))
                self.assertEqual(len(player.llm.messages), 2)
                if "say=on" in last:
                    self.assertEqual(player.conversation.last_partner, ("chat", "甲"))
                    self.assertEqual(player.memory.render(), [{"role": "assistant", "content": "一起去看海吧。"}])
                else:
                    self.assertFalse(player.memory.render())

    async def test_focus_survives_silence_links_to_body_and_clears_on_topic_change(self):
        player = self.player(
            "<<silence focus=listen:等地图故事的结尾>>",
            "<<silence focus=listen:等地图故事的结尾 head=up:soft:150>>",
            "<<action=none focus=clear>>\n好，换个话题。",
        )
        try:
            player.feed("地图后面的事我想想怎么说")
            await player._run_turn([player.inputs.get_nowait()])
            since = time.monotonic() - 17
            player.presence.focus = replace(player.presence.focus, since=since)
            await player._run_turn([])
            context = player.llm.messages[-1][-1]["content"]
            self.assertIn("等地图故事的结尾。已持续约 17 秒", context)
            self.assertEqual(player.presence.focus.since, since)
            await asyncio.wait_for(player.dispatcher._motion_task, 1)
            self.assertTrue(any(addr == "/input/LookVertical" and args[0] > 0 for _, addr, args in player.osc.sent))
            feedback = player.inputs.get_nowait()
            player.feed("先不聊地图了")
            await player._run_turn([feedback, player.inputs.get_nowait()])
            self.assertIsNone(player.presence.focus)
            self.assertEqual(len(player.llm.messages), 3)
        finally:
            await player.dispatcher.aclose()

    async def test_listening_focus_waits_for_audio_and_drops_outdated_idle_reply(self):
        player = self.player("<<silence focus=listen:等下半句>>", "<<action=none>>\n还在吗？")
        await player._run_turn([])
        sound = SimpleNamespace(sound_quiet_until=time.monotonic() + 4, reset_room=lambda: None)
        player._stt_listener = sound
        self.assertTrue(player._audio_active(time.monotonic()))
        await player._run_turn([])
        self.assertIn("idle_yielded_to_audio", player.latency._recent[-1]["marks_s"])
        self.assertFalse(any(addr == "/chatbox/input" for _, addr, _ in player.osc.sent))
        player._handle_event(LogEvent("world", "", data={"world": "new"}))
        self.assertIsNone(player.presence.focus)

    async def test_accepted_activity_stays_in_focus_until_standing_still(self):
        player = self.player("<<silence move=back:normal:150 activity=腾出位置>>",
                             "<<silence idle=still>>", allow_move=True)
        try:
            await player._run_turn([])
            await asyncio.wait_for(player.dispatcher._motion_task, 1)
            self.assertEqual(player.presence.focus.subject, "腾出位置")
            await player._run_turn([player.inputs.get_nowait()])
            context = player.llm.messages[-1][-1]["content"]
            self.assertIn("正在做的事：腾出位置", context)
            self.assertIsNone(player.presence.focus)
        finally:
            await player.dispatcher.aclose()

    async def test_listening_keeps_body_intent_available_for_the_next_decision(self):
        player = self.player(
            "<<silence head=right:soft:200 activity=看向房间另一侧>>",
            "<<silence focus=listen:等故事讲完>>",
            "<<silence>>",
        )
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player._run_turn([])
        player.feed("我继续讲，你先听。")
        await player._run_turn([player.inputs.get_nowait()])
        self.assertEqual(player.presence.focus.kind, "listen")
        await player._run_turn([])
        context = "\n".join(msg["content"] for msg in player.llm.messages[-1])
        self.assertIn("等故事讲完", context)
        self.assertIn("【身体活动意图】看向房间另一侧", context)

    def test_recent_audio_changes_when_the_same_intent_is_ready(self):
        focus = AttentionFocus("consider", "想追问", 8.0)
        quiet = Presence(0)
        quiet.focus = focus
        no_transcript = Presence(0)
        no_transcript.focus = focus
        for instant in range(5, 11):
            no_transcript.update(instant, audio_active=True, busy=False, last_heard=None)
        self.assertTrue(no_transcript.listening)
        self.assertIsNone(no_transcript.opportunity(10, 25))
        no_transcript.update(10.1, audio_active=False, busy=False, last_heard=None)
        self.assertEqual(quiet.opportunity(11.4, 25), focus)
        self.assertIsNone(no_transcript.opportunity(11.4, 25))
        self.assertEqual(no_transcript.opportunity(13, 25), focus)
        self.assertIsNone(no_transcript.opportunity(40, 25))

    async def test_model_sees_calibrated_yaw_floor(self):
        avatar = load_config(Path(__file__).resolve().parents[1] / "config.toml").avatar
        player = self.player("<<silence>>", avatar=avatar)
        await player._run_turn([])
        context = player.llm.messages[-1][-1]["content"]
        self.assertIn("非零水平目标的幅度至少抬到 0.6", context)
        self.assertIn("没有游戏朝向回读", context)

    async def test_dispatched_step_is_available_in_followup_context(self):
        player = self.player(
            "<<move=back:0.6:600>>",
            "<<action=none>>\n我看一下刚才的记录。",
            allow_move=True,
        )
        try:
            player.feed("后退一下。")
            await player._run_turn([player.inputs.get_nowait()])
            await asyncio.sleep(0)
            self.assertTrue(any(
                addr == "/input/Vertical" and args[0] < 0 for _, addr, args in player.osc.sent
            ))
            player.feed("刚才用了什么参数？")
            await player._run_turn([player.inputs.get_nowait()])
            context = "\n".join(msg["content"] for msg in player.llm.messages[-1])
            self.assertIn("后退一下。）：已派发 move=back:0.6:600", context)
        finally:
            await player.dispatcher.aclose()

    async def test_spoken_steps_require_the_requested_direction_before_dispatch(self):
        for text, first in (("哎，后退后退，倒退一点。", "我退，再退一点。"),
                            ("来后退一下，后退几步。", "<<move=forward:0.6:600>>\n好。")):
            with self.subTest(text=text):
                player = self.player(first, "<<move=back:0.5:600>>\n这里吗？", allow_move=True)
                self.addAsyncCleanup(player.dispatcher.aclose)
                player._body_llm = ScriptedLlm([])
                player._queue_player_input(Input(text, "甲", source="stt", addressed=True))
                item = player.inputs.get_nowait()
                self.assertIs(player.motion.waiting_for, item)
                await player._run_turn([item])
                report = player.latency._recent[-1]
                self.assertIn("missing_action_retry", report["marks_s"])
                self.assertNotIn("requested_motion_not_sent", report["marks_s"])
                self.assertEqual([a["details"] for a in report["actions"]], [["move=back:0.5:600"]])
                self.assertIsNone(player.motion.waiting_for)
                self.assertIsNone(player.motion.last_heard)

    def test_step_request_checks_path_order_without_turning_descriptions_into_commands(self):
        for text in ("我以前后退过。", "你刚才后退了吗？", "别后退。", "前进是什么意思？", "刚才往左走了吗？"):
            self.assertFalse(MotionRequest.parse([text]), text)
        for text, direction in (("前进两步", "forward"), ("往左挪一点", "left"), ("你再退几步吧", "back"),
                                ("请向右走一步", "right"), ("后退几步", "back")):
            request = MotionRequest.parse([text])
            self.assertEqual(request.hint(), "move=" + direction)
        repeated = MotionRequest.parse(["后退一下，后退几步。"])
        self.assertEqual(repeated.hint(), "move=back")
        twice = MotionRequest.parse(["后退一步，再后退一步。"])
        self.assertFalse(twice.review(parse_control_line("<<move=back>>"), Avatar())[0])
        request = MotionRequest.parse(["先后退两步再往左走一步"])
        for first, last, ok in (("back", "left", True), ("left", "back", False)):
            path = f"move:{first}:soft:400/move:{last}:soft:400"
            self.assertEqual(request.review(parse_control_line(f"<<motion_path={path}>>"), Avatar()), (ok, not ok))

    async def test_explicit_no_action_remains_authoritative_for_movement_requests(self):
        player = self.player("<<action=none>>\n这次我就站在这里。", allow_move=True)
        await player._run_turn([Input("后退一下。", "你")])
        self.assertEqual(len(player.llm.messages), 1)
        self.assertEqual(player.latency._recent[-1]["actions"], [])
        self.assertEqual(player.memory.render()[-1]["content"], "这次我就站在这里。")

    async def test_idle_action_without_text_reaches_the_view_axis(self):
        for control in ("<<head=right>>", "<<silence head=right>>", "<<silence head=right>>\n"):
            with self.subTest(control=control):
                player = self.player(control)
                await player._run_turn([])
                await asyncio.sleep(0)
                self.assertTrue(any(addr == "/input/LookHorizontal" and args[0] > 0
                                    for _, addr, args in player.osc.sent))
                self.assertFalse(any(addr == "/chatbox/input" for _, addr, _ in player.osc.sent))
                await player.dispatcher.aclose()

    async def test_idle_repeated_text_keeps_the_action_and_skips_the_bubble(self):
        player = self.player("<<head=right:normal:150>>\n我在这里！")
        self.addAsyncCleanup(player.dispatcher.aclose)
        player.memory.add("你在哪里？", "我在这里。")
        await player._run_turn([])
        await asyncio.sleep(0)
        report = player.latency._recent[-1]
        self.assertIn("idle_repeat_suppressed", report["marks_s"])
        self.assertEqual(report["chars"], 0)
        self.assertTrue(any(addr == "/input/LookHorizontal" and args[0] > 0
                            for _, addr, args in player.osc.sent))
        self.assertFalse(any(addr == "/chatbox/input" for _, addr, _ in player.osc.sent))
        self.assertEqual(len(player.memory.render()), 2)

    async def test_motion_can_continue_without_another_player_input(self):
        player = self.player("<<head=left:soft:100 activity=环顾房间>>", "<<head=right:soft:100>>")
        player.feed("自己活动一会儿")
        player._exit_after_turns = 2
        try:
            await asyncio.wait_for(player._turns(), 2)
            await asyncio.sleep(0.06)
            self.assertIn("环顾房间", player.llm.messages[-1][-1]["content"])
            values = [args[0] for _, addr, args in player.osc.sent if addr == "/input/LookHorizontal"]
            self.assertLess(min(values), 0)
            self.assertGreater(max(values), 0)
        finally:
            await player.dispatcher.aclose()

    async def test_body_decisions_start_alone_continue_and_yield_to_standing_still(self):
        player = self.player("<<silence idle=still>>")
        player.cfg = replace(
            player.cfg, attention=replace(player.cfg.attention, idle_check_seconds=0, body_review_seconds=1)
        )
        player._body_llm = ScriptedLlm((
            "<<head=left:normal:150 activity=留意周围>>\n我先向左转。",
            "<<head=right:normal:150 activity=观察另一侧>>",
        ))
        player._exit_after_turns = 1
        body_task = asyncio.create_task(player._body_loop())
        turns_task = asyncio.create_task(player._turns())
        try:
            async with asyncio.timeout(4):
                while not any(addr == "/input/LookHorizontal" and args[0] > 0 for _, addr, args in player.osc.sent):
                    await asyncio.sleep(0.02)
            self.assertEqual(len(player.llm.messages), 0)
            state = player._body_llm.messages[-1][-1]["content"]
            self.assertIn("留意周围", state)
            self.assertTrue(any(addr == "/input/LookHorizontal" and args[0] < 0 for _, addr, args in player.osc.sent))
            self.assertFalse(any(addr == "/chatbox/input" for _, addr, _ in player.osc.sent))
            self.assertIn("motion_narration_suppressed", player.latency._recent[-2]["marks_s"])
            player.feed("先别动")
            await asyncio.wait_for(turns_task, 1)
            await asyncio.sleep(1.05)
            self.assertFalse(player.dispatcher.autonomous_motion_enabled)
            self.assertEqual(len(player._body_llm.messages), 2)
        finally:
            body_task.cancel()
            turns_task.cancel()
            await asyncio.gather(body_task, turns_task, return_exceptions=True)
            await player.dispatcher.aclose()

    async def test_new_direct_input_invalidates_an_inflight_body_decision(self):
        entered, release = asyncio.Event(), asyncio.Event()

        class SlowBody(ScriptedLlm):
            async def stream(self, messages, model=None):
                entered.set()
                await release.wait()
                yield "<<head=left:normal:150>>"

        player = self.player("<<silence idle=still>>")
        player._body_llm = SlowBody(())
        body_task = asyncio.create_task(player._body_loop())
        try:
            await asyncio.wait_for(entered.wait(), 1)
            player.feed("先别动")
            await player._run_turn([player.inputs.get_nowait()])
            release.set()
            async with asyncio.timeout(1):
                while not any("motion_yielded_to_dialogue" in r["marks_s"] for r in player.latency._recent):
                    await asyncio.sleep(0.02)
            self.assertFalse(any(addr == "/input/LookHorizontal" and args[0] != 0 for _, addr, args in player.osc.sent))
        finally:
            body_task.cancel()
            await asyncio.gather(body_task, return_exceptions=True)
            await player.dispatcher.aclose()

    async def test_one_idle_decision_executes_a_complete_view_path(self):
        player = self.player(
            "<<silence idle=free view_path=left:soft:250/center:0:250/right:soft:250 activity=原地环顾>>",
            "<<silence>>",
        )
        try:
            await player._run_turn([])
            self.assertIn("第 1/3 段", player.dispatcher.body_state_text())
            await asyncio.wait_for(player.dispatcher._motion_task, 2)
            values = [args[0] for _, addr, args in player.osc.sent if addr == "/input/LookHorizontal"]
            left = next(i for i, value in enumerate(values) if value < 0)
            right = next(i for i, value in enumerate(values) if value > 0)
            self.assertIn(0, values[left:right])
            self.assertEqual(values[-1], 0)
            self.assertEqual(len(player.llm.messages), 1)
            self.assertTrue(player.inputs.empty())
            self.assertFalse(any(addr == "/chatbox/input" for _, addr, _ in player.osc.sent))
            player.feed("你听得见吗")
            await player._run_turn([player.inputs.get_nowait()])
            context = "\n".join(msg["content"] for msg in player.llm.messages[-1])
            self.assertIn("上段活动「原地环顾」已收尾", context)
            self.assertIn("活动模式：free", context)
        finally:
            await player.dispatcher.aclose()

    async def test_active_mode_appends_before_release_without_a_player_prompt(self):
        player = self.player(
            "<<silence view_path=left:soft:450>>",
            "<<silence view_path=left:normal:200/right:soft:200>>",
            "<<silence>>",
        )
        player._exit_after_turns = 3
        player.feed("开始活动")
        try:
            await asyncio.wait_for(player._turns(), 2)
            await asyncio.wait_for(player.dispatcher._motion_task, 2)
            values = [args[0] for _, addr, args in player.osc.sent if addr == "/input/LookHorizontal"]
            self.assertIn(-0.6, values)
            self.assertGreater(max(values), 0)
            self.assertEqual(values[-1], 0)
            self.assertEqual(len(player.llm.messages), 3)
            self.assertFalse(any(addr == "/chatbox/input" for _, addr, _ in player.osc.sent))
        finally:
            await player.dispatcher.aclose()

    async def test_mixed_motion_runs_all_steps_from_one_decision(self):
        player = self.player(
            "<<silence motion_path=move:back:normal:150/head:left:normal:150/move:forward:normal:150>>",
            allow_move=True,
        )
        try:
            await player._run_turn([])
            await asyncio.wait_for(player.dispatcher._motion_task, 2)
            relevant = [(addr, args[0]) for _, addr, args in player.osc.sent
                        if addr in {"/input/Vertical", "/input/LookHorizontal"}]
            back = next(i for i, (addr, value) in enumerate(relevant) if addr == "/input/Vertical" and value < 0)
            turn = next(i for i, (addr, value) in enumerate(relevant) if addr == "/input/LookHorizontal" and value < 0)
            forward = next(i for i, (addr, value) in enumerate(relevant) if addr == "/input/Vertical" and value > 0)
            self.assertLess(back, turn)
            self.assertLess(turn, forward)
            self.assertEqual(relevant[-2:], [("/input/Vertical", 0), ("/input/LookHorizontal", 0)])
            self.assertEqual(len(player.llm.messages), 1)
            self.assertTrue(player.inputs.empty())
        finally:
            await player.dispatcher.aclose()

    async def test_standing_still_clears_mixed_motion_steps(self):
        player = self.player(
            "<<silence motion_path=move:back:normal:600/head:left:normal:200>>",
            "<<silence idle=still>>", allow_move=True,
        )
        try:
            await player._run_turn([])
            await asyncio.sleep(0)
            await player._run_turn([])
            await asyncio.wait_for(player.dispatcher._motion_task, 2)
            turns = [args[0] for _, addr, args in player.osc.sent if addr == "/input/LookHorizontal"]
            self.assertTrue(all(value == 0 for value in turns))
            self.assertIn("站定开关：开启", player.dispatcher.body_state_text())
        finally:
            await player.dispatcher.aclose()

    async def test_desktop_glance_only_sends_eye_input_and_releases(self):
        avatar = load_config(Path(__file__).resolve().parents[1] / "config.toml").avatar
        player = self.player("<<silence gaze=left-up:normal:120>>", avatar=avatar)
        try:
            await player._run_turn([])
            self.assertIn("gaze=left:soft:500", player.llm.messages[0][0]["content"])
            self.assertIn("眼球输入：left-up", player.dispatcher.body_state_text())
            await asyncio.sleep(0.18)
            packets = [args for _, addr, args in player.osc.sent if addr == "/tracking/eye/CenterPitchYaw"]
            self.assertEqual(len(packets), 2)
            pitch, yaw = packets[0]
            self.assertLess(pitch, 0)
            self.assertLess(yaw, 0)
            self.assertEqual(packets[1], (0.0, 0.0))
            self.assertFalse(any(addr.startswith("/input/") for _, addr, _ in player.osc.sent))
            self.assertEqual(len(player.llm.messages), 1)
        finally:
            await player.dispatcher.aclose()

    async def test_open_mixed_activity_can_append_a_glance_before_turning(self):
        player = self.player(
            "<<silence motion_path=move:back:normal:400 activity=换个朝向>>",
            "<<silence motion_path=gaze:left:soft:200/head:left:normal:200>>",
            "<<silence>>", allow_move=True, avatar=Avatar(capabilities={"gaze": True}),
        )
        player._exit_after_turns = 3
        player.feed("开始活动")
        try:
            await asyncio.wait_for(player._turns(), 3)
            await asyncio.wait_for(player.dispatcher._motion_task, 2)
            events = [(addr, args) for _, addr, args in player.osc.sent]
            back = next(i for i, (addr, args) in enumerate(events) if addr == "/input/Vertical" and args[0] < 0)
            glance = events.index(("/tracking/eye/CenterPitchYaw", (0.0, -7.0)))
            release = events.index(("/tracking/eye/CenterPitchYaw", (0.0, 0.0)))
            turn = next(i for i, (addr, args) in enumerate(events) if addr == "/input/LookHorizontal" and args[0] < 0)
            self.assertLess(back, glance)
            self.assertLess(glance, release)
            self.assertLess(release, turn)
            self.assertEqual(len(player.llm.messages), 3)
        finally:
            await player.dispatcher.aclose()

    async def test_unsupported_gaze_rejects_the_entire_path(self):
        player = self.player("<<silence motion_path=head:left:normal:200/gaze:up:soft:200>>")
        self.addAsyncCleanup(player.dispatcher.aclose)
        await player._run_turn([])
        self.assertIn("gaze_disabled", player.dispatcher.body_state_text())
        self.assertFalse(player.dispatcher._motion_task)

    async def test_standing_still_releases_and_blocks_gaze(self):
        player = self.player(
            "<<silence gaze=right:normal:2000>>",
            "<<silence idle=still>>",
            "<<silence gaze=down:normal:300>>",
            avatar=Avatar(capabilities={"gaze": True}),
        )
        try:
            for _ in range(3):
                await player._run_turn([])
            eye = [args for _, addr, args in player.osc.sent if addr == "/tracking/eye/CenterPitchYaw"]
            self.assertEqual(eye, [(0.0, 12.0), (0.0, 0.0)])
            self.assertIn("standing_still", player.dispatcher.body_state_text())
        finally:
            await player.dispatcher.aclose()

    async def test_expired_continuation_cannot_restart_motion(self):
        player = self.player(
            "<<silence view_path=left:soft:150>>",
            "<<silence view_path=right:soft:200>>",
        )
        try:
            await player._run_turn([])
            request = await asyncio.wait_for(player.inputs.get(), 1)
            await asyncio.wait_for(player.dispatcher._motion_task, 2)
            await player._run_turn([request])
            values = [args[0] for _, addr, args in player.osc.sent if addr == "/input/LookHorizontal"]
            self.assertLess(min(values), 0)
            self.assertEqual(max(values), 0)
            self.assertTrue(player.dispatcher._motion_task.done())
        finally:
            await player.dispatcher.aclose()

    async def test_still_cancels_pending_view_segments(self):
        player = self.player(
            "<<silence view_path=left:soft:250/right:soft:250>>",
            "<<silence idle=still>>",
        )
        try:
            await player._run_turn([])
            await asyncio.sleep(0)
            await player._run_turn([])
            await asyncio.wait_for(player.dispatcher._motion_task, 2)
            values = [args[0] for _, addr, args in player.osc.sent if addr == "/input/LookHorizontal"]
            self.assertLess(min(values), 0)
            self.assertFalse(any(value > 0 for value in values))
            self.assertEqual(values[-1], 0)
        finally:
            await player.dispatcher.aclose()

    async def test_chat_keeps_single_motion_purpose_until_it_finishes(self):
        player = self.player(
            "<<silence move=back:normal:400 activity=退到旁边>>",
            "<<action=none>>\n我在往后挪。",
            allow_move=True,
        )
        try:
            await player._run_turn([])
            player.feed("刚才在干嘛？")
            await player._run_turn([player.inputs.get_nowait()])
            context = "\n".join(m["content"] for m in player.llm.messages[-1])
            self.assertIn("当前身体活动：退到旁边", context)
            await asyncio.wait_for(player.dispatcher._motion_task, 2)
            settled = player.inputs.get_nowait()
            self.assertIn("退到旁边", settled.text)
            self.assertTrue(player.inputs.empty())
        finally:
            await player.dispatcher.aclose()

    async def test_dialogue_can_reply_and_extend_without_cutting_a_step_short(self):
        player = self.player(
            "<<silence motion_path=move:back:normal:300/head:left:normal:250 activity=活动一下>>",
            "<<action=continue say=on motion_path=move:right:normal:200>>\n你也来吗？",
            allow_move=True,
        )
        try:
            await player._run_turn([])
            renewal = await asyncio.wait_for(player.inputs.get(), 1)
            player.feed("接下来呢？")
            await player._run_turn([renewal, player.inputs.get_nowait()])
            context = "\n".join(m["content"] for m in player.llm.messages[-1])
            self.assertIn("action=continue", context)
            self.assertIn("尚待执行：head:left", context)
            self.assertIn("第 1/3 段", player.dispatcher.body_state_text())
            await asyncio.wait_for(player.dispatcher._motion_task, 2)
            packets = [(addr, args[0]) for _, addr, args in player.osc.sent]
            turn = next(i for i, (addr, val) in enumerate(packets) if addr == "/input/LookHorizontal" and val < 0)
            step = next(i for i, (addr, val) in enumerate(packets) if addr == "/input/Horizontal" and val > 0)
            self.assertLess(turn, step)
            self.assertIn(("/chatbox/input", "你也来吗？"), packets)
        finally:
            await player.dispatcher.aclose()

    async def test_player_input_supersedes_pending_renewal_and_can_resume_after_stop(self):
        player = self.player(
            "<<silence view_path=left:normal:900>>",
            "<<silence view_path=right:strong:400>>",
            "<<silence idle=still>>",
            "<<silence idle=active head=right:normal:200>>",
        )
        stream = player.llm.stream
        async def speak_during_renewal(messages, model=None):
            if len(player.llm.messages) == 1:
                player.feed("身体停一下")
            async for chunk in stream(messages, model):
                yield chunk
        player.llm.stream = speak_during_renewal
        try:
            player._exit_after_turns = 3
            player.feed("开始活动")
            await asyncio.wait_for(player._turns(), 2)
            self.assertIn("站定开关：开启", player.dispatcher.body_state_text())
            self.assertIn("motion_yielded_to_dialogue", player.latency._recent[1]["marks_s"])
            self.assertFalse(player.latency._recent[1]["actions"])
            self.assertFalse(any(addr == "/input/LookHorizontal" and args[0] > 0 for _, addr, args in player.osc.sent))
            player.feed("可以继续了")
            await player._run_turn([player.inputs.get_nowait()])
            await asyncio.wait_for(player.dispatcher._motion_task, 1)
            self.assertTrue(any(addr == "/input/LookHorizontal" and args[0] > 0 for _, addr, args in player.osc.sent))
        finally:
            await player.dispatcher.aclose()

    async def test_late_dialogue_append_preserves_speech_without_starting_new_motion(self):
        player = self.player(
            "<<silence view_path=left:normal:250>>",
            "<<action=continue say=on view_path=right:normal:200>>\n我听见了。",
        )
        try:
            await player._run_turn([])
            renewal = await asyncio.wait_for(player.inputs.get(), 1)
            player.feed("听见了吗？")
            stream = player.llm.stream
            async def slow_reply(messages, model=None):
                await player.dispatcher._motion_task
                async for chunk in stream(messages, model):
                    yield chunk
            player.llm.stream = slow_reply
            await player._run_turn([renewal, player.inputs.get_nowait()])
            self.assertIn("view_continuation_expired", player.latency._recent[-1]["marks_s"])
            self.assertTrue(any(addr == "/chatbox/input" and args[0] == "我听见了。" for _, addr, args in player.osc.sent))
            self.assertFalse(any(addr == "/input/LookHorizontal" and args[0] > 0 for _, addr, args in player.osc.sent))
        finally:
            await player.dispatcher.aclose()

    async def test_lapwing_wave_uses_integer_emote_and_integer_release(self):
        profile = Path(__file__).resolve().parents[1] / "avatar_profiles/lapwing_goodend.toml"
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.toml"
            config.write_text(f'[avatar]\nprofile_file="{profile.as_posix()}"\n', encoding="utf-8")
            avatar = load_config(config).avatar
        player = self.player("<<gesture=wave>>", avatar=avatar)
        try:
            await player._run_turn([])
            await asyncio.sleep(0)
        finally:
            await player.dispatcher.aclose()
        values = [args[0] for _, addr, args in player.osc.sent if addr == "/avatar/parameters/VRCEmote"]
        self.assertEqual(values, [1, 0])
        self.assertTrue(all(type(value) is int for value in values))

    async def test_plain_motion_gets_a_followup_and_can_end_in_silence(self):
        player = self.player("<<head=right:soft:100>>", "<<silence>>")
        player.feed("随便活动一下")
        player._exit_after_turns = 2
        try:
            await asyncio.wait_for(player._turns(), 2)
            self.assertIn("head=right", player.llm.messages[-1][-1]["content"])
            self.assertTrue(player.inputs.empty())
        finally:
            await player.dispatcher.aclose()

    async def test_explicit_trailing_view_control_is_not_lost(self):
        player = self.player("我转过去看看。\n<<head=right:0.3:200>>")
        try:
            await player._run_turn([])
            await asyncio.sleep(0)
            self.assertEqual(len(player.llm.messages), 1)
            self.assertTrue(any(
                addr == "/input/LookHorizontal" and args[0] > 0
                for _, addr, args in player.osc.sent
            ))
            self.assertEqual(player.memory.render(), [])
        finally:
            await player.dispatcher.aclose()

    async def test_ai_selects_idle_motion_and_can_stop_it(self):
        player = self.player(
            "<<silence idle=free>>",
            "<<silence head=right:0.2:600>>",
            "<<silence idle=still>>",
            "<<silence head=left:0.2:600>>",
        )
        try:
            await player._run_turn([])
            self.assertIsNone(player.dispatcher._motion_task)
            await player._run_turn([])
            await asyncio.sleep(0)
            values = [args[0] for _, addr, args in player.osc.sent if addr == "/input/LookHorizontal"]
            self.assertAlmostEqual(max(values), 0.2)
            self.assertGreaterEqual(min(values), 0)
            self.assertIn("关闭，方向输入由你选择", player.llm.messages[-1][-1]["content"])
            await player._run_turn([])
            await asyncio.sleep(0.25)
            values = [args[0] for _, addr, args in player.osc.sent if addr == "/input/LookHorizontal"]
            self.assertEqual(values[-1], 0)
            self.assertTrue(player.dispatcher._motion_task.done())
            await player._run_turn([])
            self.assertTrue(player.dispatcher._motion_task.done())
            self.assertFalse(any(addr == "/chatbox/input" for _, addr, _ in player.osc.sent))
        finally:
            await player.dispatcher.aclose()
