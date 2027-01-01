"""Offline visual memory tests. No game windows, accounts or model endpoints."""

import asyncio
import base64
import io
import json
import sqlite3
import tempfile
import threading
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image, ImageDraw

from aiplayer.brain.dialogue import parse_tool_request
from aiplayer.brain.llm import ToolCall, ToolCallRequest
from aiplayer.config import Vision as VisionConfig, load_config
from aiplayer.latency import LatencyLog
from aiplayer.memory.photos import Frame, PhotoAlbum, save_request
from aiplayer.memory.store import MemoryStore
from aiplayer.osc import VRChatOSC, query_avatar
from aiplayer.perception.images import match_scene, scene_key
from aiplayer.perception.vision import VisionError, VisionObservation, VisionPerception, WindowInfo
from aiplayer.runtime import Input, Player
from aiplayer.speech.speakers import SpeakerLabel


def jpeg():
    buf = io.BytesIO()
    image = Image.new("RGB", (128, 96), "red")
    image.paste("blue", (64, 32, 128, 96))
    image.save(buf, format="JPEG")
    return buf.getvalue()


def scene_jpeg(*, shift=0, flipped=False, quality=88, obscured=False):
    """Simple scene with an immobile HUD and independently movable scenery."""
    image = Image.new("RGB", (640, 400), "#86a8c9")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 224, 640, 400), fill="#4a7261")
    draw.polygon([(35 + shift, 227), (198 + shift, 69), (410 + shift, 227)], fill="#3f4256")
    draw.ellipse((372 + shift, 68, 454 + shift, 150), fill="#ffde81")
    for x, y in ((124, 175), (152, 148), (324, 252), (471, 167), (495, 143)):
        draw.rectangle((x + shift, y, x + shift + 10, 340), fill="#312e1c")
        draw.ellipse((x + shift - 25, y - 38, x + shift + 35, y + 40), fill="#70a730")
    if flipped:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if obscured:
        ImageDraw.Draw(image).rectangle((246, 135, 356, 356), fill="#daa9b3")
    ImageDraw.Draw(image).rectangle((510, 290, 640, 400), fill="#dfccad")
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class Vision:
    last_capture_at = "2026-01-10 10:12:13"

    def __init__(self):
        self.captures = 0
        self.recalled = []

    def capture_image(self):
        self.captures += 1
        return jpeg()

    def describe_photo(self, image, question):
        self.recalled.append(image)
        return "蓝色外套"

    def caption_photo(self, image, prompt, question):
        return self.describe_photo(image, prompt)


class Script:
    def __init__(self, *events):
        self.events = iter(events)
        self.requests = []
        self.captions = []

    async def caption_photo(self, image, prompt, question, detail):
        self.captions.append((image, prompt))
        return "我看到湖面上有橘色晚霞，左边有一艘小帆船。"

    def choose_model(self, text):
        return "text"

    async def stream_with_tools(self, messages, tools, model):
        self.requests.append((messages, {t["function"]["name"] for t in tools}, model))
        yield next(self.events)

    def stream(self, messages, model):
        return self.stream_with_tools(messages, [], model)


class PhotoTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = self.root / "test.sqlite3"

    def test_missing_debug_options_do_not_write_any_image(self):
        folder = self.root / "debug"
        capture = Mock()
        capture.find_window.return_value = WindowInfo(1, 1, "VRChat", 0, 0, 128, 96)
        capture.capture_jpeg.return_value = jpeg()
        vision = VisionPerception(VisionConfig(output_dir=str(folder)), capture=capture)
        self.assertEqual(vision.capture_image(pid=1), jpeg())
        self.assertFalse(folder.exists())

    def player(self, *events, mode="direct", room=True, owner="", language="zh"):
        path = self.root / "config.toml"
        path.write_text(
            f'[memory]\ndb_path="{self.db.as_posix()}"\nphoto_speaker="{owner}"\n'
            f'[vision]\nenabled=true\nmode="{mode}"\nsave_latest=false\nkeep_images=false\n'
            f'output_dir="{self.root.as_posix()}/vision"\n[llm]\nvision_model="pixels"\n'
            f'[language]\ndisplay="{language}"\nspeech="{language}"\n[chatbox]\ndisplay_ms=0\n'
            '[safety]\ndry_run=true\nallow_move=false\n[latency]\nmerge_window_ms=0\n',
            encoding="utf-8",
        )
        cfg = load_config(path)
        osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True)
        self.display = []
        p = Player(cfg, osc, Script(*events), vision=Vision(), latency=LatencyLog(),
                   game_session=room, on_speech=self.display.append, logger=lambda _: None)
        self.addCleanup(osc.close)
        self.addCleanup(p.memory.close)
        self.addAsyncCleanup(p.dispatcher.aclose)
        self.addAsyncCleanup(p.photos.finish_captions)
        return p

    def test_save_requires_an_explicit_visual_request(self):
        for text in ("帮我把这一幕记下来吧", "这张照片帮我存一下", "这是我们第一次来，记住这一刻。",
                     "请记住我的样子", "记住我长什么样", "帮我拍张照！", "把这个画面保存起来",
                     "这里特别漂亮，截个图", "把这一幕记下来，我以后想看看"):
            self.assertEqual(save_request(text), "current", text)
        self.assertEqual(save_request("小羽帮我把这一幕记下来", ("AI", "小羽")), "current")
        for text in ("把刚才那张照片存起来", "记住刚刚的画面", "把那一张保存下来"):
            self.assertEqual(save_request(text), "previous", text)
        for text in ("别拍照", "不要，把这一幕记下来", "如果我说，把这一幕记下来，你会怎么办",
                     "他刚才说，把这一幕记下来。", "举例，记住这一刻", "她说“帮我拍张照”",
                     "他让我转告你，把这一幕记下来", "我只是在复述，帮我拍个照", "等一下，帮我拍照",
                     "记住这一幕，算了", "你还记得昨天的画面吗", "你保存照片了吗？", "我喜欢这里",
                     "我叫小雨，记住这个名字", "看一下我今天的样子", "/photo save 明信片"):
            self.assertEqual(save_request(text), "", text)

    def test_english_photo_requires_a_complete_imperative(self):
        self.assertEqual(save_request("AI, please save this scene.", ("AI",), language="en"), "current")
        self.assertEqual(save_request("Take a photo!"), "")
        self.assertEqual(save_request("Take a photo!", language="en"), "current")
        self.assertEqual(save_request("Save the previous screenshot.", language="en"), "previous")
        for text in ("Don't save this scene.", "Save this scene?", "Can you take a photo?",
                     "If I say 'save this scene', what happens?", "Alex said, take a photo!",
                     "Don't, save this scene.", "Take a photo. Cancel that.", "Save this scene later.",
                     "AIsave this scene.", "I love this place.", "/photo save My house"):
            self.assertEqual(save_request(text, ("AI",), language="en"), "", text)

    async def test_english_photos_obey_owner_and_keep_the_original_note(self):
        p = self.player(language="en", owner="Alex")
        self.assertIn("No saved photos", await p.photo_command("/photo list"))
        note = "AI, save this scene."
        for speaker in (None, SpeakerLabel("Alex"), SpeakerLabel("Pat", registered=True)):
            p._on_stt_transcript(note, "en", speaker)
            await p.inputs.get_nowait().photo_save
        self.assertEqual(p.vision.captures, 0)
        self.assertFalse(p.photos.index)
        p._on_stt_transcript(note, "en", SpeakerLabel("Alex", registered=True))
        await p.inputs.get_nowait().photo_save
        await p.photos.finish_captions()
        self.assertEqual(p.vision.captures, 1)
        self.assertEqual(p.photos.index[1].title, note)
        self.assertIn("Deleted photo #1", await p.photo_command("/photo forget 1"))
        self.assertFalse(p.photos.index)

    async def test_recognized_request_captures_before_dialogue_and_recall_uses_caption(self):
        recall = ToolCallRequest((ToolCall("photo", "recall_photo", '{"query":"帆船"}'),))
        p = self.player("<<action=none>>\n好，留住了。", "<<action=none>>\n湖上有晚霞。",
                        recall, "<<action=none>>\n船在左边。", owner="小雨")
        p.world.world_name = "暮色湖畔"
        owner = SpeakerLabel("小雨", registered=True)
        note = "把这一幕记下来，这是我们第一次来。"
        p._on_stt_transcript(note, "zh", owner)
        item = p.inputs.get_nowait()
        self.assertTrue(item.addressed)
        self.assertIn("已按", await item.photo_save)
        self.assertFalse(p.llm.requests)
        await p.photos.finish_captions()
        photo = p.photos.index[1]
        self.assertEqual((photo.place, photo.title, photo.avatar_id), ("暮色湖畔", note, ""))
        self.assertIn("小帆船", photo.description)
        self.assertEqual(p.llm.captions[0][0], jpeg())
        self.assertNotIn(note, p.llm.captions[0][1])
        await p._run_turn([item])
        self.assertIn("【本机照片保存结果】已按", str(p.llm.requests[0][0]))
        self.assertNotIn("base64,", str(p.llm.requests[0][0]))
        self.assertEqual(self.display, ["好，留住了。"])
        p._enter_room("second")
        for question in ("AI，你还记得那次的晚霞吗？", "AI，那艘船在左边吗？"):
            p._on_stt_transcript(question, "zh", owner)
            await p._run_turn([p.inputs.get_nowait()])
        hint, tools, model = p.llm.requests[1]
        self.assertIn("recall_photo", tools)
        self.assertIn("第一次来", str(hint))
        self.assertIn("小帆船", str(hint))
        self.assertNotIn("base64,", str(hint))
        viewed, _, model = p.llm.requests[-1]
        self.assertEqual(model, "pixels")
        self.assertIn("历史照片", str(viewed))
        self.assertIn(base64.b64encode(jpeg()).decode("ascii"), str(viewed))
        self.assertEqual((len(p.llm.captions), p.vision.captures), (1, 1))
        self.assertIsNone(p.photos.frame)

    def test_scene_comparison_needs_layout_not_just_common_colours_or_hud(self):
        key = scene_key(scene_jpeg())
        self.assertTrue(key)
        self.assertLess(len(key), 512)
        shifted = scene_jpeg(shift=51, quality=57)
        self.assertEqual(match_scene(shifted, [(1, key)]), 1)
        self.assertIsNone(match_scene(scene_jpeg(flipped=True), [(1, key)]))
        self.assertIsNone(match_scene(shifted, [(1, key), (2, key)]))
        self.assertIsNone(match_scene(shifted, [(1, b"invalid")]))
        self.assertIsNone(match_scene(b"corrupt JPEG", [(1, key)]))
        self.assertEqual(match_scene(scene_jpeg(obscured=True), [(1, key)]), 1)
        different = scene_key(scene_jpeg(flipped=True))
        others = [(i, different) for i in range(2, 162)]
        self.assertEqual(match_scene(shifted, others + [(1, key)]), 1)
        blank = io.BytesIO()
        Image.new("RGB", (640, 400), "black").save(blank, format="JPEG")
        self.assertFalse(scene_key(blank.getvalue()))
        self.assertIsNone(match_scene(blank.getvalue(), [(1, key)]))
        # A stationary panel against a blank wall has edges, but cannot
        # establish where the player is, even when the pixels are identical.
        panel = Image.new("RGB", (640, 400), "#939393")
        draw = ImageDraw.Draw(panel)
        for x in range(452, 580, 45):
            for y in range(80, 326, 80):
                draw.rectangle((x, y, x + 18, y + 40), fill="#0d1d1f")
        buf = io.BytesIO()
        panel.save(buf, format="JPEG")
        self.assertIsNone(match_scene(buf.getvalue(), [(1, scene_key(buf.getvalue()))]))

    async def test_seeing_familiar_view_cues_one_memory_without_old_pixels_or_new_calls(self):
        look = ToolCallRequest((ToolCall("look", "look_scene", "{}"),))
        p = self.player(look, "<<action=none>>\n有点眼熟。", look, "<<action=none>>\n看到了。",
                        "<<action=none>>\n嗯。", owner="小雨")
        original, current = scene_jpeg(), scene_jpeg(shift=33, quality=62)
        await p.photos.save(Frame(original, "2020-01-03 10:11:12", "", "湖边"), "我们第一次野餐")
        await p.photos.finish_captions()
        p._enter_room("second")
        p.world.world_name = "湖边"
        owner = SpeakerLabel("小雨", registered=True)
        with (patch.object(p.vision, "capture_image", return_value=current) as capture,
              patch.object(MemoryStore, "photo_image", side_effect=AssertionError("old JPEG read")),
              patch("aiplayer.memory.photos.match_scene", wraps=match_scene) as compare):
            for question in ("AI，往这儿瞧瞧", "AI，再看一眼", "AI，你好吗"):
                await p._run_turn([Input(question, "小雨", source="stt", voice_label=owner, addressed=True)])
        self.assertEqual((capture.call_count, compare.call_count, len(p.llm.requests), len(p.llm.captions)), (2, 1, 5, 1))
        prompts = [str(messages) for messages, _, _ in p.llm.requests]
        self.assertEqual([i for i, text in enumerate(prompts) if "似曾相识" in text], [1])
        self.assertNotIn("野餐", prompts[0])
        self.assertIn("第一次野餐", prompts[1])
        self.assertIn("小帆船", prompts[1])
        self.assertIn("2020-01-03", prompts[1])
        self.assertIn("最新截图", prompts[1])
        self.assertEqual(prompts[1].count("base64,"), 1)
        self.assertIn(base64.b64encode(current).decode(), prompts[1])
        self.assertNotIn(base64.b64encode(original).decode(), prompts[1])
        self.assertEqual(p.photos.select("")[0].id, 1)
        self.assertEqual(p.photos.frame.jpeg, current)
        self.assertEqual(list(p.photos.index), [1])

    async def test_local_scene_cue_is_separate_from_live_details_and_lexical_recall(self):
        p = self.player("<<look=scene>>\n", "<<action=none>>\n看到了。",
                        "<<look=scene>>\n", "<<action=none>>\n在呢。", mode="local")
        await p.photos.save(Frame(scene_jpeg(), Vision.last_capture_at, ""), "野餐地点")
        await p.photos.finish_captions()
        p._enter_room("second")
        p.vision.last_frame = None

        def observe(_):
            p.vision.last_frame = (scene_jpeg(shift=-45), Vision.last_capture_at)
            return "现场有绿树"

        p.vision.observe = observe
        await p._run_turn([Input("看一下野餐地点", "你", addressed=True)])
        self.assertNotIn("似曾相识", str(p.llm.requests[-1][0]))
        self.assertIn("相关的照片记忆", str(p.llm.requests[-1][0]))
        await p._run_turn([Input("你瞧瞧", "你", addressed=True)])
        prompt = str(p.llm.requests[-1][0])
        self.assertIn("现场有绿树", prompt)
        self.assertIn("似曾相识", prompt)
        self.assertIn("野餐地点", prompt)
        self.assertNotIn("base64,", prompt)
        self.assertEqual(len(p.vision.recalled), 1)  # Initial caption only.

    async def test_live_look_cannot_open_a_private_memory_for_another_speaker(self):
        p = self.player(*["<<look=scene>>\n", "<<action=none>>\n看到了。"] * 3, owner="小雨")
        data = scene_jpeg()
        await p.photos.save(Frame(data, Vision.last_capture_at, ""), "私人野餐")
        await p.photos.finish_captions()
        p._enter_room("second")
        visitor = Input("瞧瞧", "小雨", source="chat", addressed=True)
        with (patch.object(p.vision, "capture_image", return_value=data),
              patch.object(p.photos, "associate", side_effect=AssertionError("private match attempted"))):
            await p._run_turn([visitor])
            await p._run_turn([Input("看看", "小雨", source="stt", voice_label=SpeakerLabel("小雨"), addressed=True)])
            await p._run_turn([Input("看一下", "你", addressed=True), visitor])
        self.assertEqual(len(p.llm.requests), 6)
        self.assertNotIn("私人野餐", str(p.llm.requests))
        self.assertIsNone(p.photos.last_viewed)

    async def test_scene_lifetime_and_local_only_index_upgrade(self):
        store = MemoryStore(self.db)
        self.addCleanup(store.close)
        data = scene_jpeg()
        old = store.save_photo("在山里", "2020-01-03", data, place="山顶")
        own = store.save_photo("自己的外观", "2020-01-03", data, avatar_id="one")
        caption = AsyncMock()
        album = PhotoAlbum(store, describe=caption)
        with patch.object(store, "photo_image", wraps=store.photo_image) as read:
            await album.index_old_scenes()
            album = PhotoAlbum(store)
            await album.index_old_scenes()
            read.assert_called_once_with(old.id)
        caption.assert_not_awaited()
        self.assertIsNone(album.index[own.id].scene_key)
        self.assertTrue(album.index[old.id].scene_key)
        album.frame = Frame(data, "2026-01-03", "", "海边")
        self.assertIsNone(await album.associate(album.frame))
        album.frame = Frame(data, "2026-01-03", "", "山顶")
        self.assertEqual(await album.associate(album.frame), old.id)
        self.assertIsNone(await album.associate(album.frame))
        album.enter_room()
        self.assertEqual(await album.associate(album.frame), old.id)
        await album.command("/photo forget 1")
        self.assertFalse(album.association_hint(old.id))
        self.assertIsNone(await album.associate(album.frame))
        self.assertEqual(store.photos(), [own])
        saved = await album.save(album.frame, "这次")
        self.assertIsNone(await album.associate(album.frame))
        album.enter_room()
        self.assertEqual(await album.associate(album.frame), saved.id)

    async def test_slow_scene_comparison_skips_hint_and_cannot_retarget_the_next_turn(self):
        p = self.player("<<look=scene>>\n", "<<action=none>>\n绿树。")
        data = scene_jpeg()
        await p.photos.save(Frame(data, Vision.last_capture_at, ""), "高山野餐")
        await p.photos.finish_captions()
        p._enter_room("second")
        release = threading.Event()

        def delayed(*_):
            release.wait(3)
            return 1

        try:
            with (patch.object(p.vision, "capture_image", return_value=data),
                  patch("aiplayer.memory.photos.match_scene", side_effect=delayed) as compare):
                await asyncio.wait_for(p._run_turn([Input("看这边", "你", addressed=True)]), 1.5)
                compare.assert_called_once()
        finally:
            release.set()
        self.assertIn("最新截图", str(p.llm.requests[-1][0]))
        self.assertNotIn("高山野餐", str(p.llm.requests))
        self.assertIsNone(p.photos.last_viewed)
        self.assertEqual(await p.photos.associate(p.photos.frame), 1)

    async def test_forget_or_new_frame_during_comparison_invalidates_the_result(self):
        store = MemoryStore(self.db)
        self.addCleanup(store.close)
        album = PhotoAlbum(store)
        frame = Frame(scene_jpeg(), Vision.last_capture_at, "")
        await album.save(frame, "私人备注")
        album.enter_room()
        album.frame = frame

        async def changed(*_):
            album.frame = Frame(scene_jpeg(flipped=True), Vision.last_capture_at, "")
            return 1

        with patch("aiplayer.memory.photos.asyncio.to_thread", side_effect=changed):
            self.assertIsNone(await album.associate(frame))
        album.frame = frame
        real_thread = asyncio.to_thread

        async def deleted(fn, *args):
            if fn is match_scene:
                await album.command("/photo forget 1")
                return 1
            return await real_thread(fn, *args)

        with patch("aiplayer.memory.photos.asyncio.to_thread", side_effect=deleted):
            self.assertIsNone(await album.associate(frame))
        self.assertIsNone(album.last_viewed)
        self.assertFalse(album.index)

    async def test_transcripts_and_names_cannot_grant_themselves_photo_access(self):
        p = self.player("<<look=photo query=1>>\n", "<<action=none>>\n没看到。", owner="小雨")
        p.photos.frame = Frame(jpeg(), Vision.last_capture_at, "")
        await p.photo_command("/photo save 流星雨的私人备注")
        await p.photos.finish_captions()
        for voice in (None, SpeakerLabel("小雨"), SpeakerLabel("声音 1", "abc", 1),
                      SpeakerLabel("小雪", registered=True)):
            p._on_stt_transcript("AI，把这一幕记下来", "zh", voice)
            request = p.inputs.get_nowait()
            self.assertIn("未保存", await request.photo_save)
        p._route_ambient_input("把刚才的照片保存下来", "小雨", source="chat")
        self.assertIn("未保存", await p.inputs.get_nowait().photo_save)
        self.assertEqual(list(p.photos.index), [1])
        await p._run_turn([Input("给我看流星雨", "小雨", source="chat", addressed=True)])
        self.assertNotIn("recall_photo", p.llm.requests[0][1])
        self.assertIn("没有访问", str(p.llm.requests[-1][0]))
        self.assertNotIn("私人备注", str(p.llm.requests))
        self.assertNotIn("base64,", str(p.llm.requests))
        self.assertEqual(p.vision.captures, 0)
        disabled = self.player()
        disabled._on_stt_transcript("帮我拍张照", "zh", SpeakerLabel("小雨", registered=True))
        self.assertIn("未保存", await disabled.inputs.get_nowait().photo_save)
        self.assertEqual(disabled.vision.captures, 0)

    async def test_calling_the_ai_by_name_does_not_recall_every_named_photo(self):
        p = self.player("<<action=none>>\n在呢。", owner="小雨")
        p._on_stt_transcript("AI，把这一幕记下来。", "zh", SpeakerLabel("小雨", registered=True))
        await p.inputs.get_nowait().photo_save
        await p.photos.finish_captions()
        p._on_stt_transcript("AI，你还在吗？", "zh", SpeakerLabel("小雨", registered=True))
        await p._run_turn([p.inputs.get_nowait()])
        self.assertNotIn("小帆船", str(p.llm.requests))
        self.assertEqual(p.photos.select("船")[0].id, 1)

    async def test_previous_photo_is_explicit_and_never_replaced_by_a_live_image(self):
        p = self.player()
        p.feed("把刚刚那张照片存起来")
        self.assertIn("没有保存", await p.inputs.get_nowait().photo_save)
        frame = Frame(jpeg(), "2026-01-01 20:00", "one", "紫色湖畔")
        p.photos.frame = frame
        p.feed("把刚刚那张照片存起来")
        p.photos.frame = None
        self.assertIn("已按", await p.inputs.get_nowait().photo_save)
        photo = p.photos.index[1]
        self.assertEqual((photo.captured_at, photo.place), (frame.captured_at, frame.place))
        self.assertEqual(await p.photos.image(photo), frame.jpeg)
        p.feed("保存上一条，记住刚才的画面")
        request = p.inputs.get_nowait()
        p._enter_room("another")
        self.assertIn("未保存", await request.photo_save)
        self.assertEqual(p.vision.captures, 0)
        self.assertEqual(len(p.photos.index), 1)

    async def test_a_slow_caption_does_not_hold_up_the_reply_or_undo_forget(self):
        started, release = asyncio.Event(), asyncio.Event()
        async def slow(*_):
            started.set()
            await release.wait()
            return "一艘小船"
        p = self.player("<<action=none>>\n好。")
        p.llm.caption_photo = slow
        p.feed("记住这一刻")
        request = p.inputs.get_nowait()
        try:
            await asyncio.wait_for(started.wait(), 3)
            await asyncio.wait_for(p._run_turn([request]), 3)
            self.assertEqual(self.display, ["好。"])
            self.assertEqual(p.photos.index[1].description, "")
            self.assertIn("正在配描述", await p.photo_command("/photo"))
            self.assertIn("已删除", await p.photo_command("/photo forget 1"))
        finally:
            release.set()
        self.assertNotIn(1, p.photos.index)
        self.assertIsNone(p.photos.last_viewed)
        store = MemoryStore(self.db)
        self.addCleanup(store.close)
        self.assertFalse(store.describe_photo(1, "迟到的描述"))
        self.assertEqual(store.photos(), [])

    async def test_caption_failure_preserves_photo_and_retries_only_on_selected_recall(self):
        p = self.player("<<action=none>>\n看到了。")
        p.llm.caption_photo = AsyncMock(side_effect=[VisionError("offline"), "", "一对长椅"])
        p.photos.frame = Frame(jpeg(), Vision.last_capture_at, "")
        for note in ("桥头", "街角"):
            await p.photo_command("/photo save " + note)
            await p.photos.finish_captions()
        self.assertIn("桥头", await p.photo_command("/photo"))
        self.assertIn("暂无描述", await p.photo_command("/photo"))
        self.assertEqual(p.photos.index[1].description, "")
        self.assertEqual(await p.photos.image(p.photos.index[1]), jpeg())
        await p.photo_command("/photo ask 1 桥上有什么？")
        await p._run_turn([p.inputs.get_nowait()])
        await p.photos.finish_captions()
        self.assertEqual(p.photos.index[1].description, "一对长椅")
        self.assertEqual(p.photos.index[2].description, "")
        self.assertEqual(p.llm.caption_photo.await_count, 3)

    async def test_legacy_photos_migrate_without_capturing_or_changing_saved_pixels(self):
        db = sqlite3.connect(self.db)
        db.execute("CREATE TABLE photos(id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, "
                   "captured_at TEXT NOT NULL, avatar_id TEXT NOT NULL, jpeg BLOB NOT NULL)")
        db.execute("INSERT INTO photos VALUES(1, '蓝围巾', ?, 'one', ?)", (Vision.last_capture_at, jpeg()))
        db.commit()
        db.close()
        p = self.player()
        p.photos.set_avatar("one", "月亮")
        old = p.photos.portrait
        self.assertEqual((old.id, old.title, old.description, old.place), (1, "蓝围巾", "", ""))
        self.assertEqual(await p.photos.image(old), jpeg())
        self.assertFalse(p.llm.captions)
        self.assertFalse(p.photos.hints("蓝围巾"))
        self.assertIsNone(p.photos.select("#1")[0])
        p.memory.close()
        db = MemoryStore(self.db)
        self.addCleanup(db.close)
        self.assertEqual(db.photos(), [old])

    async def test_overlapping_memories_require_clarification_and_ignore_generic_dates(self):
        store = MemoryStore(self.db)
        self.addCleanup(store.close)
        album = PhotoAlbum(store)
        frame = Frame(jpeg(), date.today().isoformat(), "")
        first = await album.save(frame, "湖边的晚霞")
        await album.save(frame, "山顶的晚霞")
        self.assertFalse(album.hints("今天怎么样"))
        self.assertFalse(album.hints("今天？"))
        self.assertIsNone(album.select("今天的游轮")[0])
        self.assertFalse(album.hints("你喜欢哪种照片？"))
        self.assertIn("山顶", album.hints("今天的照片"))
        self.assertIn("哪次", album.select("晚霞")[1])
        self.assertIsNone(album.select("")[0])
        self.assertIn("湖边", album.hints("记得湖边的晚霞吗？"))
        self.assertEqual(album.select("")[0], first)
        self.assertIsNone(album.select("没有见过的游轮")[0])

    async def test_slow_live_observation_cannot_delay_or_replace_a_new_photo(self):
        p = self.player("<<look=scene>>\n", "<<action=none>>\n看到了。", mode="local")
        capture = Mock()
        capture.find_window.return_value = WindowInfo(1, 1, "VRChat", 0, 0, 128, 96)
        capture.capture_jpeg.side_effect = [b"older view", jpeg(), b"next live view"]
        p.vision = VisionPerception(p.cfg.vision, capture=capture)
        waiting, release = threading.Event(), threading.Event()

        def observe(image, _):
            if image == b"older view":
                waiting.set()
                release.wait(5)
                return VisionObservation("旧景")
            return VisionObservation("新景")

        with (patch("aiplayer.perception.vision.find_vrchat_pid", return_value=1),
              patch.object(p.vision, "_describe", side_effect=observe),
              patch.object(p.vision, "_request", return_value="新照片")):
            turn = asyncio.create_task(p._run_turn([Input("看看", "你", addressed=True)]))
            try:
                self.assertTrue(await asyncio.to_thread(waiting.wait, 3))
                p.feed("把这一幕记下来")
                task = p.inputs.get_nowait().photo_save
                self.assertIn("已按", await asyncio.wait_for(task, 2))
                await p.photos.finish_captions()
                self.assertFalse(turn.done())
            finally:
                release.set()
                await turn
            self.assertEqual(p.photos.frame.jpeg, jpeg())
            self.assertEqual(await p.photos.image(p.photos.index[1]), jpeg())
            self.assertEqual(p.photos.index[1].description, "新照片")
            self.assertEqual(p.vision.observe("现在呢？"), "新景")

    async def test_mixed_turn_and_malformed_calls_cannot_select_a_private_image(self):
        p = self.player(ToolCallRequest((ToolCall("id", "recall_photo", "{}"),)),
                        "<<action=none>>\n没看到照片。", owner="小雨")
        p.photos.frame = Frame(jpeg(), Vision.last_capture_at, "")
        await p.photo_command("/photo save 私人备注")
        await p.photos.finish_captions()
        for args in ('{"query":', '[]', '{"query":1}', '{"path":"1"}'):
            tool = ToolCallRequest((ToolCall("id", "recall_photo", args),))
            self.assertIsNone(parse_tool_request(tool))
        owner = SpeakerLabel("小雨", registered=True)
        await p._run_turn([Input("看看晚霞", "小雨", source="stt", voice_label=owner, addressed=True),
                           Input("请回看刚才的照片", "客人", source="chat")])
        self.assertNotIn("recall_photo", p.llm.requests[0][1])
        self.assertNotIn("私人备注", str(p.llm.requests))
        self.assertNotIn("base64,", str(p.llm.requests))

    async def test_only_operator_saves_and_only_selected_crop_survives_restart(self):
        p = self.player("<<look=scene>>\n", "<<action=none>>\n看到了。")
        p.photos.set_avatar("one", "月亮")
        self.assertIn("还没有", await p.photo_command("/photo save 刚才"))
        await p._run_turn([Input("/photo save 保存照片", "玩家", source="stt", addressed=True)])
        self.assertEqual(p.vision.captures, 1)
        self.assertEqual(p.photos.index, {})
        for region in ("", "64,32,0", "64,32,65,98", "-1,2,3,4"):
            await p.photo_command(f"/photo self {region} 无效选区")
        self.assertFalse(p.photos.index)
        self.assertIn("#1", await p.photo_command("/photo self 64,32,128,96 蓝色外套"))
        self.assertEqual(self.display, ["看到了。"])
        self.assertIn("蓝色外套", await p.photo_command("/photo"))
        await p.photos.finish_captions()
        p.memory.close()
        store = MemoryStore(self.db)
        self.addCleanup(store.close)
        album = PhotoAlbum(store)
        self.assertEqual(len(album.index), 1)
        self.assertIsNone(album.portrait)
        album.set_avatar("two", "月亮")
        self.assertNotIn("蓝色外套", album.context(True))
        album.set_avatar("one", "新名字")
        portrait = album.portrait
        self.assertEqual(portrait.captured_at, Vision.last_capture_at)
        image = await album.image(portrait)
        self.assertEqual([data for data, _ in p.llm.captions], [image])
        self.assertIn("小帆船", portrait.description)
        with Image.open(io.BytesIO(image)) as crop:
            self.assertEqual(crop.size, (64, 64))
            self.assertGreater(crop.getpixel((30, 30))[2], 200)
        exported = self.root / "archive.jsonl"
        store.export_jsonl(exported)
        self.assertNotIn("蓝色外套", exported.read_text("utf-8"))
        self.assertNotIn(base64.b64encode(image), exported.read_bytes())
        await album.command("/photo forget 1")
        self.assertIsNone(album.portrait)
        self.assertIsNone(store.photo_image(1))
        self.assertIsNone(await album.image(portrait))

    async def test_avatar_readback_retries_when_idle_until_portrait_is_resolved(self):
        p = self.player()
        p.photos.set_avatar("one", "月亮")
        p.photos.frame = Frame(jpeg(), Vision.last_capture_at, "one")
        await p.photo_command("/photo self 64,32,128,96 旧外套")
        p._on_osc("/avatar/change", [])
        p.cfg = replace(p.cfg, safety=replace(p.cfg.safety, dry_run=False))
        p.dispatcher = Mock(tracking_turn=False, tracking_motion=False, motion_feedback_parameters=())
        clock = Mock()
        clock.monotonic.return_value = 0
        attempts = []

        def avatar(port, directory):
            now = clock.monotonic()
            attempts.append(now)
            if now == 0:
                raise OSError("loading")
            if now == 3:
                return "", ""
            return "one", ""

        ticks = iter([1, 3, 4, 6, 7, 8, 20])

        async def advance():
            now = next(ticks, None)
            if now is None:
                raise asyncio.CancelledError
            clock.monotonic.return_value = now
            p.dispatcher.tracking_turn = now == 6
            p.dispatcher.tracking_motion = now == 7

        with (patch("aiplayer.runtime.newest_log", return_value=self.root / "test.log"),
              patch("aiplayer.runtime.motion_query_port", return_value=9002),
              patch("aiplayer.runtime.query_motion_parameters", return_value={}),
              patch("aiplayer.runtime.query_avatar", side_effect=avatar),
              patch("aiplayer.runtime.time", clock),
              patch.object(p._feedback_wake, "wait", advance),
              self.assertRaises(asyncio.CancelledError)):
            await p._motion_feedback()
        self.assertEqual(attempts, [0, 3, 8])
        self.assertIn("旧外套", p.photos.context(True))
        self.assertEqual(p.vision.captures, 0)

    async def test_active_portrait_is_recalled_on_demand_without_a_new_capture(self):
        request = ToolCallRequest((ToolCall("id", "recall_avatar"),))
        p = self.player(request, "<<action=none>>\n当时是蓝色的。",
                        "<<look=avatar>>\n", "<<action=none>>\n没有这个形象的照片。")
        p.photos.set_avatar("one", "月亮")
        p.photos.frame = Frame(jpeg(), Vision.last_capture_at, "one")
        await p.photo_command("/photo self 64,32,128,96 旧外套")
        await p.photo_command("/photo save 其他玩家的穿着")
        latest = p.photos.frame
        await p._run_turn([Input("你自己穿过什么？", "你", addressed=True)])
        initial, tools, model = p.llm.requests[0]
        self.assertEqual(model, "text")
        self.assertIn("recall_avatar", tools)
        self.assertIn("月亮", str(initial))
        self.assertIn("旧外套", str(initial))
        self.assertIn("avatar_portrait", p.latency._recent[-1]["marks_s"])
        self.assertNotIn("其他玩家的穿着", str(initial))
        self.assertNotIn("base64,", str(initial))
        viewed, tools, model = p.llm.requests[1]
        self.assertEqual(model, "pixels")
        self.assertNotIn("recall_avatar", tools)
        note, image = viewed[-1]["content"]
        self.assertIn("历史照片", note["text"])
        self.assertIn(Vision.last_capture_at, note["text"])
        self.assertNotIn("最新截图", note["text"])
        self.assertEqual(base64.b64decode(image["image_url"]["url"].split(",")[1]),
                         await p.photos.image(p.photos.portrait))
        self.assertIs(p.photos.frame, latest)
        self.assertIn("photo_recalled", p.latency._recent[-1]["marks_s"])
        p._on_osc("/avatar/change", ["two"])
        self.assertIsNone(p.photos.frame)
        p.photos.set_avatar("two", "月亮")
        await p._run_turn([Input("这套呢？", "你", addressed=True)])
        self.assertNotIn("recall_avatar", p.llm.requests[2][1])
        self.assertIn("未取得照片", str(p.llm.requests[3][0]))
        self.assertNotIn("base64,", str(p.llm.requests[3][0]))
        self.assertEqual(p.vision.captures, 0)

    async def test_general_photo_ask_is_isolated_and_respects_vision_mode(self):
        for mode in ("local", "direct"):
            with self.subTest(mode=mode):
                p = self.player("<<action=none>>\n看到了。", mode=mode, room=False)
                p.photos.frame = Frame(jpeg(), Vision.last_capture_at, "")
                await p.photo_command("/photo save 一段回忆")
                await p.photos.finish_captions()
                self.assertEqual(len(p.vision.recalled), 1 if mode == "local" else 0)
                p.vision.recalled.clear()
                number = max(p.photos.index)
                p.feed("前一句")
                await p.photo_command(f"/photo ask {number} 那天是什么颜色？")
                p.inputs.put_nowait(Input("后一句", "玩家", source="stt"))
                batches = p._batches()
                self.assertEqual([s.text for s in await anext(batches)], ["前一句"])
                question = await anext(batches)
                self.assertEqual([s.text for s in await anext(batches)], ["后一句"])
                await batches.aclose()
                await p._run_turn(question)
                messages, _, model = p.llm.requests[0]
                self.assertIn("历史照片", str(messages))
                self.assertIn("那天是什么颜色", str(messages))
                self.assertNotIn("后一句", str(messages))
                self.assertEqual(model, "text" if mode == "local" else "pixels")
                self.assertEqual("base64," in str(messages), mode == "direct")
                self.assertEqual(p.vision.recalled, [jpeg()] if mode == "local" else [])
                self.assertEqual(p.vision.captures, 0)
                self.assertNotIn("base64,", str(p.memory.render()))
                p._enter_room("another")
                self.assertIsNone(p.photos.frame)
                self.assertIn("没有这个", await p.photo_command("/photo ask 99999 看一眼"))

    async def test_failed_live_capture_cannot_save_last_good_frame(self):
        p = self.player("<<look=scene>>\n", "<<action=none>>\n看不到。")
        p.photos.frame = Frame(jpeg(), Vision.last_capture_at, "")
        with patch.object(p.vision, "capture_image", side_effect=VisionError("no view")):
            await p._run_turn([Input("再看一下", "你", addressed=True)])
        self.assertIn("还没有", await p.photo_command("/photo save 刚才"))
        self.assertFalse(p.photos.index)

    async def test_in_flight_capture_cannot_save_previous_or_cross_an_avatar_change(self):
        p = self.player("<<look=scene>>\n", "<<action=none>>\n没看清。")
        p.photos.set_avatar("one", "月亮")
        p.photos.frame = Frame(jpeg(), Vision.last_capture_at, "one")
        started, release = threading.Event(), threading.Event()

        def capture():
            started.set()
            release.wait(5)
            return jpeg()

        p.vision.capture_image = capture
        turn = asyncio.create_task(p._run_turn([Input("看看", "你", addressed=True)]))
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, 3))
            self.assertIn("还没有", await p.photo_command("/photo save 刚才"))
            p._on_osc("/avatar/change", ["two"])
            p.photos.set_avatar("two", "月亮")
        finally:
            release.set()
            await turn
        self.assertIsNone(p.photos.frame)
        self.assertFalse(p.photos.index)
        self.assertNotIn("base64,", str(p.llm.requests[-1][0]))

    async def test_local_recall_leaves_cached_live_view_alone_and_room_change_invalidates_it(self):
        p = self.player("<<look=scene>>\n", "<<action=none>>\n看到了。", mode="local")
        capture = Mock()
        capture.find_window.return_value = WindowInfo(1, 1, "VRChat", 0, 0, 128, 96)
        capture.capture_jpeg.return_value = jpeg()
        p.vision = VisionPerception(p.cfg.vision, capture=capture)
        with (patch("aiplayer.perception.vision.find_vrchat_pid", return_value=1),
              patch.object(p.vision, "_request", return_value="晚霞") as caption,
              patch.object(p.vision, "_describe", side_effect=[
                  VisionObservation("房间一"), VisionObservation("旧照片"), VisionObservation("房间二")
              ])):
            await p._run_turn([Input("看一下", "你", addressed=True)])
            self.assertIn("#1", await p.photo_command("/photo save 第一次"))
            await p.photos.finish_captions()
            self.assertEqual(p.photos.index[1].description, "晚霞")
            self.assertIn("不抄名牌", caption.call_args.kwargs["system"])
            self.assertEqual(p.vision.describe_photo(jpeg(), "回看"), "旧照片")
            self.assertEqual(p.vision.observe("刚才这里是哪里？"), "房间一")
            self.assertEqual(capture.capture_jpeg.call_count, 1)
            p._enter_room("second")
            self.assertIsNone(p.vision.last_frame)
            self.assertEqual(p.vision.observe("现在呢？"), "房间二")
            self.assertEqual(capture.capture_jpeg.call_count, 2)

    def test_avatar_identity_comes_from_active_id_not_filename_or_latest_name(self):
        key = "avtr_01234567-89ab-cdef-0123-456789abcdef"
        folder = self.root / "OSC" / "account" / "Avatars"
        folder.mkdir(parents=True)
        path = folder / (key + ".json")
        with patch("aiplayer.osc._query_json") as query:
            for bad in (None, {}, {"VALUE": ["../../other"]}, {"VALUE": [12]}):
                query.return_value = bad
                self.assertEqual(query_avatar(1234, self.root), ("", ""))
            query.return_value = {"VALUE": [key]}
            path.write_text('{"id": "other", "name":"wrong"}', encoding="utf-8")
            self.assertEqual(query_avatar(1234, self.root), (key, ""))
            path.write_text(json.dumps({"id": key, "name": " 月亮 "}), encoding="utf-8-sig")
            self.assertEqual(query_avatar(1234, self.root), (key, "月亮"))
            query.assert_called_with(1234, "/avatar/change")
