import asyncio
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from aiplayer.brain import Memory
from aiplayer.config import load_config
from aiplayer.latency import LatencyLog
from aiplayer.memory.store import MemoryStore
from aiplayer.osc import VRChatOSC
from aiplayer.perception.logtail import LogEvent
from aiplayer.runtime import Input, Player
from aiplayer.speech.speakers import Speakers
from aiplayer.speech.voice_activity import SpeechTiming


class _Extractor:
    dim = 3

    def create_stream(self):
        return _Stream()

    def is_ready(self, stream):
        return stream.finished

    def compute(self, stream):
        return stream.samples[:3] - .125


class _Stream:
    def accept_waveform(self, rate, samples):
        assert rate == 16_000
        self.samples = samples

    def input_finished(self):
        self.finished = True


def _audio(vector, samples=32_000):
    # Keep zero components of a synthetic embedding distinct from silence.
    return np.resize(np.array(vector, dtype=np.float32) + .125, samples)


def test_two_voices_get_distinct_labels_and_a_confirmed_name_survives_restart():
    first = _audio((1, 0, 0))
    second = _audio((0, 1, 0))
    unclear = _audio((1, 1, 0))
    with TemporaryDirectory() as directory, patch("sherpa_onnx.SpeakerEmbeddingExtractor", return_value=_Extractor()):
        store = Path(directory) / "speakers.json"
        speakers = Speakers(Path("model.onnx"), store)
        first_label = speakers.identify(first)
        assert first_label.name == "声音 1"
        assert not first_label.registered
        assert speakers.identify(second).name == "声音 2"
        assert speakers.identify(unclear) is None
        assert speakers.identify(first) == first_label
        assert not store.exists()

        speakers.enroll(1, "示例好友")
        restarted = Speakers(Path("model.onnx"), store)
        matched = restarted.identify(first)
        assert matched.context_name == "示例好友" and matched.registered
        second_label = restarted.identify(second)
        assert second_label.name == "声音 1"
        assert second_label.context_name != first_label.context_name

        restarted.forget("示例好友")
        assert Speakers(Path("model.onnx"), store).identify(first).name == "声音 1"


def test_short_audio_or_two_different_halves_stays_unidentified():
    first = _audio((1, 0, 0))
    second = _audio((0, 1, 0))
    with TemporaryDirectory() as directory, patch("sherpa_onnx.SpeakerEmbeddingExtractor", return_value=_Extractor()):
        speakers = Speakers(Path("model.onnx"), Path(directory) / "speakers.json")
        assert speakers.identify(first[:5_000]) is None
        assert "有效人声不足" in speakers.unidentified_reason
        assert speakers.identify(first[:10_000]) is None
        assert "短句" in speakers.unidentified_reason
        assert speakers.identify(np.concatenate((np.resize(first, 40_000), np.resize(second, 40_000)))) is None
        assert "分段" in speakers.unidentified_reason
        assert speakers.identify(first).name == "声音 1"
        assert not speakers.unidentified_reason


def test_long_single_voice_keeps_its_label_and_mixed_middle_is_uncertain():
    first = _audio((1, 0, 0), 144_000)
    with TemporaryDirectory() as directory, patch("sherpa_onnx.SpeakerEmbeddingExtractor", return_value=_Extractor()):
        speakers = Speakers(Path("model.onnx"), Path(directory) / "speakers.json")
        label = speakers.identify(first[:32_000])
        assert speakers.identify(first) == label
        first[48_000:96_000] = _audio((0, 1, 0), 48_000)
        assert speakers.identify(first) is None


@pytest.fixture
def tracker(tmp_path):
    with patch("sherpa_onnx.SpeakerEmbeddingExtractor", return_value=_Extractor()):
        return Speakers(Path("model.onnx"), tmp_path / "speakers.json")


def test_short_reply_can_match_but_cannot_seed_or_train_a_voice(tracker):
    first = _audio((1, 0, 0))
    second = _audio((0, 1, 0))
    short = first[:12_000]
    padded = np.pad(short, (0, 20_000))
    assert tracker.identify(short) is None
    assert tracker.identify(padded) is None
    label = tracker.identify(first)
    assert label.name == "声音 1"
    assert tracker.identify(short) == tracker.identify(padded) == label
    assert tracker.identify(second[:12_000]) is None
    with pytest.raises(ValueError, match="两段"):
        tracker.enroll(1, "示例好友")
    assert tracker.identify(first) == label
    tracker.enroll(1, "示例好友")
    assert tracker.identify(short).context_name == "示例好友"
    assert tracker.identify(second).name == "声音 2"


def test_padding_does_not_move_windows_or_turn_a_pause_into_evidence(tracker):
    first = _audio((1, 0, 0))
    assert tracker.identify(np.zeros(48_000, dtype=np.float32)) is None
    assert tracker.identify(np.concatenate((first[:6400], np.zeros(22_400), first[:6400]))) is None
    label = tracker.identify(first)
    for length in (12_000, 32_000, 69_120, 127_200):
        padded = np.pad(_audio((1, 0, 0), length), (2560, 5120))
        original = padded.copy()
        assert tracker.identify(padded) == label
        np.testing.assert_array_equal(padded, original)


def test_quiet_tail_does_not_become_a_second_speaker_window(tracker):
    speech = _audio((1, 0, 0))
    noise = np.tile(np.array([.002, -.002], dtype=np.float32), 24_000)
    assert tracker.identify(noise) is None
    label = tracker.identify(speech)
    assert label is not None
    assert tracker.identify(np.concatenate((speech, noise))) == label


def test_activity_uses_the_configured_capture_threshold(tmp_path, tracker):
    speech = _audio((.02, 0, 0))
    assert tracker.identify(speech) is None
    with patch("sherpa_onnx.SpeakerEmbeddingExtractor", return_value=_Extractor()):
        sensitive = Speakers(Path("model.onnx"), tmp_path / "speakers.json", vad_threshold=.005)
    assert sensitive.identify(speech).name == "声音 1"


def test_different_sounding_halves_must_independently_match_the_same_voice(tracker):
    first = _audio((1, 0, 0))
    label = tracker.identify(first)
    # Both halves match the same known speaker at 0.8, but only 0.28 to each other.
    left, right = (_audio((.8, y, 0)) for y in (.6, -.6))
    together = np.concatenate((np.resize(left, 48_000), np.resize(right, 48_000)))
    assert tracker.identify(together) == label
    with pytest.raises(ValueError, match="两段"):
        tracker.enroll(1, "示例好友")
    tracker.identify(first)
    tracker.enroll(1, "示例好友")
    assert tracker.identify(together).context_name == "示例好友"


def test_conflicting_speakers_cannot_be_hidden_by_a_strong_average(tracker):
    assert tracker.identify(_audio((1, 0, 0))).name == "声音 1"
    assert tracker.identify(_audio((0, 1, 0))).name == "声音 2"
    left = np.resize(_audio((1, 0, 0)), 48_000)
    right = np.resize(_audio((.6, .8, 0)), 48_000)
    assert tracker.identify(np.concatenate((left, right))) is None
    assert tracker.identify(np.concatenate((left, right, left))) is None
    assert tracker.identify(np.concatenate((left, right, right))) is None


def test_removing_leading_silence_preserves_independent_voice_checks(tracker):
    a, b = (1, 0, 0), (0, 1, 0)
    tracker.identify(_audio(a))
    tracker.identify(_audio(b))
    for count in (24_000, 32_000, 35_200):
        mixed = np.concatenate((_audio(a, count), _audio(b, count)))
        assert tracker.identify(mixed) is None
        assert tracker.identify(np.pad(mixed, (6400, 0))) is None


def test_uncertain_match_to_an_enrolled_name_does_not_fork_a_number(tracker):
    first = _audio((1, 0, 0))
    tracker.identify(first)
    tracker.identify(first)
    tracker.enroll(1, "示例好友")
    assert tracker.identify(_audio((.6, .8, 0))) is None
    assert tracker.identify(_audio((0, 0, 1))).name == "声音 2"


def _register_original(tracker):
    for _ in range(2):
        tracker.identify(_audio((1, 0, 0)))
    tracker.enroll(1, "小雨")


def _different_channel():
    return [_audio(v) for v in ((.5, .86, 0), (.54, .84, .1), (.55, .81, -.15))]


def test_room_reference_needs_clear_speech_and_never_learns_its_own_matches(tracker, tmp_path):
    _register_original(tracker)
    path = tmp_path / "speakers.json"
    original = path.read_bytes()
    clear = _audio((.8, .6, 0))
    borderline = _audio((.60, .48, .64))
    assert tracker.identify(clear[:12_000]).name == "小雨"
    assert tracker.identify(borderline[:12_000]) is None
    assert tracker.identify(clear).name == "小雨"
    assert tracker.identify(borderline[:12_000]).name == "小雨"
    for _ in range(3):
        assert tracker.identify(borderline).name == "小雨"
    # Close to the assisted matches, but far from the independently recognized voice.
    assert tracker.identify(_audio((.6, 0, .8), 12_000)) is None
    assert tracker.identify(_audio((.52, .85, 0), 12_000)) is None
    tracker.reset_room()
    assert tracker.identify(borderline[:12_000]) is None
    assert path.read_bytes() == original


def test_room_hint_is_visible_locally_but_does_not_change_the_name_or_authorize_photos(player, tracker):
    _register_original(tracker)
    player.cfg = replace(player.cfg, memory=replace(player.cfg.memory, photo_speaker="小雨"))
    log = []
    player._log = log.append
    clear = _hear(player, tracker.identify(_audio((.8, .6, 0))), "说到哪了？")
    short = _hear(player, tracker.identify(_audio((.60, .48, .64), 12_000)), "对啊。")
    assert clear.speaker == short.speaker == "小雨"
    assert player._photo_operator(clear)
    assert not player._photo_operator(short)
    assert any("[heard-audio] 小雨 (zh)" in row for row in log)
    assert any("[heard-audio] 小雨（仅称呼） (zh)" in row for row in log)


def test_unclear_window_cannot_train_room_reference(tracker):
    _register_original(tracker)
    left, right = (_audio(v, 48_000) for v in ((.99, .14, 0), (.6, .8, 0)))
    assert tracker.identify(np.concatenate((left, right))).name == "小雨"
    assert tracker.identify(right[:12_000]) is None


def test_room_evidence_cannot_override_a_competing_name_or_number(tracker):
    _register_original(tracker)
    first, second, _ = _different_channel()
    assert tracker.identify(first) is None
    temp = tracker.identify(second)
    assert tracker.identify(_audio((.8, .6, 0))).name == "小雨"
    assert tracker.identify(_audio((.6, .8, 0), 12_000)) == temp
    tracker.reset_room()
    other = _audio((0, 1, 0))
    label = tracker.identify(other)
    tracker.identify(other)
    tracker.enroll(label.number, "小雪")
    assert tracker.identify(_audio((.8, .6, 0))).name == "小雨"
    assert tracker.identify(_audio((.63, .61, .48), 12_000)) is None


def test_consensus_from_explicit_supplements_can_support_a_short_match(tracker):
    _register_original(tracker)
    for sample in _different_channel():
        tracker.identify(sample)
    tracker.supplement("小雨")
    tracker.reset_room()
    # Both registered recordings score about .62; their mean is a better fit.
    sample = _audio((.62, .36, .697), 12_000)
    assert tracker.identify(sample).name == "小雨"
    tracker.forget("小雨")
    assert tracker.identify(sample) is None


def test_inferred_number_cannot_hide_consensus_or_grant_photo_access(tracker):
    _register_original(tracker)
    for sample in _different_channel():
        tracker.identify(sample)
    tracker.supplement("小雨")
    tracker.reset_room()
    # Both saved references agree on the name. An earlier uncertain
    # utterance on this channel can look even closer in isolation.
    reply = _audio((.62, .36, .697), 12_000)
    assert tracker.identify(reply).registered
    number = tracker.identify(_audio((.55, .32, .77), 96_000))
    assert number.number is not None
    matched = tracker.identify(reply)
    assert matched.name == "小雨" and not matched.registered
    with pytest.raises(ValueError, match="两段"):
        tracker.enroll(number.number, "另一人")


def test_room_match_requires_both_the_number_and_the_utterance_to_agree(tracker):
    _register_original(tracker)
    numbered = tracker.identify(_audio((.6, .8, 0), 96_000))
    reply = _audio((.6, .8, .05), 12_000)
    assert tracker.identify(reply) == numbered
    assert tracker.identify(_audio((.8, .6, 0))).registered
    matched = tracker.identify(reply)
    assert matched.name == "小雨" and not matched.registered
    # A participant's own confirmation takes precedence over the room hint.
    assert not tracker.enroll(numbered.number, "小雪", session=numbered.session)
    assert tracker.identify(reply).name == "小雪"


def test_room_support_checks_the_speech_windows_before_using_a_name(tracker):
    _register_original(tracker)
    for sample in _different_channel():
        tracker.identify(sample)
    tracker.supplement("小雨")
    tracker.reset_room()
    reply = _audio((.54, .31, .783), 12_000)
    assert tracker.identify(reply) is None
    assert tracker.identify(_audio((.8, .15, .58))).registered
    matched = tracker.identify(reply)
    assert matched.name == "小雨" and not matched.registered
    # A weaker ending to the same voice can be kept.
    left = _audio((.65, .38, .66), 48_000)
    right = _audio((.41, .24, .88), 48_000)
    assert tracker.identify(np.concatenate((left, right))).name == "小雨"


def test_room_hint_cannot_name_two_uncertain_halves_by_their_average(tracker):
    _register_original(tracker)
    assert tracker.identify(_audio((.8, .6, 0))).registered
    # Each half is below the threshold, although their average is close to
    # the previous voice and the two halves are similar enough to group.
    mixed = np.concatenate((_audio((.55, .72, .42), 48_000), _audio((.55, .72, -.42), 48_000)))
    assert tracker.identify(mixed) is None


def test_a_strong_average_alone_can_supply_a_name_but_not_photo_access(tracker):
    _register_original(tracker)
    # Each part scores .62 against the registered voice. Their mean scores
    # .68, enough for a conversational label but no independent confirmation.
    left, right = (_audio((.62, .66, z), 48_000) for z in (.42, -.42))
    label = tracker.identify(np.concatenate((left, right)))
    assert label.name == "小雨" and not label.registered
    assert tracker.identify(left[:12_000]) is None


def test_inferred_number_cannot_break_a_tie_between_saved_profiles(tracker):
    _register_original(tracker)
    other = _audio((0, 1, 0))
    label = tracker.identify(other)
    tracker.identify(other)
    tracker.enroll(label.number, "小雪")
    assert tracker.identify(_audio((.55, .55, .63), 96_000)).number is not None
    assert tracker.identify(_audio((.70, .70, .14), 12_000)) is None


def test_two_uncertain_utterances_share_a_number_without_overriding_a_name(tracker):
    _register_original(tracker)
    first, second, third = _different_channel()
    assert tracker.identify(first) is None
    number = tracker.identify(second)
    assert number.name == "声音 2"
    assert tracker.identify(third) == number
    # The same words are even closer to the fallback number, but the saved
    # identity now has enough evidence. Both short and long speech should work.
    for samples in (32_000, 96_000):
        assert tracker.identify(_audio((.7, .71, 0), samples)).name == "小雨"


def test_consistent_windows_allow_a_number_but_not_a_name_or_two_utterances(tracker):
    _register_original(tracker)
    left = _audio((.6, .8, .05), 48_000)
    right = _audio((.6, .8, -.05), 48_000)
    label = tracker.identify(np.concatenate((left, right)))
    assert label.name == "声音 2"
    with pytest.raises(ValueError, match="两段"):
        tracker.enroll(label.number, "小雪")
    assert tracker.identify(_audio((.6, .8, 0))) == label
    assert tracker.identify(_audio((.7, .71, 0))).name == "小雨"


def test_uncertain_windows_must_agree_to_establish_a_number(tracker):
    _register_original(tracker)
    left, right = (_audio((.54, .71, tilt), 48_000) for tilt in (.45, -.45))
    assert tracker.identify(np.concatenate((left, right))) is None


def test_supplement_preserves_original_and_compares_each_name_once(player, tracker, tmp_path):
    _register_original(tracker)
    path = tmp_path / "speakers.json"
    original = path.read_bytes()
    for audio in _different_channel():
        tracker.identify(audio)
    assert path.read_bytes() == original
    assert "原声纹已保留" in player.speaker_command("/speaker add 小雨")
    updated = json.loads(path.read_bytes())
    assert updated["speakers"] == json.loads(original)["speakers"]
    assert len(updated["additional"]["小雨"]) == 1
    assert tracker.identify(_audio((.57, .83, 0))).name == "小雨"

    with patch("sherpa_onnx.SpeakerEmbeddingExtractor", return_value=_Extractor()):
        restored = Speakers(Path("model.onnx"), path)
        for sample in ((1, 0, 0), (.54, .84, -.04), (.87, .49, 0)):
            assert restored.identify(_audio(sample)).name == "小雨"
        restored.forget("小雨")
        assert "小雨" not in path.read_text(encoding="utf-8")
        assert Speakers(Path("model.onnx"), path).identify(_audio((.51, .86, 0))).name == "声音 1"


def test_supplement_keeps_a_legacy_unit_vector_exactly_as_saved(tmp_path):
    path = tmp_path / "speakers.json"
    near_one = float(np.nextafter(np.float32(1), np.float32(0)))
    original = {"小雨": [near_one, 0.0, 0.0]}
    path.write_text(json.dumps({"model": "model.onnx", "speakers": original}), encoding="utf-8")
    with patch("sherpa_onnx.SpeakerEmbeddingExtractor", return_value=_Extractor()):
        restored = Speakers(Path("model.onnx"), path)
    for audio in _different_channel():
        restored.identify(audio)
    restored.supplement("小雨")
    assert json.loads(path.read_bytes())["speakers"] == original


def test_supplement_rejects_an_unrelated_voice_even_when_it_is_consistent(tracker, tmp_path):
    _register_original(tracker)
    path = tmp_path / "speakers.json"
    original = path.read_bytes()
    for tilt in (-.1, 0, .1):
        tracker.identify(_audio((0, tilt, 1)))
    with pytest.raises(ValueError, match="还没有声纹"):
        tracker.supplement("小雪")
    with pytest.raises(ValueError, match="差异过大"):
        tracker.supplement("小雨")
    assert path.read_bytes() == original


@pytest.mark.parametrize("bad", ["silence", "short", "other", "mixed", "repeated"])
def test_supplement_rejects_unclear_or_mixed_last_three(tracker, tmp_path, bad):
    _register_original(tracker)
    path = tmp_path / "speakers.json"
    original = path.read_bytes()
    first, second, third = _different_channel()
    other = _audio((0, 0, 1))
    replacement = {
        "silence": np.zeros(32_000),
        "short": second[:12_000],
        "other": other,
        "mixed": np.concatenate((first, other)),
        "repeated": first,
    }[bad]
    for audio in (first, second, third, first, replacement, third):
        tracker.identify(audio)
    with pytest.raises(ValueError):
        tracker.supplement("小雨")
    assert path.read_bytes() == original


def test_supplement_does_not_merge_a_different_registered_speaker(tracker, tmp_path):
    _register_original(tracker)
    for _ in range(2):
        tracker.identify(_audio((0, 1, 0)))
    tracker.enroll(2, "小雪")
    original = (tmp_path / "speakers.json").read_bytes()
    for audio in _different_channel():
        assert tracker.identify(audio).name == "小雪"
    with pytest.raises(ValueError, match="混淆"):
        tracker.supplement("小雨")
    assert (tmp_path / "speakers.json").read_bytes() == original


def test_supplement_failed_save_never_mutates_the_active_profile(tracker):
    _register_original(tracker)
    for audio in _different_channel():
        tracker.identify(audio)
    with patch.object(tracker, "_save", side_effect=OSError("busy")), pytest.raises(OSError):
        tracker.supplement("小雨")
    assert tracker.identify(_audio((.57, .83, 0))).name == "声音 2"


def test_assigning_a_name_does_not_break_a_tie_with_another_voice(tracker):
    first = _audio((1, 0, 0))
    unclear = _audio((1, 1, 0))
    tracker.identify(first)
    tracker.identify(first)
    second = tracker.identify(_audio((0, 1, 0)))
    assert tracker.identify(unclear) is None
    tracker.enroll(1, "示例好友")
    assert tracker.identify(unclear) is None
    assert tracker.identify(_audio((.63, .78, 0))) == second
    assert tracker.identify(first).name == "示例好友"


def test_one_borderline_window_waits_for_more_evidence_of_a_new_speaker(tracker):
    assert tracker.identify(_audio((1, 0, 0))).name == "声音 1"
    candidate = _audio((.45, .89, 0))
    assert tracker.identify(candidate) is None
    assert tracker.identify(np.pad(candidate, (16_000, 16_000))) is None
    label = tracker.identify(np.tile(candidate, 2))
    assert label.name == "声音 2"
    assert tracker.identify(candidate) == label


def test_short_confirmation_needs_another_clear_sample_before_saving(tracker, tmp_path):
    first = _audio((1, 0, 0))
    label = tracker.identify(first)
    assert tracker.identify(first[:12_000]) == label
    assert not tracker.enroll(label.number, "小雨", session=label.session)
    pending = tracker.identify(first[:12_000])
    assert pending.name == "小雨" and not pending.registered
    assert not (tmp_path / "speakers.json").exists()
    saved = tracker.identify(first)
    assert saved.name == "小雨" and saved.registered
    assert (tmp_path / "speakers.json").exists()


def test_pending_name_recovers_from_a_failed_write_on_next_clear_sample(tracker, tmp_path):
    audio = _audio((1, 0, 0))
    voice = tracker.identify(audio)
    assert not tracker.enroll(voice.number, "小雨", session=voice.session)
    with patch.object(tracker, "_save", side_effect=OSError("busy")):
        pending = tracker.identify(audio)
        assert pending.name == "小雨" and not pending.registered
    assert not (tmp_path / "speakers.json").exists()
    assert tracker.identify(audio).name == "小雨"
    assert (tmp_path / "speakers.json").exists()


def test_forget_cancels_an_unsaved_name_and_stale_sessions_cannot_bind(tracker, tmp_path):
    first = _audio((1, 0, 0))
    label = tracker.identify(first)
    tracker.enroll(label.number, "小雨", session=label.session)
    tracker.forget("小雨")
    assert tracker.identify(first) == label
    with pytest.raises(ValueError, match="过期"):
        tracker.enroll(1, "小雨", session="old-session")
    assert not (tmp_path / "speakers.json").exists()


class _Dialogue:
    def __init__(self):
        self.messages = []

    def choose_model(self, text):
        return "offline"

    async def stream(self, messages, model):
        self.messages.append(messages)
        yield self.reply[:6]
        yield self.reply[6:]

    async def aclose(self):
        pass


@pytest.fixture
def player(tmp_path, tracker):
    path = tmp_path / "config.toml"
    path.write_text("[stt]\nspeaker_auto_enroll=true\n[memory]\nenabled=false\n[chatbox]\ndisplay_ms=0\n")
    cfg = load_config(path)
    osc = VRChatOSC(cfg.osc, cfg.chatbox, dry_run=True, logger=lambda _: None)
    player = Player(cfg, osc, _Dialogue(), latency=LatencyLog(), logger=lambda _: None)
    player._stt_listener = SimpleNamespace(speakers=tracker, sound_quiet_until=0, reset_room=lambda: None)
    try:
        yield player
    finally:
        osc.close()


def _hear(player, label, text):
    player._on_stt_transcript(text, "zh", label)
    return player.inputs.get_nowait()


def _reply(player, reply, *inputs):
    player.llm.reply = reply
    asyncio.run(player._run_turn(list(inputs)))


_ASK = "<<speaker=ask:小雨>>\n小雨，下次我能听声音认出你吗？"
_YES = "<<speaker=confirm>>\n好，小雨。"


def _captions(player):
    return [args[0] for _, address, args in player.osc.sent if address == "/chatbox/input"]


@pytest.mark.parametrize("draft", [
    "行，下次这声音我能认出来了。",
    "<<action=none>>\n行，记住了，下次你出声我能认出来。",
    "声音登记我这边写的是你的名字，可能还没同步。",
    "<<speaker=ask:你>>\n记住了，你想怎么称呼？",
    "<<speaker=confirm>>\n已经登记成功。",
    "<<action=none>>\n<<speech=ja>>\n声を登録したよ。\n<<display=zh>>\n好啦。",
])
def test_unregistered_voice_cannot_report_a_write_without_a_receipt(player, tracker, tmp_path, draft):
    audio = _audio((1, 0, 0))
    label = tracker.identify(audio)
    _reply(player, draft, _hear(player, label, "把我声音和名字对应起来吧。"))
    assert len(_captions(player)) == 1
    assert "还没登记" in _captions(player)[0]
    assert "speaker_asked" not in player.latency._recent[-1]["marks_s"]
    assert "speaker_unconfirmed" in player.latency._recent[-1]["marks_s"]
    assert "当前声音没有绑定名字" in str(player.llm.messages[0])
    _reply(player, _YES, _hear(player, tracker.identify(audio), "好的。"))
    assert not (tmp_path / "speakers.json").exists()


def test_voice_prompt_is_not_an_ack_and_failed_save_never_reaches_caption_or_speech(player, tracker):
    audio = _audio((1, 0, 0))
    player.speech_language = "ja"
    replies = []

    async def speak(reply, *args, **kwargs):
        replies.append(reply)
        await original(reply, *args, **kwargs)

    original = player._speak
    with patch.object(player, "_speak", side_effect=speak):
        _reply(player, "<<speaker=ask:小雨>>\n小雨，声音记住了，行吗？",
               _hear(player, tracker.identify(audio), "能按声音记住我吗？"))
        assert "小雨" in replies[0].display and replies[0].display.endswith("？")
        assert "小雨" in replies[0].speech and replies[0].speech.endswith("？")
        with patch.object(tracker, "_save", side_effect=OSError("unavailable")):
            _reply(player, "<<action=none speaker=confirm>>\n<<speech=ja>>\n登録したよ。\n<<display=zh>>\n保存成功。",
                   _hear(player, tracker.identify(audio), "好，记住吧。"))
    assert len(replies) == 2 and len(_captions(player)) == 2
    assert "没能保存" in replies[-1].display and "できなかった" in replies[-1].speech
    assert "保存成功" not in str(player.memory.render())
    assert tracker.identify(audio).name == "声音 1"


def test_pending_enrollment_is_distinct_from_a_saved_voice_and_console_follows_match(player, tracker, tmp_path):
    audio = _audio((1, 0, 0))
    log = []
    with patch.object(player, "_log", side_effect=log.append):
        _reply(player, _ASK, _hear(player, tracker.identify(audio), "我是小雨。"))
        _reply(player, _YES, _hear(player, tracker.identify(audio[:12_000]), "可以。"))
        assert "还差一段" in _captions(player)[-1]
        assert not (tmp_path / "speakers.json").exists()
        heard = _hear(player, tracker.identify(audio), "再说一句。")
    assert (tmp_path / "speakers.json").exists()
    assert heard.speaker == "小雨"
    assert any("[heard-audio] 小雨 (zh)" in row for row in log)


def test_whole_turn_voice_and_caption_use_the_same_enrollment_result(player, tracker, tmp_path):
    events = []
    voice = SimpleNamespace(
        started=True, pending=False,
        enqueue=lambda text, *, language: events.append((language, text)),
        wait_playback_started=lambda *args, **kwargs: events.append(("audio", "")) or True,
    )
    cfg = replace(player.cfg, language=replace(player.cfg.language, display="zh", speech="ja"),
                  tts=replace(player.cfg.tts, enabled=True, playback=True, whole_turn=True))
    live = Player(cfg, player.osc, player.llm, tts=voice, latency=LatencyLog(), logger=lambda _: None,
                  on_speech=lambda text: events.append(("caption", text)))
    live._stt_listener = player._stt_listener
    audio = _audio((1, 0, 0))
    _reply(live, "<<speaker=ask:小雨 action=none>>\n小雨，可以记住你的声音吗？",
           _hear(live, tracker.identify(audio), "我是小雨，能记住我的声音吗？"))
    assert not (tmp_path / "speakers.json").exists()
    _reply(live, "<<speaker=confirm action=none>>\n<<speech=ja>>\n未確認。\n<<display=zh>>\n还没确认。",
           _hear(live, tracker.identify(audio), "可以。"))
    assert [kind for kind, _ in events] == ["ja", "audio", "caption"] * 2
    assert "小雨" in events[0][1] and "小雨" in events[2][1]
    assert "登録した" in events[3][1] and "记下来" in events[5][1]
    assert _captions(live) == [events[2][1], events[5][1]]
    assert tracker.identify(audio).name == "小雨"
    assert (tmp_path / "speakers.json").exists()
    assert len(live.llm.messages) == 2


@pytest.mark.parametrize("text", [
    "看见你的名字牌了，小雨。声音听起来很清楚。",
    "下次听见你，我不一定能认出来。",
    "你的声音我还没记住呢。",
    "这个声音好熟，刚才那条路线我记住了。",
    "I haven't saved your voice.",
])
def test_sight_and_everyday_speech_are_not_enrollment(player, tracker, text):
    label = tracker.identify(_audio((1, 0, 0)))
    _reply(player, "<<action=none>>\n" + text, _hear(player, label, "看得清楚吗？"))
    assert _captions(player) == [text]
    assert not any("speaker_" in key for key in player.latency._recent[-1]["marks_s"])


def test_asking_for_a_voice_name_with_memory_enabled_is_not_a_fact_edit(player, tracker, tmp_path):
    player.memory = Memory(store=MemoryStore(tmp_path / "test.sqlite3"))
    audio = _audio((1, 0, 0))
    try:
        _reply(player, "<<speaker=ask>>\n怎么叫你？",
               _hear(player, tracker.identify(audio), "记住一下我的声音，给它加上名字。"))
        assert "怎么称呼" in _captions(player)[-1]
        assert "memory_write_unconfirmed" not in player.latency._recent[-1]["marks_s"]
        _reply(player, _ASK, _hear(player, tracker.identify(audio), "请记住我叫小雨。"))
        assert "小雨" in _captions(player)[-1] and _captions(player)[-1].endswith("？")
        assert not (tmp_path / "speakers.json").exists()
        _reply(player, "<<speaker=confirm>>", _hear(player, tracker.identify(audio), "对，可以保存。"))
        assert tracker.identify(audio).name == "小雨"
        assert "记下来" in _captions(player)[-1]
        assert (tmp_path / "speakers.json").exists()
    finally:
        player.memory.close()


def test_short_unidentified_answer_needs_a_new_same_voice_confirmation(player, tracker, tmp_path):
    audio = _audio((1, 0, 0))
    label = tracker.identify(audio)
    _reply(player, _ASK, _hear(player, label, "我是小雨。"))
    _reply(player, "<<speaker=ask>>\n再说一句好吗？", _hear(player, None, "好的。"))
    assert "speaker_repeat" in player.latency._recent[-1]["marks_s"]
    assert "没认清声音" in str(player.osc.sent)
    assert not (tmp_path / "speakers.json").exists()
    _reply(player, _YES, _hear(player, tracker.identify(audio), "可以记住我的声音。"))
    assert tracker.identify(audio).context_name == "小雨"


@pytest.mark.parametrize("reply", ["<<speaker=ask>>\n再说一遍？", "嗯，换个话题吧。"])
def test_unmatched_voice_cannot_keep_an_enrollment_open(player, tracker, tmp_path, reply):
    audio = _audio((1, 0, 0))
    label = tracker.identify(audio)
    _reply(player, _ASK, _hear(player, label, "我是小雨。"))
    _reply(player, reply, _hear(player, None, "好的。"))
    _reply(player, reply, _hear(player, None, "嗯。"))
    assert not player.conversation.speaker_question
    _reply(player, _YES, _hear(player, label, "好久不见。"))
    assert tracker.identify(audio) == label
    assert not (tmp_path / "speakers.json").exists()


def test_voice_consent_uses_normal_dialogue_and_survives_restart(player, tracker, tmp_path):
    first = _audio((1, 0, 0))
    label = tracker.identify(first)
    store = tmp_path / "speakers.json"
    _reply(player, _ASK, _hear(player, label, "我是小雨啊。"))
    assert not store.exists()
    _reply(player, _YES, _hear(player, tracker.identify(first), "好呀，下次也这么叫我。"))
    assert len(player.llm.messages) == 2
    assert "speaker=confirm" in str(player.llm.messages[1])
    assert "speaker=" not in str(player.osc.sent) + str(player.memory.render())
    with patch("sherpa_onnx.SpeakerEmbeddingExtractor", return_value=_Extractor()):
        restarted = Speakers(Path("model.onnx"), store)
    assert restarted.identify(first).context_name == "小雨"
    _reply(player, "欢迎回来。", _hear(player, restarted.identify(first), "猜猜我是谁？"))
    assert player.llm.messages[-1][-1]["content"] == "小雨：猜猜我是谁？"
    assert "已删除" in player.speaker_command("/speaker forget 小雨")
    assert tracker.identify(first).name != "小雨"


@pytest.mark.parametrize("case", [
    "other", "mixed", "unknown", "forged", "queued", "stt_delayed", "late", "denied", "disabled", "world", "avatar", "dry_run",
])
def test_voice_question_only_accepts_the_next_matching_live_reply(player, tracker, tmp_path, case):
    first = _audio((1, 0, 0))
    label = tracker.identify(first)
    if case == "disabled":
        player.cfg = replace(player.cfg, stt=replace(player.cfg.stt, speaker_auto_enroll=False))
    if case == "dry_run":
        player.cfg = replace(player.cfg, safety=replace(player.cfg.safety, dry_run=True))
    queued = _hear(player, label, "好啊。")
    _reply(player, _ASK, _hear(player, label, "我是小雨。"))
    if case == "world":
        player._handle_event(LogEvent("world", "Joining", data={"world": "other"}))
    elif case == "avatar":
        player._on_osc("/avatar/change", ["avtr_new"])
    answer = _hear(player, tracker.identify(first), "好的。")
    # Captured before the question, but delivered after VAD and recognition.
    before = SpeechTiming(queued.ts - 1, queued.ts, answer.ts, answer.ts, answer.ts, answer.ts)
    other_audio = _audio((0, 1, 0))
    other = _hear(player, tracker.identify(other_audio), "好的。")
    inputs = {
        "other": [other], "mixed": [answer, other], "unknown": [_hear(player, None, "好的。")],
        "forged": [Input("好的。", label.context_name)], "queued": [queued],
        "stt_delayed": [replace(answer, speech_timing=before)],
        "late": [replace(answer, ts=answer.ts + 120)],
        "denied": [replace(answer, text="不，别记住我。")],
    }
    _reply(player, "知道了。" if case == "denied" else _YES, *inputs.get(case, [answer]))
    _reply(player, _YES, _hear(player, label, "好久不见。"))
    assert tracker.identify(first) == label
    assert tracker.identify(other_audio) == other.voice_label
    assert not (tmp_path / "speakers.json").exists()


@pytest.mark.parametrize("reply", [
    "<<speaker=ask:小雨>>", "<<speaker=ask:小雨>>\n我知道小雨。",
    "<<speaker=ask:小雨>>\n你说的是小雪吗？", "<<speaker=confirm>>\n你好。",
])
def test_a_draft_or_mention_cannot_start_enrollment(player, tracker, tmp_path, reply):
    audio = _audio((1, 0, 0))
    label = tracker.identify(audio)
    _reply(player, reply, _hear(player, label, "你记得小雨吗？"))
    _reply(player, _YES, _hear(player, tracker.identify(audio), "好的。"))
    assert tracker.identify(audio) == label
    assert not (tmp_path / "speakers.json").exists()


def test_enrollment_handles_spaces_and_never_replaces_an_existing_name(player, tracker, tmp_path):
    first, other = _audio((1, 0, 0)), _audio((0, 1, 0))
    for audio in (first, other):
        _reply(player, "<<speaker=ask:Blue Sky action=none>>\n下次听到声音就叫你 Blue Sky，好吗？",
               _hear(player, tracker.identify(audio), "我是 Blue Sky。"))
        _reply(player, "<<speaker=confirm>>\n好啊。", _hear(player, tracker.identify(audio), "对，就是我。"))
    assert tracker.identify(first).name == "Blue Sky"
    assert tracker.identify(other).name == "声音 2"
    assert "speaker_rejected" in player.latency._recent[-1]["marks_s"]


def test_game_speech_cannot_become_the_console_profile_in_dialogue_or_reflection(player, tracker, tmp_path):
    store = MemoryStore(tmp_path / "test.sqlite3")
    player.memory = Memory(store=store)
    try:
        label = tracker.identify(_audio((1, 0, 0)))
        _reply(player, _ASK, _hear(player, label, "我叫小雨。"))
        _reply(player, _YES, _hear(player, label, "好啊。"))
        _reply(player, "<<silence>>", Input("我是小雨。", "你", source="chat"))
        batch = store.recent(3)
        assert [turn.source for turn in batch] == ["stt", "stt", "chat"]
        summary = _Dialogue()
        summary.reply = ('{"summary":"认识了一位朋友。","facts":[{"key":"用户称呼",'
                         '"value":"小雨","turn_id":1,"quote":"我叫小雨"}]}')
        with patch("aiplayer.runtime.ChatClient", return_value=summary):
            asyncio.run(player._summarize_memory_batch(batch))
        assert store.stats()["summaries"] == 1
        assert store.get_fact("用户称呼") is None
        assert player.memory.apply_belief_action("remember", "用户称呼", value="小晴")[0]
        fact = store.get_fact("用户称呼")
        command = f"<<memory=correct memory_id={fact['id']} memory_value=小雨>>"
        _reply(player, command, _hear(player, label, f"请把 #{fact['id']} 改成小雨。"))
        assert store.get_fact("用户称呼")["value"] == "小晴"
    finally:
        player.memory.close()
