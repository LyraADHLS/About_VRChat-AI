"""The same reply must mean the same thing at every stream boundary."""

from aiplayer.brain.reply import ReplyDraft, ReplyParts, final_reply
from aiplayer.latency import TurnTrace


def render(draft: ReplyDraft) -> ReplyParts | None:
    trace = TurnTrace(1, "问题")
    draft.filter_parameters(trace)
    return final_reply(
        draft.body, trace, receipt="", suppress_narration=False, display_language="zh",
        speech_language="ja", previous="", speech_requested=True, opportunity=False,
    )


def test_one_control_and_one_bilingual_reply_at_every_token_boundary():
    prefix = " \n<<action=none say=revise>>"
    message = prefix + "\n<<display=zh>>那就去山里。\n<<speech=ja>>じゃ、山に行こう。"
    for offset in range(len(message) + 1):
        draft = ReplyDraft()
        first = draft.append(message[:offset])
        if offset < len(prefix):
            assert not first and not draft.visible()
        second = draft.append(message[offset:])
        assert first != second
        assert draft.plan.revise and draft.action_declared
        assert not draft.can_stream(draft.visible(), describing_movement=False, moving=False)
        assert render(draft) == ReplyParts("那就去山里。", "じゃ、山に行こう。", "ja")


def test_plain_caption_after_a_control_starts_at_the_same_character_for_every_cut():
    caption = "第一句。\n\n第二段，保留换行。"
    for separator in ("", "  ", "\n", "\r\n", " \r\n  "):
        message = "<<action=none>>" + separator + caption
        for size in range(1, len(message) + 1):
            draft = ReplyDraft()
            controls = 0
            for offset in range(0, len(message), size):
                controls += draft.append(message[offset:offset + size])
                assert caption.startswith(draft.visible())
            assert controls == 1 and draft.plan.action_none
            assert draft.visible() == caption
            assert render(draft) == ReplyParts(caption)


def test_trailing_whitespace_and_late_control_do_not_repeat_an_already_visible_caption():
    for suffix in ("", "<<head=left:soft:800>>"):
        draft = ReplyDraft()
        draft.append("<<action=none>>\n我看到了。\r\n")
        visible = draft.visible()
        assert visible == "我看到了。"
        draft.append(suffix)
        assert render(draft) == ReplyParts(visible)


def test_truncated_speech_cannot_replay_a_control_or_publish_a_partial_translation():
    draft = ReplyDraft()
    for char in "<<head=left:soft:800>>\n<<display=zh>>听见了。\n<<speech=ja>>聞こ":
        draft.append(char)
    assert draft.recover_caption()
    assert draft.plan.head == "left" and draft.trailing_action() is None
    assert render(draft) == ReplyParts("听见了。")
    for fragment in ("<<display=zh>>听", "<<speech=ja>>聞こ", "<<display=zh>>听见了。<<spe"):
        broken = ReplyDraft()
        broken.append(fragment)
        assert not broken.recover_caption()


def test_only_recover_a_missing_body_action_at_the_end():
    for extra in ("", " voice=off", " speaker=confirm", " look=scene", " memory=pin"):
        draft = ReplyDraft()
        draft.append(f"好。\n<<head=left:soft:800{extra}>>")
        assert bool(draft.trailing_action()) == (not extra)
    draft = ReplyDraft()
    draft.append("<<action=none>>\n好。\n<<head=left:soft:800>>")
    assert draft.trailing_action() is None
