"""Prepare and interpret one body-model decision, without controlling the live avatar."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

from ..latency import TurnTrace
from ..motion.plan import MAX_CONTROL_LINE_CHARS, ActionPlan, parse_body_decision, pose_path_problem
from ..motion.profile import Avatar
from .llm import ChatClient
from .motion_request import preserve_turn_units
from .prompt import POSE_PATH_SYNTAX, motion_control_instructions


def motion_messages(
    avatar: Avatar, allow_move: bool, state: list[str], dialogue: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Only the selected exchange may inform a gesture. Never replay the chat history."""
    return [
        {"role": "system", "content": "你是此刻正在场的玩家，正在自己操控身体。"
         "没人和你说话的时候，你也可以按自己的意愿做点事。"
         "自己选一个身体目标。想换站姿，用 balance 改变之后持续维持的承重和活动幅度。"
         "想做一段完整的身体活动，用 pose_path 从当前姿势接着做。可以让胸腰有明显的转动、侧倾或前后变化。"
         "舒展或打量周围时，可以先把重心移到一侧，让腰、胸和肩跟着展开。"
         "明确做动作时，按当前模型标定充分用到舒适范围，别总停在小幅试探。"
         "原地交谈时双脚站稳，站姿控制会配合胸腰调整承重和屈膝。需要换站距、下蹲或单独用腿时再指定腿部。"
         "每段只写变化的部位。手在身侧放松，"
         "需要接触、指向、伸展或配合动作时再主动调整手臂。"
         "转身和移动用于有朝向或位置目标的时候。可以停在舒服的位置，从这里继续。"
         "可以用 activity=简短的意图记住正在做的事。下一段从当前姿势接上。"
         "明确安排好最后的收势时，轨迹可以用 /release 结束。"
         "用相邻姿势做连续过渡，需要停留才加 hold:毫秒。确实要跨回合维持某个姿势时再用 /hold。"
         "暂时想休息就用 <<silence>> 保留活动模式，以便稍后再做决定。"
         "持续站定和恢复由玩家对话处理，这里省略 idle。"
         "达到目的后可换一件事，避免重复刚做过的动作。用一行 <<silence 动作字段>> 安静地做。"
         "如果现场确实让你想到一个具体想聊的话题，可以另加 focus=consider:话题（无空格）。"
         "对话会在现场有开口空档时决定要不要聊，身体可以接着动。动作进度和站姿选择无需播报。\n"
         + motion_control_instructions(avatar, allow_move, level_camera=True)},
        *dialogue,
        {"role": "system", "content": "\n".join(part for part in state if part)},
    ]


@dataclass(frozen=True)
class MotionDecision:
    """A suggestion. Only the runtime knows whether the original movement is still active."""

    plan: ActionPlan | None
    sync_speech: bool
    topic: str


async def _read_instruction(
    llm: ChatClient, messages: list, trace: TurnTrace, superseded: Callable[[], bool],
) -> list[str] | None:
    """Read one control line. A new request invalidates even a partially received line."""
    header = ""
    async for chunk in llm.stream(messages, trace.model):
        if "ttft" not in trace.marks:
            trace.mark("ttft")
        header += chunk
        if superseded() or "\n" in header.lstrip() or len(header) > MAX_CONTROL_LINE_CHARS:
            if hasattr(llm, "abort"):
                llm.abort()
            break
    if superseded():
        trace.mark("motion_yielded_to_dialogue")
        return None
    return header.strip().splitlines()


def _format_problem(plan: ActionPlan, avatar: Avatar) -> tuple[str, str]:
    for name, reason in plan.blocked.items():
        if reason.startswith("invalid_") and name in {
            "pose_path", "torso", "neck", "gaze", "view", "view_path", "motion_path",
        }:
            return name, reason
    problem = pose_path_problem(plan.pose_path, avatar.coordinated_pose_axes)
    return ("pose_path", problem) if problem else ("", "")


def _repair_hint(field: str) -> str:
    if field in {"pose_path", "torso", "neck"}:
        return f"组合动作写在同一行 <<silence ...>> 内。{POSE_PATH_SYNTAX}"
    if field == "view":
        return "按角度转身只写 head=left:90deg 或 head=right:180deg。保留要求的度数，不能再加力度或毫秒。"
    return "单段用 gaze=方向:力度:毫秒。view_path 每段写方向:力度:毫秒，只有 motion_path 每段才加通道名。"


async def decide_motion(
    llm: ChatClient, messages: list, trace: TurnTrace, avatar: Avatar, *,
    background: bool, recent_request: str, superseded: Callable[[], bool], can_sync: Callable[[], bool],
) -> MotionDecision | None:
    """Allow one repair of an autonomous movement. Preserve its timing and intent."""
    trace.mark("sent")
    activity = topic = ""
    sync_speech = False
    for attempt in range(2):
        lines = await _read_instruction(llm, messages, trace, superseded)
        if lines is None:
            return None
        plan = parse_body_decision(lines[0]) if lines else None
        if not plan:
            break
        sync_speech |= background and plan.sync_speech
        if background and plan.idle:
            # Only a player can change the persistent mode. A sleeping planner cannot wake itself.
            trace.mark("body_mode_preserved")
            if plan.idle == "still":
                plan = ActionPlan(silence=True, focus=plan.focus)
            else:
                plan = replace(plan, idle="", silence=True)
        if recent_request:
            plan = preserve_turn_units(plan, recent_request, avatar)
        if plan.focus.startswith("consider:"):
            topic = plan.focus.partition(":")[2]
        if not background or attempt or trace.view_generation is not None or (sync_speech and not can_sync()):
            break
        field, problem = _format_problem(plan, avatar)
        if not field:
            break
        trace.body_retry_reason = f"{field}: {problem[:140]}"
        if field in {"pose_path", "torso", "neck"}:
            activity = plan.activity
            trace.mark("body_pose_format_retry")
        else:
            trace.mark("body_format_retry")
        messages.extend((
            {"role": "assistant", "content": lines[0]},
            {"role": "system", "content": f"刚才的身体指令未执行（{problem}）。保留原来的动作意图。" + _repair_hint(field)},
        ))
    if activity and plan and plan.pose_path and not (plan.activity or plan.pose_release):
        plan = replace(plan, activity=activity)
    if len(lines) > 1 or (lines and plan is None):
        trace.mark("motion_narration_suppressed")
    return MotionDecision(plan, sync_speech, topic)
