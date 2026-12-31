"""Describe explicit movement requests without choosing a gesture or a trajectory."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from ..motion.plan import ActionPlan, SUPPORT_CHANNELS
from ..motion.profile import BODY_PATH_AXES, FINGER_CHANNELS, LEG_CHANNELS, Avatar

WAVE_VERB = r"(?:挥(?:一?挥)?|招(?:一?招)?|摆(?:一?摆)?)"
WAVE = rf"{WAVE_VERB}(?:一下|个)?(?:左|右|双|两只)?手"
STOP_MOTION = re.compile(r"收势|站定|停(?:下|住)?|别动|保持不动")
_STEP_DISTANCE = r"(?:[\d几一二三四五六七八九十两]+[小大]?步|一点点?|[0-9]+(?:厘米|cm))"
RELATIVE_STEP = r"(?:前进|后退|倒退|退后|[左右]移|[往向]后退|[往向][前后左右](?:走|挪|迈|移动?))"
_DIRECTION = {"前": "forward", "后": "back", "左": "left", "右": "right", "退": "back"}
_REQUEST_PREFIX = r"(?:(?:你|请|试着|试试|随便|自己|先|能做到|能不能|可不可以|可以|能|[给帮向朝对]我|把|让)\s*)*"
_REPEAT_PREFIX = re.compile(rf"^\s*{_REQUEST_PREFIX}再\s*")
_BODY_ACTION_REQUEST = re.compile(
    rf"(?:^|[，,。！？!?；;\n])\s*{_REQUEST_PREFIX}"
    r"(?:"
    r"(?:(?P<mode>(?:活动|动)(?:一下|一动|一会儿|起来)|(?:恢复|暂停|开始)(?:自主|自由)?活动|"
    rf"自己活动|{STOP_MOTION.pattern})|做(?:一?个|点)动作|"
    r"(?P<legs>抬(?:起来?|一下)?(?:一只|左|右)?(?:脚|腿)|(?:分开|站开)(?:两脚|双脚|脚|腿|双腿|两腿)|蹲下|下蹲|起身)|"
    r"(?P<trunk>弯(?:弯)?腰|扭(?:扭)?腰)|(?P<head>抬头)|(?P<turn>转身)|"
    rf"(?:来\s*)?(?P<step>{RELATIVE_STEP}|退(?=一下|{_STEP_DISTANCE}))(?:\s*{_STEP_DISTANCE})?|"
    rf"(?P<wave>{WAVE}|用?(?:左|右|双|两只)手{WAVE_VERB}手?)|"
    r"(?P<frame>(?:在?胸前)?(?:用?(?:双手|两只手))?(?:在?胸前)?比(?:一?个)?爱?心(?:形)?(?:手势)?)|"
    r"(?P<arms>(?:抬|举)(?:起|一下)?(?:左|右|双|两只|两)?手(?:来)?|(?:收回|放下)(?:左|右|双|两只)?手))"
    r"(?:一下|试试|给我看)?[吗嘛吧呀啊]?(?=$|[，,。！？!?\s]|后|之后|再|然后|接着|保持|(?P=step))"
    r"|(?:左|右|双|两只|两)?(?:(?P<digits>手指|拇指|食指|中指|无名指|小指)|(?P<hands>手掌|手臂|手)|(?P<feet>脚|腿))(?:合|贴|碰|摸|按|放|搭|伸|抬|举|弯|分|靠|张|收)"
    r"[^，,。！？!?]{0,28}(?=[，,。！？!?]|$)"
    r"|(?P<yaw>(?:向|往)?[左右]?转(?:身|向)?\s*[左右]?\s*[\d.零一二三四五六七八九十百两]+\s*(?:度|°|deg)))"
)
_REQUEST_TARGETS = {
    "wave": {"left_arm", "right_arm", "gesture=wave"},
    "arms": {"arm", "left_arm", "right_arm", "gesture", "contact", "palms"},
    "legs": {"pelvis", *LEG_CHANNELS},
    "trunk": {"torso", "waist"},
    "turn": {"view"},
    "head": {"view", "neck"},
}
_REQUEST_TARGETS["hands"] = _REQUEST_TARGETS["arms"]
_REQUEST_TARGETS["digits"] = {"hand", *FINGER_CHANNELS}
_REQUEST_TARGETS["feet"] = _REQUEST_TARGETS["legs"]
_REQUEST_TARGETS["yaw"] = _REQUEST_TARGETS["turn"]
SINGLE_YAW_REQUEST = re.compile(
    r"(?:(?:请|试试|试着|好|嗯|OK)[\s，,]*)*(?:向|往)?([左右]?)转(?:身|向)?\s*([左右]?)"
    r"\s*(\d{1,3})\s*(?:度|°|deg)(?:吧|试试)?[。！!.\s]*", re.I,
)
BODY_RESULT_QUESTION = re.compile(
    r"(?:刚才|刚刚|上次)?(?:你(?:觉得自己)?\s*)?(?:刚才|刚刚)?"
    rf"(?:{WAVE}|{RELATIVE_STEP}|退(?=了)|挥|比(?:好|完|出)?(?:一?个)?爱?心|蹲下|弯腰|扭腰|屈膝|抬手|动|(?:向|往)?[左右]?转|(?:左|右|双|两只|两)?手(?:掌)?[合贴碰放抬举伸靠])"
    r"[\w.° ]{0,9}了\s*"
    rf"(?:几步|(?:{_STEP_DISTANCE}|[\d.零一二三四五六七八九十百两]+\s*(?:度|°|deg))?(?:吗|没|没有))[？?。\s]*$"
)
MOTION_CHANNELS = {
    "move", "view", "gaze", "neck", "view_path", "motion_path", "pose_path", "torso",
    "gesture", "hand", "arm", "left_arm", "right_arm", "contact", "palms", "balance", *BODY_PATH_AXES,
}

_SIDE = re.compile(r"(两只|两|双|左|右)(?=手|脚|腿|拇指|食指|中指|无名指|小指)")
_NEXT = re.compile(r"之后再?|然后再?|接着|(?<=[下腰手脚腿头身])后再?|再")


def preserve_turn_units(plan: ActionPlan, request: str, avatar: Avatar) -> ActionPlan:
    """A single agreed yaw may arrive as a stick pulse. Keep the requested units."""
    if (not avatar.angular_y_scale or avatar.head_horizontal_param or plan.head_degrees
            or plan.move != "none" or plan.blocked or plan.action_none):
        return plan
    path = plan.motion_path or plan.view_path
    direction = plan.head
    if path:
        if (len(path) != 1 or path[0].channel != "head" or direction != "none"
                or (plan.motion_path and plan.view_path)):
            return plan
        direction = path[0].direction
    if direction not in {"left", "right"}:
        return plan
    match = SINGLE_YAW_REQUEST.fullmatch(request)
    if not match:
        return plan
    before, after, angle = match.groups()
    if before + after not in ("", "左" if direction == "left" else "右") or not 1 <= int(angle) <= 360:
        return plan
    return replace(plan, head=direction, head_degrees=int(angle), head_power=0., head_ms=0,
                               view_path=(), motion_path=())

def _parts(kind: str, text: str) -> list[set[str]]:
    if kind == "frame":
        # A bare 比心 can also mean a one-handed finger heart.
        if "胸前" in text or _SIDE.search(text):
            return [{"left_arm"}, {"right_arm"}]
        return [_REQUEST_TARGETS["digits"]]
    if kind == "step":
        direction = next(_DIRECTION[ch] for ch in text if ch in _DIRECTION)
        return [{f"move={direction}"}]
    if kind == "legs" and re.search("下蹲|蹲下", text):
        return [{key} for key in sorted(SUPPORT_CHANNELS)]
    if kind == "trunk" and "弯" in text:
        return [{"torso"}]
    channels = _REQUEST_TARGETS.get(kind, MOTION_CHANNELS)
    side = _SIDE.search(text)
    if kind not in {"wave", "arms", "hands", "legs", "feet", "digits"} or not side:
        return [channels]
    sides = {"左": ("left",), "右": ("right",)}.get(side[1], ("left", "right"))
    return [{name for name in channels if name.startswith(s + "_")} for s in sides]


@dataclass
class MotionRequest:
    """Alternatives for each required body part, grouped by explicit order."""

    stages: list[list[set[str]]]
    mode: bool = False
    yaw: tuple[str, int] | None = None
    hand_alignment: str = ""
    waves: list[set[str]] = field(default_factory=list)

    @property
    def specific(self) -> bool:
        return bool(self.stages)

    def __bool__(self) -> bool:
        return self.specific or self.mode

    @classmethod
    def parse(cls, texts: list[str]) -> MotionRequest:
        request = cls([])
        for text in texts:
            if BODY_RESULT_QUESTION.fullmatch(text):
                continue
            if turn := SINGLE_YAW_REQUEST.fullmatch(text):
                before, after, degree = turn.groups()
                if len(texts) == 1 and 1 <= int(degree) <= 360:
                    request.yaw = ({"左": "left", "右": "right"}.get(before + after, ""), int(degree))
                request.stages.append([_REQUEST_TARGETS["turn"]])
                continue
            # Only a recognised first instruction gives 再/然后 a sequencing
            # meaning. "以前你会挥手吗" must remain an ordinary question.
            for index, clause in enumerate(_NEXT.split(_REPEAT_PREFIX.sub("", text))):
                parts = []
                for match in _BODY_ACTION_REQUEST.finditer(clause):
                    if match["mode"]:
                        request.mode = True
                    else:
                        groups = _parts(match.lastgroup or "motion", match["step"] or match[0])
                        parts.extend(groups)
                        if match["wave"]:
                            request.waves.extend(group for group in groups if group not in request.waves)
                        if match["hands"] and re.search(r"(?:双|两只?)手(?:掌)?合(?:十|拢)", match[0]):
                            request.hand_alignment = "palms"
                        elif match["frame"]:
                            request.hand_alignment = "frame" if len(groups) == 2 else "heart"
                if parts:
                    # Repeated words in the same stage do not imply another step.
                    if index or not request.stages:
                        request.stages.append([])
                    stage = request.stages[-1 if index else 0]
                    stage.extend(part for part in parts if part not in stage)
                elif not index and not request.mode:
                    break
        return request

    def hint(self, avatar: Avatar | None = None) -> str:
        if self.yaw:
            direction, degrees = self.yaw
            return f"head={direction or 'left 或 right'}:{degrees}deg"
        def describe(choices):
            if choices == MOTION_CHANNELS:
                return "任一身体动作"
            if avatar is not None and "wave" not in avatar.gesture_params:
                choices = choices - {"gesture=wave"}
            return "/".join(sorted(choices))

        hint = " → ".join(" + ".join(map(describe, parts)) for parts in self.stages)
        if self.hand_alignment in {"frame", "heart"} and avatar is not None and avatar.has_finger_frame:
            hint += "。胸前双手比心用 palms=frame:index:2200，已包括双臂和手指"
        if self.waves:
            hint += ("。用 pose_path 挥手时抬到肩旁，手掌朝前，"
                     "保持抬臂，用第二轴屈肘带动手掌横向摆出去再摆回来，至少三个高位姿势，"
                     "转腕只辅助掌心朝向，最后 /release")
        return hint

    def review(self, plan: ActionPlan, avatar: Avatar) -> tuple[bool, bool]:
        """Return (covers the request, proposes a conflicting movement)."""
        targets, steps = target_steps(plan, avatar)
        covered = self.coverage(targets, steps) == "sent"
        if self.yaw and avatar.angular_y_scale and not avatar.head_horizontal_param:
            direction, degrees = self.yaw
            covered = covered and plan.head_degrees == degrees and (not direction or direction == plan.head)
        if self.hand_alignment == "palms" and avatar.arm_model is not None:
            covered = covered and plan.palms is not None and plan.palms.gap_cm == 0
        if self.hand_alignment == "frame" and avatar.has_finger_frame:
            covered = covered and plan.palms is not None and plan.palms.frame_digit == "index"
        conflict = not covered and bool(targets - {"gaze", "balance"})
        return covered, conflict

    def coverage(self, targets: set[str], steps: list[set[str]]) -> str:
        """Report only channel coverage. It is not evidence of in-game contact."""
        if not self.specific:
            return "sent" if MOTION_CHANNELS & targets else "unconfirmed"
        hits = [bool(group & targets) for parts in self.stages for group in parts]
        if not all(hits):
            return "partial" if any(hits) else "unconfirmed"
        if len(self.stages) > 1:
            remaining = iter(steps)
            for parts in self.stages:
                missing = list(parts)
                for phase in remaining:
                    missing = [group for group in missing if not group & phase]
                    if not missing:
                        break
                if missing:
                    return "partial"
        return "sent"


def target_steps(plan: ActionPlan, avatar: Avatar, dispatched=None) -> tuple[set[str], list[set[str]]]:
    """Use the same side and stage information before and after dispatch."""
    targets = plan.motion_targets(dispatched)
    if "gesture" in targets and plan.gesture == "wave" and "wave" in avatar.gesture_params:
        targets.add("gesture=wave")
    for channel, side, suffix in (("arm", plan.arm_side, "arm"), ("hand", plan.hand_side, "fingers")):
        if channel in targets and side in {"left", "right", "both"}:
            sides = ("left", "right") if side == "both" else (side,)
            targets.update(f"{s}_{suffix}" for s in sides)
    if "palms" in targets and plan.palms:
        targets.update(f"{s}_arm" for s in plan.palms.sides)
        if plan.palms.frame_digit:
            targets.update(FINGER_CHANNELS)
    if "contact" in targets:
        for key in plan.contact.partition(":")[0].split("+"):
            if target := avatar.contact_targets.get(key):
                targets.add(f"{target.side}_arm")
    # Different independent paths start together. Only explicit keyframes
    # within a path prove that a later movement was scheduled.
    steps = []
    if "pose_path" in targets:
        previous = {}
        for stage in plan.pose_path:
            changed = {k for k, v in stage.targets.items() if previous.get(k) != v}
            if changed:
                steps.append(changed)
                previous.update(stage.targets)
    if "motion_path" in targets:
        for i, step in enumerate(plan.motion_path):
            if i == len(steps):
                steps.append(set())
            steps[i].add("view" if step.channel == "head" else step.channel)
            if step.channel == "move":
                steps[i].add(f"move={step.direction}")
                targets.add(f"move={step.direction}")
    elif "move" in targets:
        targets.add(f"move={plan.move}")
    if steps:
        steps[0].update(targets.difference(*steps))
    return targets, steps or [targets]
