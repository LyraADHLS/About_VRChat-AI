"""Console memory edits, from the original request to the verified receipt.

The model can propose a change. Only the input source can grant permission.
A request survives model retries but never becomes evidence for another turn.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from ..memory_store import fact_reference_ids

if TYPE_CHECKING:
    from ..action_plan import ActionPlan
    from ..conversation import Input
    from ..latency import TurnTrace
    from .memory import Memory


_MEMORY_NUMBER_WITHOUT_TARGET = re.compile(
    r"(?:把|将)(?:那|这)(?:个|一条|条)\s*[01](?:\.\d+)?\s*的\s*(?:改|调|设)"
)
_MEMORY_EDIT_REQUEST = re.compile(
    r"记一下|记下来|忘掉|遗忘|置顶|^(?:请)?记住|(?:请|帮我|以后)记住"
    r"|(?:常驻|记忆|fact|置信度|相信度).{0,30}(?:改|更正|调|设|删|忘|取消)"
    r"|(?:改|更正|调|设|删|取消).{0,30}(?:记忆|fact|置信度|相信度|常驻)",
    re.IGNORECASE,
)
_MEMORY_SUCCESS_CLAIM = re.compile(
    r"(?:^|[。！？\n，,：:】])\s*(?:我\s*)?(?:(?:已经|刚才|刚刚|刚|已)\s*)?"
    r"(?:改[好完]|改成功|[修更]改好了|写进(?:去|了)|写入成功|"
    r"(?:把|将).{0,30}(?:改成了|改为[了]?|写进去了)|"
    r"(?:那|这)(?:个|一条|条).{0,15}(?:现在是|现在也是|已经是|改好了))"
)


@dataclass
class MemoryRequest:
    """Memory intent and verified results shared by retries of a single turn."""

    text: str
    source: str
    has_input: bool
    editable: bool = False
    pin_text: str = ""
    edit_requested: bool = False
    ambiguous: bool = False
    followup: bool = False
    previous_unresolved: bool = False
    read_reply: str = ""
    query: str = ""
    receipt: str = ""
    issue: str = ""

    @property
    def needs_model(self) -> bool:
        return not (self.read_reply or self.followup or (self.edit_requested and self.ambiguous))

    @property
    def waiting_for_confirmation(self) -> bool:
        return self.previous_unresolved and not self.has_input

    @property
    def hold_output(self) -> bool:
        return self.edit_requested or self.followup or self.waiting_for_confirmation or bool(self.issue)

    def unconfirmed_claim(self, text: str) -> bool:
        return self.waiting_for_confirmation and not self.receipt and bool(_MEMORY_SUCCESS_CLAIM.search(text))


class MemoryEditor:
    """Keep the outstanding local correction separate from room conversations."""

    def __init__(self, memory: Memory, enabled: bool, log: Callable[[str], None]) -> None:
        self.memory = memory
        self.enabled = enabled
        self._log = log
        self._unresolved = False

    def reset(self) -> None:
        self._unresolved = False

    def begin(self, inputs: list[Input]) -> MemoryRequest:
        text = "\n".join(item.text for item in inputs)
        sources = {item.source for item in inputs}
        source = next(iter(sources)) if len(sources) == 1 else ("mixed" if sources else "autonomous")
        if self.memory.in_room or (inputs and source != "console") or any(item.photo_operation for item in inputs):
            return MemoryRequest(text, source, has_input=bool(inputs))
        ambiguous = bool(_MEMORY_NUMBER_WITHOUT_TARGET.search(text))
        edit = self.memory.available and (ambiguous or bool(_MEMORY_EDIT_REQUEST.search(text)))
        followup = self._unresolved and not edit and bool(
            re.search(r"(?:改|写入|更新)(?:好|成功|完)?(?:了)?[吗没]|改了没有|写进去了吗", text)
        )
        pin_text = "\n".join(
            item.text for item in inputs
            if item.source == "console" and re.search(
                r"(?:设(?:置)?|标(?:记)?|改|加)(?:为|成)?常驻|(?:把|给|将).{1,48}(?:置顶|常驻)"
                r"|(?:每轮|每次)都(?:带上|记着|记住)|(?:取消|别再?)(?:常驻|置顶)|(?:取消|去掉).{1,24}(?:常驻|置顶)",
                item.text,
            )
        )
        return MemoryRequest(
            text=text, source=source, editable=source == "console", pin_text=pin_text,
            edit_requested=edit, ambiguous=ambiguous,
            followup=followup, previous_unresolved=self._unresolved, has_input=bool(inputs),
            read_reply=self.verified_reply(text) if inputs and not edit else "",
        )

    def try_write(self, memory: MemoryRequest, plan: ActionPlan, trace: TurnTrace) -> str:
        """Return feedback for a retry. Only a verified write creates a receipt."""
        if not plan.memory:
            return ""
        # Recheck the room here: the model may have started before joining.
        if not memory.editable or self.memory.in_room:
            plan.memory = ""
            trace.mark("private_memory_blocked")
            return ""
        if memory.waiting_for_confirmation:
            return "上一项记忆修改等待用户确认"
        ok, message = self._apply(memory, plan)
        if ok:
            memory.receipt = message
            memory.issue = ""
            trace.mark("memory_write_confirmed")
            return ""
        memory.issue = message
        trace.mark("memory_write_rejected")
        return message

    def finish(self, memory: MemoryRequest, trace: TurnTrace) -> str:
        if memory.read_reply:
            trace.mark("memory_read_verified")
            return memory.read_reply
        if memory.receipt:
            self._unresolved = False
            return ""
        if not (memory.edit_requested or memory.issue or memory.followup):
            return ""
        self._unresolved = True
        trace.mark("memory_write_unconfirmed")
        if not memory.has_input:
            return ""
        if memory.followup:
            return "上一次记忆修改没有写入。"
        if memory.ambiguous:
            return "这次没有修改记忆。请告诉我是哪条，置信度不能用来确定编号。"
        if memory.issue:
            return "这次没有修改记忆。" + memory.issue.rstrip("。") + "。"
        return "这次没有修改记忆。你指的是哪条？可以说内容或编号。"

    def _apply(self, request: MemoryRequest, plan: ActionPlan) -> tuple[bool, str]:
        if not self.enabled:
            self._log("[memory] 拒绝修改：AI 自主记忆编辑已关闭")
            return False, "记忆编辑已关闭"
        pin_operation = plan.memory in {"pin", "unpin"}
        if request.pin_text and not pin_operation:
            return False, "用户请求的是常驻状态，请用 pin 或 unpin"
        request_text = request.pin_text or request.text
        problem = self._check_target(plan, request_text, request.query)
        if problem:
            return False, problem

        if pin_operation:
            ok, message = self.memory.apply_pin(
                plan.memory_id, pinned=plan.memory == "pin", by_user=bool(request.pin_text),
                basis=request.pin_text or plan.memory_basis,
                replace_id=plan.memory_replace_id,
            )
            self._log(f"[memory] {plan.memory} #{plan.memory_id}: {message}")
            return ok, message

        action, value, confidence = plan.memory, plan.memory_value, plan.memory_confidence
        confidence_request = re.search(
            r"(?:置信度|相信度)\s*(?:调整|改|调|设(?:置)?|降|升)?\s*[到成为=：:]\s*"
            r"(-?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+))\s*([%％])?",
            request_text,
        )
        if confidence_request and action == "forget":
            return False, "用户指定的是置信度，请用 correct 修改"
        if confidence_request and action in {"correct", "downgrade"}:
            confidence = float(confidence_request.group(1))
            if confidence_request.group(2):
                confidence /= 100
            if not 0 <= confidence <= 1:
                return False, "置信度需要在 0 到 1 之间"
            action = "correct"
            content_request = re.search(
                r"(?:正文|内容|名字|称呼)\s*(?:也|一并|同时)?\s*(?:改|换|设)"
                r"|改[成为]|更正为|换成",
                request_text[:confidence_request.start()] + request_text[confidence_request.end():],
            )
            if not content_request:
                value = ""
        ok, message = self.memory.apply_belief_action(
            action,
            plan.memory_key,
            fact_id=plan.memory_id or None,
            value=value,
            confidence=confidence,
            basis=plan.memory_basis,
        )
        level = "[memory]" if ok else "[memory][guard]"
        self._log(
            f"{level} {plan.memory} key={plan.memory_key!r}: {message}"
        )
        return ok, message

    def _check_target(self, plan: ActionPlan, request_text: str, memory_query: str) -> str:
        target_text = re.split(
            r"改[成为]|换成|更正为|(?:现在|以后)(?:就)?[叫是]",
            request_text,
            maxsplit=1,
        )[0]
        ordinal = r"第\s*(?:1|１|[一二三四五六七八九十两百]+)\s*[条项]"
        references = fact_reference_ids(re.sub(ordinal, "", target_text))
        if len(references) > 1 or (not references and re.search(ordinal, target_text)):
            return "这次的记忆编号不明确，请先和用户确认具体是哪条"
        if plan.memory == "remember":
            if references or plan.memory_id or re.search(r"(?:那|这|上一)条.*(?:改|更正)", request_text):
                return "用户指定了已有认知，请核对目标后用对应编号修改"
            if not plan.memory_key:
                return "新增记忆缺少名称"
        elif not plan.memory_id:
            return "修改已有记忆需要实际的 fact_id，请先核对编号"
        elif references:
            expected = next(iter(references))
            if (
                len(plan.memory_id) > 19
                or not plan.memory_id.isdecimal()
                or int(plan.memory_id) != expected
            ):
                return f"目标不符，用户指定的是 #{expected}"
        else:
            return self._memory_target_error(
                plan.memory_id, target_text, memory_query, explicit_edit=target_text != request_text,
            )
        return ""

    def _memory_target_error(
        self, fact_id: str, request_text: str, query: str, *, explicit_edit: bool,
    ) -> str:
        try:
            target = int(fact_id)
        except ValueError:
            return "事实编号无效，请先核对"
        named = self.memory.named_edit_targets(request_text)
        if not named and query and query.casefold() in request_text.casefold():
            named = {int(fact["id"]) for fact in self.memory.fact_candidates(query)}
        if named:
            if named == {target}:
                return ""
            return "检索未能唯一确认这个目标，请和用户核对具体是哪条"
        if explicit_edit or re.search(
            r"(?:那|这|上一)条|改一下|更正|忘掉|置顶|常驻|每(?:轮|次)都|(?:把|将).+记忆",
            request_text,
        ):
            return "请用用户提到的具体名称或关键词检索，核对目标后再修改"
        known = self.memory.core_facts() + self.memory.fact_candidates(query)
        if any(int(fact["id"]) == target for fact in known):
            return ""
        return "这条记忆没有出现在本轮查询或核心记忆里，请先检索核对"

    def verified_reply(self, text: str) -> str:
        if not self.memory.available or not re.search(r"(?:置信度|相信度).*?(?:多少|是什么)|对应什么", text):
            return ""
        references = fact_reference_ids(text) or self.memory.named_edit_targets(text)
        if len(references) != 1:
            if re.search(r"(?:置信度|相信度).*?多少", text):
                return "你想查哪条记忆的置信度？可以告诉我内容或编号。"
            return ""
        target = next(iter(references))
        facts = self.memory.fact_candidates(f"#{target}")
        if not facts:
            return f"没有找到启用的记忆 #{target}。"
        fact = facts[0]
        confidence = float(fact["confidence"])
        return f"#{target}「{fact['key']}」记的是「{fact['value']}」，置信度 {confidence:.2f}。"
