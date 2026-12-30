"""按回合记录模型、动作和本机输出的时间点。

首字可见表示本机提交了字幕或确认语音开始。播放尾段可以与下一轮准备重叠，
不计入上一轮的处理时长。这里无法判断远端玩家是否收到。
"""

from __future__ import annotations

import json
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import Language
from .turning import AngleTurn

__all__ = ["TurnTrace", "PlaybackTrace", "LatencyLog", "percentile"]


def percentile(values: list[float], ratio: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = int(round(ratio * (len(ordered) - 1)))
    return ordered[index]


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 1)


@dataclass
class TurnTrace:
    turn_id: int
    user_text: str
    t_start: float = field(default_factory=time.monotonic)
    marks: dict[str, float] = field(default_factory=dict)
    model: str = ""
    inputs: int = 1
    chars: int = 0
    interrupted: bool = False
    error: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)
    view_generation: int | None = None
    arm_continuation: tuple[str, float] | None = None
    dialogue_generation: int | None = None
    vision_error: str = ""
    reply_turn: int | None = None
    speech_chars: int = 0
    tts_first_audio_ms: int | None = None
    body_retry_reason: str = ""

    def mark(self, name: str) -> None:
        self.marks[name] = time.monotonic()

    def since_start_ms(self, name: str) -> float | None:
        stamp = self.marks.get(name)
        return None if stamp is None else (stamp - self.t_start) * 1000

    def gap_ms(self, first: str, second: str) -> float | None:
        a, b = self.marks.get(first), self.marks.get(second)
        return None if a is None or b is None else (b - a) * 1000

    @property
    def ttft_ms(self) -> float | None:
        return self.gap_ms("sent", "ttft")

    @property
    def first_visible_ms(self) -> float | None:
        return self.since_start_ms("first_visible")

    @property
    def total_ms(self) -> float | None:
        return self.since_start_ms("done")

    @property
    def post_llm_ms(self) -> float | None:
        return self.gap_ms("stream_done", "tts_playing")

    @property
    def tts_ms(self) -> float | None:
        return self.gap_ms("tts_enqueued", "tts_playing")

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn_id,
            "reply_turn": self.reply_turn,
            "input_chars": len(self.user_text),
            "model": self.model,
            "inputs": self.inputs,
            "chars": self.chars,
            "speech_chars": self.speech_chars,
            "tts_first_audio_ms": self.tts_first_audio_ms,
            "interrupted": self.interrupted,
            "error": self.error,
            "vision_error": self.vision_error,
            "actions": self.actions,
            **({"body_retry_reason": self.body_retry_reason} if self.body_retry_reason else {}),
            "ttft_ms": _round(self.ttft_ms),
            "first_visible_ms": _round(self.first_visible_ms),
            "total_ms": _round(self.total_ms),
            "post_llm_ms": _round(self.post_llm_ms),
            "tts_ms": _round(self.tts_ms),
            "input_wait_ms": _round(self.gap_ms("input_ready", "prompt_ready")),
            "input_to_visible_ms": _round(self.gap_ms("input_ready", "first_visible")),
            "speech_rewrite_ms": _round(self.gap_ms("speech_rewrite_started", "speech_rewrite_done")),
            "previous_voice_wait_ms": _round(self.gap_ms("waiting_for_previous_voice", "previous_voice_released")),
            "tts_queue_ms": _round(self.gap_ms("tts_enqueued", "tts_synthesis_started")),
            "tts_synthesis_ms": _round(self.gap_ms("tts_synthesis_started", "tts_audio_ready")),
            "tts_output_wait_ms": _round(self.gap_ms("tts_audio_ready", "tts_playing")),
            "marks_s": {key: round(value - self.t_start, 3) for key, value in self.marks.items()},
        }

    def summary(self, budget_ms: int | None = None) -> str:
        parts = [f"#{self.turn_id}"]
        first = self.first_visible_ms
        if first is None:
            parts.append("首字可见 ——")
        else:
            flag = "（超预算）" if budget_ms and first > budget_ms else ""
            parts.append(f"首字可见 {first:.0f}ms{flag}")
        ttft = self.ttft_ms
        parts.append(f"TTFT {ttft:.0f}ms" if ttft is not None else "TTFT ——")
        total = self.total_ms
        parts.append(f"总计 {total:.0f}ms" if total is not None else "总计 ——")
        tts = self.tts_ms
        if tts is not None:
            parts.append(f"TTS {tts:.0f}ms")
        parts.append(f"{self.chars} 字")
        if self.model:
            parts.append(self.model)
        if self.interrupted:
            parts.append("被打断")
        if self.error:
            parts.append(f"错误: {self.error}")
        return " · ".join(parts)


@dataclass
class PlaybackTrace:
    """What the selected VRChat client reported during one local playback."""

    turn: int
    muted_samples: int = 0
    unmuted_samples: int = 0
    voice_samples: int = 0
    voice_peak: float | None = None
    audio_ms: int | None = None
    submitted_ms: int | None = None
    tail_wait_ms: int | None = None
    failure_stage: str = ""

    def observe(self, readings: dict[str, float | bool]) -> None:
        muted = readings.get("MuteSelf")
        if muted is True:
            self.muted_samples += 1
        elif muted is False:
            self.unmuted_samples += 1
        level = readings.get("Voice")
        if type(level) in (int, float) and 0 <= level <= 1:
            self.voice_samples += 1
            self.voice_peak = max(self.voice_peak or 0., float(level))


class LatencyLog:
    """把每回合的延迟写进 jsonl，并在收尾时给一段汇总。"""

    def __init__(self, path: Path | None = None, keep: int = 200) -> None:
        self._path = path
        self._session = uuid.uuid4().hex[:12]
        self._recent: deque[dict[str, Any]] = deque(maxlen=keep)
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                self._path = None

    def add(self, trace: TurnTrace) -> None:
        record = trace.to_dict()
        record["session"] = self._session
        record["at"] = datetime.now().astimezone().isoformat(timespec="milliseconds")
        self._recent.append(record)
        if self._path is None:
            return
        try:
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            self._path = None

    def add_turn_result(self, turn: AngleTurn, ended: float) -> None:
        """One record per relative turn, independent of dialogue completion."""
        record = {
            "target_deg": turn.target,
            "estimate_deg": round(turn.estimate, 2) if turn.estimate is not None else None,
            "source": "calibrated_input" if turn.max_dps else "angular_y",
            "integrated_angular_y_deg": round(turn.angle, 2) if turn.samples else None,
            "response_ratio": round(turn.response_ratio, 3) if turn.response_ratio is not None else None,
            "estimates_disagree": turn.estimates_disagree if turn.response_ratio is not None else None,
            "result": turn.result,
            "elapsed_ms": round((ended - turn.requested) * 1000),
            "samples": turn.samples,
            "max_gap_ms": round(1000 * max(turn.max_gap, ended - (turn.last or ended))),
        }
        self._append_event("turns.jsonl", record)

    def add_playback(self, playback: PlaybackTrace) -> None:
        self._append_event("playback.jsonl", asdict(playback))

    def _append_event(self, name: str, record: dict[str, Any]) -> None:
        if self._path is None:
            return
        record["session"] = self._session
        record["at"] = datetime.now().astimezone().isoformat(timespec="milliseconds")
        try:
            with self._path.with_name(name).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def report(self, budget_ms: int | None = None, *, language: Language = Language()) -> str:
        ui = language.ui
        records = list(self._recent)
        if not records:
            return ui("还没有完成任何回合。", "No completed turns.")
        replies = [r for r in records if r["first_visible_ms"] is not None]
        lines = [ui(f"最近 {len(records)} 回合，显示回复 {len(replies)} 次",
                    f"Recent turns {len(records)}, visible replies {len(replies)}")]
        for key, label in (
            ("ttft_ms", "TTFT"), ("first_visible_ms", ui("首字可见", "First visible")),
            ("input_to_visible_ms", ui("输入到字幕", "Input to caption")),
            ("speech_rewrite_ms", ui("补写语音稿", "Speech rewrite")),
            ("tts_synthesis_ms", ui("语音合成", "Synthesis")), ("total_ms", ui("回复处理总计", "Total")),
        ):
            values = [r[key] for r in replies if r.get(key) is not None]
            if not values:
                continue
            p50 = percentile(values, 0.5) or 0.0
            p90 = percentile(values, 0.9) or 0.0
            lines.append(f"{label} p50 {p50:.0f}ms · p90 {p90:.0f}ms")
        firsts = [r["first_visible_ms"] for r in replies]
        if budget_ms and firsts:
            misses = sum(1 for value in firsts if value > budget_ms)
            lines.append(ui(f"超预算（>{budget_ms}ms）", f"Over {budget_ms}ms ") + f"{misses}/{len(firsts)}")
        return " | ".join(lines)
