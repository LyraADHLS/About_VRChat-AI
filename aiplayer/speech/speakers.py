"""Local speaker matching for individual speech segments."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING

from ..config import Language

if TYPE_CHECKING:
    import numpy as np


_SAMPLE_RATE = 16_000
_FRAME = _SAMPLE_RATE // 50  # 20 ms
_EDGE_CONTEXT = _SAMPLE_RATE // 4  # Keep up to 250 ms of quiet speech on each side
_MIN_WINDOW = _SAMPLE_RATE * 3 // 2  # 1.5 s per independently checked voice
_NAMED_MATCH = 0.66
_SESSION_MATCH = 0.62
_MATCH_MARGIN = 0.08
_NEW_VOICE = 0.40
_NEW_MULTIPART_VOICE = 0.54


def valid_speaker_name(name: str) -> bool:
    return (0 < len(name) <= 40 and not name.startswith("声音 ")
            and not any(ch in name for ch in ":：<>《》"))


@dataclass(frozen=True)
class SpeakerLabel:
    name: str
    session: str = ""
    number: int | None = None
    registered: bool = False

    @property
    def console_name(self) -> str:
        return self.name if self.registered or self.number is not None else f"{self.name}（仅称呼）"

    @property
    def context_name(self) -> str:
        return f"{self.name}（会话 {self.session}）" if self.session else self.name


@dataclass(frozen=True)
class _Match:
    identity: str | int | None
    score: float  # Raw similarity, before any supporting evidence.
    conversation_only: bool = False


@dataclass
class _RecentVoice:
    vector: np.ndarray
    samples: int = 1
    confirmed_name: str = ""
    fallback: bool = False

    @property
    def inferred(self) -> bool:
        return self.fallback and not self.confirmed_name


class Speakers:
    """Recognize enrolled voices and keep unregistered voices in session memory."""

    def __init__(
        self, model: Path, profiles: Path, *, vad_threshold: float = 0.018,
        logger: Callable[[str], None] | None = None,
        language: Language = Language(),
    ) -> None:
        import numpy as np
        from sherpa_onnx import SpeakerEmbeddingExtractor, SpeakerEmbeddingExtractorConfig

        self._ui = language.ui
        self._np = np
        self._vad_threshold = vad_threshold
        config = SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=1, provider="cpu")
        self._extractor = SpeakerEmbeddingExtractor(config)
        if self._extractor.dim <= 0:
            raise ValueError(self._ui("声纹模型无有效输出", "Speaker model returned invalid output."))
        self._model = model.name
        self._profiles = profiles
        self._log = logger
        self._lock = threading.Lock()
        self._session = uuid.uuid4().hex[:8]
        self._next_number = 1
        self._recent: dict[int, _RecentVoice] = {}
        self._examples: deque[np.ndarray] = deque(maxlen=3)
        self._named = self._load()
        # Temporary acoustic reference for this room, never a registration.
        self._room: dict[str, np.ndarray] = {}
        self.unidentified_reason = ""

    def reset_room(self) -> None:
        """Keep enrolled profiles, discard temporary labels and unconfirmed samples."""
        with self._lock:
            self._session = uuid.uuid4().hex[:8]
            self._examples.clear()
            self._recent.clear()
            self._room.clear()

    def identify(self, audio: np.ndarray) -> SpeakerLabel | None:
        session = self._session
        self.unidentified_reason = ""
        sample = self._extract(audio)
        with self._lock:
            if session != self._session:
                return None
            if sample is None:
                self.unidentified_reason = self.unidentified_reason or "没有可用的声纹特征"
                self._examples.clear()
                return None
            vector, parts, active, length = sample
            match = self._match(vector)
            identity, score = match.identity, match.score
            can_learn = active >= 50 and length >= _MIN_WINDOW
            clear_match = score >= _NAMED_MATCH
            verified = not match.conversation_only
            if parts:
                # Never use a mixed utterance for a new reference, even if its
                # average is close enough to recognize an existing speaker.
                fallback = isinstance(identity, int) and self._recent[identity].inferred
                matches = [self._match(part, allow_fallback=fallback) for part in parts]
                votes = {part.identity for part in matches}
                # For photo access the combined match needs at least one
                # independent match to the same saved voice within the clip.
                verified = verified and any(part.identity == identity and not part.conversation_only
                                            for part in matches)
                clear_match = clear_match and all(part.score >= _NAMED_MATCH and part.identity == identity
                                                  for part in matches)
                if votes - {None, identity}:
                    self.unidentified_reason = "分段匹配到不同说话人"
                    self._examples.clear()
                    return None
                agreement = min(float(a @ b) for a, b in combinations(parts, 2))
                if match.conversation_only and (identity not in votes or agreement < _SESSION_MATCH):
                    self.unidentified_reason = "分段音色不一致"
                    self._examples.clear()
                    return None
                if agreement < 0.55:
                    self._examples.clear()
                    if identity is None or None in votes or any(part.conversation_only for part in matches):
                        self.unidentified_reason = "分段音色不一致"
                        return None
                    return self._label(identity)

            # An explicit console supplement can still use clear recordings.
            # A conversational guess itself never updates a voice or grants photo access.
            if active >= 50:
                self._examples.append(vector)
            else:
                self._examples.clear()
            if isinstance(identity, str) and not verified:
                return SpeakerLabel(identity)
            if identity is None:
                if not can_learn:
                    self.unidentified_reason = "短句未匹配到已知声音"
                    return None
                label = self._new_voice(vector, score, parts)
                if label is None:
                    self.unidentified_reason = "候选分数接近" if score >= _NAMED_MATCH else "样本不足以区分新声音"
                return label
            if isinstance(identity, str) and can_learn and clear_match:
                # Only independent matches to the saved voice can refresh this
                # reference. A short or context-assisted match never trains it.
                previous = self._room.get(identity)
                reference = vector if previous is None else self._normalize(previous + vector)
                if reference is not None:
                    self._room[identity] = reference
            if isinstance(identity, int) and can_learn:
                voice = self._recent.pop(identity)
                blend = self._normalize(min(voice.samples, 4) * voice.vector + vector)
                if blend is not None:
                    voice.vector = blend
                    voice.samples += 1
                self._recent[identity] = voice
                if voice.confirmed_name and voice.samples >= 2:
                    try:
                        self._register(identity, voice.confirmed_name)
                    except (OSError, ValueError) as exc:
                        (self._log or logging.getLogger(__name__).warning)(
                            self._ui("[speaker] 称呼仅在本次运行生效：", "[speaker] This name is temporary. ") + str(exc)
                        )
                    else:
                        if self._log:
                            self._log(self._ui(f"[speaker] 声音 {identity} → {voice.confirmed_name}，已在本机登记",
                                               f"[speaker] Voice {identity} → {voice.confirmed_name} · saved locally"))
                        return SpeakerLabel(voice.confirmed_name, registered=True)
            return self._label(identity)

    def _new_voice(self, vector: np.ndarray, score: float, parts: list[np.ndarray]) -> SpeakerLabel | None:
        voice = _RecentVoice(vector)
        if score >= (_NEW_MULTIPART_VOICE if parts else _NEW_VOICE):
            # Never break a tie or fork a number for a voice already in the room.
            if score >= _NAMED_MATCH or any(
                float(v.vector @ vector) >= _NEW_MULTIPART_VOICE for v in self._recent.values()
            ):
                return None
            # Consistent windows can establish a temporary number, but still
            # count as just one utterance for enrollment.
            if parts and all(float(a @ b) >= _SESSION_MATCH for a, b in combinations(parts, 2)):
                voice.fallback = True
            else:
                if len(self._examples) < 2:
                    return None
                previous = self._examples[-2]
                prior = self._match(previous)
                similarity = float(previous @ vector)
                if (prior.identity is not None or prior.score >= _NAMED_MATCH
                        or similarity < max(_SESSION_MATCH, max(score, prior.score) + _MATCH_MARGIN)
                        or self._np.array_equal(previous, vector)):
                    return None
                voice = _RecentVoice(self._normalize(previous + vector), samples=2, fallback=True)
        identity = self._next_number
        self._next_number += 1
        if len(self._recent) >= 16:
            self._recent.pop(next(iter(self._recent)))
        self._recent[identity] = voice
        return self._label(identity)

    def _label(self, identity: str | int) -> SpeakerLabel:
        if isinstance(identity, str):
            return SpeakerLabel(identity, registered=True)
        if name := self._recent[identity].confirmed_name:
            return SpeakerLabel(name)
        return SpeakerLabel(f"声音 {identity}", self._session, identity)

    def _extract(self, audio: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], int, int] | None:
        # Anchor speaker windows to the utterance, not to the recorder's
        # variable pre-roll. Keep soft syllables and all internal pauses.
        peaks = self._np.flatnonzero(self._np.abs(audio) > self._vad_threshold)
        if not peaks.size:
            self.unidentified_reason = "音量过低"
            return None
        start = max(0, peaks[0] - _EDGE_CONTEXT)
        audio = self._np.trim_zeros(audio[start:peaks[-1] + 1 + _EDGE_CONTEXT])

        # Half a second can match a familiar voice. Only learn from a full
        # utterance with at least a second of activity.
        frames = audio[:len(audio) // _FRAME * _FRAME].reshape(-1, _FRAME)
        active = self._np.count_nonzero(frames.std(axis=1) > self._vad_threshold)
        if active < 25:
            self.unidentified_reason = "有效人声不足 0.5 秒"
            return None
        samples = []
        if len(audio) >= 2 * _MIN_WINDOW:
            # As soon as two complete windows fit, check them separately.
            width = min(len(audio) // 2, _SAMPLE_RATE * 3)
            gap = len(audio) - width
            starts = (0, gap // 2, gap) if len(audio) > _SAMPLE_RATE * 8 else (0, gap)
            for start in starts:
                part = self._embed(audio[start:start + width])
                if part is None:
                    return None
                samples.append(part)
            vector = self._normalize(self._np.sum(samples, axis=0))
        else:
            vector = self._embed(audio)
        if vector is None:
            return None
        return vector, samples, int(active), len(audio)

    def _pooled_examples(self) -> np.ndarray | None:
        if len(self._examples) < self._examples.maxlen:
            return None
        for a, b in combinations(self._examples, 2):
            if float(a @ b) < _SESSION_MATCH or self._np.array_equal(a, b):
                return None
        return self._normalize(self._np.sum(self._examples, axis=0))

    def _scores(self, vector: np.ndarray) -> list[tuple[float, str | int]]:
        scores: list[tuple[float, str | int]] = [
            (float((refs @ vector).max()), name) for name, refs in self._named.items()
        ]
        scores.extend((float(v.vector @ vector), n) for n, v in self._recent.items() if not v.inferred)
        return scores

    def _match(self, vector: np.ndarray, *, allow_fallback: bool = True) -> _Match:
        """Compare confirmed references before considering inferred numbers."""
        scores = self._scores(vector)
        known = self._rank(vector, scores)
        if not allow_fallback or any(
            score >= (_NAMED_MATCH if isinstance(label, str) else _SESSION_MATCH) for score, label in scores
        ):
            return known
        # A temporary number can be an earlier, less clear sample of the same
        # speaker. Only disregard it if both voices independently agree.
        count = len(scores)
        for number, voice in self._recent.items():
            if not voice.inferred:
                continue
            similarity = float(voice.vector @ vector)
            if known.conversation_only and (similarity < known.score - _MATCH_MARGIN
                    or self._rank(voice.vector, self._scores(voice.vector)).identity == known.identity):
                continue
            scores.append((similarity, number))
        if len(scores) == count:
            return known
        combined = self._rank(vector, scores)
        # Agreement between saved references beats an inferred number for
        # conversation. A dispute cannot grant permission to use photos.
        if known.identity is not None and not known.conversation_only and combined.identity != known.identity:
            return _Match(known.identity, known.score, conversation_only=True)
        return combined

    def _rank(self, vector: np.ndarray, scores: list[tuple[float, str | int]]) -> _Match:
        if not scores:
            return _Match(None, -1.0)
        scores.sort(key=lambda item: item[0], reverse=True)
        score, identity = scores[0]
        if len(scores) > 1 and score - scores[1][0] < _MATCH_MARGIN:
            return _Match(None, score)
        threshold = _NAMED_MATCH if isinstance(identity, str) else _SESSION_MATCH
        if score >= threshold:
            return _Match(identity, score)
        if isinstance(identity, str) and score >= _NEW_VOICE:
            refs = self._named[identity]
            center = self._normalize(refs.sum(axis=0)) if len(refs) > 1 else None
            consensus = float(center @ vector) if center is not None else -1.0
            if score >= threshold - _MATCH_MARGIN and consensus >= threshold:
                return _Match(identity, score)
            room = self._room.get(identity)
            if (max(score, consensus) >= threshold - _MATCH_MARGIN
                    and room is not None and float(room @ vector) >= threshold):
                return _Match(identity, score, conversation_only=True)
        return _Match(None, score)

    def enroll(self, number: int, name: str, *, session: str | None = None) -> bool:
        """Bind a manual number or a confirmed in-session voice. Return whether saved."""
        name = " ".join(name.split())
        if not valid_speaker_name(name):
            raise ValueError(self._ui("请填写 1～40 个字符的称呼", "Use a name of 1–40 characters without reserved symbols."))
        with self._lock:
            if session is not None and session != self._session:
                raise ValueError(self._ui("声音编号已过期", "That voice number has expired."))
            voice = self._recent.get(number)
            if voice is None or (voice.samples < 2 and session is None):
                raise ValueError(self._ui("需要这个编号至少有两段清楚的发言，再绑定名字", "Wait for two clear samples from this voice before registering a name."))
            pending = [v.confirmed_name for n, v in self._recent.items() if v.confirmed_name and n != number]
            if any(item.casefold() == name.casefold() for item in (*self._named, *pending)):
                raise ValueError(self._ui("这个名字已有声纹，先删除旧绑定再重新登记", "That name is registered. Remove its existing profile before replacing it."))
            if len(self._named) + len(pending) >= 32:
                raise ValueError(self._ui("本地声纹已达 32 个，先删除一项再登记", "The 32-profile limit has been reached. Remove a profile to register another."))
            if session is not None and voice.confirmed_name:
                raise ValueError(self._ui("该声音已经确认过称呼", "This voice already has a confirmed name."))
            if voice.samples < 2:
                voice.confirmed_name = name
                return False
            self._register(number, name)
            return True

    def _register(self, number: int, name: str) -> None:
        self._save(self._named | {name: self._recent[number].vector[None, :]})
        del self._recent[number]
        self._examples.clear()

    def supplement(self, name: str) -> None:
        """Console-only. Add a confirmed recording condition without replacing the original."""
        with self._lock:
            key = next((k for k in self._named if k.casefold() == name.strip().casefold()), None)
            if key is None:
                raise ValueError(self._ui("这个称呼还没有声纹，请先登记", "Register this name first."))
            vector = self._pooled_examples()
            if vector is None:
                raise ValueError(self._ui("请让同一人连续说三句不同的清楚发言，每句说满一秒后再补录", "Ask the same person to say three distinct sentences in a row, each lasting at least one second."))
            refs = self._named[key]
            score = float((refs @ vector).max())
            if score < _NEW_VOICE:
                raise ValueError(self._ui("和原声纹差异过大，没有补录", "The samples differ too much from the original voice. Nothing was added."))
            for other, known in self._named.items():
                if other != key and (float((known @ vector).max()) >= score - _MATCH_MARGIN
                                     or any(float((known @ v).max()) >= _NAMED_MATCH for v in self._examples)):
                    raise ValueError(self._ui("与其他已登记的声音混淆，没有补录", "The samples also match another name. Nothing was added."))
            matches = [n for n, voice in self._recent.items() if float(voice.vector @ vector) >= _SESSION_MATCH]
            if len(matches) > 1 or any(self._recent[n].confirmed_name for n in matches):
                raise ValueError(self._ui("有其他待确认的声音，没有补录", "Another voice needs confirmation. Nothing was added."))
            self._save(self._named | {key: self._np.vstack((refs, vector))})
            for number in matches:
                del self._recent[number]
            self._examples.clear()

    def forget(self, name: str) -> None:
        with self._lock:
            for voice in self._recent.values():
                if voice.confirmed_name and voice.confirmed_name.casefold() == name.casefold():
                    voice.confirmed_name = ""
                    return
            updated = {key: value for key, value in self._named.items() if key.casefold() != name.casefold()}
            if len(updated) == len(self._named):
                raise ValueError(self._ui("这个称呼没有登记声纹", "No local voice profile for that name."))
            self._save(updated)
            self._room = {key: ref for key, ref in self._room.items() if key in updated}
            self._examples.clear()

    def _embed(self, audio: np.ndarray) -> np.ndarray | None:
        stream = self._extractor.create_stream()
        stream.accept_waveform(_SAMPLE_RATE, audio)
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            return None
        return self._normalize(self._extractor.compute(stream))

    def _normalize(self, value) -> np.ndarray | None:
        vector = self._np.asarray(value, dtype=self._np.float32)
        if vector.shape != (self._extractor.dim,):
            return None
        length = float(self._np.linalg.norm(vector))
        if not self._np.isfinite(length) or length <= 0:
            return None
        # Loading and saving an existing unit vector must not change it by a
        # rounding step each time another reference is added.
        return vector if abs(length - 1) <= self._np.finfo(vector.dtype).eps else vector / length

    def _load(self) -> dict[str, np.ndarray]:
        if not self._profiles.exists():
            return {}
        data = json.loads(self._profiles.read_text(encoding="utf-8"))
        if data.get("model") != self._model:
            raise ValueError(self._ui("声纹登记文件与当前模型不匹配", "The saved profiles use a different speaker model."))
        named = {}
        for name, primary in data["speakers"].items():
            values = [primary, *data.get("additional", {}).get(name, [])]
            refs = [self._normalize(v) for v in values]
            if any(v is None for v in refs):
                raise ValueError(self._ui(f"{name} 的声纹数据无效", f"Invalid voice profile for {name}."))
            named[name] = self._np.stack(refs)
        return named

    def _save(self, named: dict[str, np.ndarray]) -> None:
        self._profiles.parent.mkdir(parents=True, exist_ok=True)
        # Keep the original single-vector field readable by older installations.
        data = {"model": self._model, "speakers": {name: refs[0].tolist() for name, refs in named.items()}}
        additional = {name: refs[1:].tolist() for name, refs in named.items() if len(refs) > 1}
        if additional:
            data["additional"] = additional
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self._profiles.parent, delete=False) as handle:
            pending = Path(handle.name)
        try:
            pending.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            os.replace(pending, self._profiles)
        finally:
            pending.unlink(missing_ok=True)
        self._named = named
