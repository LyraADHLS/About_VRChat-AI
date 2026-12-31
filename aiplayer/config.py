"""配置加载：config.toml -> 冻结的 dataclass，便于在代码里按字段名引用。"""

from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from .motion.profile import Avatar, load_avatar_profile
from .paths import expand_path

T = TypeVar("T")

SECRET_FILE = "secret.toml"


def _load_secret_value(
    names: tuple[str, ...],
    path: str | Path = SECRET_FILE,
    *,
    allow_nested_tts: bool = False,
) -> str | None:
    """按顺序从 secret.toml 读取一个密钥，不返回或记录密钥内容。"""
    target = Path(path)
    if not target.is_file():
        return None
    try:
        with target.open("rb") as handle:
            data = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    nested_tts = data.get("tts") if allow_nested_tts else None
    for name in names:
        value = data.get(name)
        if not value and isinstance(nested_tts, dict):
            value = nested_tts.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _load_secret(path: str | Path = SECRET_FILE) -> str | None:
    """读取 LLM 密钥。文件不存在或留空时返回 None。"""
    return _load_secret_value(("Your_key", "your_key", "api_key", "API_KEY"), path)


def _dc(cls: type[T], data: Any) -> T:
    """用 dict 里的已知字段构造 dataclass，多余的键忽略（方便加注释和扩展）。"""
    if not isinstance(data, dict):
        return cls()
    known = {f.name for f in dataclasses.fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


@dataclass(frozen=True)
class Identity:
    name: str = "AI"
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "aliases", tuple(self.aliases))


@dataclass(frozen=True)
class Osc:
    host: str = "127.0.0.1"
    send_port: int = 9000
    recv_port: int = 9001
    listen: bool = True


@dataclass(frozen=True)
class Attention:
    mode: str = "sense"
    idle_check_seconds: int = 90
    body_review_seconds: float = 6


@dataclass(frozen=True)
class Chatbox:
    max_chars: int = 144
    flush_min_chars: int = 12
    flush_min_interval_ms: int = 350
    display_ms: int = 5000


@dataclass(frozen=True)
class Language:
    display: str = "zh"
    speech: str = "ja"
    allow_runtime_switch: bool = True

    def ui(self, zh: str, en: str) -> str:
        """Select operator text without translating player input or protocol values."""
        return en if self.display.strip().lower() == "en" else zh


@dataclass(frozen=True)
class Perception:
    log_dir: str = "~/AppData/LocalLow/VRChat/VRChat"
    poll_ms: int = 40
    start_at_end: bool = True

    @property
    def log_path(self) -> Path:
        return expand_path(self.log_dir)


@dataclass(frozen=True)
class Vision:
    enabled: bool = True
    mode: str = "direct"  # direct: send pixels to DeepSeek; local: Qwen summary
    detail: str = "original"
    provider: str = "openai"
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen2.5vl:3b"
    api_key_env: str = "VISION_API_KEY"
    process_profile: str = "0"
    process_name: str = "VRChat.exe"
    ffmpeg: str = ""
    max_width: int = 1280
    timeout_s: float = 60.0
    cache_s: float = 10.0
    max_tokens: int = 450
    output_dir: str = "logs/vision"
    save_latest: bool = False
    keep_images: bool = False

    @property
    def output_path(self) -> Path:
        return expand_path(self.output_dir)

    def key_and_source(self) -> tuple[str | None, str | None]:
        env_name = self.api_key_env.strip()
        if env_name:
            value = os.environ.get(env_name)
            if value and value.strip():
                return value.strip(), f"环境变量 {env_name}"
        value = _load_secret_value(("vision_api_key", "VISION_API_KEY"))
        if value:
            return value, "secret.toml"
        return None, None


@dataclass(frozen=True)
class Stt:
    enabled: bool = True
    capture_mode: str = "process"
    device: str = ""
    process_profile: str = "0"
    process_name: str = "VRChat.exe"
    process_sample_rate: int = 16000
    process_helper: str = (
        "tools/ProcessAudioCapture/publish/process-audio-capture.exe"
    )
    model: str = (
        ".local/stt/sherpa-onnx-sense-voice-"
        "zh-en-ja-ko-yue-int8-2024-07-17/model.int8.onnx"
    )
    tokens: str = (
        ".local/stt/sherpa-onnx-sense-voice-"
        "zh-en-ja-ko-yue-int8-2024-07-17/tokens.txt"
    )
    language: str = ""
    simplify_chinese: bool = True
    use_itn: bool = True
    sample_rate: int = 48000
    channels: int = 2
    block_ms: int = 40
    pre_roll_ms: int = 500
    min_speech_ms: int = 300
    silence_ms: int = 1000
    max_utterance_s: float = 30.0
    vad_model: str = ".local/stt/silero_vad.onnx"
    vad_threshold: float = 0.018
    speaker_label: str = "环境音频"
    speaker_model: str = ""
    speaker_profiles: str = ".local/stt/speakers.json"
    speaker_auto_enroll: bool = False
    cpu_threads: int = 4
    keep_audio: bool = False

    @property
    def process_helper_path(self) -> Path:
        return expand_path(self.process_helper)

    @property
    def model_path(self) -> Path:
        return expand_path(self.model)

    @property
    def tokens_path(self) -> Path:
        return expand_path(self.tokens)

    @property
    def speaker_model_path(self) -> Path:
        return expand_path(self.speaker_model)

    @property
    def speaker_profiles_path(self) -> Path:
        return expand_path(self.speaker_profiles)


@dataclass(frozen=True)
class Llm:
    base_url: str = "https://api.deepseek.com/v1"
    api_key_env: str = "DEEPSEEK_API_KEY"
    model_main: str = "deepseek-flash"
    model_fast: str = "deepseek-flash"
    vision_model: str = "deepseek-flash"
    thinking: bool = False
    route_fast_under_chars: int = 14
    temperature: float = 0.9
    max_tokens: int = 384
    timeout_s: int = 25

    @property
    def api_key(self) -> str | None:
        value, _ = self.key_and_source()
        return value

    def key_and_source(self) -> tuple[str | None, str | None]:
        """返回 (密钥, 来源描述)。环境变量优先，其次读 secret.toml。"""
        env = os.environ.get(self.api_key_env)
        if env:
            return env, f"环境变量 {self.api_key_env}"
        value = _load_secret()
        if value:
            return value, "secret.toml"
        return None, None

    def choose_model(self, user_text: str) -> str:
        """分级路由：短输入走快模型。这是最省力的一条降延迟手段。"""
        if len(user_text) <= self.route_fast_under_chars:
            return self.model_fast
        return self.model_main


@dataclass(frozen=True)
class Latency:
    merge_window_ms: int = 600
    voice_merge_window_ms: int = 0
    max_merge_inputs: int = 6
    turn_deadline_ms: int = 2500
    latency_log: str = "logs/latency.jsonl"

    @property
    def latency_log_path(self) -> Path:
        return expand_path(self.latency_log)


@dataclass(frozen=True)
class MemoryConfig:
    enabled: bool = True
    allow_bai_edit: bool = True
    db_path: str = "memory/bai.sqlite3"
    settings_dir: str = "settings"
    recent_turns: int = 100
    recall_turns: int = 8
    recall_chars: int = 6000
    reflection_soft_turns: int = 90
    reflection_idle_s: float = 30.0
    reflection_chunk_turns: int = 40
    reflection_max_self_chars: int = 2400
    summary_chars: int = 4000
    summary_recall: int = 2
    summary_max_tokens: int = 1400
    startup_pack_chars: int = 8000
    core_facts_chars: int = 6000
    photo_speaker: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.photo_speaker, str):
            raise ValueError("memory.photo_speaker 应为本机已登记的声纹称呼")

    @property
    def db_file(self) -> Path:
        return expand_path(self.db_path)

    @property
    def settings_path(self) -> Path:
        return expand_path(self.settings_dir)


@dataclass(frozen=True)
class Tts:
    enabled: bool = False
    allow_runtime_voice_control: bool = True
    provider: str = "sapi"
    voice: str = ""
    model: str = ""
    base_url: str = ""
    ref_audio: str = ""
    ref_text: str = ""
    text_lang: str = "auto"
    prompt_lang: str = "ja"
    text_split_method: str = "cut5"
    batch_size: int = 1
    whole_turn: bool = False
    early_sentence: bool = False
    speed_factor: float = 1.0
    top_k: int = 5
    top_p: float = 1.0
    temperature: float = 1.0
    seed: int = 42
    repetition_penalty: float = 1.35
    api_key_env: str = ""
    rate: int = 0
    volume: int = 100
    playback: bool = True
    output_device: str = ""
    keep_audio: bool = False
    output_dir: str = "logs/tts"
    timeout_s: float = 45.0
    wait_timeout_s: float = 120.0

    @property
    def output_path(self) -> Path:
        return expand_path(self.output_dir)

    @property
    def ref_audio_path(self) -> Path:
        return expand_path(self.ref_audio)

    def key_and_source(self) -> tuple[str | None, str | None]:
        """返回云端 TTS 的 (密钥, 来源)，绝不回退到 LLM 密钥。"""
        provider = self.provider.strip().lower()
        if provider in {"openai-compatible", "openai_compatible"}:
            provider = "openai"
        defaults = {
            "openai": ("OPENAI_API_KEY",),
        }.get(provider, ())
        env_names = tuple(
            dict.fromkeys(
                name
                for name in (self.api_key_env.strip(), *defaults, "TTS_API_KEY")
                if name
            )
        )
        for name in env_names:
            value = os.environ.get(name)
            if value and value.strip():
                return value.strip(), f"环境变量 {name}"

        secret_names = tuple(
            f"{candidate}_api_key" for candidate in (provider,) if candidate
        ) + ("tts_api_key", "TTS_API_KEY")
        value = _load_secret_value(secret_names, allow_nested_tts=True)
        if value:
            return value, "secret.toml"
        return None, None


@dataclass(frozen=True)
class AudioMonitor:
    """Capture the player's process audio and play it on the physical headphones."""

    enabled: bool = False
    process_profile: str = "1"
    device: str = ""
    retry_s: float = 2.0
    buffer_ms: int = 60


@dataclass(frozen=True)
class Safety:
    allow_move: bool = False
    move_max_power: float = 0.6
    move_max_ms: int = 1500
    head_max_power: float = 0.8
    head_max_ms: int = 3000
    torso_max_power: float = 0.8
    torso_max_ms: int = 3000
    pose_max_ms: int = 3000
    rate_per_min: int = 20
    max_line_chars: int = 120
    banned_words: tuple[str, ...] = ()
    dry_run: bool = False


@dataclass(frozen=True)
class Config:
    identity: Identity
    osc: Osc
    attention: Attention
    chatbox: Chatbox
    language: Language
    perception: Perception
    vision: Vision
    stt: Stt
    llm: Llm
    latency: Latency
    memory: MemoryConfig
    tts: Tts
    audio_monitor: AudioMonitor
    avatar: Avatar
    safety: Safety
    source: Path | None = None


def load_config(path: str | Path | None = None, *, avatar_profile: str | None = None) -> Config:
    """显式路径优先，否则用完整的个人配置或仓库默认配置。"""
    local = Path("config.local.toml")
    candidate = Path(path) if path else (local if local.is_file() else Path("config.toml"))
    raw: dict[str, Any] = {}
    if candidate.is_file():
        with candidate.open("rb") as fh:
            raw = tomllib.load(fh)
    avatar = _dc(Avatar, raw.get("avatar", {}))
    if avatar_profile:
        avatar = dataclasses.replace(avatar, profile_file=avatar_profile)
    avatar = load_avatar_profile(avatar, candidate)
    return Config(
        identity=_dc(Identity, raw.get("identity", {})),
        osc=_dc(Osc, raw.get("osc", {})),
        attention=_dc(Attention, raw.get("attention", {})),
        chatbox=_dc(Chatbox, raw.get("chatbox", {})),
        language=_dc(Language, raw.get("language", {})),
        perception=_dc(Perception, raw.get("perception", {})),
        vision=_dc(Vision, raw.get("vision", {})),
        stt=_dc(Stt, raw.get("stt", {})),
        llm=_dc(Llm, raw.get("llm", {})),
        latency=_dc(Latency, raw.get("latency", {})),
        memory=_dc(MemoryConfig, raw.get("memory", {})),
        tts=_dc(Tts, raw.get("tts", {})),
        audio_monitor=_dc(AudioMonitor, raw.get("audio_monitor", {})),
        avatar=avatar,
        safety=_dc(Safety, raw.get("safety", {})),
        source=candidate if candidate.is_file() else None,
    )
