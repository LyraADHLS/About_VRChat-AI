"""配置加载：config.toml -> 冻结的 dataclass，便于在代码里按字段名引用。"""

from __future__ import annotations

import dataclasses
import math
import os
import re
import tomllib
import warnings
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, TypeVar

from .contact import ContactTarget

T = TypeVar("T")

SECRET_FILE = "secret.toml"
_PARAM_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
ARM_AXIS_LABELS = ("抬臂", "屈肘", "手腕或前臂转动", "上臂前后", "上臂内外旋")
ARM_AXIS_KEYS = ("lift", "bend", "wrist", "reach", "twist")
FINGER_CHANNELS = ("left_fingers", "right_fingers")
GRIP_AXES = (("拇指与后三指弯曲", 0), ("食指弯曲", 0))
FINGER_AXES = tuple((label, -1) for label in ("拇指", "食指", "中指", "无名指", "小指", "拇指对掌", "四指张开"))
LEG_CHANNELS = ("left_leg", "right_leg")
LEG_AXES = (("大腿向前", -1), ("屈膝", 0), ("脚尖向上", -1), ("腿向外打开", 0))
LOWER_BODY_AXES = {
    **dict.fromkeys(LEG_CHANNELS, LEG_AXES),
    "waist": (("腰向右侧弯", -1),),
    "pelvis": (("骨盆向右", -1), ("骨盆向前", -1), ("骨盆降低", 0)),
}
BODY_PATH_AXES = {
    "left_shoulder": (("耸肩", -1),),
    "right_shoulder": (("耸肩", -1),),
    **dict.fromkeys(FINGER_CHANNELS, FINGER_AXES),
    **LOWER_BODY_AXES,
}
RETIRED_BODY_AXES = frozenset({"left_ear", "right_ear", "tail"})
BODY_AXIS_COUNTS = {
    **{channel: {len(axes)} for channel, axes in BODY_PATH_AXES.items()},
    **dict.fromkeys(LEG_CHANNELS, {3, 4}),
    **dict.fromkeys(FINGER_CHANNELS, {2, 7}),
}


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


def expand_path(value: str) -> Path:
    """展开 ~ 和环境变量，返回绝对路径。"""
    return Path(os.path.expandvars(os.path.expanduser(value)))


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
class Avatar:
    profile_file: str = ""
    profile_name: str = ""
    thinking_param: str = "Thinking"
    emotion_params: dict[str, str] = field(default_factory=dict)
    gesture_params: dict[str, str] = field(default_factory=dict)
    gesture_values: dict[str, int] = field(default_factory=dict)
    skeleton: dict[str, str] = field(default_factory=dict)
    body_sensors: dict[str, str] = field(default_factory=dict)
    foot_ground: dict[str, tuple[str, float]] = field(default_factory=dict)
    contact_targets: dict[str, ContactTarget] = field(default_factory=dict)
    capabilities: dict[str, bool] = field(
        default_factory=lambda: {"head": True}
    )
    head_horizontal_param: str = ""
    head_vertical_param: str = ""
    neck_horizontal_param: str = ""
    neck_vertical_param: str = ""
    torso_horizontal_param: str = ""
    torso_vertical_param: str = ""
    foot_lift_param: str = ""
    left_hand_pose_param: str = ""
    right_hand_pose_param: str = ""
    left_arm_pose_param: str = ""
    right_arm_pose_param: str = ""
    left_arm_axes: tuple[str, ...] = ()
    right_arm_axes: tuple[str, ...] = ()
    body_axes: dict[str, tuple[str, ...]] = field(default_factory=dict)
    arm_guidance: str = ""
    body_guidance: str = ""
    hand_pose_values: dict[str, int] = field(
        default_factory=lambda: {
            "relaxed": 0,
            "open": 1,
            "fist": 2,
            "point": 3,
            "pinch": 4,
            "wave": 5,
        }
    )
    arm_pose_values: dict[str, int] = field(
        default_factory=lambda: {
            "neutral": 0,
            "reach": 1,
            "raise": 2,
            "point": 3,
        }
    )
    default_hand_pose: str = "relaxed"
    default_arm_pose: str = "neutral"
    motion_tick_ms: float = 50
    motion_ramp_ms: int = 120
    look_horizontal_min_power: float = 0.0
    angular_y_scale: float = 1.0
    turn_deadzone: float = 0.0
    turn_max_dps: float = 0.0
    neck_rest_pitch: float = 0.0
    standing_hip_scale: float = 1.0
    support_per_drop: tuple[float, ...] = ()
    support_entry: tuple[float, ...] = ()
    support_bend: tuple[float, ...] = ()
    pelvis_drop_cm: tuple[tuple[float, float], ...] = ()
    arm_calibration: str = ""
    arm_bits: tuple[int, ...] = ()
    finger_calibration: str = ""
    finger_bits: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if type(self.motion_tick_ms) not in (int, float) or not math.isfinite(self.motion_tick_ms):
            raise ValueError("motion.tick_ms must be a finite interval in milliseconds")
        object.__setattr__(self, "motion_tick_ms", max(1000 / 120, self.motion_tick_ms))
        object.__setattr__(self, "left_arm_axes", tuple(self.left_arm_axes))
        object.__setattr__(self, "right_arm_axes", tuple(self.right_arm_axes))
        body_axes = {}
        for channel, params in self.body_axes.items():
            if channel in RETIRED_BODY_AXES:
                continue
            if (
                channel not in BODY_PATH_AXES
                or not isinstance(params, (tuple, list))
                or len(params) not in BODY_AXIS_COUNTS[channel]
                or any(not isinstance(name, str) or not name for name in params)
            ):
                raise ValueError(f"Invalid avatar body axis mapping for {channel!r}")
            body_axes[channel] = tuple(params)
        object.__setattr__(self, "body_axes", body_axes)
        finger_width = 2 if all(len(body_axes.get(key, ())) == 2 for key in FINGER_CHANNELS) else 7
        for key, width in (("arm_bits", 6), ("finger_bits", finger_width)):
            bits = getattr(self, key)
            if not isinstance(bits, (tuple, list)) or (bits and (
                len(bits) != width or any(type(n) is not int or not 2 <= n <= 8 for n in bits)
            )):
                raise ValueError(f"motion.{key} must be {width} integers from 2 to 8 or an empty array")
            object.__setattr__(self, key, tuple(bits))
        body_params = [name for group in body_axes.values() for name in group]
        names = [
            self.thinking_param,
            self.head_horizontal_param,
            self.head_vertical_param,
            self.neck_horizontal_param,
            self.neck_vertical_param,
            self.torso_horizontal_param,
            self.torso_vertical_param,
            self.foot_lift_param,
            self.left_hand_pose_param,
            self.right_hand_pose_param,
            self.left_arm_pose_param,
            self.right_arm_pose_param,
            *self.left_arm_axes,
            *self.right_arm_axes,
            *body_params,
            *self.emotion_params.values(),
            *self.gesture_params.values(),
        ]
        axes = self.left_arm_axes + self.right_arm_axes
        if not 0 <= self.look_horizontal_min_power <= 1:
            raise ValueError("look_horizontal_min_power must be between 0 and 1")
        if not 0 <= self.angular_y_scale <= 360:
            raise ValueError("angular_y_scale must be between 0 and 360")
        if not 0 <= self.turn_deadzone < 1 or not 0 <= self.turn_max_dps <= 1440:
            raise ValueError("turn_deadzone must be in [0, 1) and turn_max_dps in [0, 1440]")
        if not -1 < self.neck_rest_pitch < 1 or not 0 <= self.standing_hip_scale <= 1:
            raise ValueError("Invalid avatar neck_rest_pitch or standing_hip_scale")
        ratios = self.support_per_drop
        if (not isinstance(ratios, (list, tuple)) or len(ratios) not in (0, 4)
                or any(type(v) not in (float, int) or not -1 <= v <= 1 for v in ratios)
                or (ratios and ratios[2] <= 0)):
            raise ValueError("support_per_drop requires forward, thigh, knee (>0), ankle ratios in [-1, 1]")
        object.__setattr__(self, "support_per_drop", tuple(ratios))
        entry = self.support_entry
        if (not isinstance(entry, (list, tuple)) or len(entry) not in (0, 5)
                or any(type(v) not in (float, int) or not -1 <= v <= 1 for v in entry)
                or entry and (entry[0] <= 0 or entry[3] <= 0 or not ratios)):
            raise ValueError("support_entry needs support_per_drop and [drop, forward, thigh, knee, ankle]")
        object.__setattr__(self, "support_entry", tuple(entry))
        bend = self.support_bend
        if (not isinstance(bend, (list, tuple)) or len(bend) not in (0, 5)
                or any(type(v) not in (float, int) or not -1 <= v <= 1 for v in bend)
                or bend and (not entry or bend[0] <= entry[0] or bend[3] <= entry[3])):
            raise ValueError("support_bend needs a deeper drop and knee bend than support_entry")
        object.__setattr__(self, "support_bend", tuple(bend))
        if self.capabilities.get("planted_stance") and (
            not entry or not all(ch in body_axes for ch in ("pelvis", *LEG_CHANNELS))
        ):
            raise ValueError("planted_stance needs support_entry and pelvis, left_leg and right_leg axes")
        curve = self.pelvis_drop_cm
        if (not isinstance(curve, (list, tuple)) or
                any(not isinstance(row, (list, tuple)) or len(row) != 2 or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in row) for row in curve) or
                curve and (tuple(curve[0]) != (0, 0) or curve[-1][0] != 1 or
                           any(a >= b or y >= z for (a, y), (b, z) in zip(curve, curve[1:])))):
            raise ValueError("pelvis_drop_cm requires increasing [axis, cm] from [0, 0] to [1, max_cm]")
        object.__setattr__(self, "pelvis_drop_cm", tuple(map(tuple, curve)))
        if any(len(group) not in {0, 3, 4, 5} for group in (self.left_arm_axes, self.right_arm_axes)):
            raise ValueError("Arm axes require lift, bend and wrist, with optional reach and twist")
        if not all(axes) or len(set(axes)) != len(axes):
            raise ValueError("Arm axis parameters must be non-empty and distinct")
        neck = (self.neck_horizontal_param, self.neck_vertical_param)
        if any(neck) and (not all(neck) or any(names.count(name) != 1 for name in neck)):
            raise ValueError("Independent neck control requires two distinct avatar parameters")
        if any(names.count(name) != 1 for name in body_params):
            raise ValueError("Body axis parameters must be distinct from other writable parameters")
        if not all(self.body_sensors) or set(self.body_sensors).intersection(names):
            raise ValueError("Body sensor parameters must be separate from writable parameters")
        foot_ground = {}
        for side, entry in self.foot_ground.items():
            pair = (entry.get("parameter"), entry.get("rest")) if isinstance(entry, dict) else entry
            if (side not in LEG_CHANNELS or not isinstance(pair, (tuple, list)) or len(pair) != 2
                    or not isinstance(pair[0], str) or not pair[0]
                    or type(pair[1]) not in (int, float) or not 0 < pair[1] < 1):
                raise ValueError(f"Invalid foot ground calibration: {side!r}")
            foot_ground[side] = (pair[0], float(pair[1]))
        ground_parameters = [parameter for parameter, _ in foot_ground.values()]
        if (len(set(ground_parameters)) != len(ground_parameters)
                or set(ground_parameters).intersection(set(names) | self.body_sensors.keys())):
            raise ValueError("Invalid foot ground calibration")
        object.__setattr__(self, "foot_ground", foot_ground)
        if any(not isinstance(label, str) or not label.strip() for label in self.body_sensors.values()):
            raise ValueError("Body sensor labels must be non-empty strings")
        arm_axes = {"left": self.left_arm_axes, "right": self.right_arm_axes}
        for key, target in self.contact_targets.items():
            arm = arm_axes.get(target.side, ())
            if (key == "off" or key != key.lower() or not _PARAM_NAME_RE.fullmatch(key)
                    or target.sensor not in self.body_sensors or len(target.pose) != len(arm)
                    or not 0 <= target.axis < len(arm)
                    or any(not (0 if index < 2 else -1) <= value <= 1
                           for index, value in enumerate(target.pose))):
                raise ValueError(f"Invalid avatar contact target: {key!r}")
            if target.palm_axes and (
                len(target.palm_axes) != len(arm)
                or any(len(vector) != 3 or not all(math.isfinite(value) for value in vector)
                       for vector in target.palm_axes)
                or not any(math.hypot(*vector) >= 0.02 for vector in target.palm_axes)
            ):
                raise ValueError(f"Invalid avatar palm calibration: {key!r}")
        for name in (*names, *self.body_sensors, *ground_parameters):
            if name and not _PARAM_NAME_RE.fullmatch(str(name)):
                raise ValueError(
                    "Avatar parameter names must contain only "
                    "ASCII letters, digits, and underscores: "
                    f"{name!r}"
                )
        object.__setattr__(
            self,
            "skeleton",
            {
                str(key): str(value).strip()
                for key, value in self.skeleton.items()
                if str(value).strip()
            },
        )
        object.__setattr__(
            self,
            "capabilities",
            {
                str(key): bool(value)
                for key, value in self.capabilities.items()
            },
        )
        for key, values in (
            ("hand_pose_values", self.hand_pose_values),
            ("arm_pose_values", self.arm_pose_values),
        ):
            if not isinstance(values, dict) or any(
                not isinstance(value, int) for value in values.values()
            ):
                raise ValueError(
                    f"Avatar {key} must map names to integer values"
                )
            object.__setattr__(
                self,
                key,
                {str(name): int(value) for name, value in values.items()},
            )

    def body_layout(self, channel: str):
        if channel in FINGER_CHANNELS and len(self.body_axes.get(channel, ())) == 2:
            return GRIP_AXES
        return BODY_PATH_AXES[channel]

    @cached_property
    def finger_model(self):
        if not self.finger_calibration:
            return None
        try:
            from .finger_kinematics import FingerModel
            names = tuple(name for key in FINGER_CHANNELS for name in self.body_axes.get(key, ()))
            return FingerModel(self.finger_calibration, names, self.finger_bits)
        except (OSError, ImportError, ValueError, KeyError, TypeError) as exc:
            warnings.warn(f"Finger geometry unavailable ({self.finger_calibration}): {exc}")
            return None

    @cached_property
    def arm_model(self):
        if not self.arm_calibration:
            return None
        try:
            from .arm_kinematics import ArmModel
            parameters = (*self.left_arm_axes, *self.body_axes.get("left_shoulder", ()),
                          *self.right_arm_axes, *self.body_axes.get("right_shoulder", ()))
            return ArmModel(self.arm_calibration, parameters, self.arm_bits)
        except (OSError, ImportError, ValueError, KeyError, IndexError, TypeError) as exc:
            warnings.warn(f"Arm geometry unavailable ({self.arm_calibration}): {exc}")
            return None

    @property
    def has_finger_frame(self) -> bool:
        return self.arm_model is not None and self.finger_model is not None and self.finger_model.width == 7

    @property
    def has_neck_control(self) -> bool:
        return bool(self.neck_horizontal_param and self.neck_vertical_param)

    @property
    def has_foot_placement(self) -> bool:
        return bool(self.foot_lift_param and "pelvis" in self.body_axes
                    and all(len(self.body_axes.get(side, ())) == 4 for side in LEG_CHANNELS))

    @property
    def coordinated_pose_axes(self) -> dict[str, tuple[str, ...]]:
        axes = {}
        for side in ("left", "right"):
            arm = getattr(self, f"{side}_arm_axes")
            if arm:
                axes[f"{side}_arm"] = arm
        if self.has_neck_control:
            axes["neck"] = (self.neck_horizontal_param, self.neck_vertical_param)
        if self.capabilities.get("torso") and self.torso_horizontal_param and self.torso_vertical_param:
            axes["torso"] = (self.torso_horizontal_param, self.torso_vertical_param)
        axes.update(self.body_axes)
        return axes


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


def _load_avatar_profile(
    base: Avatar,
    config_path: Path,
) -> Avatar:
    raw_profile = base.profile_file.strip()
    if not raw_profile:
        return base

    profile_path = expand_path(raw_profile)
    if not profile_path.is_absolute():
        profile_path = config_path.parent / profile_path
    if not profile_path.is_file():
        raise ValueError(f"Avatar profile not found: {profile_path}")

    try:
        with profile_path.open("rb") as handle:
            profile = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(
            f"Unable to read Avatar profile {profile_path}: {exc}"
        ) from exc
    if not isinstance(profile, dict):
        raise ValueError(f"Avatar profile must be a TOML table: {profile_path}")

    parameters = profile.get("parameters", {})
    emotions = profile.get("emotions", {})
    gestures = profile.get("gestures", {})
    gesture_values = profile.get("gesture_values", {})
    hand_poses = profile.get("hand_poses", {})
    arm_poses = profile.get("arm_poses", {})
    defaults = profile.get("defaults", {})
    skeleton = profile.get("skeleton", {})
    capabilities = profile.get("capabilities", {})
    motion = profile.get("motion", {})
    arm_axes = profile.get("arm_axes", {})
    body_axes = profile.get("body_axes", base.body_axes)
    body_sensors = profile.get("body_sensors", {})
    foot_ground = profile.get("foot_ground", base.foot_ground)
    contact_targets = profile.get("contact_targets", base.contact_targets)
    for name, value in (
        ("parameters", parameters),
        ("emotions", emotions),
        ("gestures", gestures),
        ("gesture_values", gesture_values),
        ("hand_poses", hand_poses),
        ("arm_poses", arm_poses),
        ("defaults", defaults),
        ("skeleton", skeleton),
        ("capabilities", capabilities),
        ("motion", motion),
        ("arm_axes", arm_axes),
        ("body_axes", body_axes),
        ("body_sensors", body_sensors),
        ("foot_ground", foot_ground),
        ("contact_targets", contact_targets),
    ):
        if not isinstance(value, dict):
            raise ValueError(
                f"Avatar profile section [{name}] must be a table"
            )

    def text_value(data: dict[str, Any], key: str, fallback: str) -> str:
        value = data.get(key, fallback)
        if not isinstance(value, str):
            raise ValueError(
                f"Avatar profile {key} must be a string, got {value!r}"
            )
        return " ".join(value.strip().split())

    def read_arm_axes(side: str, fallback: tuple[str, ...]) -> tuple[str, ...]:
        if side not in arm_axes:
            return fallback
        values = arm_axes[side]
        if not isinstance(values, dict):
            raise ValueError(f"Avatar arm_axes.{side} must be a table")
        if "twist" in values and "reach" not in values:
            raise ValueError(f"Avatar arm_axes.{side}.twist requires a reach parameter")
        return tuple(text_value(values, key, "") for key in ARM_AXIS_KEYS[:3]) + tuple(
            text_value(values, key, "") for key in ARM_AXIS_KEYS[3:] if key in values
        )

    def read_contact_targets() -> dict[str, ContactTarget]:
        targets = {}
        axes = ARM_AXIS_KEYS
        for key, values in contact_targets.items():
            if isinstance(values, ContactTarget):
                targets[key] = values
                continue
            if not isinstance(values, dict):
                raise ValueError(f"Avatar contact_targets.{key} must be a table")
            pose = values.get("pose")
            axis = values.get("axis")
            palm_axes = values.get("palm_axes", [])
            if (axis not in axes or not isinstance(pose, list)
                    or not all(type(number) in (int, float) for number in pose)):
                raise ValueError(f"Avatar contact_targets.{key} requires a numeric pose and a valid axis")
            if not isinstance(palm_axes, list) or not all(
                isinstance(vector, list) and len(vector) == 3
                and all(type(value) in (int, float) for value in vector) for vector in palm_axes
            ):
                raise ValueError(f"Avatar contact_targets.{key}.palm_axes requires three numbers per axis")
            targets[key] = ContactTarget(text_value(values, "sensor", ""), text_value(values, "side", ""),
                                         tuple(map(float, pose)), axes.index(axis),
                                         tuple(tuple(map(float, vector)) for vector in palm_axes))
        return targets

    def string_map(
        data: dict[str, Any],
        fallback: dict[str, str],
    ) -> dict[str, str]:
        source = data or fallback
        result: dict[str, str] = {}
        for key, value in source.items():
            if not isinstance(value, str):
                raise ValueError(
                    f"Avatar profile parameter {key!r} must be a string"
                )
            result[str(key)] = " ".join(value.strip().split())
        return result

    def capability_map(
        data: dict[str, Any],
        fallback: dict[str, bool],
    ) -> dict[str, bool]:
        source = data or fallback
        result: dict[str, bool] = {}
        for key, value in source.items():
            if not isinstance(value, bool):
                raise ValueError(
                    f"Avatar capability {key!r} must be true or false"
                )
            result[str(key)] = value
        return result

    def integer_map(
        data: dict[str, Any],
        fallback: dict[str, int],
    ) -> dict[str, int]:
        source = data or fallback
        result: dict[str, int] = {}
        for key, value in source.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(
                    f"Avatar pose value {key!r} must be an integer"
                )
            result[str(key)] = value
        return result

    tick = motion.get("tick_ms", base.motion_tick_ms)
    ramp = motion.get("ramp_ms", base.motion_ramp_ms)
    try:
        tick_ms = float(tick) if isinstance(tick, str) else tick
        ramp_ms = max(10, int(ramp))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Avatar profile motion.tick_ms must be numeric and motion.ramp_ms must be an integer"
        ) from exc

    calibration = text_value(motion, "arm_calibration", base.arm_calibration)
    fingers = text_value(motion, "finger_calibration", base.finger_calibration)
    return dataclasses.replace(
        base,
        arm_calibration=str(profile_path.parent / expand_path(calibration)) if calibration else "",
        arm_bits=motion.get("arm_bits", base.arm_bits),
        finger_calibration=str(profile_path.parent / expand_path(fingers)) if fingers else "",
        finger_bits=motion.get("finger_bits", base.finger_bits),
        profile_name=text_value(profile, "name", profile_path.stem),
        thinking_param=text_value(
            parameters,
            "thinking",
            base.thinking_param,
        ),
        head_horizontal_param=text_value(
            parameters,
            "head_horizontal",
            base.head_horizontal_param,
        ),
        head_vertical_param=text_value(
            parameters,
            "head_vertical",
            base.head_vertical_param,
        ),
        neck_horizontal_param=text_value(parameters, "neck_horizontal", base.neck_horizontal_param),
        neck_vertical_param=text_value(parameters, "neck_vertical", base.neck_vertical_param),
        body_axes=body_axes,
        torso_horizontal_param=text_value(
            parameters,
            "torso_horizontal",
            base.torso_horizontal_param,
        ),
        torso_vertical_param=text_value(
            parameters,
            "torso_vertical",
            base.torso_vertical_param,
        ),
        foot_lift_param=text_value(parameters, "foot_lift", base.foot_lift_param),
        left_hand_pose_param=text_value(
            parameters,
            "left_hand_pose",
            base.left_hand_pose_param,
        ),
        right_hand_pose_param=text_value(
            parameters,
            "right_hand_pose",
            base.right_hand_pose_param,
        ),
        left_arm_pose_param=text_value(
            parameters,
            "left_arm_pose",
            base.left_arm_pose_param,
        ),
        right_arm_pose_param=text_value(
            parameters,
            "right_arm_pose",
            base.right_arm_pose_param,
        ),
        emotion_params=string_map(emotions, {} if "emotions" in profile else base.emotion_params),
        gesture_params=string_map(gestures, {} if "gestures" in profile else base.gesture_params),
        gesture_values=integer_map(gesture_values, base.gesture_values),
        left_arm_axes=read_arm_axes("left", base.left_arm_axes),
        right_arm_axes=read_arm_axes("right", base.right_arm_axes),
        arm_guidance=text_value(profile, "arm_guidance", base.arm_guidance),
        body_guidance=text_value(profile, "body_guidance", base.body_guidance),
        look_horizontal_min_power=float(
            motion.get("look_horizontal_min_power", base.look_horizontal_min_power)
        ),
        angular_y_scale=float(motion.get("angular_y_scale", base.angular_y_scale)),
        turn_deadzone=float(motion.get("turn_deadzone", base.turn_deadzone)),
        turn_max_dps=float(motion.get("turn_max_dps", base.turn_max_dps)),
        hand_pose_values=integer_map(
            hand_poses,
            base.hand_pose_values,
        ),
        arm_pose_values=integer_map(
            arm_poses,
            base.arm_pose_values,
        ),
        default_hand_pose=text_value(
            defaults,
            "hand_pose",
            base.default_hand_pose,
        ),
        default_arm_pose=text_value(
            defaults,
            "arm_pose",
            base.default_arm_pose,
        ),
        skeleton=string_map(skeleton, base.skeleton),
        body_sensors=string_map(body_sensors, {} if "body_sensors" in profile else base.body_sensors),
        contact_targets=read_contact_targets(),
        foot_ground=foot_ground,
        capabilities=capability_map(
            capabilities,
            base.capabilities,
        ),
        motion_tick_ms=tick_ms,
        motion_ramp_ms=ramp_ms,
        neck_rest_pitch=float(motion.get("neck_rest_pitch", base.neck_rest_pitch)),
        standing_hip_scale=float(motion.get("standing_hip_scale", base.standing_hip_scale)),
        support_per_drop=motion.get("support_per_drop", base.support_per_drop),
        support_entry=motion.get("support_entry", base.support_entry),
        support_bend=motion.get("support_bend", base.support_bend),
        pelvis_drop_cm=motion.get("pelvis_drop_cm", base.pelvis_drop_cm),
    )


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
    avatar = _load_avatar_profile(avatar, candidate)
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
