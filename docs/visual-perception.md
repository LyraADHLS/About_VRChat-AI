# Visual Perception

The runtime supports direct visual input, local image descriptions and
operator-selected photo memories.

## 照片记忆

开启 `[vision].enabled` 和 `[memory].enabled`，就能在本机终端用中文要求拍照。日常观察不会自动加入相册。

- **「把这一幕记下来，这是我们第一次来湖边。」** 收到文字或转写后，程序立即请求截取 AI 的游戏窗口，保存完整画面、时间、你的话和已知的世界名称。画面可能包含其他玩家和名牌。
- **「把刚才那张照片存起来。」** 使用上一次成功观察的截图。没有上一张、刚换世界或刚切换 Avatar 时，不会用新截图顶替。
- **「还记得湖边那次吗？」** AI 先按地点、备注和画面描述找相关记录。需要核对细节时才用 `recall_photo` 回看，线索相同的照片可再补充景物或日期。旧照不代表现场。

要使用语音，先[在本机登记声纹](attention-and-reflection.md)，将个人配置中 `[memory]` 下的 `photo_speaker` 设为已登记的称呼，重启 AI。只填写一个名字。留空时仅本机输入可用。游戏昵称、临时声音编号和游戏聊天都不能授权。终端显示 `（仅称呼）` 时，这句话也不能保存或调取私人照片。声纹与转写都有可能出错，建议用一句明确的指令。想核对截图范围或只存一部分时，请用下面的终端命令。

### 看见熟悉的场景

下次进房回到湖边，可以只说「你看看这儿」，不用提示湖边或上次发生的事。AI 本来就要看现场时，会把这张截图的明暗轮廓、颜色分布与相册里普通照片的特征做本机比对。只有本机输入或已授权声纹的对话可用。其他玩家发言、混合来源和无人交谈时的自主观察都不会触发私人照片联想。

有一张明显更像的照片时，终端会显示 `[photo] 当前画面与旧照 #编号 相似`。模型只收到一条简短的历史提示，可以选择要不要提起。联想不发送旧图，不新增截图、模型请求或相册记录。本次进房刚存过或已经联想过的照片不会重复提示。想追问仍可直接问，或用命令指定回看。

仅仅世界同名不会命中。已知世界名不符、画面缺少细节、两张旧照难以区分或比对超时，程序都会跳过。大幅转身、换角度或遮挡可能让 AI 错过熟悉的景物。外观照单独按 Avatar ID 查找。画面相似不能证明是同一地点或同一玩家。

### 在终端核对和管理

使用 `/photo save` 或 `/photo self` 前先让 AI 看一眼，确认本次截图成功。

| 本机输入示例 | 效果 |
| --- | --- |
| `/photo` | 在终端列出当前 Avatar、照片编号、拍摄时间、地点、备注和 AI 写的描述。 |
| `/photo save 秋天的湖边` | 保存上一次成功观察的整张截图，包含其中的人物和名牌。 |
| `/photo self 720,330,960,640 蓝色外套，短发` | 只保存所选区域，标记为拍摄时 AI 自己的外观。 |
| `/photo ask 1 那天我穿了什么？` | 用照片 1 回答问题。可换为实际编号，省略问题时描述照片。 |
| `/photo forget 1` | 删除指定照片及其备注和外观关联。已说过的话、旧备份和独立的调试截图仍可能存在。 |

### 选区和外观识别

坐标以捕获图片的左上角为原点，向右、向下为正，按左、上、右、下填写像素位置。示例值只演示格式。可临时启用 `[vision].save_latest`，打开 `logs/vision/latest.jpg` 核对尺寸和区域。使用镜子或角色预览时请先确认选中的是自己的形象。选区越界、当前 Avatar 未确认、切换世界或形象后尚未重新观察时，程序会拒绝保存外观照。

程序用 AI 客户端的 OSCQuery 确认当前 Avatar ID，再从本机 OSC 配置读取模型名。角色昵称和模型名可以不同。每个 ID 使用最近保存的外观照，同名的不同 ID 分开处理。当前形象的备注和描述可在房间对话中使用。AI 需要检查细节时，可用 `recall_avatar` 回看对应的照片。换装后旧照仍代表拍摄时的样子。普通照片不绑定 Avatar，也不用于识别玩家身份。

### 图片去向

程序先把照片和备注写入本机长期记忆数据库，再在后台让视觉模型写一两句描述。描述和原备注分开保存。若生成失败，图片和备注会保留，下次实际回看这张照片时再尝试。启动或列出相册不会批量发送图片。终端显示 `[photo] #编号 已配描述` 后可用 `/photo` 核对。

配描述或回看时，`direct` 把选定的图片发给配置的视觉模型，`local` 把图片送给配置的本地视觉服务，相关文字可能进入对话模型的上下文。外观照只用裁剪后的区域。回看不会抓取新画面，也不会覆盖最近的观察。单独启用的 `save_latest` 和 `keep_images` 可能在相册外保留完整调试截图。在游戏中回复仍走当前的字幕和语音通道，请先确认画面适合分享。

## Current critical limitation

A screenshot is not a world-space sensor. It can describe visible people,
screen-relative position, clothing, actions, and scene content, but it does not
provide reliable depth, camera pose, player transform, object coordinates, or
collision information. A visible person's screen position must not be treated
as a precise 3D target.

This means screenshot vision cannot by itself support exact gaze targeting,
approach, collision-aware navigation, or precise world interaction. See
`docs/known-issues.md` KI-002.

## Scope of visual attention

The goal is continuous social presence, not frequent perception or a general
object-detection system. Perception should be limited to the area in which the
AI can plausibly hear, notice, and act.

The following sources define the default scope of attention.

```text
AI itself + current conversation partner + nearby relevant activity
```

Everything outside that circle should not receive continuous visual-model
attention. A nearby event may bring it into attention temporarily.

## Rejected direction

- Do not send every rendered frame to a cloud VLM.
- Do not use continuous full-frame visual understanding as the default state.
- Do not build a large detector catalog merely to imitate screen understanding.
- Do not make perception more complicated than the interaction it enables.

Frame screenshots plus cloud calls are expensive, slow, and fragmented. They
also encourage reaction to isolated frames instead of persistent awareness.

## Working principles

1. Perception is attention-gated.
   Idle perception stays cheap. Active interaction, a direct address, a nearby
   sound, or a meaningful visual change can open a short perception window.

2. Keep state, not a stream of descriptions.
   Store the current world, nearby people, active speaker, recent changes, and
   interaction state. Do not repeatedly ask a model to describe unchanged
   frames.

3. Prefer events over constant polling.
   New person enters the attention circle, a person leaves, the active speaker
   moves, the scene changes materially, or the AI explicitly looks.

4. Separate cheap local vision from expensive semantic vision.
   Local processing may detect motion, faces, saliency, depth, regions of
   interest, or scene changes. A VLM should be called only when semantics are
   actually needed.

5. Send regions, not always full frames.
   Use the current attention target or region of interest, lower resolution
   when sufficient, and reuse an unchanged observation instead of taking a new
   screenshot.

6. Preserve continuity across utterances.
   Visual state belongs with the AI's persistent interaction state, like audio
   attention and emotional state. It must not reset after every STT sentence.

7. Gate cloud cost explicitly.
   The design should expose configurable limits for screenshot cadence, VLM
   calls, image resolution, and event cooldown. Limits must not replace the
   attention model; they are safety rails.

## Implemented direct pipeline

```text
the dialogue model decides to call the native look_scene tool
-> find VRChat.exe whose command line contains --profile=0
-> find that PID's largest visible top-level window
-> capture the window
-> attach the JPEG as an OpenAI-compatible image_url block
-> deepseek-flash observes the pixels in the same turn
-> the same model produces action, Japanese speech, and Chinese display text
```

In direct mode the dialogue model sees the pixels. The runtime keeps the most
recent live observation in memory so the operator can explicitly save it.

DeepSeek currently enables images only on `deepseek-flash`; `deepseek-v4-pro`
does not support Vision. Thinking mode is disabled for the real-time path so a
short output budget cannot be consumed entirely by internal reasoning.

[Capture](../aiplayer/perception/vision.py) runs separately from [local image matching and cropping](../aiplayer/perception/images.py). It uses Windows Graphics
Capture by HWND first, then FFmpeg `gdigrab`, then `PrintWindow` with
`PW_RENDERFULLCONTENT`. There is no desktop-crop fallback: if all
window-specific methods fail, the request fails rather than silently observing
another window.

Native OpenAI-compatible function calling is the preferred path. The model
returns a structured `look_scene` call, and the runtime captures the image
before continuing the same turn. The AI decides whether to look during ordinary
conversation. An explicit, authorized photo request can also capture a frame
as soon as its transcript arrives. Visual turns keep the previous dialogue context, and the new
image is explicitly marked as the strongest evidence for the current scene.
Older visual descriptions are historical and may not override it. If capture
fails, the dialogue model is told that vision is unavailable and must not claim
to have seen the scene.

Each capture has a `capture_id` and SHA-256. The separate debug options
`save_latest` and `keep_images` respectively overwrite `logs/vision/latest.jpg`
or keep individual captures. Both are off in the distributed configuration.

## Optional local fallback

Setting `[vision].mode = "local"` switches back to local `qwen2.5vl:3b`
through portable Ollama. It converts the image into structured text before
DeepSeek answers; this keeps a no-network option but is not the direct-image
path.

On the current Intel Arc 130T machine:

- model store: about 2.98GB; full runtime plus model: about 5.1GB on disk;
- loaded `llama-server` working set: about 4.6GB, observed peak about 5.3GB;
- one tested image with roughly 2k prompt tokens took about 22 seconds,
  including image encoding.

`Vision.bat` is now optional. It enables the integrated GPU, Vulkan, one loaded
model, one parallel slot, an 8192-token context, and local-only operation.

Use `Setup_Vision.bat` once to install the portable runtime and model, then:

```powershell
python -m aiplayer --vision-test path\to\scene.jpg --vision-backend local
python -m aiplayer --vision-test --vision-pid 1234 --vision-backend local
```

The second command captures an arbitrary visible window and does not require
VRChat.

## Verified

- Qwen2.5-VL was called through the OpenAI-compatible image message format.
- A VRChat-style menu fixture returned a structured observation.
- A character screenshot returned position, clothing, and standing action.
- DeepSeek `deepseek-flash` directly received the same character image and
  identified the beige outer layer and deep-blue collar, ribbon, and skirt.
  It mislabeled the light inner shirt as deep blue, so clothing-layer
  segmentation remains imperfect even though the model did receive the pixels.
- An occluded Edge window was captured correctly with `PrintWindow`.
- Windows Graphics Capture captured an Edge HWND directly without a desktop
  fallback.
- A public image request completed in about 2.59 seconds after limiting image
  width to 1280 pixels and shortening visual-turn text history.
- Visual failure injects an explicit "cannot see" guard into the dialogue.
- A cached observation is reused without a second screenshot or model call.

## Not decided

- The exact boundary and update rules of the attention circle.
- Whether it is centered on the avatar, gaze, active speaker, or a combination.
- Which model handles persistent presence, faces, motion, depth, and scene changes.
- The exact screenshot cadence and per-hour VLM budget.
- How visual attention should be triggered by VRChat/OSC events.
- How visual state should affect Avatar gaze, gestures, and idle behavior.
- How visual person IDs will be linked to voice diarization in multi-person rooms.

## Research boundary

No reliable public implementation detail from Nerou/Neuro-sama has been
recorded here. Treat claims about that system as unverified until a primary
source or reproducible public implementation is reviewed. Do not base this
project's architecture on speculation.

## Next order

1. Verify capture against the real `VRChat.exe --profile=0` window.
2. Validate recognition with real players, gestures, and partial occlusion.
3. Add persistent person tracking and speaker diarization without guessing
   identities.
4. Add event-driven observations after the on-demand path is stable.

Avatar motion design remains separate from visual perception.
