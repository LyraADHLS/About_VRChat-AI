# VRChat AI Player

**简体中文** · [English guide](README.en.md)

把可自定义的 AI 角色接入一个正在运行的 VRChat 客户端。角色可以用聊天气泡和语音交谈，从游戏音频、客户端日志和按需画面了解现场，并通过 OSC 控制 Avatar。

> **本软件免费提供。** 未经书面授权，禁止倒卖、收费下载或捆绑销售原版和修改版。技术服务可独立收费，视频和直播可获收益。[查看许可](#许可)

- **对话与听觉**支持终端文字输入、游戏音频转写，以及分别设置气泡和语音的语言。AI 可以根据现场决定接话或保持安静。
- **身体动作**支持桌面移动与朝向。接入 Avatar 的参数后，手臂、头颈、胸腰等部位可以分阶段执行、同时调整、保持姿势或平滑收回。
- **视觉与记忆**支持按需截取游戏窗口，以及在本地保存对话、检索旧经历和维护常驻事实。

**日常启动**　首次配置完成后，用 VCC 双开游戏，确认 AI 已开麦，再双击 `VRChat.bat`。如果两个游戏窗口已打开，直接双击即可。

[手动配置双开](#windows-双开快速开始) · [手动配置声音](#手动设置-voicemeeter-banana) · [手动接入 Avatar](#手动接入) · [让 AI 助手接入 Avatar](#使用-ai-助手接入-avatar)

<details>
<summary>让 AI 助手配置双开和对话（可选，展开复制）</summary>

```text
请阅读本目录的 README.md、config.toml 和 VRChat.bat，帮我配置 Windows 双开。
先确认是发布包还是源码，检查 Python、进程音频工具和语音服务，跳过已完成的步骤。
保留已有的个人配置，密钥由我自行填写。请勿读取或输出密钥。
核对 AI 使用 profile 0、玩家使用 profile 1，只有 AI 的合成语音送入 B1。
列出我还需要在 VCC、Windows、Voicemeeter 和游戏中手动设置的项目，以及验证方法。
```

</details>

## Windows 双开快速开始

准备一台 Windows x64 电脑、两个能分别登录的 VRChat 账号、64 位 Python（推荐 3.12 或 3.13，安装时加入 PATH）、Voicemeeter Banana 和一个支持流式聊天的模型服务。建议先在自己的私密房间里调试。AI 会使用游戏内语音、气泡和移动输入。

使用 [VRChat Creator Companion（VCC）](https://vcc.docs.vrchat.com/) 双开时，在 **Tools → [VRC Quick Launcher](https://vcc.docs.vrchat.com/tools/vrc-quick-launcher/)** 中找到 **Profiles**。`profile` 是 VRChat 的登录配置编号。本项目默认用 **0 登录 AI 账号，1 登录玩家账号**。缺哪一行就用 `Add profile` 补上，`Desc` 只用于备注。0 是默认配置，首次启动请核对实际登录的账号。

1. **解压**。从 [Releases](https://github.com/LyraADHLS/VRChat-AI-Player/releases) 选文件名以 `windows-x64-dual.zip` 结尾的附件，解压到可写的短路径，例如 `D:\VRC-AI`。里面已带独立的音频捕获程序。下载 Source code 或克隆源码的开发者需要先[构建音频程序](docs/process-audio.md#building-the-helper)。
2. **安装**。在解压后的项目目录打开 PowerShell，运行 `.\VRChat.bat --setup`。它创建 `.venv`、安装依赖、下载约 156 MiB 的 SenseVoice 模型并退出。此步不会启动游戏或改麦克风。
3. **填密钥、确认语音版本**。打开 `secret.toml`，把自己的密钥填入 `Your_key` 的引号里。默认使用 DeepSeek。看包内 `config.toml` 的 `[tts].provider`。若为 `gpt-sovits`，已配好参考音色，还需[手动准备合成服务](docs/gpt-sovits-local.md#首次使用音色版)。配套服务默认用 CPU，支持 CUDA 的用户可选用 [NVIDIA GPU 加速](docs/gpt-sovits-local.md#nvidia-gpu-加速)。若为 `sapi`，需要 Windows 中文音色，可用 `.\.venv\Scripts\python.exe -m aiplayer --list-tts-voices` 查看。
4. **分配声音**。两个游戏客户端的播放都选 `Voicemeeter AUX Input`，系统默认播放保持耳机。Voicemeeter 的 AUX 条关闭硬件输出和 B1，只有接收 AI 语音的 VAIO 条打开 B1。AI 麦克风选 `Voicemeeter Out B1`，玩家用实体麦克风。请确认 AI 客户端的麦克风已开启。详见[双开音频](#配置语音)。
5. **启动**。首次在 Quick Launcher 中分别点 `Launch`，先开 0 再开 1，登录并选好各自的麦克风。AI 端开启 OSC、Chatbox 和麦克风。两端进入同一房间后，双击 `VRChat.bat`。以后可勾选两行，点 `Launch all selected` 双开。

**英文模式**　同一个下载包里，双击 `VRChat-EN.bat` 接入游戏，或用 `AI-EN.bat` 在本机对话。英文入口只在本次启动切换终端、字幕和语音，保留个人配置。若之前下载的 Beta 2 里没有这两个文件，可[重新下载](https://github.com/LyraADHLS/VRChat-AI-Player/releases/tag/v0.1.0-beta.2)并解压到新目录。[英文指南](README.en.md)

<details>
<summary>其他启动方式（可选）</summary>

如果想用脚本同时启动两个客户端，先完成上述首次登录和麦克风选择，关闭两个客户端，再运行下方命令。将示例路径换成实际安装目录。脚本会临时写入 VRChat 共用的桌面麦克风选择，依次启动 AI 和玩家并核对日志，成功后保留玩家麦克风。使用 `--dual` 后无需再次双击脚本。

```powershell
.\VRChat.bat --dual "D:\SteamLibrary\steamapps\common\VRChat\launch.exe"
```

| 客户端 | 启动参数（手动双开时使用） | 在程序中的用途 |
| --- | --- | --- |
| AI | `--profile=0 --osc=9000:127.0.0.1:9001` | 收发动作和气泡，识别这个客户端听到的声音 |
| 玩家 | `--profile=1 --osc=9002:127.0.0.1:9003` | 把玩家听到的游戏声音转到耳机 |

</details>

**先用普通 Avatar 测试。** 输入一句话，检查 AI 端是否出气泡、玩家端是否听到回复。再用玩家麦克风说话，检查终端有无转写。桌面行走和转向可直接使用，独立关节动作需要[接入自己的 Avatar](#配置-avatar-动作)。发布包不含 Avatar 模型、账号或密钥。仅音色版附带参考录音和逐字稿。默认关闭视觉、声纹识别和原始语音片段留存。语音转写、游戏事件和记忆摘录可能发给配置的语言模型服务，运行记录和长期记忆会写入本机。

**个人配置**。需要更改时，复制 `config.toml` 为 `config.local.toml` 再编辑。启动时优先使用这份完整配置，两个文件不合并。显式传入 `--config 文件路径` 时以该文件为准。升级时保留个人配置、`secret.toml`、`.local`、`memory` 和自定义人设。退出双开后，单独玩游戏记得把 VRChat 输出改回默认设备。

在实际使用的配置文件中设置 `[identity].name`，重启 AI 后生效。角色自称和终端显示都用这个名字。`aliases` 用于识别其他称呼和过滤自己的消息，可以留空。性格和说话风格写在 `aiplayer/brain/persona.md`，无需在设定库里重复填名字。

<details>
<summary>从源码试运行与单客户端文字测试（使用双开发布包可跳过）</summary>

在 Windows 上准备 Python 3.11 或更高版本，进入仓库根目录。先运行本地演示，确认输入、回复和 OSC 流程能跑通。演示使用模拟模型和模拟 OSC，无需打开 VRChat 或填写密钥。

```powershell
python -m pip install psutil
python tests/smoke.py
```

要运行真实对话，准备支持流式聊天接口的模型服务。示例配置使用 DeepSeek。在 `[llm]` 中按服务商填写 `base_url`、`model_main` 和 `model_fast`。将密钥放在 `[llm].api_key_env` 指定的环境变量里，也可以复制 `secret.example.toml` 为 `secret.toml` 并填写 `Your_key`。

```powershell
if (-not (Test-Path -LiteralPath secret.toml)) { Copy-Item -LiteralPath secret.example.toml -Destination secret.toml }
```

### 先接通 VRChat 文字

1. 启动要交给 AI 控制的 VRChat 客户端，在游戏中开启 OSC 和 Chatbox。
2. 核对 `[osc]` 的主机和端口。初次使用单客户端时，将 `[audio_monitor].enabled` 设为 `false`。只测试文字和气泡时，也可以将 `[safety].allow_move` 设为 `false`。
3. 运行以下命令，在终端输入一句话。回复会显示在终端，并通过 OSC 送到游戏内的聊天气泡。

```powershell
python -m aiplayer --chat --no-stt --no-tts --no-vision
```

`--chat` 使用终端输入。想同时读取世界切换等客户端日志时，加上 `--game-events`。用 `--probe` 检查 `[perception].log_dir` 能否找到游戏日志。

```powershell
python -m aiplayer --probe --no-tts
```

</details>

## 配置语音

### 手动设置 Voicemeeter Banana

**B1 是给 AI 用的虚拟麦克风通道。** 输入列的 B1 按钮决定哪些声音送进去，右侧 B1 总推子决定音量。`0 dB` 表示保持原音量，`Mute` 才是静音。按本项目的接法，只有 VAIO 列点亮 B1，AUX 和实体麦克风列都关闭 B1。

`AI 语音 → Voicemeeter Input → VAIO 列的 B1 → Voicemeeter Out B1 → AI 游戏麦克风`

1. 从 [VB-Audio 官网](https://vb-audio.com/Voicemeeter/banana.htm) 下载 Banana，以管理员身份运行安装程序，装完重启电脑。打开 **Voicemeeter Banana**。已有混音配置的用户先用菜单保存一份备份。
2. 在 Windows「设置 → 系统 → 声音」中把默认输出设为实际耳机或扬声器，默认输入设为自己的实体麦克风。在 Banana 右上角 **Hardware Out → A1** 选择这副耳机或扬声器。这里是选设备，下表的 A1 按钮才决定各列声音是否送过去。
3. **导入预设或手动接线**。先在 Banana 的 `Menu → Save Settings` 备份当前设置，再用 `Menu → Load Settings` 选择包内的 [Voicemeeter-Banana-Dual.xml](presets/Voicemeeter-Banana-Dual.xml)。导入会调整 5 个输入列，并把 B1 调到 0 dB，关闭 3 个硬件输入列的所有发送。已有直播混音时建议跳过导入，按下表手动调整。导入后核对 A1 设备和下表的按钮，若未生效请手动设置。保持 VAIO、B1 未静音。AUX 静音指关闭这列的输出路由，Windows 里的游戏音量保持开启。预设不包含 Windows 和游戏设备选择，仍需完成第 4、5 步。

| Banana 输入列 | 送到哪里 | 按钮设置 |
| --- | --- | --- |
| Voicemeeter VAIO，接收 AI 合成语音 | AI 麦克风 | 只打开 B1，关闭 A1、A2、A3、B2 |
| Voicemeeter AUX，接收两个客户端的声音 | 由程序分别捕获 | 关闭 A1、A2、A3、B1、B2 |
| 其他输入列，包括实体麦克风 | 不送入 AI 麦克风 | 关闭 B1 |

4. 启动两个客户端。打开 Windows「音量合成器」，把 VRChat 的**输出**设为 `Voicemeeter AUX Input`。有两条 VRChat 就都设，只有一条就设这一条。系统默认输出继续用耳机。程序的 `[tts].output_device` 保持 `Voicemeeter Input`，这里没有 AUX。
5. 在游戏音频设置里确认**麦克风**。AI 端（profile 0）选 `Voicemeeter Out B1` 并开麦，玩家端（profile 1）选实体麦克风。两端进入同一个私密房间。手动双开时再运行 `VRChat.bat`，用 `--dual` 启动的用户无需再运行一次。
6. **检查接线**。在终端输入一句问候。AI 说话时 VAIO 和 B1 电平应一起跳动，玩家端应听到一次回答。若 AI 听到了自己，先查 AUX 的 B1 是否误开。若能看到气泡却听不见，先看 B1 电平和 AI 端开麦状态。若整个世界都没声音，检查控制台的 `[audio-monitor]` 是否接到了玩家进程，输出是否为真实耳机。

**我能听见，别人听不见怎么办？** 先确认自己听到的是玩家客户端收到的游戏语音。用上表接线时，VAIO 直通耳机的 A1 应关闭。让另一位玩家站到 AI 身边，核对 AI 客户端的麦克风电平、开麦图标和对方的语音设置。若终端出现 `[mic]` 提示，检查 AI 端是否静音。[查看游戏麦克风回读](docs/latency.md#游戏端的麦克风回读) · [分段排查](docs/process-audio.md#who-can-hear-the-ai)

### Steam 单开与 AI 双开怎么切换

使用本项目的 Voicemeeter 双开方案时，**只切换 VRChat 的播放设备**。启动游戏后，打开 Windows「设置 → 系统 → 声音 → 音量合成器 → 应用 → VRChat → 输出设备」。系统默认输出保持为耳机或扬声器。

| 使用场景 | VRChat 输出设备 | 游戏声音怎么听 |
| --- | --- | --- |
| Steam 单开，自己玩 | 选「默认」或直接选耳机、扬声器 | 游戏直接播放，无需启动 AI |
| 玩家和 AI 双开 | 两个 VRChat 客户端都用 `Voicemeeter AUX Input`。若只显示一个 VRChat 条目，设置这一项即可 | 保持 AUX 静音，启用 `[audio_monitor].enabled = true`，由程序把玩家客户端的声音转到耳机或扬声器 |

Windows 会记住 VRChat 的输出选择。双开结束后再从 Steam 单开，记得切回「默认」，否则声音可能仍送到静音的 AUX。下次双开时再切回 AUX。要恢复原有混音，在 Banana 的 `Menu → Load Settings` 中选回自己的备份。

双开时，玩家用实体麦克风，AI 用 `Voicemeeter Out B1`，TTS 输出到 `Voicemeeter Input`。这三项都不用切到 AUX。详见[双开音频接线与启动方式](docs/process-audio.md#routing)。

### 游戏音频输入

语音识别使用本地 SenseVoice。默认的 16 kHz 进程采集先用 [Silero VAD](https://github.com/snakers4/silero-vad/releases/tag/v6.3) 判断人声。`VRChat.bat --setup` 会安装这两个模型。旧版升级或单独修复语音识别时，运行一次下面的脚本，已安装的 SenseVoice 会直接复用。

```powershell
.\Setup_STT.bat
```

`[stt].capture_mode = "process"` 用进程捕获工具监听选中的 VRChat 客户端。只有一个符合条件的无 profile 客户端时可以自动选择它。运行多个客户端时，将 `[stt].process_profile` 设为 AI 客户端的启动编号。需要监听整个 Windows 播放设备时，使用 `speaker`，并用 `[stt].device` 选择设备。进程工具的构建和探针见[进程音频说明](docs/process-audio.md)。

启动日志出现 `Silero VAD · 16 kHz` 表示已启用。模型缺失、校验失败、使用其他采样率，或手动将 `[stt].vad_model` 设为 `""` 时，程序使用原来的音量检测。检测到人声后仍需单独匹配声纹。世界里的视频也可能被转写。

### 语音合成与输出

| 方式 | 配置方式 |
| --- | --- |
| Windows SAPI | 在 `[tts]` 设 `provider = "sapi"`，`voice` 留空使用系统音色，或用 `--list-tts-voices` 查看可用音色 |
| Edge TTS | 安装 `requirements-edge.txt`，设 `provider = "edge"` 并选择音色 |
| GPT-SoVITS | 启动自己的合成服务，填写 `base_url`、有权使用的参考音频、对应文本和语言。配套服务可[从 CPU 切换到 NVIDIA GPU](docs/gpt-sovits-local.md#nvidia-gpu-加速) |
| OpenAI 兼容 TTS | 配置实现 `/audio/speech` 的服务地址、模型、音色和专用 TTS 密钥 |

GPT-SoVITS 和 OpenAI 兼容语音服务使用 `aiohttp`。`AI.bat` 和 `VRChat.bat` 会检查该依赖，手动启动前可运行 `python -m pip install -r requirements-tts.txt`。

设置好 `[tts]` 后，用对应语音语言的文本先试听一句。`--local-tts` 将声音播放到 Windows 默认输出设备。

```powershell
python -m aiplayer --tts-test "你好，这是语音测试。" --local-tts
```

在游戏中让其他玩家听见 AI 时，把 `[tts].output_device` 指向虚拟音频线的播放端，再在 AI 客户端中将麦克风设为该音频线的录制端。气泡语言由 `[language].display` 设置，语音由 `[language].speech` 设置。

源码和系统语音包默认使用 Windows SAPI，带参考音色的包默认使用 GPT-SoVITS。`AI.bat` 用于本机对话。`VRChat.bat` 用于双开，依赖 Voicemeeter Banana。仅在启用本机 9880 端口的 GPT-SoVITS 配置时，两个脚本才会尝试自动启动配套服务。使用其他音频路由时可直接运行 `python -m aiplayer`。

## 配置 Avatar 动作

默认使用 [桌面配置](avatar_profiles/desktop.toml)。走路和转身走 VRChat 的通用输入，可以用普通 Avatar。独立控制头颈、胸腰、手臂、手指和腿时，链路是 **动作字段 → TOML 里的参数名 → OSC → Avatar 的 Animator → 骨骼**。例如 `waist` 可以映射到 `MyWaistSideBend`，Animator 根据这个值驱动脊柱侧弯。

### 手动接入

1. **先查模型已经开放哪些参数。** 启用 OSC，换上要控制的 Avatar，查看它的 OSC JSON 或 Unity 工程。确认参数可写、会驱动哪部分、正负方向和中立值。 [查找 OSC 参数的方法](docs/avatar-action-guide.md#查找当前-avatar-开放的参数)
2. **缺少控制时，在 Unity 里接一次。** 在对应的 Playable Layer 的 Animator 和 Avatar 的 Expression Parameters 里加入同名参数，接上 Blend Tree 或动画状态。先 Build & Test，再把验证过的版本上传。需要旁观者看到的动作轴应启用同步。 [手动制作腰部侧弯示例](docs/avatar-action-guide.md#手动在-unity-里接入腰部侧弯)
3. **填写本地配置。** 复制 [Avatar 示例](avatar_profiles/example.toml) 到 `.local/avatars/my_avatar.toml`，用实测的参数名替换示例名，删掉没接入的部位，按已实现的能力填写 `[capabilities]`。`.local/` 适合保存自己的配置。配置字段和值域见 [Avatar 配置字段](avatar_profiles/README.md)。
4. **保存选择并验证。** 在实际使用的配置文件中将 `[avatar].profile_file` 设为 `".local/avatars/my_avatar.toml"`，重启 AI，检查启动日志中的 Avatar 文件名。已有 `.local/vrchat-avatar-profile.txt` 时，双击启动会优先用里面的路径，两处选一种即可。先测试单个动作，再检查组合、收势和旁观效果。下方命令仅用于临时测试。

```powershell
python -m aiplayer --chat --game-events --avatar-profile .local/avatars/my_avatar.toml --no-stt --no-tts --no-vision
```

**同一个 Avatar 接好一次即可。** 平时开好游戏后双击 `VRChat.bat`，不用开 Unity。调整 AI、动作节奏或本机转向标定后，重启程序即可。改了 Unity 里的动画、参数或同步设置时，先在副本上测试，再更新原 Avatar。换模型时保留旧配置，另建文件核对新模型的参数和骨骼比例。

想按度数转身或让双手合十，见[相对转向和掌面定位](docs/avatar-action-guide.md#相对转向和掌面定位)。桌面转向使用游戏的转速回读。掌面定位需要用自己的模型做一次几何标定，普通对话和现有动作可以跳过这一步。

### 使用 AI 助手接入 Avatar

```text
请根据用户提供的 VRChat Avatar 配置，将该模型接入项目现有的动作层。
所需信息包括目标部位、当前模型 OSC JSON 中的 parameters 片段，以及可编辑的 Unity 工程路径（如有）。

1. 先读 docs/avatar-action-guide.md、avatar_profiles/README.md、avatar_profiles/example.toml 和 docs/avatar-actions.md。
2. 核对可以写入的参数名和类型。用 Animator、Blend Tree 或实测确认实际部位、值域、方向和中立值。遇到未知项目时把它标为待测。只有 output 的参数用于回读。
3. 已有控制时，把实测的参数名填进 .local/avatars/my_avatar.toml，只启用接好的部位。缺少控制且有 Unity 工程时，从一个部位开始，在 Animator 和 Expression Parameters 中接同名 Float，给出中立和方向姿势。保留原有动画层和菜单。没有源工程时，列出当前能接的动作和所缺的参数。
4. 核对日常启动使用的 Avatar 配置路径。给出一个能归位的单轴测试和一个组合动作，检查收手、后退和停步。分别核对 OSC 派发、模型实际动作和旁观视角。需要旁观者看到的参数检查 Synced，最后说明该沿用已有上传还是要更新 Avatar。
```

## 按需视觉与本地记忆

视觉使用 AI 客户端的窗口截图。AI 决定观察或你明确要求拍照时，程序抓取一帧。`[vision]` 可配置直传给支持图像的模型，或由本地视觉服务先生成描述。屏幕中的相对方向可以辅助观察，持续跟踪、深度判断和自主避障仍待开发。[视觉说明](docs/visual-perception.md)

```powershell
python -m pip install -r requirements-vision.txt
```

**照片记忆只在明确要求时保存。** 开启视觉和长期记忆，在本机终端输入「把这一幕记下来，这是我们第一次来湖边」。AI 会保存此刻的截图，另写一两句画面描述。以后问「还记得湖边那次吗？」就可以按备注、地点或画面细节回忆。输入 `/photo` 查看记录，`/photo ask 1 那天天气怎么样？` 指定照片回看，`/photo forget 1` 删除。

**重游时不必先说地名。** 下次回到湖边，试试「你看看这儿」。AI 在有相册权限的对话中查看现场时，会在本机对照已保存的普通照片。画面足够像，才会想起一条旧事。联想复用当前截图，不额外调用模型，也不会自动保存新照片。

**想在游戏里直接说这句话**，先[登记自己的声纹](docs/attention-and-reflection.md)，在个人配置 `[memory]` 下将 `photo_speaker` 填为已登记的称呼。默认留空，仅本机输入可以保存和调取普通照片。声纹可能误认。配描述和回看会使用配置的视觉服务，房间内的回复可能被其他玩家听到或看到。

**想让 AI 记住自己的外观**，可在终端用 `/photo self 左,上,右,下 外观说明` 只保存指定区域。坐标取自实际截图，绑定到当时的 Avatar ID。以后使用同一 Avatar 时，AI 能参考这张旧照。[选区、回看和隐私说明](docs/visual-perception.md#照片记忆)

**换房后怎样想起熟人和共同经历？** AI 会在空闲时整理适合在游戏里提起的往事，聊天时按话题回忆。只聊了几句就退出，下次启动游戏模式后也会等空闲再整理。房间内的语音和字幕可能被旁人听见或看见。完整历史、私人设定和记忆管理请用 `AI.bat`，详见[游戏和本机对话的记忆范围](docs/attention-and-reflection.md#游戏和本机对话的记忆范围)。

启用记忆后，游戏对话仍会写入本地 SQLite。模型服务可以收到本轮上下文，开启反思后还会收到待整理的历史。公开演示前检查 `settings/`、人设、声纹称呼和录音留存。[记忆范围、换房与反思](docs/attention-and-reflection.md#游戏和本机对话的记忆范围)

```powershell
python tools/memory_admin.py stats
python tools/memory_admin.py search "要查找的话题"
```

`stats` 中的 `pending_turns` 是待整理的对话轮数，`room_notes` 是游戏里可以回忆的概述数量。将 `[memory].reflection_soft_turns` 设为 `0` 可保留归档并关闭自动整理。

## 调试与开发

```powershell
python tools/osc_probe.py --filter parameters
python tools/log_probe.py --raw --seconds 30
python -m pytest -q
```

| 想查看 | 文档 |
| --- | --- |
| 修改代码从哪里开始 | [模块分工与代码入口](docs/continuous-presence.md#修改代码时从哪里看) |
| Avatar 参数怎么映射 | [Avatar 配置字段](avatar_profiles/README.md) |
| 动作如何与对话衔接 | [持续在场与行事循环](docs/continuous-presence.md) |
| 语音服务如何接入 | [GPT-SoVITS 接入](docs/gpt-sovits-local.md) |
| 延迟怎么测 | [延迟分析](docs/latency.md) |

## 许可

本版本采用自定义的 [VRC-AI 免费分发许可协议 1.0](LICENSE)。允许商用，软件本身只能免费分发，另有书面授权的除外。

- **免费分享**　可以学习、修改和二次开发。分享时保留版权声明、原项目地址和许可全文，修改版请标明已修改。
- **收费分发**　不得出售原版、修改版或整合包，也不得以付费入群、购买课程送软件、出售网盘提取码等方式变相收费。
- **服务与创作**　用户无需购买服务就能免费获得同一版本时，可以单独收取安装、配置或调试费。可以用本项目制作视频、直播并获得收益。

旧版本按随附许可使用。第三方软件、模型、参考录音及逐字稿遵循各自的许可。

## English quick start

[Read the full English guide](README.en.md) for setup, microphone routing, avatar controls and troubleshooting.

**[Download Beta 2](https://github.com/LyraADHLS/VRChat-AI-Player/releases/tag/v0.1.0-beta.2)** · One Windows ZIP includes both languages. Run `VRChat-EN.bat` for the game or `AI-EN.bat` for terminal chat in English. The shortcuts leave your settings unchanged.

1. **First setup.** On Windows x64, install 64-bit Python 3.12 or 3.13 and Voicemeeter Banana. Extract the Windows dual-client ZIP, run `.\VRChat-EN.bat --setup` in PowerShell and enter your model API key in `secret.toml`. For speech, make sure Windows has an English SAPI voice.
2. **Sign in.** Open VRChat Creator Companion (VCC) → Tools → VRC Quick Launcher. Use profile 0 for the AI and profile 1 for yourself. Enable OSC and Chatbox on the AI client.
3. **Audio.** Set both VRChat outputs to `Voicemeeter AUX Input`. In Banana, enable B1 only on VAIO and disable all AUX routes. Select `Voicemeeter Out B1` as the AI microphone and unmute it. Use your physical microphone on the player client.
4. **Daily use.** Launch both profiles, join the same instance and double-click `VRChat-EN.bat`. For solo play, switch VRChat output back to the Windows default device.

**[License](LICENSE)** · Commercial use, monetized videos and streams are allowed. You may modify and share copies free of charge. Keep the copyright notice, project URL and full license, and mark modified versions. Resale, paid downloads and paid bundles require prior written permission. You may charge separately for technical services if the same version is available free without the service. Third-party materials retain their own terms.
