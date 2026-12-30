# GPT-SoVITS 语音设置

## 首次使用音色版

带参考音色的 ZIP 已经在 `config.toml` 中指定录音和逐字稿。`VRChat.bat --setup` 负责安装客户端依赖和识别模型，合成服务需要另行准备。参考录音和逐字稿请按其自身的使用条件处理。

1. 已在本机运行兼容的 GPT-SoVITS v2 API 时，确认监听 `127.0.0.1:9880` 且服务能读取解压目录下的录音，直接跳到第 4 步。
2. 使用配套启动脚本时，从 [GPT-SoVITS 的 Windows 整合包列表](https://huggingface.co/lj1995/GPT-SoVITS-windows-package/tree/main) 选择 `GPT-SoVITS-v3lora-20250228.7z`。将它解压到项目内的 `.local\GPT-SoVITS\portable\`。确认下一层为 `GPT-SoVITS-v3lora-20250228`，里面能直接看到 `api_v2.py` 和 `runtime\python.exe`。
3. 首次双击 `GPTSoVITSAPI.bat`，等待服务就绪并保持窗口打开。若整合包缺少 `tts_infer_cpu_v2.yaml`，脚本会复制项目附带的 CPU 配置。已有同名文件会保留。后续启动双开脚本时会尝试自动启动服务。
4. 完成 `--setup` 后，在项目目录用下方命令测试日文合成。`--local-tts` 将这次试听送到 Windows 默认输出设备。若提示找不到录音，请检查 `[tts].ref_audio` 对应的文件。旧的 `config.local.toml` 会覆盖整个包内配置，建议在新目录试用。

```powershell
.\.venv\Scripts\python.exe -m aiplayer --tts-test "こんにちは。" --local-tts
```

配套脚本默认使用 CPU。已能正常试听的用户可以继续使用当前配置，也可以尝试 [NVIDIA GPU 加速](#nvidia-gpu-加速)。

只想先跑通双开时，可复制 `config.toml` 为 `config.local.toml`（已有个人配置则直接编辑）。将 `[language]` 下的 `speech` 改为 `"zh"`、`allow_runtime_switch` 改为 `false`，将 `[tts]` 下的 `provider` 改为 `"sapi"`、`voice` 改为 `""`，使用 Windows 中文音色。

## NVIDIA GPU 加速

以下步骤适用于上面的 Windows 整合包和 `GPTSoVITSAPI.bat`。切换设备只影响语音合成，原来的音色、参考录音、语音识别和音频路由都可以保留。使用独立部署的 API 时，请在运行该服务的环境中配置设备。

**1. 检查整合包能否使用 CUDA。** 在项目根目录打开 PowerShell，使用整合包自带的 Python 执行以下命令。

```powershell
$gsv = ".local\GPT-SoVITS\portable\GPT-SoVITS-v3lora-20250228"
& "$gsv\runtime\python.exe" -c "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

显示 NVIDIA 显卡名称后再继续。显示 `CUDA unavailable` 时保留 CPU 设置。即使电脑有独立显卡，也要以[整合包中的 PyTorch 检测结果](https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_available.html)为准。Intel 和 AMD 显卡请跳过这套 CUDA 步骤。

**2. 修改服务实际读取的配置。** 退出 AI 和正在运行的 GPT-SoVITS API，备份下面的文件，再用记事本打开它。

```text
.local\GPT-SoVITS\portable\GPT-SoVITS-v3lora-20250228\GPT_SoVITS\configs\tts_infer_cpu_v2.yaml
```

在 `custom:` 下只把 `device: cpu` 改为 `device: cuda`，保留原缩进、`is_half: false` 和所有模型路径。文件名保持不变。若找不到文件，先完成[首次使用的第 3 步](#首次使用音色版)。`tools` 里的同名文件只在首次缺少配置时复制。

**3. 重启并验证。** 双击 `GPTSoVITSAPI.bat`，确认启动输出的 `TTS Config` 中 `device` 为 `cuda`。等服务启动成功，再运行[第 4 步的试听命令](#首次使用音色版)。能听到完整语音后，日常仍可直接双击 `VRChat.bat`。若要比较速度，先各预热一次，再用相同的音色和语音稿对比[对话日志](latency.md)中的 `tts_synthesis_ms`。

**退回 CPU。** 如果遇到 CUDA 报错、显存不足或双开游戏明显卡顿，关闭合成服务，将 `custom:` 下的 `device` 改回 `cpu` 或恢复备份，然后重启服务。

## 手动制作音色

双击：

```text
GPTSoVITS.bat
```

浏览器打开 WebUI 后：

1. 进入 `1-GPT-SoVITS-TTS / 1C-inference`；
2. 上传 5～15 秒目标参考音频；
3. 填写参考音频的准确逐字文本；
4. 选择参考语言和生成语言；
5. 输入目标文本并生成试听。

零样本克隆不需要先训练。效果不够时，再使用 WebUI 的 0 和 1 系列工具
切分音频、识别文本并进行微调。

## API 方式

双击：

```text
GPTSoVITSAPI.bat
```

服务地址：

```text
http://127.0.0.1:9880
```

接口直接返回 WAV。模型保持常驻，不必每句话重新启动 Python。

CPU 版可在本机的 `.local/tts-cpu-threads.txt` 写入一个正整数，重启语音服务后生效。
这个值只用于该服务的 `OMP_NUM_THREADS`，已有环境变量优先。不同 CPU 的合适线程数可能不同，
可用同一句话对比预热后的 `tts_synthesis_ms`。删除该文件并重启服务即可恢复默认值。

## 当前 CPU 实测

使用一段英文参考音频做零样本跨语言测试：

| 测试 | 生成耗时 | 音频时长 |
| --- | ---: | ---: |
| 中文 3 句 | 5.29 秒 | 3.36 秒 |
| 中文短句“你好呀” | 2.19 秒 | 1.18 秒 |
| 日文短句 | 4.24 秒 | 2.64 秒 |

首次构建参考音色会产生额外延迟。模型常驻后可复用参考缓存。

上述结果仅供参考。实际合成时间取决于硬件、文本长度和推理配置。对延迟有更高要求时，可在兼容的 GPU 环境中测试同一套 GPT-SoVITS。

## 接入 aiplayer

基础包使用 Windows SAPI。要改用 GPT-SoVITS，先准备自己的参考音频和逐字稿。在 `config.local.toml` 的 `[language]` 中设置 `speech = "ja"`（以下示例使用日语），再修改已有的 `[tts]` 字段。

```toml
provider = "gpt-sovits"
base_url = "http://127.0.0.1:9880"
voice = "my_voice"
ref_audio = "voice_profiles/my_voice/reference.wav"
ref_text = "这里填与参考录音完全对应的日语原文"
text_lang = "ja"
prompt_lang = "ja"
text_split_method = "cut5"
batch_size = 4
whole_turn = true
early_sentence = false
```

`whole_turn = true` 会先收齐并校验语音稿，开始播放时一次发出整条字幕。只有语音稿送去合成。双语模式补写语音稿失败时保留字幕。

默认整段合成。开启 `early_sentence = true` 后，程序会尝试先播放一段完整的话，同时合成剩余内容。每轮最多两次请求。保存音频或仅生成文件时仍整段合成。

程序根据上一条首段音频的合成速度选择分句位置。比如，合成 1 秒语音花了 3 秒，下一条就会找首段字数至少是后段 3 倍的句末。合成恢复后会重新估算。首次使用和合成较快时，首段至少是后段的 2 倍。全文不足 20 个字符、后段不足 5 个字符或不含文字和数字、找不到合适句末时，整段合成。这样能减少句间等待，有时也会晚一点开口。

字数只能估算时间。若句间出现停顿，可在 `logs/playback.jsonl` 查看 `tail_wait_ms`，或将 `early_sentence` 改回 `false`。

整轮播放时，上一条还在播放、下一条直接回复已经写好，程序会利用这段时间合成下一条。上一条的尾句优先，下一条的声音和字幕一起等到上一条播完。单独一句话不会因此更早开口，朗读速度由 `speed_factor` 控制。

如果长字幕只听到开头，先看服务端的目标文本是否完整。分批推理的进度条只反映当前批次。可在[延迟记录](latency.md)中按同一个会话和回合，对照语音稿字符数、实际合成时长和设备提交时长。

服务端的 `text_split_method` 和 `batch_size` 独立控制每次请求内的分段和批量推理。如需单段推理，可将两项分别设为 `"cut0"` 和 `1`。

`VRChat.bat` 自动启动本机默认服务时，AI 和语音模型同时加载。若首句到来时端口还没就绪，程序在启动后的 45 秒内等待连接，仍受请求超时限制。收到服务响应后就停止重试，避免重复朗读。已经运行的服务和其他 TTS 提供方不受影响。

`AI.bat` 会先等待 API 就绪，再启动本地对话。手动启动时先安装 `requirements-tts.txt`，再运行下方命令。

```powershell
.\GPTSoVITSAPI.bat
```

然后启动对话，或先用
`python -m aiplayer --tts-test "こんにちは、AIです。"` 验证 TTS 本身。
本例使用中文显示、日语朗读。显示和朗读语言不同时，AI 在同一次回复中先生成语音稿，再生成显示稿。`--tts-test`
不经过模型改写，所以测试文本应直接使用目标语音语言。
`prompt_lang` 应与参考录音的实际语言一致。例如，使用日语参考录音时填写 `ja`，使用中文参考录音时填写 `zh`。

如果设置 `[language].allow_runtime_switch = true`，AI 可以自主选择语音语言，
并用 `<<speech=en>>`、`<<speech=ja>>` 或 `<<speech=zh>>` 表示决定。程序不会
根据玩家某句话强制切换。该语言随每条 TTS 队列项传入 GPT-SoVITS 的 `text_lang`，
不会改变参考音频的 `prompt_lang`。

第一控制行还可以写 `voice=off` 或 `voice=on`。前者立即停止当前语音并清空队列，
后续回合只显示文字；后者恢复语音。开关状态持续到本次运行结束，不影响文字、
动作、听觉和记忆。它与 `<<silence>>` 不同，后者表示整轮完全不回复。
角色迈步和指定角度的转身可以先执行，无需等待语音合成。随台词做的手势和字幕在开播时发出。
每段由 HTTP 返回完整 WAV，尚未启用音频流式传输。

## 注意

- 这是零样本试音，不是最终高质量训练模型。
- 参考音频有英文口音时，生成的中文和日文仍可能带口音。
- 要得到自然中文和日文，最好分别提供目标语言参考音频。
- 已接入主程序 TTS、VRChat 虚拟麦克风和进程级 STT；真实 VRChat/EAC 链路仍需验证。
