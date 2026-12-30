# TTS 替代方案

源码和基础版默认使用 Windows SAPI。音色版使用 [GPT-SoVITS](gpt-sovits-local.md)。
实际启用的服务由 `config.toml` 中的 `[tts].provider` 决定。下表列出其他可选方案，其中部分需要自行接入。

## 推荐顺序

| 方案 | 成本 | 上手难度 | 中文自然度 | 主要取舍 |
| --- | --- | --- | --- | --- |
| Edge TTS | 免 API Key | 低 | 好 | 使用微软 Edge 朗读服务，不是长期 SLA；依赖第三方包 |
| Azure Speech | 有免费额度，超出后按量计费 | 中 | 很好 | 官方接口稳定，但需要账号、密钥和区域配置 |
| Piper | 本地免费 | 中 | 中等 | 轻量、离线、速度快；音色自然度通常不如神经云音色 |
| Kokoro | 本地免费 | 中 | 较好 | CPU 可跑，但要下载模型和推理依赖 |
| MeloTTS | 本地免费 | 中高 | 好 | 中文表现不错，但会安装较大的 PyTorch 依赖 |
| OpenAI 兼容接口 | 付费 | 低 | 好 | 项目已经支持，调用简单，但会产生持续费用 |

价格和免费额度会变化，应以各服务官方页面为准。不要为了“可能免费”一次申请
多个账号或批量生成试听。

## 1. Edge TTS：最适合先试声音

优点：

- 不需要 API Key；
- 中文普通话音色较多，试听和切换简单；
- 适合先确认 AI 的声音方向，不必先接受复杂控制台。

风险：

- 它调用 Edge 的在线朗读服务，不是带 SLA 的正式商业 TTS API；
- 服务或接口变化时可能失效，不适合作为唯一长期方案；
- 默认输出 MP3，项目通过 PyAV 将音频转换为 WAV；
- 使用前应核对项目许可证、服务条款和声音授权。

参考：

- <https://github.com/rany2/edge-tts>

## 2. Azure Speech：长期稳定性的优先候选

优点：

- 微软官方 Speech API；
- 中文神经音色成熟，可输出 PCM/WAV；
- REST 接口简单，现有 OpenAI 兼容 provider 的队列和 WAV 校验可以复用；
- 通常提供每月免费额度，适合低频陪伴场景。

代价：

- 需要创建 Azure 账号和语音资源，填写 key 与 region；
- 超出免费额度后按量计费；
- 云接口仍有网络延迟。

参考：

- <https://learn.microsoft.com/azure/ai-services/speech-service/text-to-speech>

## 3. 本地离线：没有按次费用

Piper 是最轻的优先试项，模型小、CPU 推理快，适合低配置机器；中文音色质量和
表现力需要先试听。

Kokoro 的英文表现通常更受认可，中文能力取决于具体模型版本和运行库，需要实际
测试后再决定。

MeloTTS 支持中文，通常需要安装 PyTorch 并下载模型。即使已安装 PyTorch，也应检查语音服务所需的其他依赖。

参考：

- <https://github.com/rhasspy/piper>
- <https://github.com/hexgrad/kokoro>
- <https://github.com/myshell-ai/MeloTTS>

## 关于 VRChat 虚拟麦克风

TTS 服务负责“生成声音”，VoiceMeeter Banana 负责把播放
声音送进 VRChat 的麦克风输入。更换 TTS 不会自动完成音频路由，也不应该把两件
事混在一起排查。

建议顺序：

1. 先用 SAPI 证明文本、队列、播放和虚拟麦克风链路都通；
2. 再接入一个低成本声音 provider；
3. 用同一段 5～10 秒中文测试音色、首音频延迟和持续播放稳定性；
4. 满意后才考虑音色克隆或声音设计。

## Edge TTS 配置

- 默认音色为 `zh-CN-XiaoxiaoNeural`；
- 使用 `requirements-edge.txt` 单独安装依赖；
- 生成的 MP3 在本地转为 24 kHz 单声道 WAV；
- 联网合成会将待朗读的文本发送给语音服务。

Edge TTS 保持可选依赖；缺少 `edge-tts` 或 PyAV 时会在启动阶段回退到 SAPI，
运行中服务失败则记录错误并保留文字对话。
