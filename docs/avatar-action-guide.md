# VRChat Avatar 动作接入指南

程序默认使用通用桌面配置。走路和改变朝向可以从通用 OSC 输入开始。想接入比 V、抬手、动肩、弯腰或独立转头，先找 Avatar 是否开放了相应参数，再决定要写配置还是需要修改 Unity 工程。 [VRChat OSC 输入](https://docs.vrchat.com/docs/osc-as-input-controller)

单独动眼睛可以先试通用眼动输入。桌面配置默认启用 `gaze = true`。让角色面对游戏里的镜子，再说「身体朝前，只用眼睛往右瞥一下」。观察镜中瞳孔相对眼角有没有移动，同时看第一人称画面有没有转向。运行其他眼动软件时，可以关闭本程序的 `gaze`。 [VRChat 官方眼动文档](https://docs.vrchat.com/docs/osc-eye-tracking)

独立头颈可以配置 `[parameters]` 下的 `neck_horizontal` 和 `neck_vertical`。两者都是 Float，范围为 `-1` 到 `1`，`0` 回中，正值分别朝右、朝上。Unity 动画层只作用于头颈。`neck=right:soft:900` 可以与举手同时执行，结束后平滑回到当前站姿。接入胸部和颈部时，自主站姿会让空闲的颈部抵消一部分转胸和前倾，倾听时更明显。明确指定颈部姿势会暂时接管。`head` 和 `view_path` 用来调游戏朝向，`gaze` 管眼球。

**听声偏头。** 接好颈部和胸部并开启自主站姿后，默认的 16 kHz 立体声进程捕获配合 Silero 人声检测，可以让角色在空闲时朝说话的一侧轻轻转头，胸部稍微跟随。每段人声只在开头判断一次。方向不明时保持原动作，指定动作优先。这个反应不会移动角色或转动游戏镜头。

躯干可用 `torso=lean_in:soft:1200` 做小幅前倾，或用 `left`、`right` 转动胸腰。肩和手指用 `[body_axes]` 逐组配置。举手时可以同时转头、耸肩或改变手型。单独释放某一组时，用对应动作名加 `=release`。例如 `right_fingers=release` 只放松右手手指。

每只手可接两条或七条轴。两轴分别控制四指合拢和食指弯曲。需要分开食指与中指、控制某根手指或让两指捏合时，参见[独立控制五指](#独立控制五指)。

## 查找当前 Avatar 开放的参数

在 Windows 上，启用 OSC 并换上已上传的 Avatar 后，可以在以下目录查找 VRChat 生成的 OSC JSON。用文件里的 `name` 辅助定位，以换装时收到的 `/avatar/change` ID 为准。测试临时构建时，可以直接用 Unity 的参数配置和 VRChat OSC Debug 核对。 [VRChat Avatar 参数说明](https://docs.vrchat.com/docs/osc-avatar-parameters)

```text
%USERPROFILE%\AppData\LocalLow\VRChat\VRChat\OSC\<用户目录>\Avatars\<Avatar ID>.json
```

查看 `parameters` 下的 `name`、`input.address` 和 `input.type`。例如，`/avatar/parameters/MyWaistSideBend` 的输入类型为 `Float`，说明客户端能接这个数值。它具体驱动哪部分、零值是什么姿势、正负方向如何，还要查 Animator 或试动作。只有 `output` 的参数用于回读。

如果同一个 Avatar 更新后仍读到旧清单，先确认游戏已经换上新版本，再备份该 Avatar 的 JSON。把旧文件移出 `Avatars` 目录后重新换上模型，让 VRChat 生成新的清单。之前自定义过的 OSC 地址可以按需迁回。 [OSC 配置文件](https://docs.vrchat.com/docs/osc-avatar-parameters)

## 手动在 Unity 里接入腰部侧弯

1. **找到实际使用的控制器。** 在 Unity 中选中 Avatar，查看 Avatar Descriptor 的 **Playable Layers**。复制已有的 **Gesture** 控制器或 SDK 的默认 Gesture 模板，把副本指定为该 Avatar 的 Gesture 控制器。在副本里添加一个躯干层和只覆盖躯干的 Avatar Mask，然后在 **Parameters** 新增 Float `MyWaistSideBend`，初始值为 `0`。 [VRChat Playable Layers](https://creators.vrchat.com/avatars/playable-layers/)
2. **用数值驱动侧弯。** 准备同一模型的左倾、中立、右倾三段 Humanoid 姿势 Clip，侧弯用脊柱的侧向肌肉曲线。在该层建一个由 `MyWaistSideBend` 驱动的 **1D Blend Tree**，三个 Clip 的阈值分别填 `-1`、`0`、`1`。要在零值恢复原有站姿，可以用一个空闲状态交还躯干控制。超过正或负的小阈值时进入 Blend Tree，接近零时过渡回空闲。预览时确认正值右倾、负值左倾。
3. **把同名参数加进 Expression Parameters。** 在 Avatar Descriptor 的 **Expressions** 中找到正在使用的参数资产，加入 Float `MyWaistSideBend`，默认值填 `0`。动作参数一般关闭 **Saved**，需要其他玩家看到时开启 **Synced**，并检查同步参数预算。 [Expression Parameters](https://creators.vrchat.com/avatars/expression-menu-and-controls/) · [参数类型和预算](https://creators.vrchat.com/avatars/animator-parameters/)
4. **测试后上传。** 先用 SDK 的 **Build & Test** 核对方向和归位。要在游戏里平时使用，就 **Build & Publish**。更新已上传条目时，确认 Pipeline Manager 使用该条目的 Blueprint ID。上传后换上新版本再测一次。 [VRChat Avatar 上传](https://creators.vrchat.com/avatars/creating-your-first-avatar/) · [Pipeline Manager](https://creators.vrchat.com/sdk/vrcpipelinemanager/)
5. **填入实际参数名。** 只接腰时可以复制 `avatar_profiles/desktop.toml` 到 `.local/avatars/my_avatar.toml`，在文件末尾追加下面这一段。程序会向 `/avatar/parameters/MyWaistSideBend` 发值。配置里填写裸参数名，使用 ASCII 字母、数字和下划线。

```toml
[body_axes]
waist = ["MyWaistSideBend"]
```

用 [README 的启动命令](../README.md#手动接入) 加载配置，再让角色试一次侧弯。下面是可供调试对照的控制行。执行器会渐变到目标，保持 700 毫秒，然后归位。

```text
<<silence pose_path=650:waist:0.35/hold:700>>
```

如需使用 AI 助手完成接入，请参考 [README 中的提示词](../README.md#使用-ai-助手接入-avatar)。只拥有已上传的 Avatar 时，给 AI 提供可写参数和实测动作即可。分享参数列表时，可以只提供 `parameters` 片段。

## 例子：接入连续右臂

以下三个名称是示例。先在 Unity 中确认同名 Float 可写，并分别让它们驱动抬臂、屈肘和手腕。这里约定零为休息姿势。如果现有 Animator 的零值含义不同，先修好映射或修改 Animator 再接入。

```toml
# .local/avatars/my_avatar.toml
name = "My Avatar"

[parameters]
thinking = ""

[capabilities]
head = true
torso = false
arms = true
fingers = false
face = false

[gestures]

[emotions]

[arm_axes.right]
lift = "MyRightLift"
bend = "MyRightBend"
wrist = "MyRightWrist"
# 可选的肩部前后轴
reach = "MyRightReach"
```

先建好 `.local/avatars/`，把上面的配置保存为 `my_avatar.toml`。在当前配置文件（如有 `config.local.toml`，就用它，否则用 `config.toml`）中，把已有的 `[avatar]` 下的 `profile_file` 改成 `".local/avatars/my_avatar.toml"`。重启后核对日志中的 Avatar 文件名。之后双击 `VRChat.bat` 会沿用这份配置。

如果只想给双击启动指定模型，也可在 `.local/vrchat-avatar-profile.txt` 里写一行 `.local/avatars/my_avatar.toml`。它优先于配置文件中的选择。显式传入 `--config` 或 `--avatar-profile` 时会跳过这个文本文件。

以站姿为零分别标定各轴。抬臂和屈肘为 0～1，腕角和肩部前后为 -1～1。腕轴改变手的朝向，肩部前后轴的正值向前。以下控制行先抬臂并略向前伸，再保持肩肘不动翻腕。无需肩部前后控制的模型可以省略 `reach` 和每段最后一个数。目标变化过快时，运行时会自动延长过渡，并在最后平滑归零。左臂可用 `[arm_axes.left]` 另接。

```text
<<silence right_arm=400:0.6:0.5:0:0.3/250:0.6:0.5:0.4:0.3>>
```

先分别验证抬臂、屈肘、翻腕和前后伸手，再组合这些轴。比如挥手可以保持抬臂，交替调整屈肘，把手在空中来回移动。每套 Avatar 的自然活动范围以实际骨骼姿势为准。

玩家明确要求挥手时，AI 自己选择是否做、用哪只手和怎样安排节奏。指定左右手或双手时会分别核对。启用手臂标定后，程序会估算抬手期间掌心的横向往返距离。已有摆动节奏但幅度太小时，只调整相应的屈肘值（日志标记 `sweep_adjusted`）。只有抬手、没有往返时，会使用原有的一次纠正机会（`sweep_incomplete`）。这些估算无法确认游戏画面。未标定的模型沿用原来的通道检查，已绑定的 `gesture=wave` 仍可用于未指定左右手的挥手。

想让角色感知动作结果，可以在 Avatar 上把 Contact Sender 放到手上，把只检测自身的 Proximity Receiver 放到要感知的区域，并将对应的本地 Float 参数经 OSC 发出。用 `[body_sensors]` 将参数名映射到区域描述，例如 `MyHandNearHip = "右手靠近右胯"`。程序只读取这些参数。开启 OSC 监听，并在游戏里验证手进入和离开区域时都有回读。 [VRChat Contacts](https://creators.vrchat.com/common-components/contacts/)

想做独立转头时还要核对发送链路。当前的 `head` 即使配置了自定义头部 Float，也会同时发 `/input/LookHorizontal` 和 `/input/LookVertical`。如果目标是身体朝前、只转颈部，给 AI 明确要求独立发送 Avatar 参数并验证相应桌面方向轴保持零。

## 相对转向和掌面定位

这些控制行供 AI 生成。玩家直接说“向左转 80 度”或“双手合十，保持两秒”即可。它们都能在关闭视觉的情况下使用。

### 桌面转身

使用 VRChat 的桌面输入，按正常流程启动 `VRChat.bat`，在 AI 客户端开启 OSC。`head=left:80deg` 或 `head=right:90deg` 控制整个角色相对当前朝向转身。`head=right:soft:600` 仍可用于大致转动。按角度控制需要本机游戏的 [AngularY 转速](https://creators.vrchat.com/avatars/animator-parameters/)和及时的 OSC 回读。`head_horizontal` 映射到独立 Avatar 参数时不提供这个模式。

默认按时间累计转速并提前收住输入。缺少初始读数时不启动，转速中断、方向相反或达到 `[safety].head_max_ms` 时停止。状态中会写下估算值和余差。正常停稳后，默认模式会参考这次的偏差调整下次松开输入的时机。场景或 Avatar 更换时清空这项校正。程序没有绝对朝向读数，慢速下大角度可能转不完。

桌面示例在 `[motion]` 中使用 `tick_ms = 16`。如果快到目标时转不动，先核对 `look_horizontal_min_power`，填能稳定转身的最小输入。`angular_y_scale` 默认按每单位 1 度/秒换算。若多次对着已知角度的地标测得稳定的比例偏差，用“旧系数 × 实际角度 ÷ 日志估计角度”校正。读数异常时设为 `0`，保留按时间转动。

如果转速读数随帧率波动，有条件实测时可以单独标定当前电脑。对准固定地标，用几档稳定输入分别测量每秒转过的角度。仅当转速随超出死区的输入近似线性增长时，在个人配置中填入 `turn_deadzone`（开始转动的输入阈值）和 `turn_max_dps`（满输入的度/秒）。程序按实际输入和每段持续时间估算角度，仍用 `AngularY` 检查是否转动、转向是否正确以及何时停稳。换机器或更改游戏灵敏度后请重新标定，或设 `turn_max_dps = 0` 恢复默认。开启延迟日志后，同目录的 `turns.jsonl` 记录每次角度控制的目标、估算值和停止原因。

### 一次性测量自己的双臂

可选。需要可编辑的 Humanoid、Chest、双侧肩臂、手和食指、中指、小指的近端骨骼，以及带手部蒙皮的网格。先确保同一个 Animator Controller 能单独驱动两边共 12 个 Float。每侧在 `[arm_axes.left]` 或 `[arm_axes.right]` 配好 `lift`、`bend`、`wrist`、`reach`、`twist`，在 `[body_axes]` 填单轴 `left_shoulder` 和 `right_shoulder`。始终使用 Animator 参数名。仅有三轴手臂或控制器结构不匹配时，保留原有关节控制即可。

1. 假设你的配置文件是 `.local/avatars/my_avatar.toml`。在项目根目录用装有 NumPy 和 SciPy 的 Python 运行下面命令。两项依赖已列在 `requirements-stt.txt`。

   ```powershell
   python tools/calibrate_arms.py .local/avatars/my_avatar.toml .local/avatars/arm-fit --prepare
   ```

2. 把 [MeasureArms.cs](../tools/MeasureArms.cs) 复制到 Unity 工程的 `Assets/Editor/`，在场景中选中带 Animator 的 Avatar 根对象。点击 `Tools → VRC AI → Measure arms`，依次选择上一步生成的 `arm-axes.txt` 和本工程里实际控制双臂的 `.controller`。工具在临时副本上采样，写出关节、手部和头部三个 CSV。只做测量时无需保存或重新上传 Avatar。
3. 回到同一个终端运行下面命令。工具会用每侧 350 个独立姿势检查误差。检查失败时先核对左右映射、控制器、驱动轴和手部网格，勿套用其他 Avatar 的文件。

   ```powershell
   python tools/calibrate_arms.py .local/avatars/my_avatar.toml .local/avatars/arm-fit
   ```

4. 在该 TOML 已有的 `[motion]` 表下增加 `arm_calibration = "arm-fit/arm-calibration.json"`，重启 AI。运行只需生成的 JSON。更换骨架、缩放、蒙皮、控制器或参数映射后重新测量。采样文件和标定数据放在本机，避免提交到公共仓库。

### 独立控制五指

**已有握合和食指两轴的 Avatar 可以直接跳到第 4 步。** 标定后，AI 能根据手形估算五个指尖的位置，并用手臂把指定指尖送向目标。拇指、中指、无名指和小指仍会一起动。要让它们分别弯曲或控制捏合间距，才需要在 Unity 接入七轴。仅修改 TOML 无法增加模型的活动范围。

1. 在 Gesture 控制器或实际负责双手的控制器里，每侧分别驱动拇指、食指、中指、无名指和小指的屈伸。第六轴让拇指向掌心对拢，第七轴让其余四指张开。所有轴都用 `-1～1`，`0` 放松，前五轴 `-1` 伸直、`1` 弯曲。建议用每指单独的混合树。拇指只受自身弯曲和对掌影响，其他各指只受自身弯曲和共同张开影响。检查原手势图层有没有覆盖这些骨骼。
2. 在 Expression Parameters 接好同名参数。检查同步开关和剩余空间。如需改变现有参数的精度，先核对菜单取值和所有使用它的动画。先在本机逐指试动，确认放松后原有追踪能恢复。修改了 Avatar 控制器，需要更新实际使用的 Avatar。
3. 在配置原有的 `[body_axes]` 下**替换**两行，填写自己的 Animator 参数名。两轴和七轴根据每行长度自动区分。直接控制关节到这里即可。

   ```toml
   left_fingers  = ["LThumb", "LIndex", "LMiddle", "LRing", "LLittle", "LOppose", "LSpread"]
   right_fingers = ["RThumb", "RIndex", "RMiddle", "RRing", "RLittle", "ROppose", "RSpread"]
   ```

4. 测量指尖需要五指末节骨骼和手部蒙皮。双手使用相同布局时，重跑双臂测量中的 `--prepare`，即可在 `arm-fit` 目录生成 `finger-axes.txt`。核对参数名，先左手后右手，每行一个。两轴共 4 行，每侧按握合、食指排列，取值为 0～1。七轴按上表排列，共 14 行。只测手指时也可手写此文件。
5. 把 [MeasureFingers.cs](../tools/MeasureFingers.cs) 复制到 `Assets/Editor/`，选中带 Animator 的 Avatar 根对象。点击 `Tools → VRC AI → Measure fingers`，选择 `finger-axes.txt` 和实际控制双手的 `.controller`。工具在临时副本上采样，另用 100 组手形检查误差。验证通过后，将 `finger_calibration = "arm-fit/finger-calibration.json"` 写进配置已有的 `[motion]` 并重启 AI。若要指定指尖相对身体的位置，还需完成双臂测量。

| 想做的事 | AI 控制行 |
| --- | --- |
| 握起其余四指，右手食指指向额头前方 4 厘米（两轴） | `<<silence palms=right:index:forehead:0:0:4:out:1500 right_fingers=650:0.85:0>>` |
| 左手伸出食指和中指并分开，保持一秒 | `<<silence left_fingers=580:0.57:-1:-1:1:1:0.71:1/hold:1000>>` |
| 右手拇指与食指捏合，其余三指伸直 | `<<silence right_fingers=580:pinch:index:0:-1/hold:1200>>` |
| 抬起双手，左手比剪刀手，右手捏合 | `<<silence palms=both:17:23:18:forward:1500 left_fingers=580:0.57:-1:-1:1:1:0.71:1 right_fingers=580:pinch:index:0:-1>>` |
| 用右手食指指向额头前方 4 厘米 | `<<silence palms=right:index:forehead:0:0:4:out:1500 right_fingers=650:0.57:-1:1:1:1:0.71:0>>` |

单独控制手指和使用 `pose_path` 时，恰好两个轴值都表示握合、食指，范围为 0～1。在七轴的 `pose_path` 里只想改拇指和食指时，第三项写 `keep`，如 `pose_path=600:right_fingers:0.4:-1:keep`。

`pinch` 仅适用于已标定的七轴手。依次写与拇指配合的手指、指腹间距（厘米）、其余三指的屈伸值。最后一项可省略，省略时沿用原值。可选 `index`、`middle`、`ring`、`little`。程序按本机标定寻找能达到目标的关节组合。指腹间距和指尖位置都是估算，零间距也无法证实真实碰触。

### 如何读懂手的位置

坐标原点默认在胸部，沿角色自身的右、上、前三个方向计量，单位为模型中的厘米。弯腰后，参考坐标也会一起转动。程序按当前 Avatar 的臂长和关节旋转范围计算手掌位置。加载手指标定后，还会按手形计算指尖位置。平时直接用自然语言提要求即可，下表展示 AI 内部使用的控制行。

| 想做的事 | AI 控制行 |
| --- | --- |
| 两掌相对合拢，保持两秒 | `<<silence palms=0:2000>>` |
| 胸前双手比心，让左右食指尖和左右拇指尖分别靠拢 | `<<silence palms=frame:index:2200>>` |
| 两掌隔开八厘米，保持一秒 | `<<silence palms=8:1000>>` |
| 右掌在胸部右侧 18、上方 8、前方 25 厘米，保持 1.8 秒 | `<<silence palms=right:18:8:25:1800>>` |
| 从当前右掌位置再抬高 5 厘米 | `<<silence palms=right:current:0:5:0:1800>>` |
| 两掌从各自当前位置向内靠 2 厘米 | `<<silence palms=both:current:-2:0:0:1500>>` |
| 双臂向上伸直，保持两秒 | `<<silence palms=both:up:2000>>` |
| 左臂向上，右掌放到右肩前上方 | `<<silence palms=left:up+right:shoulder:2:8:20:1500>>` |
| 左右手在胸前分别到达不同高度 | `<<silence palms=left:-18:8:25+right:16:24:22:1400>>` |
| 双肘向外，两手指尖在头顶前方 5 厘米处朝内、向下靠拢 | `<<silence palms=both:tips:crown:0:0:5:out:tipin-down:2000>>` |

左右手用 `left`、`right`，向左的坐标取负。用 `both` 指定绝对位置时两侧镜像，第一个坐标填向外的非负距离。用 `+` 分别指定两只手时，末尾只写一次保持时间。轨迹进入保持段后开始计时，接受 100～30000 毫秒，省略时默认 2000 毫秒。单手目标会给另一只手留出活动空间。避免同时指定同侧肩、臂或 `contact`。双手里任一位置目标不可达时，整组定位请求都会被拒绝。

`current` 只用于掌面。程序在收到指令时取一次起点，优先用近期关节回读，其次用控制器发出值。两者都缺失时会返回 `unknown_current_palm`。`both:current` 的第一项表示每只手向外移动多少，负数表示向内。收手后再发指令，起点就是收手后的位置。

想要双手比心，可以直接说“在胸前用双手比个心”。只说“比个心”时，AI 也可以选择单手手势。`frame` 需要双臂标定和每手七轴的独立手指标定。它会一起调整双肩、手臂和手指，优先让上方两指向内、向下弯，再检查按同步精度取整后两对指尖的间距。同一条指令里请留出这些关节。下方为拇指，上方可用 `index`、`middle`、`ring` 或 `little`，可达范围随模型变化。

动作后可以问“刚才比心了吗”。保持期间收到完整的肩、臂和手指参数时，程序会按标定估算两对指尖的间距和朝向。某只手的手指控制归零时，游戏可能已接管手形，程序会将指尖位置标为未知。实际接触、袖口遮挡和旁观者看到的轮廓仍需在游戏中确认。

合掌时直接用 `palms=0:2000`。如果双手都接入七轴并已标定，程序会根据指腹位置调整手腕和手指，给拇指留出空间。同一条指令里指定了手形时，优先保留指定的手形。掌距按两个掌面参考点估算，目标为零也可能留有缝隙。

定位指尖时，同侧手指可指定一个手形，默认随手臂保持和放松。手指另写 `/hold:毫秒` 时取两者中较长的保持时间。只写 `/hold` 会保留手形，直到放松或下个动作接替。多段手形会改变指尖位置，请分次定位。

- **伸直方向**可选 `up` 向上、`forward` 向前、`side` 向外。加载双臂标定后，启动窗口和 AI 都能看到这三个方向的预计偏角。左右臂分别取上臂、前臂偏角中较大的一个。例如向上为 `44°/44°` 时，双臂只能斜举。角度由标定计算，游戏里还会受到其他动画影响。
- **位置**默认指掌面。加 `tips` 默认用放松时的指尖。加载手指标定后，`tips` 以中指为准，也可改填 `thumb`、`index`、`middle`、`ring`、`little` 指定某个指尖。坐标前可用 `shoulder` 指同侧肩，也可用 `crown` 头顶、`forehead` 额头、`cheek` 同侧脸颊。头部位置取自测量时的中立姿势，独立转头、低头、头发和服装都会影响实际效果。
- **朝向**可在坐标后加 `out` 展肘或 `straight` 伸肘。接着可用 `in`、`down`、`up`、`forward` 描述掌心方向，或用 `tipin`、`tipdown`、`tipin-down` 描述指尖方向。指定已标定的指尖时，方向取自指腹中心到指尖的连线。朝向属于偏好，位置优先。

以前的标定文件仍能用于合掌、伸臂和掌面定位。缺少指尖或头部参考点时，重新测量即可补充。若测不到可靠的头部网格，仍可使用胸部、肩部坐标。

**手只能斜着举起来怎么办？** 在 Unity 里一起检查抬臂、肩部上提和伸肘的最大值。若滑杆推到头仍无法举直，需要调整该 Avatar 控制器里的动作范围，保留原有的放松姿势和小幅动作。改变控制器后，重新测量双臂，复核贴胸等已有接触目标，并更新游戏中实际使用的 Avatar。日常更改 AI 或 Python 代码无需重传。不同 Avatar 共用这一套控制语法，各自使用自己的标定。

身体状态会标明估算依据。控制器发出值描述本地指令，参数回读描述游戏传回的驱动值。两者都无法证明掌面已真实接触。动作结束后只保留停留期间的回读估计，缺失时报告未知。需要确认贴近身体时，用已标定的 `contact` 和接近传感器。

### 手臂刚放松，接下个动作时跳了一下

如果 OSC 数值是连续的，只有在收手后马上抬手才跳，先在 Unity 的 Animator 里看控制权交接。若 `Released` 一直播放静止片段，切回 `Controlled` 时，手臂可能还在往放松姿势走，新动作已经开始了。

使用这类控制器时，可以在副本上试用 [ArmHandoff.cs](../tools/ArmHandoff.cs)。普通 Avatar 和没有这个现象的控制器可以跳过。

1. 把脚本放入 Unity 工程的 `Assets/Editor/`。在 Project 窗口选中控制双臂的 `.controller`，点击 `Tools → VRC AI → Copy controller with smooth handoffs`，选择上面测量时生成的 `arm-axes.txt`。要处理手指，就选控制手指的文件和 `finger-axes.txt`。
2. 查看 Console 列出的图层。工具只处理能识别的交接结构，要求一维混合树各轴在零点指向同一个放松片段。副本让两个状态持续采样同一棵树，保留原有切换时间和追踪开关。找不到匹配层时不会保留副本。
3. 在 Avatar 副本的 Playable Layers 里，把对应槽位换成新生成的 `… Smooth.controller`。工具不会自动替换。用 SDK 的 Build & Test 试一次“收手后立即合掌”，再确认放松、走路和原有手势。若效果不合适，换回原控制器即可。要让已上传的模型生效，需要用测试通过的副本更新 Avatar。

### 起步或停步时小腿突然折起

如果 Avatar 在原地使用 Foot IK 锁脚，先检查 Base 控制器。旁观端看到的位移和收到的站姿参数可能错开。锁脚状态或它与行走的过渡一旦混入缺少脚部目标的步态片段，脚踝可能突然被拉到膝盖上方。只延长 Python 的等待时间无法保证两边同时停下。

普通 Avatar 无需改动。对于在第一层有一对相互切换的站立状态、仅其中一个开启 Foot IK 的控制器，可以在工程副本上试用 [StanceHandoff.cs](../tools/StanceHandoff.cs)。两边需要使用 `VelocityX` 和 `VelocityZ` 的 Freeform Directional 2D 混合树，中心有唯一的静止姿势。工具也支持把两棵这样的树放在一维本机与旁观切换树下。

1. 把脚本放入 `Assets/Editor/`，在 Project 窗口选中 Base 的 `.controller`。执行 `Tools → VRC AI → Copy controller for stationary foot IK`。
2. 在 Avatar 副本上将 Base 换成生成的 `… Stationary IK.controller`。切换时先在静止姿势上松脚，再进入步态。脚底固定时用 0.10 秒退出，已自由时用 0.05 秒，再用 0.15 秒混入第一步。移动输入本身不等待这段动画。每个客户端都依据自己的水平速度判断何时可以重新锁脚。停步时先回到同一个落脚姿势，若仍满足原有的即时锁脚条件，就直接恢复支撑。此工具不增加同步参数。
3. 用 SDK 依次检查走动、后退、急停、分腿、下蹲和连续收势。特别检查从蹲姿起步时膝盖有没有突然伸直，第一步脚底是否滑动，短按时是否能及时停下。若结果不合适，换回原控制器。确认后更新已上传模型，再从另一个客户端检查旁观效果。

### 原地下蹲时，旁观者看到脚先浮起

固定两个客户端的视角，让角色在同一位置做两次相同的蹲起。第一次让手臂自然放松，第二次在下蹲前轻微屈肘并保持头颈姿势。观察本机镜子和旁观画面里的鞋底、膝盖、头部谁先动。如果只有旁观端在放松时出问题，检查头和双手在 Animator 中的控制权。

在桌面模式下，头、左手、右手都由动画控制时，旁观端可以直接播放动画。放松手臂有可能使其中一只手提前交还追踪，改变整个人的同步方式。具体取决于控制器里的 `Animator Tracking Control`。[VRChat 追踪控制说明](https://creators.vrchat.com/avatars/state-behaviors/#animator-tracking-control)

以下调整只适合有下身动画、头和双手各自可以接管和释放的控制器。先做副本。用内置 Int 参数 `VRMode` 区分桌面（0）和 VR（1），只调整桌面分支。原有的 VR 追踪设置保持不变。[VRChat 内置参数](https://creators.vrchat.com/avatars/animator-parameters/)

1. 找到骨盆、双腿、抬脚和站距各自进入及退出动画的条件。沿用它们的阈值。单独抬膝时，骨盆下沉量可以为零。
2. 让头和两只手在下身动画期间可以自然放松，同时保持 `Animation`。这个状态沿用原来的姿势混合树，保留新手势和头部动作的入口。确认参数归零时姿势自然，不要给头或手常驻一个偏移量。
3. 等下身各轴都退出后再交回追踪。原地换姿势时沿用已有的收势过渡，避免经过零点就切换。开始走路时，已经放松的手臂可随步态恢复摆动，仍在保持的手势继续生效。
4. 检查最后一段交回追踪的过渡。如果新动作要等过渡结束才能开始，在桌面分支将 `Interruption Source` 设为 `Destination`，允许目标状态立即响应新动作。复测时让单腿抬膝接下蹲，再从蹲姿起步，最后停步并放松双手。

这些设置在 Avatar 控制器内生效。单靠修改本地程序无法替换已上传模型的控制器。先在副本上检查正常行走和放松，再使用同一上传版本做双开对照。

### 本机流畅，旁观者看到连续小跳动

先确认两边看到同一个已上传版本。SDK 的 **Build & Test 只对本机可见**，另一个客户端看不到这次的测试副本。[VRChat Avatar 测试说明](https://creators.vrchat.com/avatars/)

在两端同时录一次转身和短距离后退，找出各自开始动的第一帧。如果旁观端连名字牌都跟着整个人停住再跳走，先查两端帧率和位置同步。如果名字牌走得平稳，只有关节跳动，再查下面的动画参数。给所有动作统一加等待时间会拖慢本机响应。

本机通过 OSC 写入的 Float 可以比同步后的值更精细。远端按收到的样本插值，小幅转腰或抬手时仍可能出现停顿。先检查掉帧、表达式参数的同步开关、精度和动画控制权。修改自定义插值时长会同时影响本机和旁观者。[VRChat 参数精度和插值说明](https://creators.vrchat.com/avatars/animator-parameters/)

若本机已经流畅，且这些参数由 **Simple 1D** 混合树控制，可以单独试用 [ObserverMotion.cs](../tools/ObserverMotion.cs)。普通 Avatar 可跳过。

1. 把脚本放进 Unity 工程的 `Assets/Editor/`，先保存工程。每个控制器准备一份文本文件，每行一个动作参数原名。只选默认值为零、范围在 `-1` 到 `1` 之间的连续 Float。不要填 OSC 地址、开关、移动速度或追踪状态。
2. 在 Project 窗口选中对应的 `.controller`，点 `Tools → VRC AI → Copy controller for observers`，再选文本文件。工具生成 `… Observer.controller`。身体与手指分属两个控制器时，分别处理。需要交接修正时，先完成上一节，再用修正后的控制器生成副本。
3. 在 Avatar 副本的 Playable Layers 里替换对应槽位。新控制器根据 `IsLocal` 选择显示方式。本机沿用原姿势，旁观者看到的姿势会逐帧跟随收到的参数。状态切换与脚底固定仍按原条件触发。新增变量只在 Animator 内部用，无需写入 Expression Parameters 或 Python 配置。
4. 先检查本机行走、原始手势、表情和收势。再用私有上传版本对照另一客户端的缓慢转腰、停手后再次抬手、下蹲后单腿抬起。旁观动作会多约 0.1 秒跟随时间，并增加动画计算量。若体验变差，换回原控制器。已经上传的版本需要重新构建并更新才会改变。

**下蹲总在同一高度顿一下时**，检查下沉轴的混合树。同样的参数增量如果在不同区段对应不同的下降距离，可以用实测距离做旁观端平滑。普通线性轴仍然只填参数名。

例如，某个模型在轴值 `0`、`0.25`、`1` 时分别下降了 `0`、`2`、`22` 厘米。把文本文件中这一行写成 `MyPelvisDrop | 0:0 0.25:2 1:22`，参数名和数值换成你自己的。竖线两侧留空格。每对数字表示轴值和下降厘米数，与 [`pelvis_drop_cm`](../avatar_profiles/README.md) 使用同一组测量值。

只给从 0 到 1、至少有一个中间点且两列严格递增的轴填写距离。工具只对阈值完全匹配的混合树使用距离平滑。共用同一参数但阈值不同的动画仍按参数值平滑。没有匹配项时会提示检查，原控制器保留。已有旁观层的模型请从生成旁观层前的控制器副本开始。验证时要同时看原地下蹲和蹲起后立刻迈步。

## 游戏里按这个顺序验收

1. **先测单个参数。** 打开 VRChat 的 OSC Debug，在自己的客户端发送一个从资料确认过的值，观察地址、类型和实际动作，随后还原。监听回传可以运行 `python tools/osc_probe.py --filter parameters`。它默认绑定 9001。运行中的 AI 控制程序可能已占用该端口，可以先退出控制程序再测。 [OSC Debug](https://docs.vrchat.com/docs/osc-debugging)
2. **再测动作控制行。** 用对应 profile 启动，让角色做一次这个动作。日志里的 `dispatched` 证明程序提交了指令。参数回读可以验证收到的数值。用游戏画面验收骨骼是否动作、过渡和归位是否正确。
3. **最后用旁观视角验收。** 让另一位玩家观察动作和收势。如果两边画面有差异，检查上传版本、Expression Parameters 的同步设置和动作层的同步方式。 [VRChat Animator 参数](https://creators.vrchat.com/avatars/animator-parameters/)

确认上面的 `MyWaistSideBend` 是 Float 且默认值为零后，先退出控制程序，再从仓库根目录在 PowerShell 运行下面的单轴测试。地址和端口按自己的 OSC 配置填写。

```powershell
@'
import socket
import time
from aiplayer.osc import encode_message

target = ("127.0.0.1", 9000)
address = "/avatar/parameters/MyWaistSideBend"
with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
    try:
        sender.sendto(encode_message(address, 0.35), target)
        time.sleep(1)
    finally:
        sender.sendto(encode_message(address, 0.0), target)
'@ | python -
```
