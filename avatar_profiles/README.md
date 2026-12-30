# Avatar Profile

想手动接入、让 AI 帮你读 OSC 清单或排查动画，见 [Avatar 动作接入指南](../docs/avatar-action-guide.md)。

## 连续手臂控制

在可编辑的 Avatar 中，把 Float 表情参数接到对应的 Animator 控制轴。抬臂、屈肘和手腕或前臂旋转为必填，可选上臂前后和上臂内外旋。参数默认值为零。需要让其他玩家看到动作时，在 Avatar 中配置参数同步。

```toml
[arm_axes.right]
lift = "MyRightArmLift"
bend = "MyRightElbowBend"
wrist = "MyRightWristTurn"
reach = "MyRightArmReach"  # 可选，正值向前，负值向后
twist = "MyRightArmTwist"  # 可选，需要同时配置 reach
```

左臂可独立配置在 `[arm_axes.left]`。每个控制轴使用不同的参数名。启用连续参数的手臂使用连续控制通道。

AI 可输出 `<<silence right_arm=400:0.6:0.5:0:0.3/250:0.6:0.5:0.4:0.3>>`。每段依次给出过渡时间（毫秒）、抬臂量、屈肘量、手腕或前臂旋转，以及已接入的上臂前后和内外旋。抬臂和屈肘为 0～1，其余轴为 -1～1。省略末尾的可选轴时使用零。可提交一到四段，每段请求 100～2000 毫秒。控制器会按变化幅度限速，并在末段后平滑归零。

新指令从当前输出姿势接管对应手臂，另一只手臂可以继续执行。连续段可跨过对话回合。AI 可用 `right_arm=release` 提前放下，或用站定同时释放两侧。方向和手臂输出都结束后，AI 可以根据动作反馈决定下一步。状态记录的是控制器发送的目标值，Avatar 上的实际骨骼姿势由 Animator 决定。

轨迹末尾写 `/hold` 时，达到目标后保留姿势，直到 AI 调整、释放或切换场景。限时保持用 `/hold:毫秒`。要只调整一个轴，可用 `keep` 保留其他轴，例如 `right_arm=350:keep:keep:0.35:keep/hold` 只翻腕并保留新姿势。

可以在 profile 顶层填 `arm_guidance`，为 AI 提供当前 Avatar 的标定说明，例如用实际观察过的参数解释手要如何伸到胸前。先在自己的 Avatar 上确认对应的骨骼走向。

## 可选的手臂几何标定

想让 AI 合掌、调整两掌间距，或把一只手移到胸前某个坐标，先按照[一次性测量自己的双臂](../docs/avatar-action-guide.md#一次性测量自己的双臂)生成本机标定文件。每侧需要五个手臂轴和一个肩部轴。在已有的 `[motion]` 中用 `arm_calibration` 指向这个文件，路径相对于当前 profile。单独控制关节时可以跳过这一步。

标定能根据参数估算掌面朝向、掌距、指尖和肘部位置。AI 可以指定伸臂方向、相对头顶或肩部的位置，也能给左右手分别指定目标。参见[位置与方向示例](../docs/avatar-action-guide.md#如何读懂手的位置)。各个 Avatar 共用控制语法，骨长、关节范围和头部参考点需要分别测量。确认是否贴近身体仍需下面的接近读数。

两轴手和七轴手都可以按[手指测量步骤](../docs/avatar-action-guide.md#独立控制五指)生成 `[motion].finger_calibration`。配合双臂标定，可以指定某个指尖相对胸部或头部的位置。两轴手只控制握合与食指，其余手指联动。要分别弯曲每根手指或按距离捏合，需要接入每手七个 Float。

如果两侧使用相同的网络精度，可选填 `[motion].arm_bits` 和 `finger_bits`，每个数填该轴在当前 Avatar 上实际使用的同步位数（2～8）。手臂按 `lift, bend, wrist, reach, twist, shoulder` 排列，前两项为非负值，其他项有正负。两轴手填握合、食指两项，均为非负值。七轴手按五指屈伸、拇指对掌、四指张开排列，七项均有正负。程序据此选择其他客户端也能表示的定位终点。此设置不会修改 Unity 同步配置。没有确认位数时留空。

## 可选的手部接触反馈

在 Avatar 中给手掌或手腕放置 Contact Sender，在身体目标位置放置产生 Float 接近读数的 Contact Receiver。把 Receiver 的输出名称配置为可由本机 OSC 读回。先标定手接近该位置时的手臂姿势，再配置一个允许微调的轴。

```toml
[body_sensors]
MyHandNearHip = "右手靠近右胯"

[contact_targets.right_hip]
sensor = "MyHandNearHip"
side = "right"
pose = [0.0, 0.0, 0.0, 0.0]  # lift, bend, wrist, reach，按本头像标定
axis = "lift"                 # 任一已启用的手臂轴
```

`contact=right_hip` 持续保持单手靠近目标，`contact=off` 放开。已分别配置左右手目标时，可以用 `contact=left_target+right_target:5000` 同时靠近，并从两只手均进入目标范围时起保持五秒。`pose` 项数应与对应手臂的参数数量一致。用 `idle=still` 可收回当前接触姿势。本机启动时可通过 OSCQuery 刷新数值稳定的接近读数。读数过期会重置保持计时，限时动作超时后会自动收手。

在 Unity 中测过掌心位置的模型可选填 `palm_axes`。顺序与 `pose` 相同，每一项用三个数记录对应控制轴增加一个单位时，掌心在目标坐标系中的位移（米）。用目标姿势附近的小幅度正负采样计算。控制器用这些数据估计掌心偏移并选择微调轴，接触确认和计时仍使用 Receiver 的实测信号。只填 `axis` 的模型继续使用单轴微调。

## 可选的双脚支撑标定

在平地上试一个双脚着地的对称蹲姿，记下骨盆下沉量。把骨盆前移、大腿前摆、屈膝、脚尖上抬四个轴值分别除以下沉量，按此顺序填写到模型配置的 `[motion].support_per_drop`。向后移用负值。四个比值都要在 -1 到 1 之间，屈膝比值须大于 0。没有合适的实测数据时省略这一项，保留独立控制。

在同一段 `pose_path` 里给出正的下沉量、双腿前三轴数值和双侧屈膝量时，控制器按下沉深度和两腿的共同弯曲程度逐渐加入支撑。左右越不对称，调整越弱。单腿独立屈膝时不调整。骨盆前后轴写 `keep` 时保持原值。侧移和站距仍由原指令决定。

部分控制器的骨盆下降速度会在中途改变，或在开始蹲下时切换脚底 IK。可按实测结果在 `[motion]` 里选填以下各项，格式见 [example.toml](example.toml)。

- `pelvis_drop_cm` 按顺序记录下沉轴值和相对站立时的下降厘米数。从 `[0, 0]` 到轴值为 `1`，两列均须递增。控制器按实际下降距离安排过渡。
- `support_entry` 记录切换脚底 IK 附近双脚保持着地的一组轴值，依次为下沉、前移、大腿前摆、屈膝和脚尖上抬。需先填写 `support_per_drop`。没有测量时请留空。
- `support_bend` 是深蹲与自由站姿之间的过渡姿势。仅当起身转入走路时膝盖跳动，且已测量 `support_entry` 时，再考虑填写。五个轴的顺序与 `support_entry` 相同，下沉量和屈膝量都应更大。可以在 Unity 的模型副本上固定一组轻微屈膝的轴值，切换脚底 IK，选择膝盖、脚踝位移都较小且脚底贴地的一组。无法复测时省略，静站仍使用 `support_entry`。

填写 `support_entry` 后，从自由站姿下蹲或迈步会先稳住双脚。迈步时先把重心移到支撑腿，再抬另一只脚。两步之间收拢双脚时，临时参与支撑的关节会回到落脚位置。分腿下蹲后直接移动时，先收脚，再让骨盆和双腿一起起身。保持站立平衡时，起身会直接衔接当前重心。

如果静站时脚跟着骨盆一起滑，先在 Unity 副本里试一试 `support_entry` 这组值。保持这组值并让骨盆缓慢左右移动，确认两只脚都能留在原地。再把支撑各轴一起归零，确认单腿可以独立抬起。两项都通过后，可在 `[capabilities]` 下启用 `planted_stance = true`。它需要骨盆、左右腿和已标定的 `support_entry`，默认关闭。

开启后，静站时会保持双脚着地，单独抬腿前会先卸掉支撑，落脚后恢复。先沿用原有的 `standing_hip_scale`，观察站姿、迈步、下蹲和起步时的衔接，再逐步调整幅度。如果脚仍在滑、膝盖跳动或单腿抬不起来，先关闭该选项，复核模型的脚底 IK 切换条件。

如果 OSC 参数连续，膝盖却在收脚后再次迈步时跳动，请在 Unity 副本中检查脚底 IK 和 Humanoid 的腿部拉伸。若控制器有独立的支撑和站立状态，且下一次迈步要等上次过渡结束才生效，可在“支撑 → 站立”的过渡上试用 `Interruption Source = Destination`，让站立状态的下一步提前接手。改后复查连续迈步、单腿站立、下蹲和正常行走。

## 可选的脚下反馈

在 Avatar 上用朝下的 VRCRaycast 测脚部下方到世界碰撞面的距离，并接出本地 Float 参数。射线原点跟随脚，方向保持朝地面。未命中时让读数回到射线最大长度。`rest` 是平地站立时的读数（米），左右脚分别填写。

```toml
[foot_ground.left_leg]
parameter = "MyLeftGround_Distance"
rest = 0.105

[foot_ground.right_leg]
parameter = "MyRightGround_Distance"
rest = 0.105
```

收到脚下反馈时，原地换站距若失去支撑会收脚。游戏回读着地和速度可用时，`move=left:20cm` 会使用游戏自身的步态移动，按速度估计位移并收步。厘米模式接受 5～60 厘米。

An Avatar profile maps AI actions to the parameters exposed by a VRChat Avatar.
This keeps model-specific parameter names out of the core runtime.

## Quick setup

1. Copy [`example.toml`](example.toml) to a new file, for example `my_avatar.toml`.
2. Change the parameter names to the exact names in the Avatar's Unity
   Animator. Remove the groups your Avatar does not expose.
3. Make sure the parameter types match:

```text
Bool  for switches such as Thinking
Int   for discrete gestures or poses
Float for head and torso blends
```

4. Point `config.toml` at the file:

```toml
[avatar]
profile_file = "avatar_profiles/my_avatar.toml"
```

5. Restart the runtime.

Multiple Avatars can have separate profiles:

```text
avatar_profiles/
├─ example.toml
├─ desktop.toml
└─ my_avatar.toml
```

Only the selected profile changes when switching Avatars.

## Parameter fields

```toml
[parameters]
thinking = "Thinking"
head_horizontal = "HeadTurnX"
head_vertical = "HeadTurnY"
neck_horizontal = "NeckYaw"
neck_vertical = "NeckPitch"
torso_horizontal = "TorsoYaw"
torso_vertical = "TorsoPitch"
left_hand_pose = "LeftHandPose"
right_hand_pose = "RightHandPose"
left_arm_pose = "LeftArmPose"
right_arm_pose = "RightArmPose"
```

`head_horizontal` and `head_vertical` optionally mirror the standard VRChat
look inputs. To control the avatar's head pose independently, configure both
`neck_horizontal` and `neck_vertical` and drive a head-only animation layer.
The two neck parameters accept floats from -1 to 1. Positive values turn
right or look up, respectively. Zero is neutral. `neck=right-up:soft:900`
can run alongside an arm pose and returns to neutral when the time expires.

The torso channels accept normalized floats. Hand and arm pose parameters use
integer presets:

```text
torso=lean_in:0.5:900
hand=left:point:700
arm=right:reach:700
```

The Avatar Animator must implement those parameters and their animation
layers. Empty parameter names disable the corresponding optional action.

### Additional pose axes

Every entry under `[body_axes]` is optional. Each array lists Animator Float
parameters in command order. Zero is the avatar's neutral pose. Keep these
names separate from the other parameters in the profile.

```toml
[body_axes]
left_shoulder = ["LShoulderLift"]
right_shoulder = ["RShoulderLift"]
left_fingers = ["LGrip", "LIndexCurl"]
right_fingers = ["RGrip", "RIndexCurl"]
left_leg = ["LeftLegSwing", "LeftKneeBend", "LeftAnklePitch", "LeftLegOut"]
right_leg = ["RightLegSwing", "RightKneeBend", "RightAnklePitch", "RightLegOut"]
waist = ["WaistSideBend"]
pelvis = ["PelvisSide", "PelvisForward", "PelvisDrop"]
```

Shoulder lift uses −1 to 1, with positive values raising the shoulder. The two
finger values use 0 to 1. The first curls the thumb, middle, ring and little
fingers, and the second curls the index finger independently.

For independent fingers, map seven signed floats per hand. The order is
thumb, index, middle, ring and little finger curl, thumb opposition, then
finger spread. Zero is relaxed. Each curl goes from −1 (straight) to 1 (bent).
Measure both hands for distance targets using [the finger setup guide](../docs/avatar-action-guide.md#独立控制五指).

The leg axes use forward swing (−1 to 1), knee flexion (0 to 1), toes up
(−1 to 1), and optional outward foot placement (0 to 1, with 0 for the resting
stance). Three-axis profiles remain supported. Each foot can open independently.
For example, `<<pose_path=850:left_leg:keep:keep:keep:0.55+right_leg:keep:keep:keep:0.55/hold>>`
widens both sides and holds the target. Use `keep` on the fourth axis when
adjusting a leg in that stance. To enable stepping into the new stance, add an
optional `foot_lift` Float under `[parameters]` and map it to the Avatar's foot
target height: negative lifts the left foot, positive lifts the right, and zero
returns both to the ground. With both four-axis legs and the pelvis configured,
the controller shifts weight, lifts and repositions one foot at a time, then
sets it down. A fourth-axis target or `=release` on a single leg also uses this
foot placement path. The Avatar determines the height and planted-foot behavior. The
waist value bends the spine sideways (−1 to 1, positive right).
Pelvis controls shift the avatar's pelvis right and forward (−1 to 1), and
down (0 to 1). Avatar authors calibrate the physical ranges. These controls
can participate in `pose_path` with the existing upper-body channels. Walking
releases active pelvis and leg targets so the locomotion animation can take over.

Example `<<silence right_shoulder=600:0.35 right_fingers=600:0.75:0/hold>>`.
Each group accepts up to four `milliseconds:value[:value]` segments separated
by `/`. Use `keep` to retain an axis. Poses return to neutral by default.
`/hold` retains the pose until a new target or `=release`. For a timed hold,
append `/hold:milliseconds` (400–30000 ms). `idle=still` releases all groups.

### Skeleton and capabilities

The skeleton section records the Avatar's Unity transform names for the future
Unity/IK adapter and for avatar authoring. These names are not sent through
VRChat OSC:

```toml
[skeleton]
hips = "Hips"
spine = "Spine"
head = "Head"
left_upper_arm = "Left Upper Arm"
```

The capabilities section lists the movements available to the AI.

```toml
[capabilities]
head = true
torso = false
arms = false
fingers = false
face = false
```

If a capability is unavailable, the AI can use an alternative action. It must
not report movement of an unsupported body part. The skeleton
fields are metadata until a Unity-side adapter consumes them.

Emotion and gesture names are mutually exclusive or one-shot parameters,
depending on the channel:

```toml
[emotions]
neutral = "EmoNeutral"
happy = "EmoHappy"

[gestures]
wave = "GestureWave"
nod = "GestureNod"
```

Pose presets are also Avatar-specific:

```toml
[hand_poses]
relaxed = 0
open = 1
fist = 2
point = 3
pinch = 4
wave = 5

[arm_poses]
neutral = 0
reach = 1
raise = 2
point = 3

[defaults]
hand_pose = "relaxed"
arm_pose = "neutral"
```

Parameter names must use ASCII letters, digits, and underscores. They must
exist in the Avatar's Animator. If a name is wrong, VRChat normally ignores the
message rather than reporting an error, so the action will appear to do
nothing.

## What this file does not do

This is an OSC/Animator mapping, not direct bone control. It does not create
Animator layers, IK targets, animations, or synchronized parameters by itself.
Those must be prepared in the Avatar's Unity project.

If another Avatar has different parameter names, copy and edit the profile
instead of changing the runtime code.

## Synchronization

An OSC parameter can drive the local Animator even when other players cannot
see it. For actions that should be visible to other VRChat users, the Avatar
must synchronize an appropriate parameter through its expression/sync setup,
subject to VRChat's parameter budget and type limits.

Use small semantic parameters and let the Avatar's Animator expand them into
more detailed motion. Do not make every bone a separate synchronized network
parameter.

If the wearer sees smooth motion but an observer sees small repeated steps,
see the [optional Unity controller copy for observers](../docs/avatar-action-guide.md#本机流畅旁观者看到连续小跳动).
It keeps smoothing inside the Animator and uses no extra synced parameters.
