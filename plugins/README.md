# VRChat 运动控制插件

该插件独立于对话程序运行，通过 VRChat OSC `/input/*` 将外部模块提供的目标方向和距离转换为移动与转向输入。

插件无法获取地图、碰撞信息或世界坐标。请在用户监督下使用跟随功能。

启动：

```powershell
python -m plugins.bai_motion --dry-run
```

通过标准输入逐行发送 JSON。一个外部视觉模块应持续更新目标：

```json
{"cmd":"follow","bearing":0.25,"distance":2.0}
```

- `bearing`：`-1` 左，`0` 正前，`1` 右。
- `distance`：可选的近似距离，用来调整前进或后退。
- 目标超过 1 秒没有更新时会自动停止。

手动测试：

```json
{"cmd":"manual","forward":0.25,"turn":-0.1}
{"cmd":"stop"}
```

退出：

```json
{"cmd":"quit"}
```

正式发送到 VRChat 前先使用 `--dry-run`。跟随控制器是独立进程，不能替代
视觉目标检测，也不负责人物身份识别、避障或路径规划。
