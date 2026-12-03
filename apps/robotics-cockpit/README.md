# Robotics Cockpit (`apps/robotics-cockpit`)

AIRBOT Play 双臂（12-DoF + G2 夹爪）与 LeRobot Episode 盲操采集驾驶舱，面向 Meta Ray-Ban Display 600×600 加色显示与 Neural Band。

## 功能特性

- **12-DoF 双臂遥测仿真 + Rosbridge 适配器 (`telemetry_sim.py`)**：
  - 对齐 `airbot_lerobot_bridge.embodiment` 关节限位与 G2 夹爪行程（`0..0.072m`）。
  - 实时监测关节力矩、电机温度与限位裕度，支持人工或故障注入触发过载告警。
  - 可选 `RosbridgeTelemetryAdapter` 连接 ROS2 `rosbridge_websocket` 订阅 `/airbot_play/{left,right}/joint_states` 与 `/lerobot/episode_state`。
- **盲操 Episode 状态机 + Glasses HUD (`app.py`)**：
  - **捏合 (`index tap/click`)**：开始录制 / 停止进入确认态。
  - **左滑 / 右滑 (`thumb left/right`)**：废弃或保存 Episode，并触发 `band.buzz` 触觉确认。
  - **Briefing Card (`display.cards.set`)**：含实时峰值力矩折线图与双分页详情（双臂力矩柱状图 + 采集/温控曲线）。
  - **过载多模态告警**：触发 `notify.post` + `voice.speak` + `band.buzz`（500ms 强震）+ 高对比红字 HUD（严格 `<= 40` 字）。

## 运行方式

```bash
# FakeVisor 演练模式（默认端口 8099）
.venv/bin/python apps/robotics-cockpit/app.py --demo --port 8099

# 仅正常采集状态演示（不触发过载告警）
.venv/bin/python apps/robotics-cockpit/app.py --demo --port 8099 --no-overload

# 真机 ADB 模式（Pixel 8 Pro）
.venv/bin/python apps/robotics-cockpit/app.py --adb 3A231FDJG0008A --watch

# Rosbridge 实时接入
.venv/bin/python apps/robotics-cockpit/app.py --port 8099 --rosbridge ws://127.0.0.1:9090
```

## 测试

```bash
.venv/bin/pytest -v apps/robotics-cockpit/test_robotics_cockpit.py
```
