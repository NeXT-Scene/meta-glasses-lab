# ADR-0004：具身遥操驾驶舱与 DepthCrafter × SpatialForge 4DGS 扫描管线集成决策

- **状态：** 已采纳（Accepted）
- **日期：** 2026-12-02
- **关联文档：** [`Parthenon/README.md`](../../../Parthenon/README.md) · [`airbot-quest-teleop/README.md`](../../../airbot-quest-teleop/README.md) · [`DepthCrafter/README.md`](../../../DepthCrafter/README.md) · [`SpatialForge/README.md`](../../../SpatialForge/README.md)

## 背景（Context）

Mnesis Labs 已积累两条核心具身与空间资产，但在消费级与便携场景仍存在断层：
1. **具身遥操与数据采集侧：** 过往 `airbot-quest-teleop`（AIRBOT Play 双臂 12-DOF ROS2/MoveIt2 与 `airbot_lerobot_bridge`）及现有 **Mnesis Daedalus / LeRobot** 管线依赖 Quest 头显或桌面电脑显示器，操作员双手忙碌且视线频繁偏离机械臂本体，Episode 启停/存废操作繁琐，关节过载缺乏即时盲操感知。
2. **3D/4DGS 空间重建侧：** **DepthCrafter**（CVPR 2025 Highlight）具备无相机位姿先验的视频级时序一致深度估计能力，**SpatialForge** 积累了 MR 空间网格、手势迟滞防抖（22mm/34mm）与 OBJ/glTF 互操作经验；但在真实第一视角采集阶段，缺少前端采集引导与物理质检门，导致后端重建受运动模糊、曝光异常与视角空洞严重拖累。

## 决定（Decision）

将 `greatwhite` 眼镜定位为 **Mnesis Daedalus（遥操）** 与 **Mnesis Ambrosia / 4DGS（空间建图）** 的轻量随身前端，落地两条深度集成管线：

1. **具身遥操盲操驾驶舱（`apps/robotics-cockpit/`）：**
   - **数据结构与通信对齐：** 兼容 AIRBOT Play 双臂 **12-DOF 关节温度 / 力矩 / 夹爪开合状态** 与 **LeRobot Episode 状态机**（`IDLE → RECORDING → REVIEW → SAVED / DISCARDED`），内置高拟真仿真器 `telemetry_sim.py` 与可选 WebSocket `rosbridge` 适配器（未来平滑接入 **Zephyrus Protocol**）。
   - **盲操映射：** 捏合（Pinch）启停 Episode 录制，左右滑动选择保存或废弃，每次确认伴随 `band.buzz` 触觉反馈；双臂遥测通过 `display.cards.set`（含 `chart` 趋势图）展示。
   - **安全级告警：** 任意关节超温或过载时，立即推送红色高对比 HUD + `notify.post` + `voice.speak` + 急促 `band.buzz`。
2. **3D/4DGS 空间扫描引导仪（`apps/gsplat-scanner/`）：**
   - **球面覆盖拓扑：** 将目标扫描空间划分为 **3 俯仰环 × 12 方位角 = 36 个扇区**，实时在 HUD 与 Briefing Card（`chart`）上反馈覆盖进度，并生成 **Next-Best-View（NBV）** 下一步移动引导（≤ 40 字）。
   - **端侧质量门（前置 Themis 过滤）：** 基于 `numpy/PIL` 实时计算**拉普拉斯清晰度方差**、**亮度曝光区间**与**角速度门控**——超速转动触发 `band.buzz` 减速提示与防抖警告，借鉴 SpatialForge 手势迟滞思路避免状态频繁抖动。
   - **标准导出契约：** 采集完成后导出 **COLMAP / Nerfstudio / DepthCrafter 兼容目录**（标准 `transforms.json` + 逐帧清晰度/曝光质量清单），作为下游 DepthCrafter 深度序列生成与 4DGS/SpatialForge 物理孪生重建的标准输入。

## 备选方案（Alternatives Considered）

- **在眼镜手机端直接运行实时 3DGS 训练或 MoveIt2 逆解：** 移动端算力与热功耗无法承受，且破坏“眼镜做轻量化交互闭环、工作站/边缘主机做重计算”的分层原则。
- **继续完全依赖 PC 屏幕与鼠标键盘控制采集：** 无法解决单人双臂遥操手眼分离和手持移动扫描视角盲拍的痛点。

## 后果与约束（Consequences）

- **正向：** 无需重型 VR 头显即可在真实工作台实现单人盲操 LeRobot 采集；通过端侧清晰度与 36 扇区门控，显著提升进入 DepthCrafter 与 Mnesis Ambrosia 的原始视频有效帧率。
- **约束：** 眼镜端仅做状态机、轻量图像质检（NumPy/PIL 毫秒级运算）与 HUD 提示；实际机械臂底层伺服控制（如 1000Hz CAN 环）与 DepthCrafter GPU 推理（512×256 ~8.6fps / 1024×576 ~2.1fps on A100）严格保留在上位机/工作站侧，物理急停按钮仍为不可替代的最终安全底线。
