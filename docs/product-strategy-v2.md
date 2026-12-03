# Mnesis EgoWear OS · 全景产品战略规划 v2.0

> **版本：** v2.0 ｜ **状态：** 现行战略规划（取代 `product-design.md` 单一原型草案，与其设计红线保持兼容）
> **适用硬件：** Meta Ray-Ban Display（代号 `greatwhite`，含 Neural Band）→ 远期平滑演进至自研 **Mnesis Iris**
> **品牌与设计真值：** 品牌命名体系对齐 [`Parthenon`](../../Parthenon/departments/2-phidias-brand-naming-system.md)，光学视觉对齐 [`Phidias`](../../Phidias/README.md)（暖赤陶 `#D8794F` / 象牙白 `#F4F0E7` / 爱琴海青 `#36545C` / `φ = 1.618`）。

---

## 1. 战略定位与硬件第一性原理

### 1.1 在 Mnesis Labs 版图中的位置

Mnesis Labs 的核心使命是构建**具身智能的时空记忆数据引擎（Spatial Memory for Embodied AI）**——*"We don't build the robot. We build its experience."*

在整体产品矩阵中，**Mnesis EgoWear OS** 是面向日常佩戴与一线现场的第一视角（Egocentric）穿戴操作系统与软件验证底座：

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    Mnesis EgoWear OS (greatwhite / Iris)                │
│   视觉/语音/sEMG 感知  ·  600×600 Phidias 微 HUD  ·  触觉震动闭环        │
└───────────┬──────────────────────────┬──────────────────────┬───────────┘
            │ 遥操与 Episode 状态       │ 36扇区扫描与质量门    │ 空间记忆与对话摘要
            ▼                          ▼                      ▼
  ┌──────────────────┐      ┌────────────────────┐   ┌──────────────────┐
  │ Mnesis Daedalus  │      │ DepthCrafter       │   │ Mnesis Ambrosia  │
  │ AIRBOT / LeRobot │      │ × SpatialForge     │   │ 个人/产线记忆引擎 │
  │ 具身采集与真机控制 │      │ 3D/4DGS 重建管线    │   │ (Themis 清洗)    │
  └──────────────────┘      └────────────────────┘   └──────────────────┘
```

- **短期载体（现在）：** 基于消费级成品 **Meta Ray-Ban Display（`greatwhite`）+ Neural Band**，通过 Visor/VDK 极客双模底座快速打通真实场景闭环，避免在未验证产品价值前过早陷入硬件流片风险。
- **长期演进（未来）：** 沉淀成熟的 600×600 微显示交互语法、流式隐私计算架构与质量门控算法，直接迁移至自研走量硬件 **Mnesis Iris**（Iris-Worker 纯采集与 Iris-Manager 单目显示 SKU），并通过官方 **DAT SDK** 推出面向开发者的合规消费级应用。

### 1.2 硬件物理边界与不可妥协的红线

所有产品线设计必须服从 `greatwhite` 硬件的物理定律（详见 [ADR-0002](decisions/0002-phidias-additive-hud-design-rules.md)）：

| 物理维度 | 硬件规格与约束 | 产品交互推论 |
|---|---|---|
| **光学显示** | 右眼单目 **600×600 加色光学波导屏**，约 **20° FOV**，**纯黑 `#000000` = 完全透明** | 禁止全屏背景遮罩；深底高对比亮色；安全边距 ≥ 8%（48px）；**单屏 ≤ 40 字、无滚动、字号 ≥ 24px 等效** |
| **手势输入** | **Neural Band sEMG**：捏合（Pinch）= `Enter`、拇指四向滑动 = 方向键；支持 `band.buzz` 腕部震动 | **单任务 ≤ 3 次手势完成**；禁止摩擦/复杂多指手势作为主路径；用触觉震动替代强视觉弹窗 |
| **第一视角视觉** | **1080p 相机**（Visor 走 Wi-Fi Direct 实时流，DAT 走官方授权流），镜框 **硬件 LED 拍摄常亮不可关闭** | 必须围绕“透明可感知的公开拍摄/瞬时识物”设计场景，严禁偷拍叙事 |
| **语音与麦克风** | 官方 App 独占 `"Hey Meta"` 唤醒；第三方通过 `voice.transcripts` 获取流式转写或主动按键触发 | 日常免唤醒被动理解必须遵守**零原始音频留存**原则，并配物理级 Mute Zone |
| **连接与供电** | 零售版受 AVB + QFPROM + SELinux 锁死，**Type-C 连电脑仅充电，不走 ADB/DP** | 真机开发经由配对手机（Pixel 8 Pro `3A231FDJG0008A` ADB / Network Door `:7333`）；无真机使用 `visor fake :8099` |

---

## 2. 五大核心产品线全景规划

### 产品线 A：具身机器人遥操作与 AIRBOT / LeRobot 盲操驾驶舱

- **对应模块：** `apps/robotics-cockpit/`
- **技术溯源：** 继承 `airbot-quest-teleop` 的 AIRBOT Play 双臂（6-DOF + G2 夹爪 × 2 = **12-DOF**）、ROS2/MoveIt2 与 `airbot_lerobot_bridge` 工程资产，面向 **Mnesis Daedalus** 与 **LeRobot** 数据采集流水线。

#### 核心痛点
1. **视线撕裂：** 传统遥操作（PC 终端或 VR 头显透视）下，采集员低头看桌面机械臂末端姿态时，无法同时确认屏幕上的 Episode 编号、录制状态或关节力矩告警。
2. **双手被占用：** 操作员双手握持主手/VR 手柄进行双臂示教时，腾不出手去点键盘的 `Start / Save / Discard` 快捷键，导致大量无效轨迹污染数据集，或需额外配备一名“按键助手”。

#### 产品设计方案
- **第一视角盲操控制器（sEMG 替代键盘）：**
  - 右手拇指食指**单次捏合（Pinch）**：开始 / 结束当前 LeRobot Episode 录制。
  - 结束后的**左右滑动（Swipe Left / Right）**：左滑废弃重录（Discard），右滑合格归档（Save）；每次状态切换触发不同节律的 **`band.buzz` 震动确认**，无需低头看手机。
- **600×600 右眼叠层驾驶舱（≤ 40 字/屏）：**
  - 常驻极简角标：当前 `EP #042`、`REC ● 00:18`、双臂峰值负载百分比及夹爪开合态。
  - Briefing Card（`display.cards.set`）详情页：展示 12-DOF 关节温度/力矩折线图（`chart`）与最近 5 条 Episode 质量摘要。
- **硬件安全护栏：**
  - 当任一关节电流/力矩或温度超过安全阈值时，**即时切换红色高对比告警 HUD** + 连续短促 `band.buzz` + `notify.post` + `voice.speak` 语音警告（如 `"左臂 J4 过载，请松手"`），触发软急停保护。
- **协议衔接：** 通过 `telemetry_sim.py` 提供本地 12-DOF 高拟真仿真与可选 WebSocket `rosbridge` 适配器，未来与 **Zephyrus Protocol** 对齐实现低延迟回传。

---

### 产品线 B：结合 DepthCrafter × SpatialForge 的 3D/4D 高斯扫描引导仪

- **对应模块：** `apps/gsplat-scanner/`
- **技术溯源：** 融合 **DepthCrafter**（CVPR 2025 Highlight，无相机位姿先验即可生成时序一致长视频深度序列，`465.84 ms/frame` @1024×576）与 **SpatialForge**（MR 空间建模、手势迟滞防抖、OBJ/glTF-GLB 导出与测量体系），服务 **Mnesis 4DGS** 与 **Mnesis Ambrosia** 物理孪生重建。

#### 核心痛点
1. **盲拍缺角：** 普通用户或产线人员绕物体/工位拍摄 3DGS 素材时，无法直观感知哪些视角已经充分覆盖、哪些仰角仍有空洞，导致后端重建出现“破面”或“漂浮伪影”。
2. **动态模糊与曝光失效：** 转头过快导致帧间运动模糊、逆光造成高光过曝，传统做法直到上传云端跑完 COLMAP SfM 才发现整段废片。

#### 产品设计方案
- **36 扇区球面覆盖罗盘（3 俯仰环 × 12 方位角）：**
  - 在右眼 HUD 上将围绕目标物体的观测空间抽象为 **3 环（俯视 / 平视 / 仰视）× 12 方位 = 36 个扇区**。
  - 实时计算已命中扇区比例，并在 Briefing Card 中通过 `chart` 呈现各环覆盖度。
- **Next-Best-View（NBV）即时导航：**
  - 用极简箭头 + ≤ 40 字指令（例如 `"↗ 右上移 30° · 补全俯视扇区"`）引导佩戴者自然走位，补齐稀疏视角。
- **端侧实时质量门控（Quality Gate）：**
  - 基于 `numpy/PIL` 实时评估帧间**拉普拉斯清晰度方差**（过滤运动模糊）与**亮度/过曝比例**。
  - 当头部转动角速度超过阈值时，立刻触发 **`band.buzz` 温和长震 + HUD 提示 `"转头过快 · 放慢扫描"`**，从源头杜绝废片。
- **标准化下游导出：**
  - 一键导出 **COLMAP / Nerfstudio / DepthCrafter 兼容目录**（标准 `transforms.json` + 逐帧清晰度/曝光质量清单），直接喂给 DepthCrafter 做无位姿稠密深度补全与 SpatialForge / 4DGS 资产生成。

---

### 产品线 C：AI 第一视角识物与空间记忆（Vision Copilot）

- **对应模块：** `apps/vision-copilot/`

#### 核心痛点
- 实验室、工作室与日常家居中，“刚放下的示波器探头/钥匙/扭矩扳手去哪了”是高频时间黑洞；同时面对陌生电子元器件、外文铭牌或实验仪器，掏手机打开拍照识物 App 打断双手当前作业。

#### 产品设计方案
- **瞬时视觉识物（< 3s 本地 / < 5s 云端）：**
  - 捏合或语音触发 `camera.photo` / 流截取帧 → 经可插拔 AI Provider（优先 `OpenAI` / `Anthropic` / `Gemini` / 本地 `Ollama` VLM，无网无密钥时自动降级为内置离线视觉特征分析器）提炼 **三行高对比结论（≤ 40 字）** 推送至 `display.layout.show` 与 `display.cards.set`，可选伴随 `voice.speak` 播报。
- **SQLite FTS5 空间物品记忆库（`memory_store.py`）：**
  - 每次识物或后台巡检自动提取并结构化存储：`物体名称`、`空间位置线索（如“工作台左侧示波器旁”）`、`时间戳`、`标签`。
  - 支持自然语言检索（如 `"示波器探头在哪"`、`"刚才看到的电容型号"`），在眼镜屏上直接回显最后一次目击的场景位置与相对时间。

---

### 产品线 D：Mnesis Bee —— 零音频留存的主动式个人记忆助手

- **对应模块：** `apps/mnesis-bee/`
- **对标与超越对象：** 对标 Amazon 收购的 **bee.computer**（全天候个人对话记忆、待办提取、每日摘要），并用眼镜端光学微显示 + 手腕震动弥补无屏穿戴设备的交互短板。

#### 为什么 Mnesis Bee 能超越纯语音/胸针形态？
| 维度 | 传统可穿戴记忆硬件（如 Bee 胸针/手环） | Mnesis Bee（眼镜 HUD + Neural Band） |
|---|---|---|
| **交互确认** | 无视觉反馈，只能回家看手机 App 才知是否记录正确或漏记 | **现场静默闭环**：抽取命中 → 手腕 `band.buzz` 轻震 → 右眼闪现极简确认卡 → 捏合归档 / 滑动丢弃 |
| **隐私安全感** | 别人看到胸针常亮难辨是否在录音，用户自己也不易即时暂停 | 镜框硬件 LED 可见透明 + **Mute Zone 静音隐私区**一键开关 + **零原始音频落盘**承诺 |
| **实时价值密度** | 偏向事后回顾（Post-hoc Digest） | 具备**实时对话辅助**：当场识别日程邀约、好物推荐或人物偏好并提示微卡片 |

#### 核心功能矩阵
1. **流式零音频留存抽取器（`extractor.py`）：** 监听 `voice.transcripts` / `assistant.turns`，原始音频波形永不落盘（详见 [ADR-0003](decisions/0003-privacy-first-ephemeral-audio-bee.md)），仅在内存滑动窗口完成语义解析后销毁。
2. **四类高价值结构化记忆：**
   - **To-Do 承诺待办：** 自动识别中英文对话中的行动承诺（“周四前把 BOM 发你”）及截止时间。
   - **日程邀约（`.ics` 导出）：** 提取时间/地点/参与人，一键生成标准 RFC 5545 `.ics` 日历文件。
   - **好物/知识推荐雷达：** 捕获对话中提及的书籍、论文（如 arXiv 编号）、硬件工具或餐厅，归类入雷达清单。
   - **人物偏好记忆（Personal CRM）：** 沉淀沟通对象的忌口、兴趣、在研项目与习惯，下次会面静默提示。
3. **Daily Memory Digest：** 每日自动生成结构化 Markdown 记忆日报，同步推送至眼镜 Briefing Card 与本地知识库。

---

### 产品线 E：双栈软件架构、Fun Lab 生态扩展与北极星指标

- **对应模块：** `apps/shared/`、`apps/fun-lab/`、`apps/design-showcase/`、`apps/mission-control/`
- **战略意义：**
  - 通过 **`apps/shared/`** 抽象统一的 `connect_auto`（支持 `fake` / `adb` / `network`）、Phidias 主题与 `≤ 40` 字红线校验器、可插拔多模型 `ai_provider`，避免各应用重复造轮子。
  - 通过 **`apps/fun-lab/`** 孵化高传播度的极客工具（舞台 MIDI/FLOW 8 免翻谱提词、路演 WPM 语速教练、sEMG 呼吸专注），扩大开发者社区与早期内测人群（详情见 [12 个脑洞评估目录](creative-ideas-catalog.md)）。
  - 通过 **`apps/mission-control/`** 构建桌面研发中控台（`:8765`），联动 FakeVisor 模拟器（`:8099`）与 Phidias 光学画廊，缩短“改一行代码 → 眼镜端验收”的反馈环路。

#### 双栈分发战略（Visor 验证 vs DAT 商业化）

| 阶段 | 技术路线 | 核心目的 | 合规与分发边界 |
|---|---|---|---|
| **S0 · 视觉原型** | Web Apps (600×600 HTML/JS) | 零成本验证加色光学排版、方向键+Enter 交互流 | 浏览器 / 眼镜浏览器，无相机/麦克风 |
| **S1 · 极客验证** | **Visor + VDK**（本阶段主力） | 验证 1080p 实时流、自建大模型、提词器、原始 sEMG + 震动 | 个人自用 / ≤ 100 人内测，严禁公开上架 |
| **S2 · 官方商业化** | **Meta DAT SDK**（`mwdat-*`） | 将已验证 PMF 的轻量化场景移植到官方通道 | 合规上架 App Store / Play Store / TestFlight |

> 详细技术选型与迁移路径见 [ADR-0001：EgoWear OS 双栈架构决策](decisions/0001-egowear-dual-stack-architecture.md)。

---

## 3. 北极星指标与产品度量体系（North Star Metrics）

### 3.1 平台级北极星指标

1. **端到端交互完成率（Single-Glance Completion Rate）**：佩戴者在**不掏出手机**的前提下，通过 `≤ 3` 次 Neural Band 手势完成一次核心任务的占比（目标 **≥ 90%**）。
2. **600×600 光学信息可读合规率**：所有推送屏显的**字数 ≤ 40 字、无截断/重叠、安全边距 ≥ 8%** 自动化校验通过率（**100% 硬门禁**）。
3. **高价值时空记忆日均沉淀量**：每位活跃佩戴者每日产出的经 Themis/人工确认的有效资产数（机器人 Episode / 合格 3DGS 扫描帧 / 空间物品线索 / Bee 结构化记忆）。

### 3.2 五大产品线关键 KPI 矩阵

| 产品线 | 核心指标 | 目标阈值 | 验收方式 |
|---|---|---|---|
| **Robotics Cockpit** | 遥操作状态切换延迟 / 过载告警触发延迟 | 手势→震动确认 **< 150ms**；过载→红色 HUD+语音 **< 300ms** | `test_robotics_cockpit.py` + FakeVisor 实测 |
| **4DGS Scanner** | 无效模糊帧拦截率 / 36 扇区完成耗时 | 模糊/超速帧拦截率 **≥ 95%**；单桌面场景扫全 36 扇区 **< 90s** | `quality_gate.py` + `transforms.json` 校验 |
| **Vision Copilot** | 识物端到端延迟 / FTS5 寻物召回率 | 本地 VLM **< 3s**（云端 **< 5s**）；自然语言寻物 Top-1 命中 **≥ 90%** | `test_vision_copilot.py` + 离线/在线基准 |
| **Mnesis Bee** | 原始音频落盘字节数 / 记忆抽取准确率 | 原始音频落盘 **= 0 Bytes**（硬红线）；4 类记忆抽取 F1 **≥ 85%** | `test_mnesis_bee.py` + 对话基准集 |
| **Fun Lab & 底座** | 舞台提词同步延迟 / 跨端切换成功率 | MIDI/语音状态→HUD 刷新 **< 100ms**；`fake`/`adb`/`network` 无缝切换 | `test_fun_lab.py` + `tools/doctor.py` |

---

## 4. 风险矩阵与边界声明（Non-Goals）

- **绝不触碰固件破解：** 零售版 `greatwhite`（Qualcomm Aurora / Android 14 / QFPROM 熔丝 + AVB + SELinux）不可 Root 或刷入第三方 ROM；全部能力严格建立在官方 DAT SDK 与用户本人授权的 Visor 协议接管之上。
- **绝不做重度沉浸 AR：** 20° FOV 与单目加色波导不适合 3D 空间游戏、长文阅读或复杂视频剪辑，所有 UI 严守“微信息提示（Micro-glanceable HUD）”哲学。
- **隐私零妥协：** 所有涉及麦克风连续监听的功能必须默认支持物理/软件 Mute Zone，且原始音频流禁止写入磁盘或未经确认上传第三方训练。
