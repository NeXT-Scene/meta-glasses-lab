# Mnesis EgoWear OS · 开发路线图 v2.0

> 对齐 [`docs/product-strategy-v2.md`](product-strategy-v2.md) 与 [`docs/decisions/`](decisions/)（ADR 0001–0004）；建议按阶段推进，一阶段一 PR，PR 描述引用对应 Phase 编号。

---

## Phase 0 · 基础环境与双模底座（已完成 ✅）

- **目标：** 跑通 DAT 官方与 Visor/VDK 双栈编译、模拟器与真机调试通道。
- **已验证产出：**
  - `repos/meta-wearables-dat-android`（`./gradlew :samples:assembleDebug`）、`repos/visor`（APK 92M）与 `repos/visor-kit`（`visor` CLI）构建通过。
  - Pixel 8 Pro（`3A231FDJG0008A`）已安装 Visor APK；`.venv` 已安装 `visor_kit` Python 客户端。
  - AI 辅助链路就绪：`.cursor/rules/` ×15、`meta-wearables` MCP、`mockdevice` MCP、`.mcp.json`（`vdk-docs`）。

---

## Phase 1 · 公共基础设施与 Phidias 光学交互规范（进行中 🚧）

- **目标：** 固化双模开发底座、硬件排障手册与 600×600 加色光学设计系统。
- **核心交付：**
  - **工具链与底座：** `requirements-dev.txt`、`Makefile`、`tools/fake_visor_daemon.py`（PTY 守护 `visor fake --port 8099`）、`tools/doctor.py`（USB/ADB/Network Door/MIDI/FLOW 8/BRIO/Ollama 诊断）及 `docs/hardware-connection-guide.md`。
  - **公共 SDK 封装（`apps/shared/`）：** `connector.py`（`connect_auto` 支持 `fake`/`adb`/`network`）、`hud_theme.py`（Phidias 加色风格封装与 `≤ 40` 字红线校验）、`ai_provider.py`（OpenAI/Anthropic/Gemini/Ollama + 离线智能回退）。
  - **光学设计规范与交互画廊：** `docs/hud-design-system.md` 与零外部构建依赖的 `apps/design-showcase/`（`mix-blend-mode: screen` 真实背景透视模拟 + 方向键/Enter 交互 + 五大场景高保真屏）。
- **验收标准：**
  - `http://127.0.0.1:8099/display` 返回 `200`，`visor_kit.connect_fake(8099)` 调用 `glasses.status` 成功。
  - `apps/design-showcase/index.html` 可直接作为 600×600 Web App 打开，且安全边距（≥ 8%）与字数红线（≤ 40 字）检测生效。

---

## Phase 2 · 具身遥操驾驶舱与 3D/4D 高斯扫描引导仪（进行中 🚧）

- **目标：** 打通 Mnesis Labs 两大核心具身与空间数据采集前端，服务 **Mnesis Daedalus / LeRobot** 与 **DepthCrafter × SpatialForge** 重建管线（见 [ADR-0004](decisions/0004-embodied-teleop-and-4dgs-integration.md)）。
- **核心交付：**
  - **具身遥操作盲操驾驶舱（`apps/robotics-cockpit/`）：**
    - `telemetry_sim.py`：兼容 AIRBOT Play 双臂 12-DOF 关节温度/力矩/夹爪与 LeRobot Episode 状态机，提供可选 WebSocket `rosbridge` 适配器。
    - `app.py`：捏合启停 Episode、左右滑存废 + `band.buzz` 震动确认、双臂遥测 Briefing Card（含 `chart`）及关节过载红色 HUD + `notify.post` + `voice.speak` 告警。
  - **3D/4DGS 空间扫描引导仪（`apps/gsplat-scanner/`）：**
    - `quality_gate.py`：基于 `numpy/PIL` 的拉普拉斯清晰度方差、亮度曝光与 3×12（36 扇区）球面覆盖网格，生成 Next-Best-View 引导与角速度防抖门控。
    - `app.py`：实时推送 36 扇区进度卡、角速度过快 `band.buzz` 提示，并导出标准 COLMAP / Nerfstudio / DepthCrafter 兼容目录（`transforms.json` + 清晰度清单）。
- **验收标准：**
  - `test_robotics_cockpit.py` 与 `test_gsplat_scanner.py` 全绿；`--demo --port 8099` 在 FakeVisor 上正常推送卡片与告警且字数 ≤ 40。

---

## Phase 3 · AI 第一视角记忆、Mnesis Bee 与 Fun Lab 创新孵化（进行中 🚧）

- **目标：** 验证零音频留存个人记忆助手、空间寻物及 3 个 P0 脑洞原型（见 [ADR-0003](decisions/0003-privacy-first-ephemeral-audio-bee.md) 与 [创意目录](creative-ideas-catalog.md)）。
- **核心交付：**
  - **[空间助手本地测试版](spatial-ai-handoff.md)**（`apps/spatial_ai/`）已验证 CPU 识别、相对深度、会话找物和模拟 HUD。下一步按 Phase 4 验证相机与显示并发、时延和稳定性。
  - **第一视角识物与空间记忆（`apps/vision-copilot/`）：** `memory_store.py`（SQLite FTS5 空间物品库）+ `app.py`（拍照帧识物、≤ 40 字三行高对比回显、自然语言寻物检索）。
  - **Mnesis Bee（`apps/mnesis-bee/`）：** `extractor.py`（零原始音频落盘流式抽取器：To-Do / `.ics` 日程 / 好物雷达 / 人物 CRM + Markdown Daily Digest）+ `app.py`（Mute Zone 开关、`band.buzz` 轻震 + 捏合确认归档）。
  - **Fun Lab（`apps/fun-lab/`）：** `stage_midi_hud.py`（CoreMIDI / Keystation / MPK Mini / FLOW 8 舞台提词）、`pitch_coach_hud.py`（路演 WPM 与口头禅教练）、`semg_focus_reflex.py`（Neural Band 呼吸番茄钟与手势反应标定）。
- **验收标准：**
  - 三组 pytest 全部通过，Mnesis Bee 严格满足零原始音频文件写入，`--demo --port 8099` 端到端链路可用。

---

## Phase 4 · 全栈中控台联调与真机实测（Pixel 8 Pro）

- **目标：** 构建桌面研发演武场中控台，并在真机（Pixel 8 Pro `3A231FDJG0008A` + 配对 `greatwhite` 眼镜）上完成端到端走查。
- **核心交付：**
  - **研发中控台（`apps/mission-control/`）：** FastAPI（`127.0.0.1:8765`）聚合硬件诊断、一键触发五大应用 Demo、实时中英文对话注入 Mnesis Bee、交互触发机械臂过载与高斯扫描打卡，并静态挂载 `/design-showcase`。
  - **真机实测闭环：** 通过 `connect_adb("3A231FDJG0008A")` 与 Network Door（`:7333`）验证真实光波导可读性、Neural Band 捏合/滑动延迟与 Wi-Fi Direct 1080p 流稳定性。
- **验收标准：**
  - 全仓 `pytest -v` 与 `ruff check apps tools` 全绿；FakeVisor 与 Mission Control 均通过浏览器交互与截图验收；真机至少跑通 1 次完整识物与 1 次 Mnesis Bee 确认归档。

---

## Phase 5 · 官方化移植与商业分发（DAT SDK 路线）

- **目标：** 按 [ADR-0001](decisions/0001-egowear-dual-stack-architecture.md) 将已验证 PMF 的轻量化能力移植至 Meta 官方 **DAT SDK**（`mwdat-core` / `display` / `camera` / `inputs` / `speech`），面向消费者与企业客户合规上架。
- **候选首批移植应用：**
  1. 极简无手触多步计时器 / 舞台静态提词（#07 / #01 精简版）
  2. 电子元器件 / 铭牌第一视角参数识物（#10，`mwdat-camera` + `mwdat-display`）
  3. 工业产线 SOP 盲操核验客户端（#05，衔接 **Mnesis Iris** 企业内测）
- **验收标准：**
  - Meta Wearables Developer Center 项目建档，MockDeviceKit 自动化交互全通，完成 TestFlight / Google Play 封闭测试通道上架。
