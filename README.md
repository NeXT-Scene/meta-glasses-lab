# NeXT-Scene / meta-glasses-lab

**Mnesis EgoWear OS** —— 基于 Meta Ray-Ban Display（代号 `greatwhite`，600×600 右眼加色光学屏 + Neural Band sEMG + 1080p 相机）的智能眼镜研发工作区。覆盖**官方两条路**（Web Apps / DAT SDK）与**第三方协议栈**（Visor + VDK），连接 **Mnesis Daedalus / LeRobot** 具身遥操、**DepthCrafter × SpatialForge** 4DGS 空间重建、**Project Aria MPS** 数据契约与 **Mnesis Bee** 零音频留存记忆引擎，供 Codex / Antigravity / Claude Code 自助开发。

---

## 在本机测试空间识别

**接手开发请先读 [空间助手云端交接](docs/spatial-ai-handoff.md)**，其中包含可复现命令、实验数据、真机验收计划和本地排障记录。

使用 Python 3.11–3.13，在仓库根目录运行 `python3 start_spatial.py`。默认只监听本机 8770 端口。首次使用会建立独立虚拟环境并下载校验模型。选择「咖啡桌」和「开始识别」，输入「杯子在哪」。支持图片、视频、摄像头和实验性 Visor ADB 输入。[安装、真机接入和已知限制](apps/spatial_ai/README.md)

## 🧭 文档与架构导航

### 核心规划、实测手册与调研报告（`docs/`）
| 文档 | 内容摘要 |
|---|---|
| [**本地联调与真机实测指南**](docs/testing-and-live-guide.md) | **保姆级实操手册**：电脑浏览器 vs 镜片分工、Pixel 8 Pro 3 分钟激活、即时直投、6 大应用逐项测试与排障 |
| [全景产品战略 v2](docs/product-strategy-v2.md) | 五大产品线规划（Robotics Cockpit / 4DGS Scanner / Vision Copilot / Mnesis Bee / 双栈架构）与北极星指标 |
| [12 个创意脑洞评估](docs/creative-ideas-catalog.md) | 音乐人舞台 MIDI HUD、路演 WPM 教练、sEMG 呼吸专注等 12 方向的可行性/隐私/硬件评分 |
| [Project Aria Gen 2 调研与迁移分析](docs/project-aria-migration-analysis.md) | Aria Gen 1/2 vs Meta Display 传感器对比、三维迁移矩阵、`projectaria_tools` v2.4.1 & 14 Skills 拆解 |
| [开发路线图 v2](docs/roadmap.md) | Phase 0–5 阶段划分、模块落点与验收标准 |
| [技术路线与架构边界](docs/architecture.md) | Web Apps / DAT SDK / Visor+VDK 的信任模型差异与能力边界 |
| [产品设计红线（PRD 骨架）](docs/product-design.md) | 600×600 加色显示、≤ 40 字/屏、20° FOV 与 Neural Band 交互基线 |
| [HUD 光学设计系统](docs/hud-design-system.md) | Phidias 暖赤陶/象牙白体系在加色波导屏上的适配规范与触觉震动词典 |
| [真机连接与排障指南](docs/hardware-connection-guide.md) | Type-C 仅充电原理、Pixel 8 Pro ADB / Visor v3.2.0 / DAT `DisplayAccess` / Network Door `:7333` |
| [环境搭建手册](docs/environment.md) | Java/Gradle/Android SDK/Python `.venv` 与已知构建坑 |
| [AI Agent 开发守则](docs/agent-guide.md) | 开发红线、API 查证优先级与提交约定 |

### 架构决策记录（`docs/decisions/`）
- [ADR-0001：EgoWear OS 双栈架构与连接适配器策略](docs/decisions/0001-egowear-dual-stack-architecture.md)
- [ADR-0002：Phidias 品牌体系在 600×600 加色光学微显示上的 HUD 设计红线](docs/decisions/0002-phidias-additive-hud-design-rules.md)
- [ADR-0003：Mnesis Bee 隐私优先架构与零原始音频留存约束](docs/decisions/0003-privacy-first-ephemeral-audio-bee.md)
- [ADR-0004：具身遥操驾驶舱与 DepthCrafter × SpatialForge 4DGS 扫描管线集成](docs/decisions/0004-embodied-teleop-and-4dgs-integration.md)
- [ADR-0005：Project Aria MPS 兼容桥接与双轨数据契约决策](docs/decisions/0005-project-aria-compatibility-bridge.md)

---

## 🧩 应用与工具矩阵

| 模块路径 | 对应产品线 / 职能 | 核心能力 |
|---|---|---|
| [`apps/spatial_ai/`](apps/spatial_ai/README.md) | 空间识别与找物 | CPU 物体检测、相对深度、会话记忆、FakeVisor 和实验性 ADB 输入输出 |
| `apps/shared/` | 公共双模底座 | `connect_auto`（fake/adb/network）、`probe_adb_visor_status`、Phidias HUD 主题与 `≤ 40` 字校验、可插拔 AI Provider |
| [`apps/design-showcase/`](apps/design-showcase/README.md) | 光学设计画廊 | 零依赖 `600×600` `mix-blend-mode: screen` 透视模拟、五大场景交互与红线检测 |
| [`apps/robotics-cockpit/`](apps/robotics-cockpit/README.md) | 产品线 A · 具身遥操 | AIRBOT 12-DOF 仿真/`rosbridge`、LeRobot Episode 盲操采集与过载声光震动告警 |
| [`apps/gsplat-scanner/`](apps/gsplat-scanner/README.md) | 产品线 B · 4DGS 扫描 | 3×12 球面扇区覆盖引导、拉普拉斯清晰度/角速度门控与 `transforms.json` 导出 |
| [`apps/vision-copilot/`](apps/vision-copilot/README.md) | 产品线 C · 识物与寻物 | 第一视角 VLM 识物（< 40 字回显）+ SQLite FTS5 空间物品记忆检索 |
| [`apps/mnesis-bee/`](apps/mnesis-bee/README.md) | 产品线 D · Mnesis Bee | 零原始音频落盘对话抽取（待办 / `.ics` 日程 / 好物雷达 / CRM）+ Daily Digest |
| [`apps/fun-lab/`](apps/fun-lab/README.md) | 脑洞实验室（P0 孵化） | 舞台 MIDI/FLOW 8 提词、路演 WPM 语速教练、sEMG 呼吸番茄钟与手势标定 |
| [`apps/aria-bridge/`](apps/aria-bridge/README.md) | Project Aria 兼容桥接 | 将 Display / `gsplat-scanner` 会话导出为 `projectaria_tools` v2.4.1 MPS 标准目录 + 差异标注 |
| [`apps/mission-control/`](apps/mission-control/README.md) | 全栈研发中控台 | FastAPI（`:8765`）三模目标切换、⚡ 即时直投真机镜片、五大应用一键推流与硬件体检 |
| `tools/` | 工程运维脚本 | `fake_visor_daemon.py`（PTY 守护 `:8099`）与 `doctor.py`（ADB/Visor/蓝牙/MIDI/Ollama 诊断） |

---

## 两条核心技术路线一张表

| 维度 | Web Apps（官方） | DAT SDK（官方） | Visor + VDK（第三方） |
|---|---|---|---|
| 栈 | HTML/JS（React/Vite） | Swift 26.4+ / Kotlin 2.2+ | Kotlin / Python / TS / JSON-RPC / MCP |
| 运行 | 眼镜浏览器 | 手机原生 App | Android 手机 + 局域网 |
| 相机/麦克风 | ❌ | ✅ | ✅ 1080p Wi-Fi Direct |
| 屏幕 | 600×600 网页视口 | 组件化布局 API | 自定义布局 + Briefing 卡片 + 提词器 |
| Neural Band | 方向键 + Enter | `mwdat-inputs` | 原始 sEMG + `band.buzz` 震动 |
| 模拟器 | Chrome 键盘 | MockDeviceKit | `visor fake` 浏览器模拟器 |
| 合规 | 可上架 | 可上架 | 仅自用/小范围内测 |

---

## 本地仓库（统一工作区）

```text
~/Documents/GitHub/meta-glasses-lab/
├── apps/                             ← EgoWear OS 应用集群、Aria 兼容桥与共享底座
├── docs/                             ← 实测指南、战略规划、12 脑洞、Aria 调研、路线图与 ADR
├── tools/                            ← FakeVisor 守护与硬件诊断脚本
├── repos/
│   ├── meta-wearables-dat-android    ← github.com/NeXT-Scene/meta-wearables-dat-android (submodule / fork)
│   ├── visor                         ← github.com/NeXT-Scene/visor (submodule / fork)
│   └── visor-kit                     ← github.com/NeXT-Scene/visor-kit (submodule / fork)
├── .cursor/rules/                    ← DAT 官方 AI 规则 ×15
├── .mcp.json                         ← vdk-docs MCP
└── .venv/                            ← visor-kit Python 客户端（已装）
```

> 注：`meta-wearables-dat-ios` 仅保留 GitHub fork（`NeXT-Scene/meta-wearables-dat-ios`），本地已精简移除，专注 Android / Visor 开发。所有 submodule 均配 `upstream`，可通过 `git submodule foreach "git fetch upstream"` 同步官方更新。

## 已验证的状态（可跳过重跑）

```bash
# DAT 官方：Android 全量配置成功（含 DisplayAccess 示例已装至 Pixel 8 Pro）
(cd repos/meta-wearables-dat-android && ./gradlew :samples:assembleDebug)

# Visor：APK 产出 + CLI 产出
(cd repos/visor && ./gradlew :app:assembleDebug)          # → app/build/outputs/apk/debug/app-debug.apk (92M)
(cd repos/visor-kit && ./gradlew :cli:installDist)        # → tools/cli/build/install/visor/bin/visor

# 无真机：FakeVisor + Python 客户端
make fake-start
.venv/bin/python -c "import asyncio, visor_kit; asyncio.run((lambda: visor_kit.connect_fake(8099))())"

# 真机：Pixel 8 Pro（3A231FDJG0008A）已预装官方签名 Visor v3.2.0 Release APK 与 DisplayAccess v1.0
make doctor
make visor-status
```

## AI 辅助工具链

| 工具 | 已注册 |
|---|---|
| Claude Code → Meta 文档 MCP | `meta-wearables`（Connected） |
| Claude Code → DAT MockDeviceKit | `mockdevice`（Connected） |
| Claude Code → VDK 离线文档 | `vdk-docs`（待 approve） |
| Hermes / Cursor → 官方文档 | `~/.hermes/config.yaml` + `~/.cursor/mcp.json` |
| DAT 官方 AI 规则 | `mwdat-android` + `.cursor/rules/` ×15（android & ios） |

⚠️ `visor agents` 有 upstream bug（`Docs.kt` 递归 → `StackOverflowError`），不要当环境问题排查；AI 指引改用 `visor docs-mcp` 或直接读仓库 md。

## 下一步

1. **立即开测：** 先看 [**本地联调与真机实测指南**](docs/testing-and-live-guide.md) 完成 Pixel 8 Pro Visor 3 分钟激活，再打开 `http://127.0.0.1:8765/` 使用「⚡ 即时直投」。
2. **战略与架构：** 阅读 [全景产品战略 v2](docs/product-strategy-v2.md)、[Project Aria 迁移分析](docs/project-aria-migration-analysis.md) 与 [开发路线图 v2](docs/roadmap.md)。
3. **眼镜端配对提醒：** 首次在 Visor 内需由你手动登录 Meta 账号完成眼镜密钥配对（agent 不代填凭据）。
