# Agent Guide — 给 Codex / Antigravity / Claude Code 的项目说明

> 原拟为根目录 `AGENTS.md`，因该文件名受系统保护而改用本文档；各 AI 工具侧链到本文件即可。

## 这个仓库是什么

NeXT Scene 的 Meta Ray-Ban Display 眼镜开发工作区：规划、产品设计、文档。**代码不在本仓库**，在四个 fork 里：

| 目录（本地） | GitHub | 用途 |
|---|---|---|
| `../meta-rayban-dev/meta-wearables-dat-android` | NeXT-Scene/meta-wearables-dat-android | 官方 DAT SDK（Android/Kotlin） |
| `../meta-rayban-dev/meta-wearables-dat-ios` | NeXT-Scene/meta-wearables-dat-ios | 官方 DAT SDK（iOS/Swift） |
| `../meta-rayban-dev/visor` | NeXT-Scene/visor | 第三方 Android 客户端（协议接管） |
| `../meta-rayban-dev/visor-kit` | NeXT-Scene/visor-kit | VDK：Python/TS/Kotlin 客户端 + CLI + MCP |

## 开工前必读

1. `docs/architecture.md` — DAT 与 Visor 的边界，选错方向等于重写。
2. `docs/environment.md` — 构建命令与已知坑（都实测过）。
3. `docs/roadmap.md` — 当前阶段与验收标准。
4. `docs/product-design.md` — 600×600 设计红线。

## 硬约束（违反即返工）

- 屏幕 **600×600，纯黑 = 透明**：深底 + 高对比亮色，单屏无滚动，正文 ≥ 24px 等效，字数 ≤ 40/屏。
- 输入只有 **方向键 + Enter**（Neural Band 捏合 = Enter）。不要设计滑动手势作为主路径。
- 官方 Web Apps **拿不到**相机、麦克风、文本输入。
- 真机调试用 `adb -s 3A231FDJG0008A`（Pixel 8 Pro，已装 Visor）。
- 无真机时用 `visor fake` + `http://127.0.0.1:8099/display`；`visor fake` 必须 PTY 启动。
- 不要承诺 root/越狱：零售固件 AVB + QFPROM 锁死，可行路径是协议接管。

## API 查证优先级（别猜 API）

1. `meta-wearables` MCP（官方 DAT / Web Apps 文档）
2. `vdk-docs` MCP（VDK 全量离线文档，`visor docs-mcp`）
3. 仓库内 `docs/`、`samples/`、`.cursor/rules/`

## 提交约定

- 一阶段一 PR，PR 描述引用 `docs/roadmap.md` 的 Phase 编号。
- 改动 DAT fork 时保留 `upstream` 可 fast-forward；不要 squash 上游历史。
- 新增产品决策写进 `docs/decisions/NNNN-title.md`（ADR 短格式：背景 / 决定 / 后果）。