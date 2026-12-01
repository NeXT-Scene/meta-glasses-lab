# 开发路线图（给 Codex / Antigravity 的任务分解）

> 每个阶段产出可在本仓库 `apps/` 或独立仓库落地；建议一阶段一个 PR。

## Phase 0 · 环境与工具链（已完成 ✅）

- DAT android/ios fork 与本地构建通过；AI 插件（Claude/Cursor 规则、MockDeviceKit MCP）装好。
- Visor APK 已构建并安装到 Pixel 8 Pro；FakeVisor + Python 客户端连通。

## Phase 1 · Hackathon 0：Hello HUD（1–2 天）

目标：在 **FakeVisor 浏览器模拟器** 上跑通端到端最小链路。

- `apps/hello-hud/`：纯 HTML 单文件 Web App，600×600 深色 UI，方向键导航 + Enter 确认。
- 用 `visor fake` 的 Display 模拟器验收；键盘 = 手势。
- 验收：浏览器打开即呈现 3 屏卡片，键盘可全程操作。

## Phase 2 · Briefing 卡片注入（Visor 路线，2–3 天）

- 用 visor-kit Python 客户端写脚本：向 Briefing 注入自定义卡片（JSON）。
- `apps/briefing-cards/`：数据来源（Google Calendar / 天气 API）→ 卡片渲染 → 定时刷新。
- 验收：`visor fake` 中 Briefing 出现自定义卡片；真机 Pixel 8 Pro + Visor 上复现。

## Phase 3 · 第一视角视觉管线（Visor 路线，3–5 天）

- `visor live` 1080p 流 → 本地 VLM（Ollama / LM Studio）→ 识别结果写回屏幕卡片。
- `apps/vision-pipeline/`：Python async 管线，支持拍照触发（捏合手势 → `camera.photo`）。
- 验收：端到端延迟 < 3s；识别结果在模拟器屏上可见。

## Phase 4 · 官方化移植（DAT 路线，1–2 周）

- 把 Phase 1–3 验证过的交互照搬到 DAT Android 示例 App（Kotlin, `mwdat-display` + `mwdat-camera`）。
- 目标：上架可行性评估 + TestFlight/内测分发准备。
- 验收：Meta 开发者后台项目建立，MockDeviceKit 全交互通过，真机调试通过。

## Phase 5 · Neural Band 深度玩法（可选）

- 原始 sEMG 手势自定义映射（双击 = 拍照，旋转 = 翻页）。
- 手腕运动数据 → 自定义触发器。

## 任务分配建议

| 任务 | 工具 |
|---|---|
| Phase 1–2 前端/卡片 | Codex（JS/Python 为主） |
| Phase 3 视觉管线 | Antigravity（多文件重构 + 异步管线） |
| Phase 4 DAT 移植 | Antigravity（Kotlin/Swift 大工程） |
| 所有阶段的 API 查证 | meta-wearables MCP + vdk-docs MCP |