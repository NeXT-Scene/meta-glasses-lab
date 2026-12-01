# NeXT-Scene / meta-glasses-lab

Meta Ray-Ban Display（代号 `greatwhite`）智能眼镜开发工作区。覆盖**官方两条路**（Web Apps / DAT SDK）与**第三方一条路**（Visor + VDK），给出选型、架构、产品设计与开发流程，供 Codex / Antigravity / Claude Code 自助开发。

## 两条路线一张表

| 维度 | Web Apps（官方） | DAT SDK（官方） | Visor + VDK（第三方） |
|---|---|---|---|
| 栈 | HTML/JS（React/Vite） | Swift 26.4+ / Kotlin 2.2+ | Kotlin / Python / TS / JSON-RPC / MCP |
| 运行 | 眼镜浏览器 | 手机原生 App | Android 手机 + 局域网 |
| 相机/麦克风 | ❌ | ✅ | ✅ 1080p Wi-Fi Direct |
| 屏幕 | 600×600 网页视口 | 组件化布局 API | 自定义布局 + Briefing 卡片 + 提词器 |
| Neural Band | 方向键 + Enter | `mwdat-inputs` | 原始 sEMG + 震动 |
| 模拟器 | Chrome 键盘 | MockDeviceKit | `visor fake` 浏览器模拟器 |
| 合规 | 可上架 | 可上架 | 仅自用/小范围 |

## 本地仓库（统一工作区）

```
~/Documents/GitHub/meta-glasses-lab/
├── repos/
│   ├── meta-wearables-dat-android  ← github.com/NeXT-Scene/meta-wearables-dat-android (submodule / fork)
│   ├── visor                       ← github.com/NeXT-Scene/visor (submodule / fork)
│   └── visor-kit                   ← github.com/NeXT-Scene/visor-kit (submodule / fork)
├── .cursor/rules/                  ← DAT 官方 AI 规则 ×15
├── .mcp.json                       ← vdk-docs MCP
└── .venv/                          ← visor-kit Python 客户端（已装）
```

> 注：`meta-wearables-dat-ios` 仅保留 GitHub fork（`NeXT-Scene/meta-wearables-dat-ios`），本地已精简移除，专注 Android / Visor 开发。所有 submodule 均配 `upstream`，可通过 `git submodule foreach "git fetch upstream"` 同步官方更新。

## 已验证的状态（可跳过重跑）

```bash
# DAT 官方：Android 全量配置成功
(cd repos/meta-wearables-dat-android && ./gradlew :samples:assembleDebug)

# Visor：APK 产出 + CLI 产出
(cd repos/visor && ./gradlew :app:assembleDebug)          # → app/build/outputs/apk/debug/app-debug.apk (92M)
(cd repos/visor-kit && ./gradlew :cli:installDist)        # → tools/cli/build/install/visor/bin/visor

# 无真机：FakeVisor + Python 客户端
repos/visor-kit/tools/cli/build/install/visor/bin/visor fake --port 8099
.venv/bin/python -c "import visor_kit; v = await visor_kit.connect_fake(8099); print(await v.call('glasses.status'))"

# 真机：Pixel 8 Pro 已装 Visor（3A231FDJG0008A）
adb -s 3A231FDJG0008A install -r repos/visor/app/build/outputs/apk/debug/app-debug.apk
```

## AI 辅助工具链

| 工具 | 已注册 |
|---|---|
| Claude Code → Meta 文档 MCP | `meta-wearables`（Connected） |
| Claude Code → DAT MockDeviceKit | `mockdevice`（Connected） |
| Claude Code → VDK 离线文档 | `vdk-docs`（待 approve，见下方） |
| Hermes / Cursor → 官方文档 | `~/.hermes/config.yaml` + `~/.cursor/mcp.json` |
| DAT 官方 AI 规则 | `mwdat-android` + `.cursor/rules/` ×15（android & ios） |

⚠️ `visor agents` 有 upstream bug（`Docs.kt` 递归 → `StackOverflowError`），不要当环境问题排查；AI 指引改用 `visor docs-mcp` 或直接读仓库 md。

## 下一步

1. 在 Codex / Antigravity 启动开发前，先跑通 **Hackathon 0**（见 `docs/roadmap.md`）。
2. 眼镜侧：开发者模式 → Meta AI App 版本号连击 5 次 → **Developer mode apps**。
3. 真机配对：首次需你手动登录 Meta 账号取设备密钥（agent 不代填凭据）。