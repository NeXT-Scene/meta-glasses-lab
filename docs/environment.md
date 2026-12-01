# 环境搭建（已实测通过，可照抄）

## 前置

| 依赖 | 版本 | 位置 |
|---|---|---|
| Java | 17 | `/opt/homebrew/opt/openjdk@17` |
| Gradle | 9.7.1（wrapper 自动下载） | — |
| Android SDK | 已装 | `~/Library/Android/sdk` |
| Xcode | 26.x（DAT iOS 需要 26.4+） | App Store |
| Python | 3.11（项目 `.venv`） | `~/hermes-workspace/meta-rayban-dev/.venv` |
| Node | 24.x | 系统 |
| 设备 | Pixel 8 Pro（Android 13, husky, `3A231FDJG0008A`） | adb |

## 一、官方 DAT 仓库

```bash
mkdir -p ~/hermes-workspace/meta-rayban-dev && cd ~/hermes-workspace/meta-rayban-dev
git clone https://github.com/NeXT-Scene/meta-wearables-dat-android
git clone https://github.com/NeXT-Scene/meta-wearables-dat-ios
# upstream 同步
git -C meta-wearables-dat-android remote add upstream https://github.com/meta/meta-wearables-dat-android
git -C meta-wearables-dat-ios     remote add upstream https://github.com/meta/meta-wearables-dat-ios
```

### AI 辅助插件（在项目根目录跑，别在子目录）

```bash
cd ~/hermes-workspace/meta-rayban-dev
bash meta-wearables-dat-android/install-skills.sh claude     # → mwdat-android 插件 + mockdevice MCP
bash meta-wearables-dat-android/install-skills.sh cursor     # → .cursor/rules/ ×15
bash meta-wearables-dat-ios/install-skills.sh claude         # iOS 插件
bash meta-wearables-dat-ios/install-skills.sh cursor
ls .cursor/rules | wc -l   # 应为 15
```

### 官方文档 MCP（免鉴权）

```bash
claude mcp add --transport http meta-wearables https://mcp.developer.meta.com/wearables
claude mcp list | grep meta    # → ✔ Connected
```

Hermes：`~/.hermes/config.yaml` → `mcp_servers.meta-wearables.url`。
Cursor：`~/.cursor/mcp.json` → `mcpServers.meta-wearables.url`。

## 二、Visor + visor-kit

```bash
unset NO_PROXY no_proxy     # 关键：否则 gh 打到 Clash fake-ip（198.18.x）超时
gh repo fork macedonga/visor     --org NeXT-Scene --clone=false
gh repo fork macedonga/visor-kit --org NeXT-Scene --clone=false
git clone https://github.com/NeXT-Scene/visor      && git -C visor      remote add upstream https://github.com/macedonga/visor
git clone https://github.com/NeXT-Scene/visor-kit  && git -C visor-kit  remote add upstream https://github.com/macedonga/visor-kit
```

### 构建（两个仓库都要 local.properties！）

```bash
export JAVA_HOME=/opt/homebrew/opt/openjdk@17
SDK="$HOME/Library/Android/sdk"
echo "sdk.dir=$SDK" > visor/local.properties
echo "sdk.dir=$SDK" > visor-kit/local.properties     # 漏了必炸：visor 把 visor-kit 当 included build

(cd visor && ./gradlew :app:assembleDebug)     # 242 tasks, ~4m40s 首跑
(cd visor-kit && ./gradlew :cli:installDist)   # → tools/cli/build/install/visor/bin/visor
```

### 无真机开发

```bash
visor-kit/tools/cli/build/install/visor/bin/visor fake --port 8099
# Display 模拟器: http://127.0.0.1:8099/display   (600×600)
# RPC: ws://127.0.0.1:8099/rpc   MCP: http://127.0.0.1:8099/mcp
```

⚠️ `visor fake` 是交互式 REPL，**stdin 为管道/EOF 时立即退出**。后台启动必须用 PTY（`terminal(pty=true, background=true)`），起完先 `curl -I http://127.0.0.1:8099/display` 返回 200 再继续，别信进程还在。

### Python 客户端

```bash
python3 -m venv .venv
.venv/bin/pip install "./visor-kit/clients/python[network]"
```

```python
import asyncio, visor_kit
async def main():
    v = await visor_kit.connect_fake(8099)          # 或 connect_adb("3A231FDJG0008A") / connect_network(url, token)
    print(await v.call("glasses.status"))
    await v.close()
asyncio.run(main())
```

实测返回：`{'paired': True, 'link': 'connected', 'model': 'Fake glasses', 'display': True, 'battery': 80, 'worn': True, ...}`

### 真机部署

```bash
adb devices
adb -s 3A231FDJG0008A install -r visor/app/build/outputs/apk/debug/app-debug.apk
# 首次打开 Visor → 手动登一次 Meta 账号取设备密钥（agent 不代填）
```

## 已知坑

| 现象 | 原因 | 处理 |
|---|---|---|
| `gh api` dial tcp 198.18.x timeout | `NO_PROXY=*` 使 gh 直连，DNS 落到 Clash fake-ip | `unset NO_PROXY no_proxy` |
| visor-kit 报 `SDK location not found` | included build 缺 local.properties | 两个仓库都写 |
| `visor fake` 端口没监听 | 后台 stdin EOF | PTY 启动 |
| `visor agents` StackOverflowError | upstream `Docs.kt` 资源递归 bug | 改用 `visor docs-mcp` |
| install-skills.sh `access rights` 报错 | GitHub archive 下载被墙 | 但 cursor 规则已写完，`ls .cursor/rules` 核实 |