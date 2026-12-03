# Meta Ray-Ban Display (`greatwhite`) 真机与双模连接指南

> 适用对象：Mnesis EgoWear OS / `meta-glasses-lab` 开发者
> 参考设备：Meta Ray-Ban Display（代号 `greatwhite`）+ Neural Band + Pixel 8 Pro（`husky`, Serial `3A231FDJG0008A`）

---

## 1. 为什么零售版 `greatwhite` 用 Type-C 连 Mac 只能充电，不走 ADB 也不出画面？

很多开发者首次把 Meta Ray-Ban Display 的充电线 / 充电盒 Type-C 插到 Mac 上时，会发现系统既没有识别到 `adb devices`，也没有外接显示器信号，只能充电。这是**硬件安全熔丝与零售固件策略**导致的正常现象，并非线材或 Mac 端口故障：

| 机制层 | 零售版 `greatwhite` 实际行为 | 对开发者的影响 |
|---|---|---|
| **芯片启动链 & 熔丝** | 高通 Aurora / Android 14（`user` / `release-keys`），QFPROM 熔丝已烧录 + AVB 2.0 + TrustZone + 严格 SELinux | 不存在公开 Root / 刷机 / 解锁 Bootloader 通道 |
| **USB Gadget 策略** | 零售版 `sys.usb.config` 在非工程签名下屏蔽 `adb`、`mtp`、`uvc` 等数据接口，仅保留 USB PD / 5V 充电协商 | Mac `adb devices` 为空，`ioreg` 即使出现设备也无 ADB 接口 |
| **光学显示通道** | 右眼 600×600 波导加色微显仅由眼镜内部系统服务驱动，USB-C 不支持 DisplayPort Alt-Mode 视频输入 | 无法把眼镜当成 Mac 的 Type-C 便携屏直连 |
| **隐私 LED 硬锁** | 相机/录像触发时镜框 LED 硬件级常亮 | 无法通过软件关闭隐私灯 |

> **核心结论**：Mac 不能直接用 USB-C 调试或投屏零售版 `greatwhite`。必须把 **Mac（或算力主机）→ Pixel 8 Pro（手机宿主）→ 眼镜** 作为标准链路，或通过 **FakeVisor (`:8099`)** 在 Mac 上本地闭环开发。

---

## 2. 四种合法连接路径

### 路径 A：无真机双模开发 — FakeVisor (`:8099`)

适合所有 HUD 布局、Neural Band 手势模拟、AI Vision/Audio 管线验证：

```bash
# 启动持久化 PTY 守护进程（默认端口 8099）
make fake-start
# 或：
.venv/bin/python tools/fake_visor_daemon.py start --port 8099

# 打开浏览器查看 600×600 右眼模拟画布 & Briefing 卡片
open http://127.0.0.1:8099/display
```

Python 代码统一使用 `apps/shared/connector.py`：

```python
from apps.shared.connector import connect_auto

async with await connect_auto(mode="fake", port=8099) as visor:
    status = await visor.call("glasses.status")
```

> ⚠️ 注意：`visor fake` 是交互式 REPL，如果不用 PTY 直接后台运行，stdin 收到 EOF 会立刻退出。务必通过 `tools/fake_visor_daemon.py`（底层使用 `pty.openpty()`）守护运行。

---

### 路径 B：Pixel 8 Pro (`3A231FDJG0008A`) — USB / 无线 ADB (`connect_adb`)

真机完整能力（1080p 相机流、真实 Neural Band 原始 sEMG + 震动、真实 600×600 显示）通过 **Pixel 8 Pro 上的 Visor App** 转发到 Mac：

#### 1) USB ADB 连接（最稳、延迟最低）
1. Pixel 8 Pro 开启 **Developer Options → USB Debugging**，通过数据线连接 Mac。
2. 确认设备已授权：
   ```bash
   adb devices -l
   # 期望看到: 3A231FDJG0008A device usb:... product:husky ...
   ```
3. 确认手机端已安装 **官方签名 Release 版 Visor**（包含完整 Meta Client Tokens；当前已预装 `v3.2.0` `versionCode=30200`；请勿使用本地无 token 的 debug 包覆盖，否则 Meta 登录会失败）：
   - 首次激活：在 Pixel 8 Pro 上打开 **Visor** → 登录 Meta 账号配对 `Meta RB Display 0006` + `Meta Band 00FV` → **Settings → Advanced → 开启 Developer mode**。
   - **单会话互斥重要提示**：官方 Meta AI App（`com.facebook.stella`）与第三方 Visor（`com.macedonga.visor`）**不能同时持有眼镜的活动连接会话**。切到 Visor 极客栈开发时，请先在 Visor 中接管眼镜会话并开启 Developer mode（必要时停止 Meta AI 后台占用）；反之验证官方 DAT SDK 示例（如已预装的 `DisplayAccess` / `com.meta.wearable.dat.externalsampleapps.displayaccess`）时，保持 `com.facebook.stella` 在线（注意：官方 DAT 连真机需 Meta Developer Portal 的 `mwdat_application_id` / `mwdat_client_token`，未填 token 时也可先用 `DisplayAccess` 内置 MockDeviceKit 预览）。
   - 验证手机侧监听状态：
     ```bash
     make visor-status
     # 或：
     JAVA_HOME=/opt/homebrew/opt/openjdk@17 repos/visor-kit/tools/cli/build/install/visor/bin/visor -s 3A231FDJG0008A status
     ```
     当手机开启 Developer mode 后，`localabstract:visor-kit` 会进入监听状态，`make doctor` 中的 `adb_pixel` 将显示 `LISTENING`。
4. Python 连接（`visor_kit` 自动执行 `adb forward tcp:0 localabstract:visor-kit`）：
   ```python
   from apps.shared.connector import connect_auto

   async with await connect_auto(mode="adb", serial="3A231FDJG0008A") as visor:
       print(await visor.call("glasses.status"))
   ```

#### 2) 无线 ADB 连接（摆脱手机 USB 线，适合机器人遥操作 / 走动测试）
```bash
# 方式 1（Android 11+ 原生无线调试，无需插线）：
# 在 Pixel 8 Pro「开发者选项 → 无线调试 → 使用配对码配对设备」获取 IP:Port 与 6 位配对码
adb pair <pixel-ip>:<pair-port>
adb connect <pixel-ip>:<debug-port>

# 方式 2（先插一次 USB 切到 TCP/IP 5555）：
adb -s 3A231FDJG0008A tcpip 5555
adb connect <pixel-ip>:5555
```

之后传 `serial="<pixel-ip>:5555"` 给 `connect_auto(mode="adb", serial="...")` 即可。

---

### 路径 C：局域网 Network Door (`:7333`)

当 Mac 与 Pixel 8 Pro 在同一局域网下，且不希望走 ADB 时，可开启 Visor 的 **Network Door**（WebSocket JSON-RPC）：

1. 在 Pixel 8 Pro 的 Visor App 中开启 **Network Door**，记录本机局域网 IP（如 `192.168.1.42`）、端口 `7333` 与生成的 **Client Bearer Token**。
2. 在 Mac 端配置环境变量或显式传入 `connect_auto`：
   ```bash
   export VISOR_MODE=network
   export VISOR_NETWORK_URL="ws://192.168.1.42:7333/rpc"
   export VISOR_NETWORK_TOKEN="<your-bearer-token>"
   ```
   ```python
   from apps.shared.connector import connect_auto

   async with await connect_auto(
       mode="network",
       url="ws://192.168.1.42:7333/rpc",
       token="<your-bearer-token>",
   ) as visor:
       print(await visor.call("glasses.status"))
   ```
3. **Scope 权限提示**：与 ADB/Fake（默认拥有全部 scope）不同，Network Door 仅持有你在 Visor App 中授予该 Token 的 scopes（如 `display`、`band`、`camera`、`conversations`），未授权调用会返回 `VisorError(code="scope_denied")`。

---

### 路径 D：眼镜浏览器（`600×600 Web App`）

官方 Web Apps 路线及轻量级可视化页面可以直接在眼镜端浏览器打开（纯黑 `#000000` 自动变透明）：

1. 运行 `make doctor` 查看 Mac 局域网 IP（例如 `192.168.1.10`）。
2. 在 Mac 启动本地 Web 服务（如 `python -m http.server 8080` 或 FastAPI 应用）。
3. 在眼镜浏览器或通过 Visor 打开 `http://<mac-lan-ip>:8080/`。
4. 页面遵循 `viewport <= 640px` 自动切换为 **600×600 纯黑全屏加色模式**，并通过方向键 + Enter 响应 Neural Band 滑动与捏合。
5. 若网页需通过 TypeScript VDK 控制硬件，页面中使用 `Visor.connectGlasses()`，并在手机端 `Visor > Settings > Apps > <your-app> > Visor access` 中授权。

---

## 3. 工作台本地外设与 AI 底座自检

本工作区除眼镜链路外，还服务于 **MIDI 舞台提词/音画联动**、**FLOW 8 音频采集**、**Logitech BRIO 桌面第一视角替身相机** 与 **Ollama 本地大模型**：

```bash
make doctor
# 或 JSON 模式：
.venv/bin/python tools/doctor.py --json
```

常见外设与服务排查：
- **Behringer FLOW 8（USB 10-in/4-out 调音台）**：用于舞台/实验室高质量低延迟音频流输入（替代或增强眼镜麦克风）。
- **Logitech BRIO（USB 4K 摄像头）**：无真机时用于桌面视觉/机器人遥操作/4DGS 调试的视频源替身。
- **USB MIDI 键盘/控制器（如 M-Audio Keystation 61 MK3、AKAI MPK Mini Mk II）**：用于音乐人舞台 HUD 节拍/和弦/翻页触发联调。
- **Ollama (`http://127.0.0.1:11434`)**：若本机尚无已拉取模型（`models: []`），`apps/shared/ai_provider.py` 会自动无缝降级到 `OfflineFallbackProvider`（支持文本摘要与 Pillow 图像特征离线分析），不影响离线测试与演示；有需要时可执行 `ollama pull qwen2.5vl:7b` 开启本地视觉推理。
