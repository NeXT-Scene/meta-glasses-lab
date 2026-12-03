# Meta Ray-Ban Display 本地联调与真机实测指南

> **先给直接答案：**
> 1. **在本地输入文字或点按钮，能不能马上在 Meta Ray-Ban Display 眼镜里看到？**
>    **能！** 只要把中控台顶部目标切换为 **`真机 Pixel 8 Pro (ADB)`**（或 **`真机局域网 (Visor :7333)`**），且 Pixel 8 Pro 上的 Visor 已开启 Developer mode，你在 Mac 电脑浏览器打字或点按钮后，**约 1 秒内就会直接出现在你右眼的真实镜片上**（同时可触发语音播报与 Neural Band 手腕震动）。
> 2. **这些网址是在本地电脑浏览器打开吗？**
>    **是的。** `http://127.0.0.1:8765/`、`http://127.0.0.1:8099/display`、`http://127.0.0.1:8765/design-showcase/` 全部在 **Mac 本机浏览器** 打开；它们是你操控和预览眼镜画面的“工作台”，真实眼镜镜片接收的是 Pixel 8 Pro 通过蓝牙低功耗/Wi-Fi Direct 转发过去的原生 600×600 HUD、Briefing 卡片与提词器信号。

---

## 1. 一张图看懂：电脑浏览器 vs 手机 vs 眼镜真实镜片

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│ 1. 你的 Mac 电脑浏览器（全部 127.0.0.1 网址都在这里打开）                        │
│                                                                             │
│  • http://127.0.0.1:8765/                 ← 研发中控台（输入文字/点按钮发指令） │
│  • http://127.0.0.1:8099/display          ← FakeVisor 模拟器（无真机时预览屏） │
│  • http://127.0.0.1:8765/design-showcase/ ← Phidias 光学画廊（背景透视调色）   │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │ 发送指令到 FastAPI 后端 (:8765)
                 ┌─────────────────┴─────────────────┐
                 ▼                                   ▼
   【模式 A · 本地模拟预览】              【模式 B · 真机实测（秒现镜片）】
   http://127.0.0.1:8099/rpc            adb forward → Pixel 8 Pro (3A231FDJG0008A)
   （Mac 本地 FakeVisor 虚拟眼镜）        上的 Visor v3.2.0（或局域网 :7333）
                 │                                   │
                 ▼                                   ▼ 蓝牙 LE / Wi-Fi Direct
   显示在 Mac 浏览器右栏窗口中             真实 Meta Ray-Ban Display 0006 右眼镜片
   （`:8099/display` 600×600 画布）        + Meta Band 00FV 腕带震动 + 镜框语音播报
```

> **补充说明（与官方 Web Apps 路线的区别）：**
> 只有当你按 [`docs/hardware-connection-guide.md`](hardware-connection-guide.md) 路径 D 在眼镜内置浏览器里访问 Mac 局域网 IP（如 `http://<mac-lan-ip>:8080/`）时，才是“眼镜打开网页”；平时做 **Visor + VDK** 联调时，所有 `127.0.0.1` 网页一律在 **Mac 电脑浏览器** 打开。

---

## 2. Pixel 8 Pro 真机首次激活（3 分钟完成）

> **⚠️ 单会话互斥铁律（必看）：**
> 官方 **Meta AI App（`com.facebook.stella`）** 与第三方 **Visor（`com.macedonga.visor`）** **不能同时持有眼镜的活动蓝牙会话**。
> - 走 **Visor 极客全能力路线**（即时直投、1080p 视频流、自建大模型、Mnesis Bee、sEMG 震动）→ 必须在 **Visor** 中连接眼镜并开启 Developer mode（必要时在手机系统设置里强行停止或断开 Meta AI 后台占用）。
> - 走 **官方 DAT SDK 路线**（已预装的 `DisplayAccess` 示例 App）→ 需保持官方 **Meta AI** 在线。

### 2.1 手机端已完成与待你操作的 3 步

Pixel 8 Pro（序列号 `3A231FDJG0008A`）已通过 USB 连上 Mac，且本仓库已帮你卸载无 Token 的旧 debug 包并预装了**官方签名 Release 版 Visor（`v3.2.0`, `versionCode=30200`）**。你只需完成以下 **3 步首次激活**：

1. **打开 Visor 并登录 Meta 账号：**
   在 Pixel 8 Pro 桌面打开 **Visor** App，使用你的 Meta 账号登录（agent 不代填凭据）。
2. **接管配对眼镜与腕带：**
   在 Visor 引导页配对已在线的 **`Meta RB Display 0006`** 与 **`Meta Band 00FV`**（若提示被 Meta AI 占用，先在手机「设置 → 应用 → Meta AI」点强行停止，再回到 Visor 重试）。
3. **开启 Developer mode（打开监听门）：**
   进入 Visor App → **Settings → Advanced → 打开 Developer mode**。
   - 若打算无线走动测试（不插 USB 线），顺手打开 **Network Door** 并记下手机局域网 IP（端口 `7333`）与 **Bearer Token**。

### 2.2 Mac 端一句话验证真机是否就绪

在仓库根目录执行下面任一命令：

```bash
# 方式 1：快速查看 Pixel 8 Pro 上 Visor 监听状态
make visor-status

# 方式 2：全套体检（ADB 在线、Visor 版本与监听、蓝牙设备、Meta AI 冲突、MIDI/Ollama）
.venv/bin/python tools/doctor.py
```

- 当输出中 `adb_pixel` 显示 **`LISTENING`**，或刷新中控台 `http://127.0.0.1:8765/` 顶部横幅变成绿色 **`真机就绪：发送即现眼镜镜片`** 时，即代表真机链路完全打通！

### 2.3 顺带验证官方 DAT 路线（`DisplayAccess` 示例 App）

Pixel 8 Pro 上也已预装官方 DAT SDK 示例 **`DisplayAccess`**（`com.meta.wearable.dat.externalsampleapps.displayaccess`, `v1.0`）：
- **离线看效果：** 打开 `DisplayAccess` 后可直接切换内置 **MockDeviceKit** 模拟设备，体验官方组件化 600×600 布局。
- **真机跑 DAT：** 保持官方 `Meta AI`（`com.facebook.stella`）在线，并在 Meta Wearables Developer Center 申请 `mwdat_application_id` / `mwdat_client_token` 后再编译注入。

---

## 3. 保姆级逐项测试手册（先模拟器看懂 → 再一键切真机看镜片）

### 准备动作：确认 Mac 后台两个服务在线

正常情况下团队已帮你把 FakeVisor（`:8099`）与 Mission Control（`:8765`）拉起；如重启过电脑或端口不通，执行：

```bash
cd /Users/musofan/Documents/GitHub/meta-glasses-lab

# 1. 启动/检查 FakeVisor 模拟器 (:8099)
make fake-status || make fake-start

# 2. 检查中控台 (:8765)；若未监听则后台启动
curl -fsS http://127.0.0.1:8765/api/status >/dev/null || \
  nohup .venv/bin/uvicorn apps.mission-control.server:app --host 127.0.0.1 --port 8765 >/tmp/mnesis_mission_control.log 2>&1 &
```

然后在 Mac 电脑浏览器打开中控台首页：
- **中控台主界面**：[`http://127.0.0.1:8765/`](http://127.0.0.1:8765/)
- **纯 600×600 光学画廊**（可直接体验背景透视）：[`http://127.0.0.1:8765/design-showcase/`](http://127.0.0.1:8765/design-showcase/)

> **通用操作节奏：** 先保持顶部下拉框在 **`FakeVisor 本地模拟器 (:8099)`**，观察页面右侧实时嵌出的 600×600 模拟器画面；确认效果后，点顶部 **`一键切到真机 ADB`**（确认序列号为 `3A231FDJG0008A`），再用完全相同的操作就能在真实眼镜镜片看到结果！

---

### 0 号测试：⚡ 即时直投 Meta Display（浏览器打字 → 1 秒现镜片）

1. **浏览器操作：**
   - 打开 `http://127.0.0.1:8765/`，在最顶部主卡片 **「⚡ 即时直投 Meta Display」** 中：
     - **标题框**填：`实验室提醒`
     - **通道下拉框**选：`HUD 全屏布局 (≤40字)`（若想投大段演讲稿，改为 `Prompter 提词器 (长文本)`；也可测 `Briefing 常驻卡片` 或 `Notify 系统通知`）
     - **正文框**输入：`左臂 J3 力矩正常，准备录制 EP #042`（右上角会实时提示字数 `XX / 40 字`）
     - 勾选 **`眼镜语音播报 (voice.speak)`** 与 **`Neural Band 震动 (band.buzz)`**
     - 点击 **`⚡ 立即推送到眼镜`**。
2. **命令行等效（可选）：**
   ```bash
   # 推送到 FakeVisor (:8099)
   curl -s -X POST http://127.0.0.1:8765/api/display/push \
     -H "Content-Type: application/json" \
     -d '{"target":"fake","port":8099,"title":"测试直投","text":"右眼镜片实时显示成功！","channel":"hud","speak":true,"buzz":true}'

   # 切为真机 Pixel 8 Pro ADB 直投（把 target 改为 adb 并传 serial）
   curl -s -X POST http://127.0.0.1:8765/api/display/push \
     -H "Content-Type: application/json" \
     -d '{"target":"adb","serial":"3A231FDJG0008A","title":"测试直投","text":"右眼镜片实时显示成功！","channel":"hud","speak":true,"buzz":true}'
   ```
3. **预期结果：**
   - 模拟器或真实右眼镜片 1 秒内亮起象牙白/暖赤陶高对比界面，同时手腕轻震并播报语音；若在 `hud` 通道输入超过 40 字，后端会自动裁剪并提示改选 `prompter`。

---

### 1 号测试：`robotics-cockpit`（AIRBOT 双臂遥操驾驶舱 + 过载告警）

1. **浏览器操作：**
   - 在 **「五大应用场景一键推流」** 找到 **`AIRBOT 遥操驾驶舱`**，点击 **`推送遥操 HUD`**。
   - 在下方 **「机械臂过载告警演练」** 保留关节 `J3`、力矩 `18.6`（或改大），点击 **`触发过载告警`**。
2. **命令行运行：**
   ```bash
   # FakeVisor (:8099)
   .venv/bin/python apps/robotics-cockpit/app.py --demo --port 8099

   # 真机 ADB（戴上眼镜并用 Neural Band 捏合开始/结束录制、左右滑存废）
   .venv/bin/python apps/robotics-cockpit/app.py --adb 3A231FDJG0008A --watch
   ```
3. **预期结果：**
   - 镜片显示 LeRobot Episode 状态与双臂 12-DOF Briefing 趋势图卡片；触发过载时，镜片切为红色高对比告警 HUD（`≤ 40` 字）、腕带强震（500ms）并伴随语音告警。

---

### 2 号测试：`gsplat-scanner`（DepthCrafter × SpatialForge 3D/4DGS 扫描引导仪）

1. **浏览器操作：**
   - 在 **「五大应用场景一键推流」** 点击 **`推送扫描罗盘`**。
   - 在下方 **「高斯扫描视角打卡 (36 扇区)」** 连续点击 **`视角打卡 +1`**；将角速度从 `18.5` 改为超速值（如 `95`）再点打卡，测试防抖减速提醒。
2. **命令行运行：**
   ```bash
   # FakeVisor (:8099)，自动导出标准重建目录到 /tmp/mnesis_gsplat_export
   .venv/bin/python apps/gsplat-scanner/app.py --demo --port 8099

   # 真机 ADB
   .venv/bin/python apps/gsplat-scanner/app.py --adb 3A231FDJG0008A --demo
   ```
3. **预期结果：**
   - 镜片实时显示 Next-Best-View 移动方向提示（`≤ 40` 字）与 3×12=36 扇区覆盖进度条卡；本地 `/tmp/mnesis_gsplat_export/` 生成 `transforms.json`、`frame_quality_manifest.json`、COLMAP `sparse/0/` 与 `depthcrafter/depthcrafter_manifest.json`。

---

### 3 号测试：`vision-copilot`（AI 第一视角识物与空间寻物）

1. **浏览器操作：**
   - 在 **「五大应用场景一键推流」** 点击 **`推送识物卡片`**。
2. **命令行运行（支持写入记忆 + 自然语言找东西）：**
   ```bash
   # 1. FakeVisor 端到端演练
   .venv/bin/python apps/vision-copilot/app.py --demo --port 8099

   # 2. 写入一条空间位置记忆（自动调用 Ollama/云端 VLM 或离线分析器）
   .venv/bin/python apps/vision-copilot/app.py --scene "示波器探头 @ 实验台蓝色收纳盒" --port 8099 --speak

   # 3. 自然语言空间寻物回显到镜片
   .venv/bin/python apps/vision-copilot/app.py --query "示波器探头在哪" --port 8099

   # 若需 CLI 直连真机 Pixel 8 Pro，只需加环境变量：
   VISOR_MODE=adb VISOR_ADB_SERIAL=3A231FDJG0008A .venv/bin/python apps/vision-copilot/app.py --query "示波器探头在哪"
   ```
3. **预期结果：**
   - 镜片推送三行高对比识物/寻物位置卡片（严格 `≤ 40` 字），不依赖外网 API 也可通过离线分析器完整跑通。

---

### 4 号测试：`mnesis-bee`（零原始音频留存的随身记忆助手）

1. **浏览器操作：**
   - 在 **「对话记忆实时抽取与眼镜提醒」** 文本框点击 **`示例：具身评审 + 人物偏好`**（或直接输入任意中英文对话），点击 **`抽取记忆并推送眼镜卡片`**。
   - 观察下方 4 栏抽取结果（**To-Do 待办** / **日程邀约 `.ics`** / **好物/文献雷达** / **人物偏好 CRM**），点击 **`下载 .ics 日程`** 可直接导入系统日历。
   - 勾选右上角 **`Mute Zone（隐私静音）`** 再点抽取，验证镜片提示静音拦截。
2. **命令行运行：**
   ```bash
   # FakeVisor 演练（含 4 类记忆、band.buzz、捏合归档、导出 .ics 与 Digest）
   .venv/bin/python apps/mnesis-bee/app.py --demo --port 8099

   # 注入自定义对话（真机模式加 VISOR_MODE=adb VISOR_ADB_SERIAL=3A231FDJG0008A）
   .venv/bin/python apps/mnesis-bee/app.py --port 8099 \
     --transcript "明天上午10点在Room B和Alex同步，我今晚把测试报告发他，Alex只喝美式。"
   ```
3. **预期结果：**
   - 全程**零原始音频文件落盘**；命中记忆后手腕轻震并弹出极简确认卡，可在眼镜端捏合确认归档。

---

### 5 号测试：`fun-lab`（舞台 MIDI/FLOW 8 · 路演 WPM 教练 · sEMG 呼吸专注）

1. **浏览器操作：**
   - 在 **「舞台 MIDI / 路演 / 专注」** 卡片下拉选择 `Stage MIDI`、`Pitch Coach` 或 `sEMG Focus`，点击 **`推送 HUD`**。
2. **命令行运行：**
   ```bash
   .venv/bin/python apps/fun-lab/app.py --mode stage --demo --port 8099
   .venv/bin/python apps/fun-lab/app.py --mode pitch --demo --port 8099
   .venv/bin/python apps/fun-lab/app.py --mode focus --demo --port 8099
   ```
3. **预期结果：**
   - `stage` 自动探测本机接入的 Keystation / MPK Mini / FLOW 8 并推送和弦/BPM/提词 HUD；`pitch` 输出实时 WPM 语速与口头禅提醒；`focus` 启动呼吸节拍震动与捏合反应速度标定。

---

### 6 号测试：`aria-bridge`（Meta Display → Project Aria MPS 兼容格式导出）

1. **命令行运行：**
   ```bash
   # 1. FakeVisor 演示（导出至 /tmp/mnesis_aria_mps_export 并推送进度与完成卡片）
   .venv/bin/python apps/aria-bridge/app.py --demo --port 8099 --output-dir /tmp/mnesis_aria_mps_export

   # 2. 将 2 号测试导出的 gsplat-scanner 目录转为 Aria MPS 兼容结构
   .venv/bin/python apps/aria-bridge/app.py --demo --port 8099 \
     --input-dir /tmp/mnesis_gsplat_export --output-dir /tmp/mnesis_aria_mps_export

   # 3. 真机 ADB 模式
   .venv/bin/python apps/aria-bridge/app.py --adb --serial 3A231FDJG0008A
   ```
2. **预期结果：**
   - 镜片显示进度 HUD（23 字）→ 完成 HUD（27 字）与 Briefing Card（38 字），本地目录输出标准 `mps/slam/`、`mps/hand_tracking/`、`mps/neural_band/` 与 `aria_gen2_field_diff.json`。

---

## 4. 常见排障速查表

| 现象 / 报错 | 原因定位 | 立即处理办法 |
|---|---|---|
| `Visor Developer mode is not listening` / `visor status` 无响应 | Pixel 8 Pro 上 Visor 未打开、未登录配对，或 **Developer mode** 开关未打开 | 在 Pixel 8 Pro 点开 **Visor → Settings → Advanced → 开启 Developer mode**，然后刷新 `:8765` |
| Visor 里找不到或连不上 `Meta RB Display 0006` | 官方 **Meta AI (`com.facebook.stella`)** 正在后台独占眼镜蓝牙会话 | 在手机「设置 → 应用 → Meta AI」点**强行停止**，回 Visor 重新连接眼镜 |
| 把眼镜 Type-C 线直接插到 Mac 没反应 | 零售版 `greatwhite` QFPROM/AVB 锁死 USB 数据口，Type-C 仅支持充电 | 拔掉眼镜直连线，保持 **Mac → Pixel 8 Pro → 眼镜** 链路 |
| 想拔掉手机 USB 数据线自由走动 | 当前使用的是有线 USB ADB | 方案一（推荐）：在手机 Visor 开启 **Network Door (:7333)**，中控台顶部选 `真机局域网 (Visor :7333)` 填入手机 IP 与 Token；方案二：执行 `adb -s 3A231FDJG0008A tcpip 5555 && adb connect <手机IP>:5555` 切无线 ADB |
| 浏览器打不开 `127.0.0.1:8099/display` 或 `:8765` | 后台守护进程未启动或端口被占用 | 执行 `make fake-start` 重启 `:8099`；执行 `.venv/bin/uvicorn apps.mission-control.server:app --host 127.0.0.1 --port 8765` 启动中控台 |
| 单屏文字在镜片上被截断 | `hud` 模式硬性限制 `≤ 40` 字（20° FOV 可读红线） | 长段落请在「⚡ 即时直投」下拉改选 **`Prompter 提词器 (长文本)`** |
| 全仓一键体检与回归验证 | 想确认所有代码、风格与硬件链路正常 | 运行 `make doctor && .venv/bin/pytest -v && .venv/bin/ruff check apps tools` |
