# Mission Control — 全栈演武场中控台

**Mnesis EgoWear OS** 的统一研发调试中控台（FastAPI + Phidias 光学控制台界面），支持**一键切换本地模拟器 (`FakeVisor :8099`) 与真实 Meta Ray-Ban Display 眼镜 (`Pixel 8 Pro ADB` / `局域网 :7333`)**，提供「⚡ 即时直投 Meta Display」、五大应用一键推流、Mnesis Bee 实时对话记忆抽取、机械臂过载告警演练、4DGS 高斯扫描打卡，以及 FakeVisor 与 Phidias 光学画廊的一站式预览。

## 电脑浏览器 vs 眼镜真实镜片

- **在 Mac 电脑浏览器打开**：
  - `http://127.0.0.1:8765/`：中控台主界面（输入文字、点击触发推流、查看诊断与日志）
  - `http://127.0.0.1:8099/display`：FakeVisor 600×600 本地光学模拟器窗口
  - `http://127.0.0.1:8765/design-showcase/`：Phidias 光学交互画廊
- **显示在真实 Meta Display 右眼镜片上**：
  - 在中控台顶部栏将目标切换为 **`真机 Pixel 8 Pro (ADB)`**（默认自动填入 `3A231FDJG0008A`）或 **`真机局域网 (Visor :7333)`**；
  - 确认顶部状态条显示 **“真机就绪：发送即现眼镜镜片”**（若未就绪，按提示在 Pixel 8 Pro 打开 Visor → 登录配对 → 设置 → 高级 → 开启 Developer mode）；
  - 此后在「⚡ 即时直投」输入框打字或点击任意应用按钮，内容会在 1 秒内直达真机右眼镜片，并可联动语音播报与 Neural Band 震动。

## 架构与核心端点

默认监听：`http://127.0.0.1:8765`

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/` | Phidias 风格中文研发中控台（`static/index.html`） |
| `GET` | `/api/status` | 聚合硬件诊断：FakeVisor `:8099`、`glasses.status`、ADB 设备与 `visor_adb_ready`（Visor 安装与 `localabstract:visor-kit` 监听状态）、Ollama 与 CoreMIDI/USB |
| `POST` | `/api/display/push` | **即时直投**：接收 `text`、`title`、`channel` (`hud`/`prompter`/`card`/`notify`)、`speak`、`buzz` 及目标配置，自动校验 40 字红线并推送至当前选定目标 |
| `POST` | `/api/apps/{app_name}/demo` | 一键调用 `robotics-cockpit`、`gsplat-scanner`、`vision-copilot`、`mnesis-bee`、`fun-lab`，推送 Briefing 卡片、600×600 HUD 或告警至眼镜端 |
| `POST` | `/api/bee/ingest` | 接收中英文对话文本，实时执行 `mnesis-bee` 抽取器并返回待办、日程（`.ics`）、好物雷达与人物记忆，同时自动推送提醒卡至眼镜 |
| `POST` | `/api/robotics/overload` | 触发机械臂过载告警（推送红色告警 HUD、`notify.post`、`voice.speak` 与 `band.buzz`） |
| `POST` | `/api/gsplat/step` | 触发高斯扫描视角打卡（推进 36 扇区覆盖率并推送 Next-Best-View HUD 与 Briefing 卡） |
| `POST` | `/api/local-mps/run` | 异步启动 `.venv-perception/bin/python apps/local-mps/app.py`（自动注入 `KMP_DUPLICATE_LIB_OK=TRUE` 与 `HF_HOME`/`TORCH_HOME=~/.cache/mnesis-models`），完成后自动向当前目标推送 ≤40 字 Briefing 卡片与 HUD |
| `GET` | `/api/local-mps/status/{job_id}` | 查询 Local MPS 任务状态（`queued/running/succeeded/failed`）、11 阶段进度、输出目录、`.rrd` 路径与 ATE/点数指标 |
| `GET` | `/design-showcase/` | 静态挂载 `apps/design-showcase/`（Phidias 600×600 光学模拟画廊） |

## 启动方式

```bash
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/uvicorn apps.mission-control.server:app --host 127.0.0.1 --port 8765
```

## 测试

```bash
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/pytest -v apps/mission-control/test_mission_control.py
```
