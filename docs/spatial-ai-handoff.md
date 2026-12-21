# 空间助手 v0.1 · 云端开发交接

**当前任务属于 [Phase 3](roadmap.md)。下一步优先确认 Mac 启动和真机并发，再决定是否扩展模型。** 已交付在电脑上运行的本地测试版。Android APK、手机端模型和眼镜固件均无改动。接手时检查 `git status -sb`、`git log -1 --oneline`、`git submodule status`。若缺少 `start_spatial.py`，先确认当前分支包含本次 PR，合并前可在云任务选择 `feat/spatial-ai-cloud-handoff`。保留已有编辑，使用当前检出即可。

| 要做的事 | 入口 |
|---|---|
| 运行独立测试版、排查 Mac 路径、连接手机 | [应用指南](../apps/spatial_ai/README.md) |
| 理解技术选型及未实现能力 | [ADR-0007](decisions/0007-spatial-ai-cpu.md) |
| 研究 SHARP、DA3、COLMAP、gsplat 与 Three.js | [方案与复现路径表](research/spatial-ai-plan.md) |
| 查看历史几何基准、对接离线管线 | [几何对比](research/geometry-bakeoff.md) · [Local MPS](local-mps-pipeline.md) |
| 了解仓库规约和硬件边界 | [Agent Guide](agent-guide.md) · [架构](architecture.md) · [硬件手册](hardware-connection-guide.md) |

![云端 Chromium 实测，杯子位于勺子左侧](images/spatial-ai-v01.png)

## 需求与进展

1. **云端搭建。** 起点是 main 的 `1e5d667`。按主仓 gitlink 拉取 DAT Android、Visor、visor-kit 三个子模块，分别为 `73193a6`、`ae2ae78`、`489d5fc`。先用 Python 3.12 和 OpenJDK 21 跑通无硬件工作流。原云端配置草稿包含安装、服务启动和 HUD 检查，发布与新任务恢复未确认。后续空间助手的可选依赖另见下方脚本。新任务不要假设进程或缓存仍在。
2. **空间理解调研。** 用户提出单图约 120 万高斯、深度与射线图推点云、约 10 fps、离线优化相机轨迹。SHARP 单图 GPU 推理、已有高斯的新视角渲染、DA3 批处理吞吐量和采集到镜片的时延是四个不同指标。仓库记录的 M2 Max 上 DA3-BASE 110 帧 / 11.81 秒约 9.31 fps，加入 BA 后约 5.28 fps。Sim(3) 对齐后的轨迹误差不能直接解释为物体距离误差。在线可尝试局部姿态，闭环和全局 BA 留给离线。
3. **实现与验证。** 用户要求可下载、能在本地实际测试。先以杯子和勺子代替暂不支持的钥匙，打通真实检测、相对深度、按类找物、历史和模拟 HUD。独立包约 78 MiB，含两款 ONNX 模型、CC0 样例、Visor Python 客户端及许可证，首次安装需要 PyPI。GitHub 源码通过脚本获取大文件。
4. **最后一条本地反馈。** 用户从 Mac 主目录执行 `python3 start_spatial.py`，Python 报 `[Errno 2]`，无法定位脚本。已建议检查下载和解压位置，用完整路径运行。尚未收到 Mac 启动成功、手机连接或镜片显示的证据。先解决文件定位，再看 Python 版本、依赖和设备，避免直接重装环境。

## 新云任务如何复现

从仓库根目录执行。仅试用独立识别时有 Python 3.11–3.13 及 venv 即可，推荐 3.12。

```bash
python3 start_spatial.py --check
python3 start_spatial.py
```

在同机浏览器访问 `http://127.0.0.1:8770/`。自检需同时打印两条 OK，包括杯子、猫和 64×64 深度结果。独立入口用 `.venv-spatial`。它只在存在本地 visor-kit 客户端时支持投送，按需初始化该子模块。

完整流程用 Linux、Bash、Git、make、curl、unzip、sha256sum 和 Java 17+。浏览器回归另需 Python Playwright、Chromium、FFmpeg 和 libx264。无需个人令牌或云端模型 API。安装用 GitHub 及其发布资源、raw.githubusercontent.com、PyPI 和 files.pythonhosted.org，保留平台 HTTPS 代理及证书校验。

```bash
bash tools/setup_spatial_cloud.sh
export JAVA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v java)")")")"
make fake-start
make fake-status
make check
.venv/bin/ruff check apps/spatial_ai start_spatial.py tools/pack_spatial.py tools/check_spatial_browser.py
node --check apps/spatial_ai/ui/app.js
.venv/bin/uvicorn apps.mission-control.server:app --host 127.0.0.1 --port 8765
```

在第二个终端运行。浏览器脚本使用已装 Playwright 的解释器，默认找系统 chromium，缺少时使用 Playwright 的浏览器。首次配置可用独立测试环境安装 Playwright。目标为同机回环地址，应用 WebSocket 校验 Origin 和 Host，外部预览域名不适用。

```bash
python3 tools/check_spatial_browser.py --mission --fake
.venv/bin/python apps/ego-capture/app.py --probe --fake --port 8099
```

- 中控台从 `/spatial/` 进入。浏览器脚本没有 `--mission` 时测试独立服务，省略 `--fake` 时只测本机预览。启用 `--fake` 会覆盖当前模拟镜片内容。
- 检查服务端 `/api/status` 中 `fake_visor.http_online` 和 `rpc_online`。模拟器 `/display` 应为 200。使用 `make fake-start` 提供 PTY，直接把交互式 CLI 接到关闭的标准输入会立即退出。先查看 `make fake-logs` 确认状态。仅关闭本次启动的进程。
- ADB、Ollama、`.venv-perception` 缺失可触发 doctor 告警。无硬件流程可以继续。根目录 `make install` 使用 `.venv`，未包含 ONNX 和 PyAV。完整脚本会补齐。检查 pytest 的跳过计数，单独跑 `make lint` 未覆盖新模块。
- 云端曾遇到 Gradle 主目录不可写、JVM 未使用 HTTPS 代理，源码构建 CLI 还依赖 visor-site 文档。仓库锁定的 visor-kit 与 v0.1.2 仅差 CI 工作流，脚本用同版本官方发行包并核对 SHA-256。升级子模块时重新检查兼容性，已有 CLI 需单独核对版本。
- 新打包时在根目录执行 `.venv/bin/python -m tools.pack_spatial /tmp/Mnesis-Spatial-AI-0.1.zip`。目标路径需尚不存在。脚本验证模型和上游许可文件，显式选择内容，校验 ZIP。将包解压到新目录后从该目录执行 `python3 start_spatial.py --check`。不提交本地虚拟环境、设备信息、模型缓存或用户视频。

## 从代码接手

| 文件 | 当前行为与易错点 |
|---|---|
| [start_spatial.py](../start_spatial.py) 与 [assets.py](../apps/spatial_ai/assets.py) | 启动器按文件自身路径切目录，建立隔离环境并验证模型。若 Python 连脚本都没找到，内部切目录逻辑尚未执行。 |
| [vision.py](../apps/spatial_ai/vision.py) | YOLOX-Tiny 用 416×416 BGR 输入，解码三个网格。同类框做抑制。MiDaS Small 输出逐帧相对逆深度，中心区域方差过大时放弃比较。 |
| [scene.py](../apps/spatial_ai/scene.py) | 同类框 IoU 大于 0.3，连续两帧确认。中断超过一秒重建关联。覆盖画面超过 68% 的物体不作左右参照，修复餐桌包围勺子却被用作方向基准的问题。 |
| [server.py](../apps/spatial_ai/server.py) 与 [bridge.py](../apps/spatial_ai/bridge.py) | WebSocket 先传输入和反馈配置，再传两字节目标与深度开关，浏览器输入后接 JPEG。ADB 摄像头按序解析 AVC/HEVC，只排队最新解码帧。接收计时无法反映相机端全部排队。HUD 变化限频，目标消失时请求关闭。 |
| [ui/app.js](../apps/spatial_ai/ui/app.js) | 中文查询匹配类别和少量别名。标签页内存按类别保存最近观察，列表展示最近 8 项。切换来源会暂停识别但保留历史，刷新清空。时间来自浏览器，文件回放显示观察时刻。 |
| [Mission Control](../apps/mission-control/server.py) | 挂载同一应用。现有 Vision Copilot 的提示词离线回退可演示 FTS5 检索，不能用来证明图像识别准确率。不要把模拟结果并入真实记录。 |

## 测试证据与解释

| 检查 | 结果与边界 |
|---|---|
| Python | 原基线 114 项通过，新增 9 项覆盖确认与丢失、重复实例、HUD 清理、协议和来源校验、坏帧、AVC/HEVC 解码及真实模型。安装可选依赖后合计 123 项通过。默认排除 9 项 perception，有一条 Starlette 测试客户端弃用警告。 |
| 摄像头与回放 | FakeVisor 接受 camera.live 订阅，默认不发帧，探针 idle_no_frames 属预期。先前合成 504×896、15 fps、2 秒视频，导入 30 帧，步长 3 读出 10 帧。用真实场景另测运动模糊、转头和重定位。 |
| 浏览器 | Chromium 测试覆盖内置图片、查询、历史与清空、深度图、MP4、模拟摄像头、FakeVisor、390 像素宽布局。CPU 样例视频开启深度约 6.6–8 fps，关闭约 13.7–14.6 fps。数据来自短时静态照片编码视频，不能推断真机体验。 |
| 尚未验证 | 真实 Pixel 与 Display、连续运行温度、采集至显示 P95、实际场景误报率、Mac 和 Windows 的安装、GPU 重建。当前测试没有运行开放式 VLM、DA3 或 SHARP。 |

## 下一位 Agent 的优先顺序

1. **Mac 首次运行。** 确认解压目录、`python3 --version` 和 `--check`，再跑咖啡桌、猫咪、真实摄像头。见[路径排障](../apps/spatial_ai/README.md)。若反复找不到文件，可增加 macOS 双击启动入口。
2. **真机分步验收。** 在授权的本地 Mac 连接已配对 Pixel。依次测样例输入与 ADB 输出、眼镜输入与本机预览、眼镜输入与 ADB 输出。记录协商分辨率、时间戳、丢帧、断线、温度和电耗，持续 15 分钟。若无法并发，评估抓拍后显示。正式产品路线参考 DAT BirdSpotter 的相机就绪后挂载显示，其识别是模拟实现。
3. **时间与精度。** 为帧增加采集时间、来源与 ID。测试网络拥塞、快速转头、过期提示、同类遮挡和重连。目标为跟踪 ≥10 Hz、短提示 P95 ≤500 ms、正确提示 ≥90%、目标缺席误报 ≤5%。这些是验收建议，尚无真机结论。
4. **模型演进。** 比较关闭深度和低频深度，先做逐项消融。增加钥匙类需另选模型或训练。若引入 VLM，使用独立工作线程和过期检查，明确用户数据授权，单独测问答时延。若引入 DA3，先改内存输入和重叠窗口，再对齐尺度、内参和坐标，检查 `ba_refined`。按需加入三维回放。

每次交接更新实际运行命令、平台、结果、未运行项及下一步。保留失败样例时使用有授权或可再生成的输入。
