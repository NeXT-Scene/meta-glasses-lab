# Project Aria（Gen 1 / Gen 2）→ Meta Ray-Ban Display 深度技术调研与迁移可行性分析

> **版本：** v1.1（2026-12-04 补充 Mnesis Local MPS 实测落地数据） ｜ **日期：** 2026-12-03（更新 2026-12-04） ｜ **作者：** Project Aria 专项技术研究员 & 产品团队（Mnesis EgoWear OS）
> **一手调研信源（均已实时拉取校验）：**
> 1. Project Aria Gen 2 官方文档：[`facebookresearch.github.io/projectaria_tools/gen2/`](https://facebookresearch.github.io/projectaria_tools/gen2/)
> 2. Project Aria Tools 源码仓库：[`github.com/facebookresearch/projectaria_tools`](https://github.com/facebookresearch/projectaria_tools)（实测最新 `version.txt = 2.4.1`，最近推送 `2026-12-03`）
> 3. Project Aria Plugins 源码仓库：[`github.com/facebookresearch/projectaria-plugins`](https://github.com/facebookresearch/projectaria-plugins)（`aria-ark` v1.0.0，含 14 个官方 AI Coding Skills，最近推送 `2026-12-02`）
> **关联决策、实测与代码：** [ADR-0005](decisions/0005-project-aria-compatibility-bridge.md) · [ADR-0006](decisions/0006-local-mps-stack.md) · [Local MPS 使用指南](local-mps-pipeline.md) · [几何 Bake-off](research/geometry-bakeoff.md) · [手部 Bake-off](research/hands-bakeoff.md) · [`apps/local-mps/`](../apps/local-mps/README.md) · [`apps/aria-bridge/`](../apps/aria-bridge/README.md)

---

## 核心结论摘要（Executive Summary）

1. **硬件本质定位不同，但生态正在发生交汇：** Project Aria Gen 2 是面向空间计算与具身 AI 科研的**度量级多传感器真值采集眼镜**（4 目全局快门 HDR SLAM 相机 + 12MP RGB + 双目 400×400 IR 眼动 + 硬件同步 800Hz 双 IMU + 7 麦空间阵 + 鼻托骨导/接触麦 + PPG/气压计/磁力计/GNSS/ALS + 自研低功耗端侧协处理器 + SubGHz 多机同步，**无视觉显示屏**）；而 Meta Ray-Ban Display（`greatwhite` + Neural Band）是面向消费与一线作业的**轻量交互闭环眼镜**（独有**右眼 600×600 ~20° FOV 加色光学波导微显示 + 原生标配 Meta Neural Band sEMG 肌电与触觉震动腕带**，但仅有单目 1080p RGB 相机与常规低频 IMU）。
2. **最关键的一手发现（`projectaria_tools` v2.4.1）：** Meta 已在 Aria Gen 2 官方教程 **Tutorial 9（`Tutorial_9_neural_band_emg.ipynb`）** 中正式为 VRS 引入 **Meta Neural Band `emg` 流（StreamId `241-1`）**，包含腕带 sEMG 电极阵列 + 腕带 IMU 校准与双时钟批处理模型。这证明 Meta 内部已将 **Neural Band** 作为连接科研侧（Aria Gen 2）与消费侧（Meta Ray-Ban Display）的共同人机意图接口。
3. **软件资产迁移呈现明显三分层：**
   - **可直接复用（~30%）：** MPS 标准目录与 CSV/JSONL 数据契约（`closed_loop_trajectory.csv` / `open_loop_trajectory.csv` / `online_calibration.jsonl` / `wrist_and_palm_poses.csv` / `semidense_points.csv.gz`）、Rerun 可视化架构（`aria_rerun_viewer` / `viewer_mps` 思路）、开源视觉模型（EgoBlur 匿名化、Boxer 3D 框抬升）、以及 `projectaria-plugins` 的多端 AI Coding 插件与 Skill 工程规范（`.claude-plugin` / `.codex-plugin` / `GEMINI.md` / Source-of-Truth 规则）。
   - **适配降级可替代（~45%）：** 轨迹与半稠密点云可通过 **VDK（`camera.live` + `glasses.motion` 5–60Hz）+ DepthCrafter（CVPR'25）+ COLMAP / VGGT / 4DGS** 离线替代；手腕/手掌位姿可通过 **Neural Band（`band.motion` + `band.gestures`）+ 单目手部关键点模型（HaMeR / WiLoR）** 降级替代；`web-app-creator` 的实时 WebSocket 架构可改接 Visor/VDK；`gen2_mp_csv_exporter` 的设计范式可直接复用为本仓库的 **`apps/aria-bridge/`**。
   - **硬件受限不可迁移（~25%）：** **严禁/无法直接调用 Meta 云端 MPS（`aria_mps`）处理 Display 数据**（无原厂多目 CV+IMU 同步 VRS 与设备签名，健康检查与服务端鉴权均会拒绝）；无法复现 90Hz 双目红外眼动（瞳孔中心/直径/聚散深度）；无法直连 `aria.sdk_gen2` / `aria_gen2` 硬件控制协议与 SubGHz 多机硬件时间对齐。
4. **对 Mnesis Labs 的战略落地建议：** 采用**“双轨采集 + 统一 MPS 兼容 Schema 底座”**——用 **Meta Ray-Ban Display（远期 Mnesis Iris）** 负责低成本大规模日常第一视角采集与右眼 HUD/震动实时人机闭环，用 **Aria Gen 2** 负责实验室级度量真值标定与模型评测；两者通过 [`apps/aria-bridge/`](../apps/aria-bridge/README.md) 汇入统一的 **Aria MPS 兼容目录 + `ego_manifest.json` 精度分级契约**，无缝服务 **Mnesis Daedalus（AIRBOT/LeRobot）**、**DepthCrafter × SpatialForge 4DGS** 与 **Mnesis Ambrosia（Themis）**。

---

## 1. 官方生态真实结构与最新演进快照

### 1.1 `projectaria_tools`（v2.4.1）真实目录与核心工具链

通过 GitHub API 直接核查 `facebookresearch/projectaria_tools`（`main` 分支，`version.txt = 2.4.1`，Apache 2.0 协议），该仓库是 C++/Python 混合构建的科研工具集，已全面统一支持 **Aria Gen 1 与 Aria Gen 2** 数据：

| 模块路径 | 核心组件与入口 | 真实能力摘要 |
|---|---|---|
| `core/mps/` | `MpsDataProvider`、`MpsDataPathsProvider`、`TrajectoryReaders.cpp`、`HandTrackingReader.cpp`、`OnlineCalibrationsReader.cpp`、`GlobalPointCloudReader.cpp`、`EyeGazeReader.cpp` | 定义了 MPS 标准文件名（`MpsFileNames.h`）及全部 C++ 权威 CSV/JSONL 读取器与列契约（例如 `kCloseLoopTrajectoryColumns` 20 列、`kOpenLoopTrajectoryColumns` 20 列、`readWristAndPalmPosesV2` 27 列、`readHandTrackingResultsV2` 155 列、`kGlobalPointCloudColumns` 7 列）。 |
| `projectaria_tools/core/` | `data_provider.py`、`calibration.py`、`vrs.py`、`sophus.py`、`stream_id.py`、`sensor_data.py`、`gen2_mp_csv_exporter.py`、`mps/utils.py` | VRS 流读取、相机内外参投影/去畸变（`Fisheye624` / `KannalaBrandtK3` / `Fisheye62` / `FisheyeCubicPlusRd4`）、SE3 刚体变换、多传感器时间戳队列对齐。 |
| `projectaria_tools/tools/aria_rerun_viewer/` | `aria_rerun_viewer.py`、`aria_data_plotter.py` | 基于 **Rerun** 的交互式 3D/2D/1D 多模态可视化工具，支持 Gen 1 & Gen 2，可按流名过滤（`--enabled-streams`）与按流降采样（`--subsample-rates vio_high_frequency=10`）。 |
| `projectaria_tools/tools/viewer_mps/` | `viewer_mps.py`、`rerun_viewer_mps.py` | 将 VRS 视频与云端 MPS 输出（轨迹、半稠密点云、眼动、手部关键点）联合渲染至 Rerun。 |
| `projectaria_tools/tools/gen2_mp_csv_exporter/` | `run_gen2_mp_csv_exporter.py` | **Gen 2 专属关键工具**：将端侧协处理器记录在 VRS 中的 MP 流（`vio_high_frequency`、`vio`、`eyegaze`、`handtracking`）导出为与云端 MPS 完全兼容的 `slam/open_loop_trajectory.csv`、`slam/online_calibration.jsonl`、`eye_gaze/generalized_eye_gaze.csv`、`hand_tracking/hand_tracking_results.csv`。 |
| `projectaria_tools/tools/vrs_to_mp4/` | `vrs_to_mp4.py` | 将 VRS 图像流与音频流转码为标准 MP4 视频。 |
| `projectaria_tools/tools/dataset_downloader/` | `dataset_downloader_main.py` | 开放数据集（Aria Gen 2 Pilot、AEA、ADT、ASE、DTC Objects）断点下载工具。 |
| `tools/visualization/` & `tools/mps_visualization/` | `AriaViewer`、`MPS3DSceneViewer`、`EyeGazeAriaViewer` | 传统 C++ Pangolin 桌面可视化器。 |
| `examples/Gen2/python_notebooks/` | **Tutorial 1 ~ 9** | 涵盖 VRS 读取、标定、多流顺序访问、SubGHz 时间对齐、MPS 基础、VIO/轨迹、手部追踪、眼动追踪，以及最新 **Tutorial 9：Meta Neural Band sEMG (`emg` / StreamId `241-1`)**。 |

### 1.2 `projectaria_tools/gen2/` 官方文档与端侧 MP 能力

官方文档站（Docusaurus 构建）由四大板块组成：根概览（`/`）、ARK 用户手册（`/ark/*`，含 Aria Studio、Client SDK、Companion App、On-device MP、MPS、Timecode Bridge）、科研工具与开放数据集（`/research-tools/*`，含 EgoBlur、Boxer、FoundationStereo、HLOC 集成）、以及技术规范（`/technical-specs/*`，含硬件规格、Profiles、坐标系统、标定、VRS StreamId 映射、MPS 数据格式）。

- **Gen 2 预定义采集 Profiles：** `profile8`（通用录制：800Hz IMU + 30Hz 4×CV 512×512 + 10Hz RGB 2560×1920 + 5Hz ET + 16kHz Opus 音频 + 100Hz 磁力计 + 50Hz 气压计 + 1Hz GPS）、`profile9`（通用推流：10Hz CV + 5Hz RGB 模糊脱敏）、`profile10`（RGB 3MP 2016×1512 @30Hz 录制）、`mp_streaming_demo`（仅端侧 MP 演示推流）。
- **Gen 2 自研低功耗协处理器端侧 MP（On-device MP）：**
  - **VIO**：融合 4 CV 相机 + 2 IMU，输出 10Hz 常规 6DoF 位姿 + **800Hz 高频 IMU 预积分 VIO**（`vio` / `vio_high_frequency` 动态 StreamId `371-*`）。
  - **Eye Tracking**：最高 **90Hz**，输出单眼/双眼射线、瞳孔 3D 位置、瞳孔直径、眨眼状态、聚散深度（Vergence Depth）与瞳距（IPD）。
  - **Hand Tracking**：**30Hz** 双手 6DoF 手腕位姿 + **21 个 3D 手指关键点**（设备坐标系）。

### 1.3 `projectaria-plugins` 真实插件与 14 个 Skill 全景清单

核查 `facebookresearch/projectaria-plugins`（Apache 2.0，定位为 Project Aria 官方 AI Coding Assistant 插件市场），其同时封装了 **Claude Code（`.claude-plugin/marketplace.json`）**、**Codex（`.codex-plugin/plugin.json`）**、**Gemini CLI（`gemini-extension.json` + `GEMINI.md`）** 与 **Pi（`package.json`）** 四套 Agent 运行时清单，并配备自动化 CI 校验脚本（`scripts/validate_marketplace.py`、`validate_skills.py`、`check_required_files.py`）。

当前仓库发布 1 个核心插件 **`aria-ark`（v1.0.0）**，内含 **14 个领域 Skills**：

| # | Skill 名称 | 核心能力与依赖工具 | 关键特色/工程资产 |
|---|---|---|---|
| 1 | `aria-knowledge` | Gen 2 / ARK 稳定概念索引 + Source-of-Truth 文档路由表 | 采用“稳定概念内嵌 + 易变参数/列定义指向官方文档或源码”原则，避免模型幻觉。 |
| 2 | `client-sdk` | `aria_gen2` CLI & `aria.sdk_gen2` Python SDK 配对、录制、HTTP 推流、多机时间映射 | 区分了 Streaming 相机 bitmask（`1/2/4/8=SLAM, 64=RGB`）与 VRS StreamId 的命名空间陷阱。 |
| 3 | `client-sdk-ros2-integration` | Aria Gen 2 → ROS2 桥接（自定义 `AriaRaw` 消息、标定同步） | 规避 `aria_data_types` 包名、`ROS_DOMAIN_ID`、6768 端口常见坑。 |
| 4 | `cloud-streaming` | 眼镜直推公网 HTTPS 采集端点（外场多机集中采集） | 脱离本地 PC 的外场部署方案。 |
| 5 | `custom-profile` | 基于设备内置预定义 JSON 安全微调自定义 Profile | 编码了热失控、掉帧与 MPS 拒收风险规则。 |
| 6 | `integrations` | Aria 数据对接开源 SOTA 模型：**FoundationStereo（双目度量深度）** + **HLOC（视觉重定位）** | 给出开源仓库链接与标定对齐方式。 |
| 7 | `mps` | `aria_mps` CLI（`pip install projectaria-mps`）单序列/Multi-SLAM 作业提交与下载 | 含健康检查→加密→24h 断点续传→云端计算→下载全流水线与排障强制手册。 |
| 8 | `pilot-dataset` | Aria Gen 2 Pilot 开放数据集加载（VRS + MPS + ASR/心率/手物交互/深度/3D 检测） | 多人室内外科研基准数据集指南。 |
| 9 | `projectaria-tools` | `projectaria_tools` Python/C++ API（VRS、MPS、标定、SE3、时间域映射） | 指向 C++ 头文件作为精确签名真值。 |
| 10 | `timecode-bridge` | 通过 `projectaria_timecode_bridge` 硬件将外部 LTC 时间码转为 SubGHz 广播 | 与光学动捕（OptiTrack/Vicon）、电影机、专业录音机硬同步。 |
| 11 | `vrs-cli` | 原生 `vrs` CLI（`vrs check`、`vrs print`）文件级结构校验 | 区别于语义级 `projectaria-tools` 与质量级 `vrs-health-check`。 |
| 12 | `vrs-health-check` | `run_vrs_health_check` 录制质量门检（丢帧、传感器一致性、标定完整性） | 上传 MPS 前的前置硬门禁。 |
| 13 | `web-app-creator` | 实时 WebApp 生成套件（macOS 后端 `ws://localhost:17300` + Three.js 模板 + 完整语音管线） | 内置 `websocket_bridge.py`、`DevicePoseAndHands.html`、`StreamPanel.html`、`aria-glasses.obj`、`useAriaAudio.ts`（VAD+Whisper+LLM+TTS）。 |
| 14 | `webrtc-streaming` | 低延迟 WebRTC 推流（双向语音对讲、跨网 STUN/TURN、边推流边录全速 VRS） | 专为遥操作与实时 AI 助手优化；提示 RTP 视频时间戳为宿主机接收时间。 |

---

## 2. 硬件传感器逐项对比：Aria Gen 1 vs Aria Gen 2 vs Meta Ray-Ban Display

下表基于 Aria Gen 1 官方规格页、Aria Gen 2 官方硬件规格页（`technical-specs/device/hardware`）以及本仓库对 Meta Ray-Ban Display（`greatwhite` + Neural Band）的实测与协议分析整理：

| 对比维度 | Project Aria Gen 1 | Project Aria Gen 2 | Meta Ray-Ban Display（`greatwhite` + Neural Band） | 工程影响评估 |
|---|---|---|---|---|
| **产品定位与获取方式** | 第一代科研采集眼镜（ARK 合作申请，不可公售） | 第二代全天候科研采集眼镜（ARK 合作申请，折叠镜腿） | 消费级零售 AI + HUD 智能眼镜（公开零售，AVB/QFPROM/SELinux 锁定） | Display 可规模化采购与日常佩戴；Aria 仅限科研合作方。 |
| **光学微显示（HUD）** | ❌ 无显示屏 | ❌ 无显示屏（仅开放式扬声器交互） | ✅ **独有核心优势：右眼单目 600×600 加色光学波导屏**（~20° FOV，纯黑 `#000000` 全透明，支持 `display.layout.show` / `display.cards.set` / 提词器） | **Display 独有**，可构建第一视角实时视觉反馈、遥操状态机与现场记忆确认闭环。 |
| **腕部肌电与触觉交互** | ❌ 无 | ⚠️ 可选配对 Meta Neural Band（`projectaria_tools` v2.4.1 Tutorial 9 新增 `emg` 流 `241-1`，含原始 sEMG + 腕带 IMU） | ✅ **原生标配 Meta Neural Band**（sEMG 捏合/四向拇指滑动手势 + `band.motion` 腕部 IMU/姿态 + **`band.buzz` 触觉震动反馈**；VDK 开放手势/姿态/震动，DAT 仅开放抽象手势） | **Display 原生即享零视觉盲操 + 触觉闭环**；Aria Gen 2 侧重科研原始 sEMG 波形录制。 |
| **主 RGB 相机** | 1× 8MP（最大 2880×2880 @30fps，110°×110° 鱼眼，卷帘快门） | 1× **12MP Sony IMX681**（最大 4032×3024 @24fps / 2016×1512 @30fps，133°H×99°V 广角，卷帘快门，独立彩色 ISP） | 1× 单目 RGB（第三方通道：Visor `camera.live` 1080p Wi-Fi Direct 实时流 + `camera.photo`；DAT 授权视频流；拍摄时硬件 LED 常亮不可关） | Display 画质足以支撑 VLM 识物、单目深度与 3DGS 扫描，但缺少 133° 超广角标定出厂参数与可控曝光/FPS Profile。 |
| **SLAM / CV 相机** | **2× 单色全局快门**（640×480 @30fps，150°×120° 鱼眼） | **4× 自研堆叠数字像素单色全局快门 HDR**（512×512 @30fps，119°×119°，**>110 dB 单帧 HDR**，前置构成**宽重叠双目立体对**） | ❌ **完全缺失**（无任何辅助 CV / SLAM 全局快门相机） | **最大几何鸿沟**：Display 无原生双目立体视觉与无畸变宽基线 SLAM 观测，必须靠离线 SfM / VGGT / DepthCrafter 补齐。 |
| **眼动追踪（Eye Tracking）** | **2× IR 相机**（640×480，最高 90Hz，全局快门） | **2× 400×400 IR 相机 + 每眼 8 颗 IR LED**（端侧实时高达 **90Hz**，输出单/双眼射线、瞳孔位置与直径、眨眼、聚散深度、IPD） | ❌ **完全缺失**（镜框无向内红外眼动相机与 IR LED） | **硬件不可逾越缺口**：无法获取佩戴者视线焦点（Gaze Fixation）与 3D 凝视点。 |
| **IMU 惯性测量单元** | **2× 6 轴 IMU**（1000Hz + 800Hz，与相机硬件纳秒同源时钟） | **2× 6 轴 IMU**（典型 **800Hz**，最高 **1600Hz**，与 4 CV 相机硬件纳秒同步，供端侧 VIO 预积分） | ⚠️ **单侧消费级 IMU**（VDK `glasses.motion` 暴露 5–60Hz 加速度计/陀螺仪/磁力计/姿态四元数 + `band.motion` 腕部 IMU，**无硬件相机帧级同步时间戳**） | Display 无法跑亚厘米级紧耦合 VIO，但 30–60Hz 头部角速度与姿态足以驱动防抖质检门与粗位姿先验。 |
| **麦克风与骨传导** | **7 麦空间阵列**（48kHz） | **7 麦空间阵列（48kHz）+ 鼻托 Knowles V2S200D 接触麦/骨导麦（48kHz，强风降噪隔离佩戴者人声）** | ⚠️ 消费级多麦降噪（面向通话与 `"Hey Meta"`；第三方通过 VDK 获语音流/转写，**无 7 通道原始空间阵列裸流与鼻托接触麦**） | Display 满足 ASR/对话记忆（如 Mnesis Bee），但无法做科研级声源定位（DOA）或强噪声风洞级纯净人声分离。 |
| **生物与环境传感器** | 磁力计（10Hz）、气压计（50Hz）、GPS、Wi-Fi/BLE 信标 | 磁力计（100Hz/400Hz）、气压计（100Hz/240Hz）、**鼻托 PPG 心率（128Hz/512Hz）**、**ALS 多光谱+UV 环境光**、**GNSS**、**佩戴近距离传感器**、**SubGHz 无线多机时间对齐** | ⚠️ 仅手机代理 GPS + 基础磁力计/佩戴检测（**无 PPG 心率、无气压计、无多光谱 ALS、无 SubGHz 硬件时钟同步**） | Display 面向轻量交互，缺少生理遥测与纳秒级多机物理同步能力。 |
| **算力与端侧感知** | 高通 SD835，4GB RAM，128GB UFS，Android 7.1；无端侧 MP，全靠云端 MPS | **Meta 自研低功耗定制协处理器**，端侧实时运行 **VIO（10Hz+800Hz）+ Eye Tracking（90Hz）+ 21 点 Hand Tracking（30Hz）** | 高通 Aurora / Android 14（系统全锁，无法在眼镜端部署第三方原生推理）；需依赖配对手机/边缘主机（Pixel 8 Pro / Mac）运行 AI 推理 | Display 的 AI 算力必须遵循“眼镜轻交互 + 手机/工作站重推理”分层架构（参见 ADR-0001/0004）。 |
| **续航与连接** | ~1.5 小时连续录制（2.5Wh），磁吸 USB，75g | **6–8 小时连续录制**，Wi-Fi 6E + BT 5.3（双天线），USB 控制+推流 | 日常混合续航（数小时，1080p 连续推流受热与功耗限制），**Type-C 仅充电无 ADB/DP**，需经手机 BT/Wi-Fi Direct 转发 | Display 必须用手机（ADB / LAN `:7333`）作为桥接网关，且不适合高热连续 8 小时无休重采集。 |
| **数据协议与云服务** | 开放 VRS 文件 + `aria_mps` 云端 MPS（SLAM/Hand/Gaze） | 开放 VRS 文件 + `aria.sdk_gen2`（HTTP/HTTPS/WebRTC/ROS2）+ `aria_mps` 云端 MPS | **无 VRS、无 MPS 访问权**；两条互斥路径：**DAT SDK**（合规上架但能力受限）或 **Visor/VDK**（开放流与 HUD 但不可上架） | 需通过自建转换桥接层（`apps/aria-bridge`）将 VDK / 扫描数据映射为 Aria MPS 兼容 Schema。 |

> **关键洞察：** Meta Ray-Ban Display 并不是“缩水版 Aria Gen 2”，而是**与 Aria Gen 2 能力高度互补的另一半拼图**——Aria Gen 2 是**“只看只录不显示”的科研传感器阵列**，Meta Ray-Ban Display 是**“能看能显能震动”的随身人机闭环终端**。

---

## 3. 功能迁移可行性三维矩阵

以下将 `projectaria_tools`（v2.4.1）与 `projectaria-plugins`（`aria-ark` v1.0.0）的核心能力逐项归类到三个决策象限：**可直接复用（Direct Reuse）**、**适配降级可替代（Adapted / Degraded Replacement）**、**硬件受限不可迁移（Hard-Blocked）**。

### 3.1 `projectaria_tools` 核心组件迁移矩阵

| 组件 / 能力 | 迁移评级 | 在 Aria Gen 2 中的原貌 | 迁至 Meta Ray-Ban Display 的工程方案与替代栈 | 关键落差 / 风险提示 |
|---|---|---|---|---|
| **MPS 标准目录与 CSV/JSONL Schema**（`closed_loop_trajectory.csv`、`open_loop_trajectory.csv`、`online_calibration.jsonl`、`wrist_and_palm_poses.csv`、`semidense_points.csv.gz`） | 🟢 **可直接复用** | `core/mps/` 权威 C++ 读取器定义的标准目录树与精确列名 | **直接复用为 Mnesis 统一时空落盘契约**，由 `apps/aria-bridge/vrs_mps_bridge.py` 严格按同列名导出，使下游训练与可视化脚本零改动兼容双硬件。 | Display 导出需附带 `ego_manifest.json` 标注精度等级与字段缺失（如无双目 SLAM 相机标定）。 |
| **`aria_rerun_viewer` / `viewer_mps` 可视化架构** | 🟢 **可直接复用（架构/Rerun 生态）** | 基于 Rerun SDK 将 RGB、轨迹、点云、手部、IMU 1D 曲线联合可视化 | 保留 Rerun 作为 Mnesis 统一 3D 回放器；针对 Display 导出的 MPS 兼容目录 + RGB 帧目录编写轻量 Rerun 加载清单（`rerun_ingest_manifest.json`），绕开对 `.vrs` 文件的强绑定。 | 原生 `aria_rerun_viewer --vrs` 强依赖 `.vrs` 输入，需改为读取 MPS CSV + PNG/MP4 帧流。 |
| **开放科学后处理模型（`EgoBlur`、`Boxer`）** | 🟢 **可直接复用（已落地）** | `EgoBlur` 对第一视角图像做人脸/车牌打码；`Boxer` 从带位姿图像+点云抬升 3D 框 | **已落地 `apps/local-mps/privacy/egoblur.py`**：支持 Meta EgoBlur v2.0.1（Apache-2.0，手动置入 `.jit` 生效，含 MPS→CPU 安全回退）及默认商用合规兜底 `mediapipe_blazeface` + OpenCV Haar（TUM 640×480 实测 **`2.48–17.4 ms/帧`**）；`Boxer` 可接在 Local MPS 导出结果之后。 | EgoBlur 官方 `.jit` 需人工在 `projectaria.com/tools/egoblur/` 填表获取；无 `.jit` 时默认兜底已保障零阻塞运行。 |
| **`gen2_mp_csv_exporter` 设计范式** | 🟢 **可直接复用（已落地）** | 将 Gen 2 端侧 MP 流直接导出为与云端 MPS 同构的 CSV/JSONL | **已落地 `apps/aria-bridge/vrs_mps_bridge.py` + `apps/local-mps/pipeline.py`**：导出完整 `mps/` 目录（含 27 列腕掌 + 155 列 21 点手部 CSV）并通过官方 `projectaria_tools.core.mps` 6 项 C++ reader 实测校验。 | 原生二进制仅认 Gen 2 VRS，我们以 Python 管线 + 官方 C++ reader 验证闭环替代。 |
| **标定、投影与去畸变数学库（`calibration_utils.py` / `OPENCV` / `Fisheye624`）** | 🟡 **适配降级可替代（已落地）** | 出厂标定 + MPS 在线标定（含 rolling shutter readout time 与相机-IMU 时延） | **已落地 `apps/local-mps/calib.py` + `sync.py`**：支持 OpenCV ChArUco 标定板生成与视频解算（`source="charuco"`，无标定时自动降级 `estimated_prior`）；IMU 与视觉角速度互相关时间同步实测恢复误差 **`< 5 ms`**。 | Display 无出厂单机精细标定 JSON，建议真机首测前用 `calib.py board` 完成一次屏幕标定。 |
| **MPS SLAM 6DoF 轨迹（1kHz 闭环 / 800Hz VIO）** | 🟡 **适配降级可替代（已实测落地）** | 4 CV 相机 + 800Hz 双 IMU 融合的厘米级度量 6DoF 轨迹（带 `graph_uid` 回环消除漂移） | **已落地胜出方案 `da3-base+pycolmap_ba`（详见 [`geometry-bakeoff.md`](research/geometry-bakeoff.md) 与 [ADR-0006](decisions/0006-local-mps-stack.md)）**：`depth-anything/DA3-BASE`（Apache-2.0，0.504 GiB，M2 Max MPS）+ `pycolmap 4.2.1` 全局 BA + IMU 静止段重力 Z-up 对齐。TUM 实测：`freiburg1_desk` (110 帧) Sim3 ATE **`0.0288 m`**（端到端 **`0.02935 m`**）、`freiburg2_xyz` (120 帧) Sim3 ATE **`0.00381 m`**（优于纯 COLMAP `0.00383 m`），峰值内存 `2.07 GB`；`Pi3`（CC-BY-NC-4.0）已淘汰，`MapAnything-Apache`（4.58 GiB）保留为可选插件。 | 单目视觉在无外部标定尺时仍存在绝对尺度漂移，且 IMU 为 5–60Hz 异步采样，不可混同 Aria Tier-1 硬件真值。 |
| **MPS 半稠密点云（`semidense_points.csv.gz`）与立体深度（FoundationStereo）** | 🟡 **适配降级可替代（已实测落地）** | 4 CV 相机多视角三角化半稠密点云；前置双目跑 FoundationStereo 获度量深度 | **已落地 `apps/local-mps/geometry/points.py`**：利用 `DA3-BASE` 逐帧稠密深度与置信度，经反投影 + 多视角重投影一致性过滤（`rel_depth_tol=0.15`）+ 一阶误差传播 + 4 cm 体素降采样，TUM `freiburg1_desk` 110 帧端到端导出 **`25,000` 个**兼容 `Point3DSample` 点云（耗时 `0.24 s`）并通过官方 `GlobalPointCloudReader` 校验。 | 缺少前置双目物理视差，绝对米制尺度依赖 metric 深度先验、已知参照物或遥操机械臂基座标定。 |
| **MPS 手部追踪（30Hz 21 关键点 + 手腕/手掌位姿）** | 🟡 **适配降级可替代（已实测落地）** | 4 广角 CV 相机联合观测双手，输出 30Hz 21 关节 3D 坐标与手腕/手掌法向量 | **已落地 `apps/local-mps/hands/`（详见 [`hands-bakeoff.md`](research/hands-bakeoff.md)）**：默认 **MediaPipe HandLandmarker (`VIDEO`, Apache-2.0, 7.5 MB)** 在 M2 Max 达 **1080p `35.68 FPS`**（TUM 无手场景 `0.0%` 误检）；结合几何 metric 深度图锚定（原始 Z 轴抖动降低 **2.7×–3.5×**，MAE `0.971 cm`）+ **One-Euro 平滑**（加速度抖动再降 **−68% ~ −87%**）+ `<=0.5s` SLERP 插值；融合 `band.gestures` 捏合对齐均值误差 **`6.27 ms`**（100% `< 30 ms`）与离画面 `band.motion` 四元数填补（朝向 MAE **`3.32°`**）。**WiLoR (MANO)** 保留为可选插件并在无 MANO 授权文件时优雅跳过。 | Display 单目 RGB FOV 较窄，手出画超过 `0.5 s` 仅靠单手 Band IMU 维持腕部朝向（标注 `pose_source="neural_band_imu"`），无法还原离画面手指细粒度弯曲。 |
| **VRS 二进制容器与 `VrsDataProvider`** | 🟡 **适配降级可替代** | 高效多流纳秒同步二进制容器（支持 H.265/Opus/IMU/Pose 混合封装） | **不强行构造伪造 `.vrs` 文件**。Display 侧以轻量 **目录包（RGB 帧/MP4 + JSONL 遥测 + 标准 MPS CSV/JSONL + `ego_manifest.json`）** 作为落地格式；仅当未来与外部 VRS-only 管线强对接时，再在工作站离线通过 `pyvrs` 打包。 | 避免在 macOS/移动端引入重型 C++ VRS 编译链；且非 Aria VRS 永远无法通过云端 MPS 校验。 |
| **Meta 云端 MPS 服务（`aria_mps` CLI）** | 🔴 **硬件受限不可迁移** | 上传 Aria VRS → Meta 云端跑闭源 SLAM / Multi-SLAM / Hand Tracking | **彻底不可行（严禁尝试绕过）**：Meta 云端 MPS 强制要求经 `vrs_health_check` 校验的真实 Aria Gen 1/2 VRS（需多目 CV 相机流、硬件同步双 IMU、设备标定与 ARK 账号授权）。 | 必须在本地工作站/Mnesis 云端以开源替代栈（DepthCrafter + COLMAP/VGGT + HaMeR）自建“Mnesis Local MPS”。 |
| **红外眼动追踪（90Hz Eye Gaze / 瞳孔 / IPD / 聚散深度）** | 🔴 **硬件受限不可迁移** | 双目 400×400 IR 相机 + 16 颗 IR LED 端侧实时估算 90Hz 视线射线 | **彻底不可行**：Display 无向内眼动相机。在视觉注意任务中仅可用“头部中心视线（Head-Forward Ray）+ VLM 显著性区域”作极粗粒度近似，严禁混同真实眼动真值。 | 在 `ego_manifest.json` 中显式标记 `eye_gaze: unavailable (hardware_absent)`。 |
| **Aria 硬件控制协议（`aria.sdk_gen2` / 端侧协处理器 / SubGHz 多机硬同步 / 7 麦空间阵 / PPG）** | 🔴 **硬件受限不可迁移** | USB/Wi-Fi 控制 Aria 录制推流、自定义 Profile、SubGHz 纳秒对齐、心率与骨导音频 | **彻底不可行**：Display 控制层必须走 **Visor/VDK（研发内测）** 或 **Meta DAT SDK（商业上架）**；多机时间对齐降级为 NTP / PTP 软件时钟或视觉闪光/音频拍板同步。 | 硬件与固件全锁（ADR-0001），无底层替换空间。 |

### 3.2 `projectaria-plugins`（14 个 Skills）迁移矩阵

| 分类 | 包含 Skills | 迁移评级 | 在 Mnesis EgoWear OS 中的复用方式 |
|---|---|---|---|
| **AI 插件架构与工程规范** | 仓库整体架构（`.claude-plugin` / `.codex-plugin` / `gemini-extension.json` / `SKILL.md` + `scripts/validate_*.py`）+ `aria-knowledge` 路由范式 | 🟢 **可直接复用** | 直接复制其**“一处源码多 Agent 分发（Claude/Codex/Gemini/Pi）+ Source-of-Truth 索引 + CI 自动校验”**范式，构建未来的 **`mnesis-egowear-plugins`**（覆盖 VDK、DAT、Phidias 40 字红线、gsplat-scanner、aria-bridge）。 |
| **实时 WebApp 与可视化模板** | `web-app-creator`（`websocket_bridge.py`、3D 姿态模板、语音管线）、`integrations`（FoundationStereo/HLOC 范式） | 🟡 **适配降级可替代** | 借鉴 `web-app-creator` 的 `ws://localhost` 事件桥 + 3D 姿态前端面板，对接本仓库 **`apps/mission-control/`** 与 **`apps/aria-bridge/`**；将 `integrations` 替换为 **DepthCrafter + VGGT + SpatialForge 4DGS**。 |
| **机器人与流媒体集成模式** | `client-sdk-ros2-integration`、`webrtc-streaming`、`cloud-streaming` | 🟡 **适配降级可替代** | 借鉴其 ROS2 自定义消息、标定同步和低延迟双向音频设计模式，但在协议层替换为 **Visor/VDK + `rosbridge` / Zephyrus Protocol**（与 `apps/robotics-cockpit/` 对齐）。 |
| **开放数据集与本地数据读取** | `projectaria-tools`、`pilot-dataset`、`vrs-cli` | 🟢/🟡 **科研端直接复用** | 当 Mnesis 算法团队使用 **Aria Gen 2 Pilot Dataset** 做预训练或评测基准时直接安装使用；与 Display 数据在 MPS CSV 层无缝对齐。 |
| **Aria 硬件与云端 MPS 强绑定 Skills** | `client-sdk`、`mps`、`custom-profile`、`vrs-health-check`、`timecode-bridge` | 🔴 **不可直接用于 Display** | 仅在团队采购/接入真实 Aria Gen 2 科研设备时启用；对 Display 数据需用本仓库自建的 `apps/gsplat-scanner/quality_gate.py`（替代 `vrs-health-check`）与 `apps/aria-bridge/`（替代 `gen2_mp_csv_exporter` + 部分本地 MPS 导出）。 |

---

## 4. 对 Mnesis Labs 具身数据引擎的战略建议

Mnesis Labs 的使命是构建**具身智能的时空记忆数据引擎（Spatial Memory for Embodied AI）**。调研 Project Aria Gen 2 后，最关键的战略判断是：**不要在消费级眼镜（Meta Display / 自研 Iris）与科研级眼镜（Aria Gen 2）之间做非此即彼的二选一，而要用统一的数据 Schema 将两者编织成“金字塔型双轨数据飞轮”。**

### 4.1 双轨互补架构：消费级随身闭环 × 科研级真值标定

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                     Mnesis Unified Ego-Schema (MPS-Compatible)               │
│   mps/slam/{closed_loop_trajectory.csv, online_calibration.jsonl, ...}       │
│   mps/hand_tracking/wrist_and_palm_poses.csv + neural_band/band_events.jsonl │
│   + ego_manifest.json (硬件谱系 · 精度分层 Tier-1/2/3 · 字段缺口显式声明)       │
└───────────────────▲──────────────────────────────────────▲───────────────────┘
                    │                                      │
   ┌────────────────┴─────────────────┐   ┌────────────────┴──────────────────┐
   │  轨道 A：科研真值层（Tier-1）      │   │  轨道 B：规模采集与交互层（Tier-2） │
   │  Project Aria Gen 2 + ARK/MPS    │   │  Meta Ray-Ban Display / Mnesis Iris│
   │  · 4 CV HDR + 800Hz IMU + IR眼动 │   │  · 1080p RGB + 60Hz IMU + 600HUD  │
   │  · 原厂 VRS + 云端/端侧 MPS 真值  │   │  · Neural Band sEMG + 震动盲操    │
   │  · 作用：算法评测基准、尺度标定、  │   │  · 本地替代栈：DepthCrafter +     │
   │    手部/深度模型蒸馏教师数据       │   │    COLMAP/VGGT + HaMeR + Themis   │
   └──────────────────┬───────────────┘   └──────────────────┬────────────────┘
                      │                                      │
                      └──────────────────┬───────────────────┘
                                         ▼
        ┌────────────────────────────────────────────────────────────────┐
        │                  Mnesis 下游统一消费引擎                        │
        │  · Mnesis Daedalus（AIRBOT / LeRobot 具身策略训练）             │
        │  · DepthCrafter × SpatialForge（3D/4DGS 物理孪生重建）          │
        │  · Mnesis Ambrosia + Themis（时空记忆检索、质量门控与资产清洗）  │
        │  · Rerun Unified Viewer（双硬件同屏可视化审片）                 │
        └────────────────────────────────────────────────────────────────┘
```

### 4.2 统一 Data Schema 核心设计原则（`ego_manifest.json` + MPS 交集）

1. **列名零漂移（Zero-Drift Column Parity）：** 所有交集文件严格沿用 `projectaria_tools/core/mps/` C++ 读取器定义的列名与单位（时间戳 `tracking_timestamp_us` 单调微秒 + `utc_timestamp_ns` 墙钟纳秒；四元数 `qx,qy,qz,qw` 单位化；重力单位 `m/s²`；位置单位米）。任何已支持 Aria MPS 的下游训练代码或 Rerun 脚本，无需改写解析器即可读取 Meta Display 数据。
2. **显式精度分级与诚实缺失标注（Explicit Provenance & Honesty）：** 严禁将 Display 的单目估计位姿或 Neural Band 腕部代理位姿伪装成 Aria 亚厘米级度量真值。必须在 `ego_manifest.json` 与 `aria_gen2_field_diff.json` 中标明：
   - `quality_tier`：`tier1_aria_mps_metric`（Aria 云端 MPS）、`tier2_display_local_mps`（已落地，Display + `da3-base+pycolmap_ba` + MediaPipe + EgoBlur 本地管线；保留 `tier2_display_sfm_depthcrafter` 为向后兼容别名）、`tier3_display_vdk_prior`（Display 实时先验/IMU 航位推算）。
   - `sensor_availability`：显式列出 `eye_gaze: absent`、`slam_cv_cameras: 0`、`neural_band_semg: gesture_and_imu_only`。
3. **打通 Neural Band 跨代资产：** 鉴于 Aria Gen 2（v2.4.1 Tutorial 9）与 Meta Display 共用 **Meta Neural Band**，我们在 MPS 目录旁新增 `mps/neural_band/band_events.jsonl`，将 Display 的 `band.motion`（IMU/四元数）与 `band.gestures`（手指/捏合/滑动）统一记录到与 `tracking_timestamp_us` 对齐的时间轴上，为未来 **sEMG 意图预测 + 机器人灵巧手遥操（Mnesis Daedalus）** 提前沉淀多模态对齐语料。
4. **为自研硬件 Mnesis Iris 提供规格演进坐标：** 从 Aria Gen 2 的硬件设计吸取三条最关键的传感器教训，直接输入未来 **Mnesis Iris** 的 EVT/DVT 规格定义：
   - 至少增加 **2 颗全局快门低功耗单色 CV 相机** 与主 IMU 做硬件帧同步（即可在本地跑出接近 Aria 的度量级 VIO，大幅减轻后端 DepthCrafter/COLMAP 的尺度漂移）；
   - 预留 **鼻托接触麦/骨导麦** 以解决工业车间与户外强风下的语音记忆（Mnesis Bee）信噪比瓶颈；
   - 原生支持 **Aria MPS 兼容的出厂标定 JSON 与端侧时间戳单调时钟**。

### 4.3 可落地的分阶段迁移实施清单与最新状态

| 阶段 | 当前状态 | 核心交付物 | 实测验收结果 / 下一步标准 |
|---|---|---|---|
| **Phase 0：Schema 兼容桥接落地** | **已完成 ✅** | `apps/aria-bridge/`（`vrs_mps_bridge.py` + `app.py` + `test_aria_bridge.py`）与 [ADR-0005](decisions/0005-project-aria-compatibility-bridge.md) | 已支持 `tier2_display_local_mps`（兼容别名 `tier2_display_sfm_depthcrafter`）及 27 列 + 155 列手部 CSV 导出，主 `.venv` 9/9 PASSED，FakeVisor 推送合规 ≤40 字。 |
| **Phase 1：Local MPS 离线几何与采集管线** | **已完成 ✅** | `apps/ego-capture/` + `apps/local-mps/`（`ingest`, `calib`, `sync`, `geometry/*`, `bench/*`, `pipeline`, `app`, `third_party.lock.json`）、[`geometry-bakeoff.md`](research/geometry-bakeoff.md)、[ADR-0006](decisions/0006-local-mps-stack.md) | 选定商用合规 **`da3-base+pycolmap_ba`**（Apache-2.0 + BSD-3）；TUM `freiburg1_desk` 110 帧端到端 ATE **`0.02935 m`**、**`25,000`** 点云、官方 `projectaria_tools` 6 项 C++ reader 全绿，生成 `local_mps.rrd`（24 MB）。 |
| **Phase 2：手部 3D 关键点 + Neural Band 融合与隐私门禁** | **已完成 ✅** | `apps/local-mps/hands/`（MediaPipe + 深度锚定 + One-Euro + `band_fusion` + WiLoR 可选插件）、[`hands-bakeoff.md`](research/hands-bakeoff.md)、`apps/local-mps/privacy/egoblur.py` | MediaPipe 1080p 实测 **`35.68 FPS`**，One-Euro 降抖 **−68% ~ −87%**，Band 捏合对齐均值 **`6.27 ms`**（100% `< 30 ms`）；EgoBlur/BlazeFace 脱敏 **`2.48–17.4 ms/帧`**；双环境 120/120 测试全绿。 |
| **Phase 3：真机标定闭环、双硬件联合基准与 Plugin 生态化** | **待推进 🚧** | 1) 用真实 `Meta RB Display 0006` 录制 ChArUco 标定与手部/Band 会话复核；2) 按需申请 EgoBlur `.jit` / MANO 权重；3) 引入 Aria Gen 2 Pilot Dataset 对比并封装 **`mnesis-egowear-plugins`** | 1) 完成真实 `greatwhite` 首次 ChArUco 标定与 30s 真机 Local MPS 端到端录像回放；2) 输出相对 Aria Gen 2 Pilot 的量化误差基准并发布多端 Agent Skill 包。 |

---

## 5. 参考信源索引

- Project Aria Gen 2 Documentation: <https://facebookresearch.github.io/projectaria_tools/gen2/>
- Aria Gen 2 Hardware Specification: <https://facebookresearch.github.io/projectaria_tools/gen2/technical-specs/device/hardware>
- Aria Gen 2 On-Device Machine Perception: <https://facebookresearch.github.io/projectaria_tools/gen2/ark/device/on_device_mp>
- Aria Gen 2 Profiles: <https://facebookresearch.github.io/projectaria_tools/gen2/technical-specs/device/profile>
- Aria Gen 2 `gen2_mp_csv_exporter` Docs: <https://facebookresearch.github.io/projectaria_tools/gen2/research-tools/projectariatools/tools/exportcsv>
- Aria Gen 2 Python Visualization (`aria_rerun_viewer` & `viewer_mps`): <https://facebookresearch.github.io/projectaria_tools/gen2/research-tools/projectariatools/tools/pythonviz>
- `projectaria_tools` GitHub Repository (v2.4.1): <https://github.com/facebookresearch/projectaria_tools>
- `projectaria_tools` MPS C++ Readers (`MpsFileNames.h`, `TrajectoryReaders.cpp`, `HandTrackingReader.cpp`, `OnlineCalibrationsReader.cpp`, `GlobalPointCloudReader.cpp`, `SensorCalibrationJson.cpp`)
- `projectaria_tools` Tutorial 9 (Neural Band sEMG): `examples/Gen2/python_notebooks/Tutorial_9_neural_band_emg.ipynb`
- `projectaria-plugins` GitHub Repository (`aria-ark` v1.0.0, 14 Skills): <https://github.com/facebookresearch/projectaria-plugins>
- Mnesis EgoWear 内部决策：[ADR-0001](decisions/0001-egowear-dual-stack-architecture.md) · [ADR-0002](decisions/0002-phidias-additive-hud-design-rules.md) · [ADR-0004](decisions/0004-embodied-teleop-and-4dgs-integration.md)
