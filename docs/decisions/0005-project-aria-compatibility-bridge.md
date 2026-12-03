# ADR-0005：Project Aria MPS Schema 兼容桥接层与双硬件统一时空数据契约

- **状态：** 已采纳（Accepted）
- **日期：** 2026-12-03
- **关联文档：** [`docs/project-aria-migration-analysis.md`](../project-aria-migration-analysis.md) · [`docs/decisions/0001-egowear-dual-stack-architecture.md`](0001-egowear-dual-stack-architecture.md) · [`docs/decisions/0004-embodied-teleop-and-4dgs-integration.md`](0004-embodied-teleop-and-4dgs-integration.md) · [`apps/aria-bridge/README.md`](../../apps/aria-bridge/README.md)

## 背景（Context）

Mnesis Labs 的具身时空记忆数据引擎需要同时吸纳两类差异显著但高度互补的第一视角穿戴硬件数据：
1. **科研级度量真值侧（Project Aria Gen 2 + ARK）：** 具备 4 目全局快门 HDR SLAM CV 相机、12MP RGB、双目 90Hz 红外眼动、硬件纳秒同步 800Hz 双 IMU、7 麦空间阵+鼻托接触麦、PPG/气压计/SubGHz 多机同步，并通过 `projectaria_tools`（v2.4.1）与云端 `aria_mps` 产出事实行业标准的 **MPS 目录树与 CSV/JSONL Schema**（`closed_loop_trajectory.csv`、`open_loop_trajectory.csv`、`online_calibration.jsonl`、`semidense_points.csv.gz`、`wrist_and_palm_poses.csv` 等），且生态原生支持 **Rerun**（`aria_rerun_viewer` / `viewer_mps`）与开源模型（EgoBlur、Boxer、FoundationStereo、HLOC）。
2. **消费级随身闭环侧（Meta Ray-Ban Display `greatwhite` + Neural Band，远期自研 Mnesis Iris）：** 具备 Aria 所没有的 **右眼 600×600 加色光学 HUD** 与 **原生标配 Neural Band sEMG + `band.buzz` 震动**，适合一线大规模日常采集与即时交互，但缺少多目 CV 相机、红外眼动、硬件同步高频双 IMU，也**无法使用原厂 VRS 协议或提交 Meta 云端 MPS 服务**。

若为 Meta Display 另起一套与 Aria MPS 完全割裂的私有落盘格式，将导致下游 **Mnesis Daedalus（LeRobot）**、**DepthCrafter × SpatialForge 4DGS**、**Mnesis Ambrosia（Themis）** 与 **Rerun 可视化器** 必须长期维护两套互不兼容的读取器与坐标系逻辑；反之，若强行在轻量运行环境中引入重型 C++ `projectaria_tools` / VRS 编译依赖，或试图伪造 VRS 提交给 Meta 云端 MPS，又会带来不可接受的工程耦合与平台合规/鉴权阻断。

## 决定（Decision）

建立纯 Python、零 C++ 原生编译依赖的 **Project Aria MPS 兼容桥接层（`apps/aria-bridge/`）**，确立如下五项长期架构契约：

1. **采用 Aria MPS 目录树与精确列名作为 Mnesis 跨硬件交集底座：**
   - `apps/aria-bridge/vrs_mps_bridge.py` 将 Meta Ray-Ban Display 来源数据——包括 **`apps/gsplat-scanner/` 导出目录**（`transforms.json` + `frame_quality_manifest.json` + `colmap/sparse/0/cameras.txt`）与 **Visor/VDK 实时会话**（`camera.live` 帧元信息 + `glasses.motion` 5–60Hz IMU + `band.motion` + `band.gestures`）——转换为与 `projectaria_tools/core/mps/` C++ 读取器列名 **100% 一致**的标准目录包：
     - `mps/slam/closed_loop_trajectory.csv`（严格对齐 `TrajectoryReaders.cpp` 中 `kCloseLoopTrajectoryColumns` 20 列）
     - `mps/slam/open_loop_trajectory.csv`（严格对齐 `kOpenLoopTrajectoryColumns` 20 列）
     - `mps/slam/online_calibration.jsonl`（严格对齐 `OnlineCalibrationsReader.cpp` / `SensorCalibrationJson.cpp` 的 `CameraCalibrations`、`ImuCalibrations`、`ImageSizes`、`ReadoutTimesSec` 字段）
     - `mps/slam/semidense_points.csv.gz`（gzip 压缩，严格对齐 `GlobalPointCloudReader.cpp` 7 列）
     - `mps/hand_tracking/wrist_and_palm_poses.csv`（严格对齐 `HandTrackingReader.cpp` `readWristAndPalmPosesV2` 27 列）
     - `mps/slam/summary.json` 与 `mps/hand_tracking/summary.json`
2. **新增 Neural Band 跨代扩展流，对接 Aria Gen 2 `emg` 演进方向：**
   - 鉴于 `projectaria_tools` v2.4.1（Tutorial 9）已为 Aria Gen 2 引入 Meta Neural Band `emg` 流（StreamId `241-1`），我们在标准目录旁扩展 `mps/neural_band/band_events.jsonl`，在单调 `tracking_timestamp_us` 时间轴上统一沉淀 VDK `band.motion` 与 `band.gestures` 肌电意图事件。
3. **强制诚实溯源与精度分层（`ego_manifest.json` + `aria_gen2_field_diff.json`）：**
   - 每次导出必须同步生成 `ego_manifest.json`、`aria_gen2_field_diff.json` 与 `rerun_ingest_manifest.json`，显式声明：
     - 数据精度等级（`tier1_aria_mps_metric` / `tier2_display_sfm_depthcrafter` / `tier3_display_vdk_prior`）；
     - 传感器缺失与替代来源（例如 `eye_gaze: hardware_absent`、`slam_cv_cameras: 0`、位姿来自单目 SfM/球面先验而非 4CV+800Hz 紧耦合 SLAM、手腕位姿来自 Neural Band/单目代理而非 30Hz 四目 CV 21 关键点），**严禁下游将降级代理数据误用为度量真值**。
4. **本地开源“Local MPS”替代栈分工：**
   - Display 数据严禁上传或伪造为 Aria VRS 提交给 Meta 云端 `aria_mps`；高精度几何与手部重建在工作站侧通过 **DepthCrafter（时序一致单目深度）+ COLMAP/VGGT（闭环位姿与稀疏/稠密点云）+ HaMeR/WiLoR（手部 3D 关键点）+ EgoBlur（隐私打码）** 完成，再由 `aria-bridge` 封装为标准 MPS 包。
5. **眼镜端实时闭环遵守 Phidias 光学红线：**
   - `apps/aria-bridge/app.py` 复用 `apps/shared/` 的双模连接器（支持 `--demo --port 8099` 与 `--adb --serial 3A231FDJG0008A`）及 Phidias 主题组件，在导出完成时向眼镜/FakeVisor 推送进度 HUD 与 `display.cards.set` 常驻摘要卡片，全部单屏文本强制通过 `≤ 40` 字红线校验并触发 `band.buzz` 震动确认。

## 备选方案（Alternatives Considered）

- **方案 A：把 Meta Display 视频封装为 `.vrs` 并尝试调用 Meta 云端 `aria_mps` 处理。**
  - *否决原因：* Meta 云端 MPS 强制执行 `vrs_health_check`、多目 CV+IMU 同步校验、设备出厂标定验证与 ARK 伙伴账号鉴权，Display 单目视频既不满足物理传感器前提，也违反平台服务边界。
- **方案 B：在 `meta-glasses-lab` 中直接强依赖 `projectaria-tools` C++/Python 原生 wheel 做写盘。**
  - *否决原因：* `projectaria_tools` 主要是只读解析器（C++ 依赖 Boost/Eigen/Sophus/VRS/zstd/lz4，且官方明确限定 Python 3.10–3.12 兼容窗口），将其引入轻量穿戴运行时徒增环境脆弱性；而 MPS 输出本身是开放标准的 CSV/JSONL/GZIP 文本格式，用标准库 + NumPy 生成更加透明、零依赖且可 100% 单元测试校验。
- **方案 C：仅保留 `gsplat-scanner` 的 Nerfstudio `transforms.json`，不兼容 Aria MPS。**
  - *否决原因：* `transforms.json` 缺乏时间戳、IMU 速度/角速度、重力向量、在线标定、手腕/手掌位姿与质量分数，无法满足具身策略训练（LeRobot/Daedalus）与 Rerun 跨硬件联合评测需求。

## 后果与约束（Consequences）

- **正向：**
  - 下游 Rerun 可视化器、具身训练管线与 Themis 质检器可用同一套 MPS 解析接口消费 Aria Gen 2 与 Meta Ray-Ban Display（及未来 Mnesis Iris）两类硬件数据；
  - 纯 Python 实现使得 `apps/aria-bridge/` 可在任意 macOS/Linux 开发机上秒级运行与单测，零外部编译成本；
  - 显式 `aria_gen2_field_diff.json` 防止科研与工程团队误混不同物理精度的数据集。
- **约束：**
  - 本桥接层仅负责 **Schema 映射、坐标变换与诚实元数据封装**，不能凭空创造缺失的物理精度（如红外眼动或硬件 800Hz 同步）；进入训练前必须以 `ego_manifest.json` 中的 `quality_tier` 字段做数据配比与加权；
  - 若未来 `projectaria_tools` 升级 MPS CSV/JSONL 列定义，需同步更新 `vrs_mps_bridge.py` 常量与 `test_aria_bridge.py` 列名断言测试。
