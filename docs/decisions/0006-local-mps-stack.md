# ADR-0006：Mnesis Local MPS 本地离线感知技术栈选型与双环境隔离决策

- **状态：** 已采纳（Accepted）
- **日期：** 2026-12-04
- **关联文档：** [ADR-0005：Project Aria 兼容桥接](0005-project-aria-compatibility-bridge.md) · [`docs/local-mps-pipeline.md`](../local-mps-pipeline.md) · [`docs/research/geometry-bakeoff.md`](../research/geometry-bakeoff.md) · [`docs/research/hands-bakeoff.md`](../research/hands-bakeoff.md) · [`apps/local-mps/third_party.lock.json`](../../apps/local-mps/third_party.lock.json)

## 背景（Context）

在 [ADR-0005](0005-project-aria-compatibility-bridge.md) 确立“统一 Aria MPS 兼容 Schema + 本地替代栈”之后，我们需要在本地工作站硬件约束下落地一套真正可运行的 **Mnesis Local MPS（`apps/local-mps/`）** 感知管线：
- **硬件与磁盘约束**：主力开发机为 Apple M2 Max（32 GB 统一内存，macOS arm64，PyTorch MPS 可用，**无 CUDA**），初始磁盘剩余约 26–28 GiB，必须全程保留 **`>= 10 GiB`** 可用空间，且单次推理峰值内存 `<= 20 GB`。
- **商用与合规红线**：优先采用宽松商用许可（Apache-2.0 / BSD / MIT）；严禁默认捆绑非商用权重（如 CC-BY-NC-4.0）或绕过需人工填表/注册的官方门控（MANO、EgoBlur `.jit`）。
- **工程稳定性要求**：主 `.venv` 需保持轻量快速（供 Visor/HUD/中控台与 CI 秒级回归），避免被 `torch` / `pycolmap` / `projectaria-tools` 拖慢或触发 macOS `libomp` 冲突。

## 决定（Decision）

基于在 Apple M2 Max 上对 TUM RGB-D（`freiburg1_desk` 110 帧 / `freiburg2_xyz` 120 帧）与真实手部序列的系统 Bake-off 实测，拍板以下四项核心技术栈决策：

### 1. 几何重建默认选型：`da3-base+pycolmap_ba`（快速预览档 `da3`）
- **默认生产后端**：`HybridLearnedBaBackend` = **`depth-anything/DA3-BASE`**（`ByteDance-Seed/Depth-Anything-3` commit `3d835ec1`，代码与权重均 **Apache-2.0**，`0.504 GiB`，MPS 推理）+ **`pycolmap 4.2.1`**（**BSD-3-Clause**）全局 Bundle Adjustment。
  - **实测依据**：`freiburg1_desk` Sim3 ATE RMSE **`0.0288 m`**（端到端管线 `0.02935 m`，`evo 1.38.3` 交叉校验 5 位全吻合），`freiburg2_xyz` Sim3 ATE RMSE **`0.00381 m`**（优于纯 `colmap_sift` 的 `0.00383 m` 且更快 `27.61 s` vs `33.54 s`），峰值内存仅 **`2.07 GB`**；同时输出 100% 帧注册率与逐帧稠密深度+置信度（支撑 `points.py` 生成 25,000 半稠密世界点及 `hands/` 腕部深度锚定），克服纯 COLMAP 在宽基线 `stride=15` 退化至 10/30 注册（`0.866 m`）的短板。
- **快速预览档**：纯 `DA3-BASE`（`--backend da3`），两序列耗时仅 `11.1–11.8 s`（`0.0408 m` / `0.0090 m`）。
- **淘汰与延后项**：
  - **淘汰 `Pi3`（`a65e87ee`）与 `DA3-LARGE/GIANT`**：权重均为 **CC-BY-NC-4.0（禁止商用）**，且 `Pi3` 在无 CUDA 时回退纯 PyTorch RoPE2D，4 帧即需 `9.28 s` / `3.80 GB`。
  - **延后 `MapAnything-Apache`（`3d10cf7a`）为可选 adapter**：虽为 Apache-2.0 且具 metric 尺度，但单分片权重高达 `4.58 GiB` 且非 CUDA 强制 `minibatch_size=1`，不作默认。

### 2. 3D 手部与 Neural Band 融合默认选型：MediaPipe + 深度锚定 + One-Euro + Band Fusion
- **默认零授权后端**：**MediaPipe HandLandmarker (`VIDEO` mode)**（`mediapipe 1.2.3`，**Apache-2.0**，`7.5 MB`）+ 几何模块 metric 深度图锚定（无深度图自动回退 `0.085 m` 手掌宽度先验）+ **One-Euro 时序平滑** + `<= 0.5 s` 短遮挡线性/SLERP 补全 + **`band_fusion.py`**。
  - **实测依据**：1080p 原生分辨率下 **`35.68 FPS`**（纯 CPU XNNPACK，不抢占 MPS 显存），TUM 无手场景 **0.0% 误检**；metric 深度锚定较先验降低原始 Z 轴抖动 **2.7×–3.5×**，One-Euro 进一步降抖 **−68% ~ −87%**；`band.gestures` 捏合对齐均值误差 **`6.27 ms`**（最大 `8.64 ms`，100% 满足 `< 30 ms`）；手部离画面 `0.80 s` 由 `band.motion` 四元数填补，朝向 MAE **`3.32°`**。
- **可选插件**：**WiLoR** 保留为可插拔高精度后端，启动前检查 `MANO_MODEL_DIR` / `~/.cache/mnesis-models/mano`，缺失时严格不绕过 MPI 许可并优雅跳过（`skipped=True`）。

### 3. 隐私脱敏选型：Meta EgoBlur 契约 + Apache-2.0 商用自动兜底
- 优先加载用户按官方流程申请并本地放置的 **Meta EgoBlur v2.0.1**（`28133e56`，**Apache-2.0**）`.jit` TorchScript 权重，并在 Apple Silicon 上内置 **MPS→CPU 安全回退**（规避 TorchScript 算子不兼容）。
- 当本地无 `.jit` 权重时，默认无缝降级为商用合规的 **Apache-2.0 `mediapipe_blazeface`（224 KB）+ OpenCV Haar** 兜底（TUM 实测 `2.48–17.4 ms/帧`），同时支持 `missing_weights_policy="skip"|"error"`。

### 4. 双虚拟环境隔离、缓存与版本锁定策略
- 设立独立 **`.venv-perception`**（`tools/setup_perception.sh` 幂等构建），`pytest.ini` 默认配置 `addopts = -m "not perception"` 与 `norecursedirs = .git .venv .venv-perception repos third_party`，保障主 `.venv` 秒级 111+ 全绿回归。
- 统一在 `apps/local-mps/third_party.lock.json` 锁定第三方仓库 commit SHA 与核实许可证；外部源码浅克隆至被 `.gitignore` 忽略的 `third_party/`，不污染 git submodules；所有大文件权重与 TUM 数据集统一放 `~/.cache/mnesis-models` 与 `~/.cache/mnesis-datasets` 并强制 `>= 10 GiB` 磁盘守卫。
- 将 `apps/aria-bridge/vrs_mps_bridge.py` 升级支持 **`quality_tier="tier2_display_local_mps"`**（保留 `tier2_display_sfm_depthcrafter` 为兼容别名）与 155 列 `hand_tracking_results.csv`，并以官方 `projectaria_tools.core.mps` C++ 6 项读取器作为端到端强制校验门禁。

## 备选方案（Alternatives Considered）

- **在主 `.venv` 中混装所有重型感知依赖**：显著增加环境体积与 OpenMP 冲突风险，拖慢日常 HUD 与中控台迭代。
- **以 DepthCrafter 作为几何重建主路径**：DepthCrafter 侧重视频深度连续性而非多视角相机位姿与 BA 精修，现保留于 `gsplat-scanner` 4DGS 导出下游，不放在 Local MPS 位姿关键路径。
- **直接使用纯 `pycolmap` 作为唯一默认后端**：缺少逐帧稠密深度图（无法支撑点云融合与手部深度锚定），且在第一视角快速转头宽基线场景易发生大规模丢帧。

## 后果与约束（Consequences）

- **正向**：全栈默认组件 100% 商用合规（Apache-2.0 / BSD-3-Clause / MIT），可在无 CUDA 的 MacBook 上 ~31.6 秒跑通 110 帧端到端重建并通过官方 `projectaria_tools` C++ reader 校验，模型总占用仅 ~1 GiB（剩余磁盘 26 GiB）。
- **约束**：macOS arm64 下运行 `.venv-perception` 须传入 `KMP_DUPLICATE_LIB_OK=TRUE`；高精度 MANO 手部网格与官方 EgoBlur `.jit` 车牌检测依赖用户按官方协议手动补齐权重；端到端精度仍受单目尺度先验与 Display 异步 IMU 帧率制约，不可混同 Aria Gen 2 Tier-1 硬件真值。
