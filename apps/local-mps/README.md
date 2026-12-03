# Mnesis Local MPS (`apps/local-mps`)

面向 **Meta Ray-Ban Display（`greatwhite` + Neural Band）** 的本地工作站级 Project Aria MPS 兼容感知管线，在 Apple Silicon（M2 Max MPS / CPU，无 CUDA）上端到端输出与官方 **`projectaria_tools` v2.4.1** 100% 兼容的 **Tier-2（`tier2_display_local_mps`）** 轨迹、半稠密点云、3D 手部关键点、EgoBlur 脱敏帧与 **Rerun `.rrd`** 可视化文件。

## 默认胜出栈与 TUM 实测基线（详见 `docs/research/geometry-bakeoff.md` & `hands-bakeoff.md`）

- **几何重建（默认 `auto` → `hybrid` / `da3+pycolmap_ba`）**：`depth-anything/DA3-BASE`（Apache-2.0，0.504 GiB，MPS）+ `pycolmap 4.2.1`（BSD-3-Clause）全局 Bundle Adjustment。
  - **TUM `freiburg1_desk` 端到端实测（110 帧, `stride=5`）**：Sim3 ATE RMSE **`0.02935 m`**（bake-off 基准 `0.0288 m`），输出 **25,000** 个多视角一致半稠密 3D 点云，全链路耗时 ~31.6 s（几何 25.3 s、点云 0.24 s、手部 2.12 s、脱敏 1.93 s、PAT 校验 0.10 s、Rerun `.rrd` 0.74 s），官方 `projectaria_tools.core.mps` 读出 `closed_loop=110` / `open_loop=110` / `online_calibration=3` / `semidense_points=25000`。
- **3D 手部追踪（默认 `mediapipe`）**：MediaPipe HandLandmarker（Apache-2.0，7.5 MB）+ 深度锚定 + One-Euro 平滑 + Meta Neural Band 离画面融合（1080p `35.7 FPS`，捏合对齐误差均值 `6.27 ms` < 30 ms）。
- **隐私脱敏（默认 `egoblur`）**：Meta EgoBlur v2.0.1（Apache-2.0；若未手动放置 `.jit` 权重，自动降级至商用合规 Apache-2.0 `mediapipe_blazeface` 兜底，17.4 ms/帧）。
- **第三方版本与许可锁定**：见 [`third_party.lock.json`](third_party.lock.json)。

## 管线阶段（支持逐阶段落盘缓存与 `--rerun-from` 断点重跑）

1. **`ingest` (`ingest.py`)**：解码 `ego-capture` 会话目录、本地 MP4、TUM RGB-D 序列或图像目录，复用 `apps/gsplat-scanner/quality_gate.py` 过滤模糊/欠曝帧并筛选关键帧。
2. **`calib` (`calib.py`)**：加载 ChArUco 标定 JSON、TUM 出厂内参或 `estimate_prior_intrinsics` 先验。
3. **`geometry` (`geometry/`)**：支持 `hybrid` (`da3+pycolmap_ba`) / `da3` / `mapanything` / `colmap` / `pi3` 后端。
4. **`scale_gravity` (`geometry/scale.py`)**：度量深度尺度对齐 + 静止段 IMU 加速度计重力方向 Z-up 对齐。
5. **`points` (`geometry/points.py`)**：深度反投影 + 多视角一致性检查 + 体素降采样，导出兼容 `Point3DSample` 点云。
6. **`sync` (`sync.py`)**：视觉角速度与陀螺仪角速度互相关时间偏移估计。
7. **`hands` (`hands/`)**：单目 3D 手部 21 关键点追踪 + Neural Band `band_fusion`。
8. **`privacy` (`privacy/egoblur.py`)**：EgoBlur 人脸/车牌脱敏。
9. **`export_aria` (`apps/aria-bridge/vrs_mps_bridge.py`)**：封装为标准 `mps/` 目录树与 `ego_manifest.json`（`quality_tier="tier2_display_local_mps"`）。
10. **`pat_verify`**：调用官方 `projectaria_tools.core.mps` C++ 读取器交叉验证轨迹、在线标定、点云与手部 CSV。
11. **`rerun_rrd`**：生成可直接用 `rerun local_mps.rrd` 打开的 3D 可视化录像。

## 快速运行

```bash
# 1. 在 TUM freiburg1_desk 上运行完整端到端管线（.venv-perception）
KMP_DUPLICATE_LIB_OK=TRUE HF_HOME=~/.cache/mnesis-models TORCH_HOME=~/.cache/mnesis-models \
  .venv-perception/bin/python apps/local-mps/app.py \
  --tum freiburg1_desk --stride 5 --max-frames 110 \
  --output-dir /tmp/mnesis_local_mps_tum_final --backend auto

# 2. 处理 ego-capture 会话并向 FakeVisor :8099 推送 <=40 字完成摘要卡
KMP_DUPLICATE_LIB_OK=TRUE HF_HOME=~/.cache/mnesis-models TORCH_HOME=~/.cache/mnesis-models \
  .venv-perception/bin/python apps/local-mps/app.py \
  --session /tmp/ego_cap_01 --output-dir /tmp/mnesis_local_mps_out \
  --push --fake --port 8099

# 3. 处理本地视频 + IMU 并推送到真实 Meta Ray-Ban Display（Pixel 8 Pro ADB）
KMP_DUPLICATE_LIB_OK=TRUE HF_HOME=~/.cache/mnesis-models TORCH_HOME=~/.cache/mnesis-models \
  .venv-perception/bin/python apps/local-mps/app.py \
  --video sample.mp4 --imu glasses_motion.jsonl \
  --output-dir /tmp/mnesis_local_mps_out \
  --push --adb --serial 3A231FDJG0008A

# 4. 仅从 export_aria 阶段开始重跑（复用已缓存的 geometry.npz）
KMP_DUPLICATE_LIB_OK=TRUE .venv-perception/bin/python apps/local-mps/app.py \
  --tum freiburg1_desk --stride 5 --max-frames 110 \
  --output-dir /tmp/mnesis_local_mps_tum_final --rerun-from export_aria
```

## 测试

```bash
# 轻量单元测试（主 .venv，无重型依赖）
.venv/bin/pytest -v apps/local-mps/tests/test_pipeline.py apps/aria-bridge/test_aria_bridge.py

# 官方 projectaria_tools reader + Rerun .rrd 感知测试（.venv-perception）
KMP_DUPLICATE_LIB_OK=TRUE .venv-perception/bin/pytest -v -m perception apps/local-mps/tests/test_pipeline.py
```
