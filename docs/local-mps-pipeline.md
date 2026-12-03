# Mnesis Local MPS · 本地离线感知与重建管线使用指南

> **适用模块：** [`apps/ego-capture/`](../apps/ego-capture/README.md) · [`apps/local-mps/`](../apps/local-mps/README.md) · [`apps/aria-bridge/`](../apps/aria-bridge/README.md)
> **架构决策与评测证据：** [ADR-0006：Mnesis Local MPS 技术栈选型](decisions/0006-local-mps-stack.md) · [几何重建 Bake-off 报告](research/geometry-bakeoff.md) · [3D 手部与 Band 融合报告](research/hands-bakeoff.md) · [`third_party.lock.json`](../apps/local-mps/third_party.lock.json)
> **实测运行平台：** Apple M2 Max（32 GB 统一内存，macOS arm64，PyTorch MPS 可用，**无 CUDA**）

---

## 1. 管线定位与默认胜出栈

Meta Ray-Ban Display（`greatwhite` + Neural Band）无法直接提交 Meta 云端 `aria_mps` 服务。**Mnesis Local MPS** 在本地工作站（Apple Silicon MPS / CPU）上提供一套**商用合规、零 CUDA 依赖、与官方 `projectaria_tools` v2.4.1 C++ 读取器 100% 兼容**的离线感知与重建管线，输出标准 **Tier-2（`tier2_display_local_mps`）** 目录包与 **Rerun `.rrd`** 三维可视化录像：

| 感知子系统 | 默认胜出方案 | 许可证（商用合规） | 权重占用 | Apple M2 Max 实测基线 |
|---|---|---|---:|---|
| **几何重建 + 稠密深度** | `da3-base+pycolmap_ba`（`depth-anything/DA3-BASE` + `pycolmap 4.2.1` 全局 BA） | Apache-2.0 + BSD-3-Clause | `0.504 GiB` | TUM `freiburg1_desk` (110 帧) ATE **`0.0288 m`**（端到端 `0.02935 m`）；`freiburg2_xyz` (120 帧) ATE **`0.00381 m`**；峰值内存 **`2.07 GB`** |
| **半稠密 3D 点云** | 深度反投影 + 多视角重投影一致性过滤 + 体素降采样（`geometry/points.py`） | 项目自研 | — | `freiburg1_desk` 110 帧端到端产出 **`25,000` 个**兼容 `Point3DSample` 世界点（耗时 `0.24 s`） |
| **3D 手部 21 点 + 腕带融合** | MediaPipe HandLandmarker (`VIDEO`) + 深度锚定 + One-Euro 平滑 + Neural Band 融合 | Apache-2.0 | `7.5 MB` | 1080p **`35.7 FPS`**（超实时）；One-Euro 抖动降幅 **−68% ~ −87%**；Band 捏合对齐均值 **`6.27 ms`**（100% `< 30 ms`）；离画面 Band IMU 朝向 MAE **`3.32°`** |
| **第一视角隐私脱敏** | Meta EgoBlur v2.0.1（手动放 `.jit` 生效）+ 自动降级 `mediapipe_blazeface` + OpenCV Haar | Apache-2.0 | `0.23 MB`（兜底） / `~0.8 GiB`（`.jit`） | `freiburg1_desk` 端到端脱敏 **`2.48–17.4 ms/帧`**，TorchScript 自动兼容 MPS→CPU 安全回退 |
| **Schema 校验 & 可视化** | `projectaria_tools.core.mps` C++ 读取器 + `rerun-sdk 0.33.0` | Apache-2.0 / MIT | — | 官方 6 项 C++ reader 校验全绿，生成 **`local_mps.rrd`**（110 帧约 `24 MB`） |

---

## 2. 环境安装、磁盘预算与 macOS 关键避坑

### 2.1 一键搭建 `.venv-perception` 与 TUM 基准数据

为避免重型深度学习依赖（`torch`、`pycolmap`、`mediapipe`、`projectaria-tools`、`rerun-sdk`）污染日常轻量开发环境，本仓采用**双虚拟环境隔离**：
- **主环境 `.venv`**：轻量 Visor / FastAPI / 单元测试环境（`pytest.ini` 默认设置 `addopts = -m "not perception"`）。
- **感知环境 `.venv-perception`**：重型视觉与重建专用环境，由幂等脚本一键安装：

```bash
cd /Users/musofan/Documents/GitHub/meta-glasses-lab

# 安装 .venv-perception 并下载解压 TUM freiburg1_desk & freiburg2_xyz（自动清理 .tgz）
bash tools/setup_perception.sh

# 若仅需配置环境、跳过 TUM 数据集下载：
SKIP_TUM=1 bash tools/setup_perception.sh
```

验证环境与硬件体检：

```bash
# 1. 验证全部核心感知包与 Apple Silicon MPS 可用性
KMP_DUPLICATE_LIB_OK=TRUE .venv-perception/bin/python -c \
  "import torch, pycolmap, mediapipe, rerun, projectaria_tools; print('MPS:', torch.backends.mps.is_available())"

# 2. 运行全仓体检（核查磁盘余量、.venv-perception、MPS 与缓存大小）
.venv/bin/python tools/doctor.py
```

### 2.2 磁盘预算与模型缓存规则（红线）

- **全局缓存目录**：所有模型权重统一存入 `~/.cache/mnesis-models`（通过 `HF_HOME` 与 `TORCH_HOME` 指定），数据集统一存入 `~/.cache/mnesis-datasets`，**严禁将模型权重、数据集或大体积测试视频写入 Git 仓库目录**。
- **磁盘红线**：运行任何下载或重建前须保证本机剩余磁盘 **`>= 10 GiB`**（`tools/doctor.py` 在 `< 15 GiB` 报 `WARN`，`< 10 GiB` 报 `FAIL`；`tools/setup_perception.sh` 低于 `10 GiB` 会自动中止）。当前仅保留胜出权重（`DA3-BASE` 518 MiB + `MediaPipe` 7.5 MiB + `BlazeFace` 228 KB），总缓存约 ~1 GiB，剩余空间 26 GiB。

### 2.3 ⚠️ macOS arm64 必配环境变量：`KMP_DUPLICATE_LIB_OK=TRUE`

在 Apple Silicon 上，同进程导入 `torch` 与 `pycolmap` / `projectaria_tools` 会因两套 `libomp.dylib` 冲突触发 `OMP: Error #15` 崩溃。
- **强制约定**：所有直接调用 `.venv-perception/bin/python` 的命令务必加上：
  ```bash
  KMP_DUPLICATE_LIB_OK=TRUE HF_HOME=~/.cache/mnesis-models TORCH_HOME=~/.cache/mnesis-models
  ```
- 代码侧 `apps/local-mps/geometry/colmap_baseline.py` 已内置 `_import_pycolmap()` 预加载 `torch`，防止 `pycolmap` 先占 `libomp` 引发 SIGSEGV。

---

## 3. 11 阶段端到端架构与缓存机制

```text
输入（ego-capture 会话 / MP4+IMU / TUM 序列 / 图像目录）
  │
  ▼  1. ingest        (ingest.py + gsplat-scanner quality_gate 清晰度/关键帧筛选)
  ▼  2. calib         (calib.py: ChArUco JSON / TUM 出厂内参 / estimated_prior)
  ▼  3. geometry      (geometry/: 默认 da3-base+pycolmap_ba / da3 / colmap / mapanything)
  ▼  4. scale_gravity (geometry/scale.py: 度量深度尺度 + IMU 静止段重力 Z-up 对齐)
  ▼  5. points        (geometry/points.py: 深度反投影 + 多视角一致 + 体素降采样)
  ▼  6. sync          (sync.py: 视觉角速度 vs 陀螺仪互相关时间偏移估计 <5ms)
  ▼  7. hands         (hands/: MediaPipe 21点 + 深度锚定 + One-Euro + Neural Band 融合)
  ▼  8. privacy       (privacy/egoblur.py: EgoBlur .jit 或 Apache-2.0 BlazeFace/Haar)
  ▼  9. export_aria   (apps/aria-bridge: 导出 tier2_display_local_mps 标准 mps/ 目录)
  ▼ 10. pat_verify    (官方 projectaria_tools.core.mps C++ 6 项 reader 交叉校验)
  ▼ 11. rerun_rrd     (导出 local_mps.rrd 3D 轨迹/视锥/RGB/点云/手部录像)
```

- **阶段级落盘缓存与断点重跑**：每个阶段的输出（如 `geometry.npz`）会自动缓存到 `--output-dir` 下，支持用 `--rerun-from <stage>` 跳过昂贵几何阶段快速重跑下游（如 `--rerun-from export_aria` 或 `--rerun-from hands`）。
- **TUM `freiburg1_desk`（110 帧, `stride=5`）端到端实测分解**：总耗时约 **`31.6 s`**（几何 `25.3 s` · 点云 `0.24 s` · 手部 `2.12 s` · 隐私脱敏 `1.93 s` · PAT 校验 `0.10 s` · Rerun `.rrd` `0.74 s`），Sim3 ATE RMSE **`0.02935 m`**，输出 **25,000 个**半稠密点与 **24 MB** `.rrd`。

---

## 4. 完整 CLI 工作流手册

### 4.1 采集或导入标准第一视角会话（`apps/ego-capture/`）

```bash
# 1. 真机录制 30 秒（Pixel 8 Pro ADB + Meta Ray-Ban Display 实时视频 + IMU + Neural Band）
.venv/bin/python apps/ego-capture/app.py --adb --serial 3A231FDJG0008A \
  --quality high --frame-rate 24 --glasses-motion-hz 30 --duration 30 \
  --output-dir /tmp/mnesis_session_live

# 2. 导入眼镜本机已拍视频（captures.list -> captures.import -> adb pull）
.venv/bin/python apps/ego-capture/app.py --from-captures --adb --serial 3A231FDJG0008A \
  --output-dir /tmp/mnesis_session_capture

# 3. 从本地 MP4 生成标准会话目录（无真机 / 离线联调推荐）
.venv/bin/python apps/ego-capture/app.py --from-video /path/to/clip.mp4 \
  --output-dir /tmp/mnesis_session_video
```

### 4.2 可选：生成 ChArUco 标定板并标定眼镜相机内参

```bash
# 1. 生成可在 Mac 屏幕全屏显示的 ChArUco 标定板（PNG + HTML + JSON）
KMP_DUPLICATE_LIB_OK=TRUE .venv-perception/bin/python apps/local-mps/calib.py board \
  --output-dir /tmp/mnesis_charuco_board

# 2. 用眼镜对着屏幕录制一段多角度标定视频后解算内参
KMP_DUPLICATE_LIB_OK=TRUE .venv-perception/bin/python apps/local-mps/calib.py calibrate \
  --video /tmp/mnesis_session_calib/video.mp4 \
  --output /tmp/mnesis_charuco_board/display_camera_calibration.json
```

### 4.3 运行 Local MPS 离线管线（`apps/local-mps/app.py`）

```bash
# 1. 在 TUM freiburg1_desk 上运行完整端到端管线（默认胜出后端 auto -> da3+pycolmap_ba）
KMP_DUPLICATE_LIB_OK=TRUE HF_HOME=~/.cache/mnesis-models TORCH_HOME=~/.cache/mnesis-models \
  .venv-perception/bin/python apps/local-mps/app.py \
  --tum freiburg1_desk --stride 5 --max-frames 110 \
  --output-dir /tmp/mnesis_local_mps_tum_final --backend auto

# 2. 处理 ego-capture 会话并将 <=40 字完成摘要推送到 FakeVisor (:8099)
KMP_DUPLICATE_LIB_OK=TRUE HF_HOME=~/.cache/mnesis-models TORCH_HOME=~/.cache/mnesis-models \
  .venv-perception/bin/python apps/local-mps/app.py \
  --session /tmp/mnesis_session_live --output-dir /tmp/mnesis_local_mps_out \
  --push --fake --port 8099

# 3. 处理本地视频 + IMU，快速预览（--backend da3）并直推真实眼镜（Pixel 8 Pro ADB）
KMP_DUPLICATE_LIB_OK=TRUE HF_HOME=~/.cache/mnesis-models TORCH_HOME=~/.cache/mnesis-models \
  .venv-perception/bin/python apps/local-mps/app.py \
  --video sample.mp4 --imu glasses_motion.jsonl --backend da3 \
  --output-dir /tmp/mnesis_local_mps_out \
  --push --adb --serial 3A231FDJG0008A

# 4. 仅重跑下游导出（复用缓存的 geometry.npz）
KMP_DUPLICATE_LIB_OK=TRUE .venv-perception/bin/python apps/local-mps/app.py \
  --tum freiburg1_desk --stride 5 --max-frames 110 \
  --output-dir /tmp/mnesis_local_mps_tum_final --rerun-from export_aria
```

> **网页一键触发：** 也可在研发中控台 [`http://127.0.0.1:8765/`](http://127.0.0.1:8765/) 的 **「Local MPS 离线感知管线」** 面板中选择输入源（TUM / `--session` / `--video`）与后端，后台异步执行并实时查看阶段进度与 `.rrd` 路径。

---

## 5. 使用 Rerun 查看三维重建与轨迹录像

管线会在 `<output-dir>/local_mps.rrd` 生成标准 Rerun 三维记录（含世界系相机轨迹、相机视锥、RGB 关键帧、半稠密点云及 3D 手部骨架）：

```bash
# 使用 .venv-perception 内置的 rerun viewer 直接打开三维回放窗口
.venv-perception/bin/rerun /tmp/mnesis_local_mps_tum_final/local_mps.rrd
```

同时，`<output-dir>/mps/` 目录树可直接被官方 `projectaria_tools.core.mps` C++/Python 读取器消费（包括 `closed_loop_trajectory.csv`、`open_loop_trajectory.csv`、`online_calibration.jsonl`、`semidense_points.csv.gz`、`wrist_and_palm_poses.csv` 27 列、`hand_tracking_results.csv` 155 列及扩展 `mps/neural_band/band_events.jsonl`）。

---

## 6. 已知局限与待办清单（Honest Limitations & TODOs）

1. **硬件物理缺口（不可软件绕过）**：
   - Meta Ray-Ban Display 无双目/四目全局快门 CV 相机与红外眼动相机，**严禁将 Local MPS 导出包提交 Meta 云端 `aria_mps`**，且不包含 `mps/eye_gaze/`（`ego_manifest.json` 与 `aria_gen2_field_diff.json` 均已显式标注）。
   - 单目重建存在绝对尺度漂移风险；在无外部已知尺寸参照物时，建议结合 `calib.py` ChArUco 标定与 IMU 静止段重力对齐。
2. **真机 ChArUco 实拍标定待办**：
   - 待用户完成 Pixel 8 Pro Visor Developer mode 首次激活后，用真实 `Meta RB Display 0006` 录制一次 ChArUco 标定视频与含真实手部/Neural Band 捏合的 30 秒会话，固化 `greatwhite` 真实标定 JSON 并做真机端到端复核。
3. **受控许可权重（需用户按官方流程手动获取，本仓库绝不绕过）**：
   - **Meta EgoBlur 官方 `.jit` 权重**（Apache-2.0）：如需替换默认的 `mediapipe_blazeface` 兜底检测器并启用高精度车牌脱敏，请访问 <https://www.projectaria.com/tools/egoblur/> 提交邮箱下载 `ego_blur_face.jit` / `ego_blur_lp.jit`，放入 `~/.cache/mnesis-models/egoblur/`（或配置 `EGOBLUR_FACE_MODEL_PATH` / `EGOBLUR_LP_MODEL_PATH`）。
   - **WiLoR + MANO 高精度网格手部插件**（仅限非商用科研）：如需启用 778 顶点 MANO 手部网格，请在 <https://mano.is.tue.mpg.de/> 完成个人学术注册下载 `MANO_RIGHT.pkl` / `MANO_LEFT.pkl`，放入 `~/.cache/mnesis-models/mano/`（或配置 `MANO_MODEL_DIR`）；未提供时系统会自动优雅跳过，不影响主流程。
