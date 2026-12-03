# Project Aria MPS Compatibility Bridge (`apps/aria-bridge`)

将 **Meta Ray-Ban Display（`greatwhite` + Neural Band）** 采集数据（`apps/gsplat-scanner/` 扫描目录、Visor/VDK 会话或演示数据）导出为 **Project Aria Tools（v2.4.1）MPS 标准目录树与 CSV/JSONL Schema**，并向眼镜 / FakeVisor 推送符合 Phidias 光学规范（单屏 `≤ 40` 字）的进度与完成摘要卡片。

> 深度技术调研见 [`docs/project-aria-migration-analysis.md`](../../docs/project-aria-migration-analysis.md)，架构决策见 [`docs/decisions/0005-project-aria-compatibility-bridge.md`](../../docs/decisions/0005-project-aria-compatibility-bridge.md)。

## 导出目录结构（严格对齐 `projectaria_tools/core/mps/`）

```text
<output_dir>/
├── ego_manifest.json                         # Mnesis 统一时空清单 + 精度分层（Tier-2 / Tier-3）
├── aria_gen2_field_diff.json                 # 与 Aria Gen 2 硬件/MPS 字段差异显式标注
├── rerun_ingest_manifest.json                # Rerun 3D 回放与下游具身训练管线清单
└── mps/
    ├── slam/
    │   ├── closed_loop_trajectory.csv        # 精确 20 列（对齐 TrajectoryReaders.cpp）
    │   ├── open_loop_trajectory.csv          # 精确 20 列（对齐 TrajectoryReaders.cpp）
    │   ├── online_calibration.jsonl          # 对齐 OnlineCalibrationsReader.cpp / SensorCalibrationJson.cpp
    │   ├── semidense_points.csv.gz           # 精确 7 列 gzip 压缩（对齐 GlobalPointCloudReader.cpp）
    │   └── summary.json
    ├── hand_tracking/
    │   ├── wrist_and_palm_poses.csv          # 精确 27 列 v2 含法向量（对齐 HandTrackingReader.cpp）
    │   └── summary.json
    └── neural_band/
        └── band_events.jsonl                 # Mnesis 扩展：对齐 Aria Gen 2 emg (241-1) 时间轴
```

> **诚实溯源红线：** Display 缺乏双目/四目全局快门 CV 相机与红外眼动相机，导出结果**不可直接提交 Meta 云端 `aria_mps`**，也不包含 `mps/eye_gaze/`；所有字段级差异与单目替代来源均已记录在 `aria_gen2_field_diff.json` 与 `ego_manifest.json` 中。

## 快速运行

```bash
# 1. FakeVisor 模拟器演练（推送进度 HUD + Briefing Card 至 :8099）
.venv/bin/python apps/aria-bridge/app.py --demo --port 8099

# 2. 真机 Meta Ray-Ban Display 推流（经由 Pixel 8 Pro ADB）
.venv/bin/python apps/aria-bridge/app.py --adb --serial 3A231FDJG0008A

# 3. 转换 gsplat-scanner 扫描目录为 Aria MPS 兼容包
.venv/bin/python apps/aria-bridge/app.py --demo --port 8099 \
  --input-dir /tmp/mnesis_gsplat_export \
  --output-dir /tmp/mnesis_aria_mps_export

# 4. 离线导出并执行 Schema 校验（不连接 Visor）
.venv/bin/python apps/aria-bridge/app.py --dry-run --output-dir /tmp/mnesis_aria_mps_export
```

## 测试与静态检查

```bash
.venv/bin/pytest -v apps/aria-bridge/test_aria_bridge.py
.venv/bin/ruff check apps/aria-bridge
```
