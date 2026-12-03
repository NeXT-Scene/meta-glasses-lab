# 3DGS / 4DGS Spherical Scanner (`apps/gsplat-scanner`)

面向 Meta Ray-Ban Display 1080p 相机与 DepthCrafter / SpatialForge / Mnesis 4DGS 的第一视角空间扫描引导仪。

## 功能特性

- **图像质量门控 (`quality_gate.py`)**：
  - 基于纯 `numpy + Pillow` 计算 3×3 拉普拉斯清晰度方差（自动剔除运动模糊帧）。
  - 亮度均值与欠曝/过曝像素比例评估。
  - **防抖角速度门控 (`DebouncedVelocityGate`)**：连续超速（默认 `> 1.2 rad/s`）且通过冷却窗口后触发 `band.buzz` 提醒佩戴者减速。
- **36 扇区球面覆盖与 Next-Best-View (`SphericalCoverageGrid`)**：
  - `3 俯仰环（低/平视/高）× 12 方位角（每 30°）= 36 扇区`。
  - 实时计算最近未覆盖扇区并生成 `<= 40` 字的眼镜 HUD 下一视角移动引导。
- **标准重建目录导出**：
  - 一键导出 Nerfstudio / 3DGS `transforms.json`（含正交 `4×4` `transform_matrix`）、`frame_quality_manifest.json`、COLMAP `sparse/0/{cameras,images,points3D}.txt` 与 `depthcrafter/depthcrafter_manifest.json`。

## 运行方式

```bash
# FakeVisor 演练模式（默认端口 8099，导出到 /tmp/mnesis_gsplat_export）
.venv/bin/python apps/gsplat-scanner/app.py --demo --port 8099

# 指定导出目录与扫描步数
.venv/bin/python apps/gsplat-scanner/app.py --demo --port 8099 --steps 18 --export-dir /tmp/my_scan

# 真机 ADB 模式
.venv/bin/python apps/gsplat-scanner/app.py --adb 3A231FDJG0008A --demo
```

## 测试

```bash
.venv/bin/pytest -v apps/gsplat-scanner/test_gsplat_scanner.py
```
