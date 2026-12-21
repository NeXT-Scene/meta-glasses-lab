# ADR-0007 · 空间助手首版采用本机推理与固定 HUD

状态为 v0.1 已实施，真机链路待验证。属于 [路线图 Phase 3](../roadmap.md)，硬件验收进入 Phase 4。

## 背景

用户希望通过 Meta Ray-Ban Display 实时理解空间并获得 AI 反馈，最初提出 SHARP、Depth Anything 3、gsplat、Three.js 和 COLMAP。当前云机只有 CPU，真实相机、眼镜显示与温控仍需本地测试。最短可验收场景是用户选择一个物品，看见左右提示，移开视角后能够区分当前发现与上次观察。

## 决定

- v0.1 将检测和深度推理放在电脑。用 YOLOX-Tiny 识别 COCO 80 类，按相邻帧重叠匹配短时目标。MiDaS Small 给出画面内部的相对远近。两者通过 ONNX Runtime CPU 在本地执行，资源按 SHA-256 校验。
- 浏览器提供图像、视频和摄像头输入。Visor/VDK 实验通道经授权的 Pixel 使用 ADB。真实设备需显式设置 SPATIAL_ADB_SERIAL。默认本机预览，使用模拟器时明确选择 FakeVisor。
- 仅用固定 HUD 反馈，遵守 [ADR-0002](0002-phidias-additive-hud-design-rules.md) 的 600×600、每屏最多 40 字约束。历史记录仅保留在当前标签页，按类别展示最近观察。没有额外授权时不将画面发到远端或持久化。
- [Local MPS](0006-local-mps-stack.md) 继续承担离线 DA3 和 pycolmap 路径。单帧识别无需等待全局轨迹。Apple [SHARP 模型协议](https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL) 限于非商业科研并排除产品开发，产品链路不依赖其权重。

## 后果

普通电脑无需 GPU 和密钥就能验证识别、历史和 HUD。相机左右方向随佩戴者转头变化。相对深度不能跨帧比较或用于安全测距，未提供世界坐标锚定。当前类别不含钥匙，查询仅匹配中文类别和别名。若需要任意物品、开放问答、跨房间记忆或手机独立运行，先按[下一阶段试验](../research/spatial-ai-plan.md)分别评估精度、延迟、功耗、数据授权与 SDK 条件。
