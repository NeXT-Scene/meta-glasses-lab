# Phidias × Meta Ray-Ban Display — Optical HUD Design Showcase

> 零外部构建依赖（纯 HTML5 + CSS3 + Vanilla JS）的 **600×600 右眼加色光学微显示交互画廊**与真机 Web App 直连端。  
> 完整规范请参阅 [docs/hud-design-system.md](../../docs/hud-design-system.md)。

## 核心特性

1. **加色光学物理模拟（`mix-blend-mode: screen`）**：
   - 画布严格限定为 `600px × 600px`，纯黑 `#000000` 自动透明透出背景，高对比亮色前景（象牙白 `#F4F0E7`、亮赤陶 `#D8794F`、爱琴海青 `#36545C/#6FA7B5`、语义绿 `#2CE668`、语义红 `#FF5252`）逼真还原波导叠加视觉。
   - 支持一键切换 4 种背景：**实验室机械臂台**、**咖啡馆桌面**、**舞台现场**、**纯黑眼镜模式**。
2. **Neural Band 离散交互映射**：
   - `Enter` / `Space` → 拇指食指捏合确认（Pinch）
   - `↑` / `↓` → 上下滑动移动焦点
   - `←` / `→` → 左右滑动切换五大核心场景
   - `Esc` → 返回 / 清除告警
   - 内置 `band.buzz` 触觉震动词典实时指示器。
3. **光学红线检测器**：
   - **8% 安全边距叠层（48px）** + **φ = 1.618 黄金比例栅格**开关。
   - 实时统计单屏中英文字数/Token（`<= 40` 红线）、最小正文字号（`>= 24px`）与零滚动溢出校验。
4. **五大高保真交互场景**：
   - `robotics-teleop`：Robotics Teleop HUD（支持模拟 J4 扭矩过载告警与 E-Stop 复位）
   - `gsplat-compass`：4DGS Scanner Compass（12 扇区 360° 视角打卡罗盘）
   - `vision-snap`：AI Vision Snap（拍照 Privacy LED 联动 + 3 行高对比识物结果 + 空间记忆召回）
   - `mnesis-bee`：Mnesis Bee Proactive Card（零录音留存 · To-Do / `.ics` 日程 / 硬件雷达轮播归档）
   - `stage-midi`：Stage MIDI Prompter（124 BPM 和弦条 + 28px 免翻谱舞台提词器）
5. **眼镜端直接打开**：
   - 当视口宽度 `<= 640px` 或访问 `?mode=glasses`（也可指定 `?scene=stage-midi`）时，自动隐藏桌面控制栏，进入纯黑 `#000000` 全屏 `600×600` 光学输出模式。

## 运行方式

- **方式 A（直接打开）：** 在浏览器打开 `apps/design-showcase/index.html`（完全离线可用）。
- **方式 B（静态服务 / Mission Control）：**
  ```bash
  python3 -m http.server 8080 --directory apps/design-showcase
  ```
  或通过 Mission Control 访问 `http://127.0.0.1:8765/design-showcase/`。
