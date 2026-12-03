# Phidias × Meta Ray-Ban Display 光学与交互设计规范

> **版本：** v1.0 · **适用硬件：** Meta Ray-Ban Display（右眼 600×600 单目加色波导微显示 + Neural Band sEMG 腕带）  
> **母体品牌系统：** Mnesis Labs **Phidias**（`Phidias/tokens/`）  
> **核心信条：** *"Memory for machines, kept in measure."* —— 克制、高对比、零噪音、一眼读完。

---

## 1. 光学物理基础：从纸面象牙白到加色波导（Additive Optics）

Phidias 母体视觉面向高反射率纸面屏幕（地面为暖象牙白 `--cream: #F4F0E7`，文字为深墨黑 `--ink: #211D17`）。然而 **Meta Ray-Ban Display 是一块右眼单目加色叠加微显示屏（~20° FoV，600×600 px）**，其光学特性决定了色彩与材质的根本逆转：

1. **纯黑即完全透明（`#000000` = 0 nits）：** 黑色像素不发光，佩戴者直接透过镜片看到真实物理世界。**严禁**将 Phidias 纸面浅色（`#F4F0E7` / `#FBF9F3`）作为全屏底色铺满 600×600 画布，否则会形成刺眼白雾遮挡真实视线。
2. **禁止投影与暗底遮罩：** 加色显示器无法投影出“黑色阴影”，`box-shadow` 与半透明黑底在物理镜片上均无遮挡效果。结构层次必须由 **1px 细线边框（Hairlines）**、**留白间距** 与 **克制的局部微弱亮度底衬** 完成。
3. **控制像素点亮面积（Duty Cycle）：** 建议单屏发光像素总面积控制在 **≤ 18%**（紧急告警除外），既保护现实视场通透度，也降低波导杂散光晕（Halation）与功耗。

---

## 2. 色彩适配映射表（Phidias → Display HUD）

基于 `Phidias/tokens/colors.css` 进行光学反转与亮度校准：

| 语义角色 | Phidias 母体 Token | 光学 HUD 色值 | 用途与光学约束 |
|---|---|---|---|
| **Optical Void（透明底）** | *（纸面无对应）* | `#000000` | 全屏默认画布底色，物理上 100% 透视 |
| **Primary Ink（主前景）** | `--cream` (`#F4F0E7`) | `#F4F0E7` | 主正文、Hero 数据、核心标题；相比 `#FFFFFF` 更柔和，减少夜间波导光晕 |
| **Peak Focus（焦点高光）** | `--paper-pure` (`#FFFFFF`) | `#FFFFFF` | **仅限**当前选中焦点框与极关键数值跃迁，禁止大面积使用 |
| **Signal Accent（赤陶信号）** | `--terra-bright` (`#D8794F`) | `#D8794F` | 核心品牌信号、当前激活步骤、进度条与首要按钮高亮（母体 `#B85C3C` 在暗底偏暗，统一提亮至 `#D8794F`） |
| **Aegean Structure（爱琴海青）** | `--aegean` (`#36545C`) | `#36545C`（结构线）/ `#5D8F9C`（辅助可读文字） | 静态标尺、罗盘刻度、低优先级轨道（`#36545C` 在加色光下呈沉稳冷青，若需承载可读文字则提亮为 `#5D8F9C`） |
| **Muted Metadata（微标签）** | `--stone-light` (`#857C6E`) / `--muted` (`#A39B8B`) | `#A39B8B` | 大写跟踪标签、时间戳、次级提示（禁止使用更暗的 `#6E675B`，避免低亮度下不可读） |
| **Semantic Nominal（安全/锁定）** | *（扩展自 `visor_kit`）* | `#2CE668`（HUD 亮绿）/ `#009914` | 遥操作正常、4DGS 扇区锁定、同步就绪 |
| **Semantic Alert（告警/过载）** | *（扩展自 `visor_kit`）* | `#FF5252`（HUD 亮红）/ `#E5484D` | 机械臂扭矩过载、急停告警、字数/红线超限 |
| **Semantic Caution（警告/缓冲）** | *（扩展）* | `#E8A838` | 扫描视角漂移、语音静音区提示 |

> **配套端规范：** 手机端 / Web 中控台（如 Mission Control 与设计画廊控制栏）仍严格保持 Phidias 原生浅色体系（`#F4F0E7` 象牙白画布 + `#211D17` 深墨文字 + `#B85C3C` 赤陶主点缀）。

---

## 3. 空间几何与黄金比例栅格（8% 安全边距 + φ = 1.618）

基于 `Phidias/tokens/spacing.css` 的 **8pt 基础网格** 与 **φ = 1.618 宏观节奏**，在 600×600 正方形视口中定义刚性边界：

### 3.1 安全边距（Safe Margin = 8%）

- **画布尺寸：** `600px × 600px`
- **四边安全边距：** `600 × 0.08 = 48px`（精确对应 `--space-6: 48px`）
- **有效内容安全区（Safe Area）：** `504px × 504px`（坐标 `[48, 48]` 至 `[552, 552]`）
- **外圈 48px 缓冲区：** 受限于镜片边缘畸变与佩戴偏移容差，**严禁**放置任何文字、按钮或关键指示图标。

### 3.2 φ = 1.618 栅格切分（504px 安全区内）

将 `504px` 有效宽高按黄金比例 `φ = 1.618` 并向 8pt 网格对齐：

- **黄金主/副区切分：** `504 / 1.618 ≈ 311.5px` → **`312px`（主焦点区） : `192px`（遥测/上下文区）**（`312 + 192 = 504`）
- **次级黄金阶梯：**
  - `312px` → 主读数 / 视觉提词区 / 扫描罗盘核心
  - `192px` → 次级操作栏 / 上下文线索
  - `120px` → 紧凑信息条高度
  - `72px` → 顶部身份栏（`Φ` 印章 + 模式标签）高度
  - `48px` → 安全边距（`--space-6`）
  - `24px` → 模块呼吸间距（`--space-4`）
  - `16px` → 行内元素间距（`--space-3`）
  - `8px` → 最小微调单位（`--space-2`）

### 3.3 圆角与容器克制

- **卡片/焦点框圆角：** `4px`（`--radius-md`）或 `2px`（`--radius-sm`），**绝不使用胶囊圆角（Pill UI）**。
- **全圆角（`999px` / `--radius-seal`）：** 仅用于品牌 `Φ` 印章、4DGS 圆形扫描罗盘及分页圆点指示器。
- **表面处理：** 允许最高 `rgba(54, 84, 92, 0.14)` 或 `rgba(216, 121, 79, 0.10)` 的极淡加色框衬，配合 `1px solid` 细线；**禁止**大面积不透明色块填充。

---

## 4. 字体排版与「单屏 ≤ 40 字」红线

遵循 `Phidias/tokens/typography.css` 的核心二元律：**“Serif for what is SAID, Sans for what is LABELLED.”**

| 层级 | 字体家族 | 光学 HUD 字号 | 字重与行距 | 适用内容 |
|---|---|---|---|---|
| **Hero / Stat** | `Newsreader` (Serif) | `48px – 64px` | `500`, `leading: 1.0` | 核心倒计时、BPM、扭矩读数、扫描完成度 |
| **Heading / Card Title** | `Newsreader` (Serif) | `30px – 36px` | `500`, `leading: 1.15` | 识物结果名、日程标题、提词主题 |
| **Body / Prompt（正文红线）** | `Newsreader` + CJK Serif/Sans 回退 | **`>= 24px`（推荐 `24px – 28px`）** | `400`, `leading: 1.35` | 提词文本、Bee 主动提醒、三行识物线索 |
| **Label / Telemetry** | `Schibsted Grotesk` (Sans) | `16px – 18px` | `600`, UPPERCASE, `tracking: 0.14em` | 模式状态、时间戳、键位标签（仅限 1–3 个短词） |

### 强制内容红线（Content Guardrails）

1. **正文最小字号 ≥ 24px：** 任何供人眼阅读的句子或核心描述不得小于 `24px`。
2. **单屏总字数 ≤ 40 字（Redline）：** 英文按单词计数、中文按字符计数（混合文本按 `CJK字符数 + 英文单词数 <= 40` 校验）。单屏必须在 **1.5 秒内** 扫视完毕。
3. **单屏零滚动（Zero Scroll）：** 600×600 画布强制 `overflow: hidden`；超出内容必须拆分为离散分页（`pager`），由 Neural Band 左右滑动翻页。
4. **≤ 3 次手势闭环：** 任何日常任务从唤起到确认完成不超过 3 次 Neural Band 动作。
5. **零 Emoji 原则：** 不使用任何 Emoji；状态符号由 `Φ`、希腊字符与 1.5px 几何细线图标承担。

---

## 5. Neural Band 交互语法（捏合 Enter + 四向滑动）

严格禁止将“连续摩擦滑动 / 拖拽滚动条”作为主路径；所有交互映射为离散数字键位：

| 物理手势（Neural Band） | 模拟器键盘映射 | Visor / 通用语义 | 具体交互行为 |
|---|---|---|---|
| **拇指食指捏合（Pinch）** | `Enter` / `Space` | **确认 / 执行（Confirm）** | 激活当前聚焦按钮、拍照识物、打卡 4DGS 扇区、归档 Bee 卡片、切换节拍器/急停 |
| **双指捏合 / 长按（Back）** | `Escape` / `Backspace` | **返回 / 取消（Dismiss）** | 关闭详情层、静音/重置告警、退回上一级 |
| **拇指左右滑（Swipe L / R）** | `ArrowLeft` / `ArrowRight` | **切换场景 / 翻页（Switch）** | 在五大场景或同组 Briefing 卡片间横向切换 |
| **拇指上下滑（Swipe U / D）** | `ArrowUp` / `ArrowDown` | **移动焦点 / 步进（Step）** | 垂直移动选项焦点框、步进切换提词行或调节参数档位 |

---

## 6. 触觉震动词典（`band.buzz` Haptic Lexicon）

对应 `visor-kit` 协议方法 `band.buzz(durationMs, strength)`，为盲操提供不依赖视觉的体感反馈：

| 语义代号 | `durationMs` | `strength` (0–100) | 脉冲节律 | 触发场景与体感隐喻 |
|---|---|---|---|---|
| `NAV_DETENT` | `18` | `25` | 单次轻脆微震 | 上下移动焦点、左右翻页、MIDI 节拍微提示（如机械表冠棘轮） |
| `CONFIRM_TICK` | `35` | `45` | 单次笃定短震 | Pinch 捏合确认、拍照触发、待办归档 |
| `PASSIVE_WHISPER` | `45` | `35` | 双击间隔 `60ms` 轻脉冲 | Mnesis Bee 主动记忆卡片静默到达，提醒抬眼而不打断对话 |
| `OBJECTIVE_DONE` | `80` | `65` | 渐强饱满单震 | 4DGS 12/12 视角扫描完成、校准锁定、任务收口 |
| `ALERT_OVERLOAD` | `180` | `95` | 急促双震 (`120ms` + `70ms`停 + `180ms`) | 机械臂扭矩过载（>10 Nm）、安全边界侵入、紧急停止 |

---

## 7. 双模对齐：`visor_kit.layout` 与 600×600 Web App

1. **SDK 原生布局路线（Visor `display.layout.show` / `display.cards.set`）：**
   - `visor_kit.layout.stat` 对应 Serif Hero；`visor_kit.layout.header` 对应顶部 Sans+标识；`visor_kit.layout.change` 使用 `#2CE668` / `#FF5252`（兼容 `#009914` / `#E5484D`）。
   - `apps/shared/hud_theme.py` 中的 `<= 40` 字校验器与本规范红线完全一致。
2. **Web App 直连路线（600×600 Browser / Showcase）：**
   - 当浏览器视口宽度 `<= 640px`（或携带 `?mode=glasses`）时，自动隐藏桌面控制面板，进入 `#000000` 纯黑全屏光学输出模式，可直接部署于眼镜端 WebView 使用。
