# ADR-0001：EgoWear OS 双栈架构与连接适配器策略（Visor/VDK 验证 vs DAT SDK 商业化）

- **状态：** 已采纳（Accepted）
- **日期：** 2026-12-02
- **关联文档：** [`docs/architecture.md`](../architecture.md) · [`docs/product-strategy-v2.md`](../product-strategy-v2.md)

## 背景（Context）

Meta Ray-Ban Display（`greatwhite`）零售硬件受 Qualcomm Aurora / Android 14 的 QFPROM 熔丝、AVB、TrustZone 与 SELinux 全链路锁定，Type-C 连 Mac 仅供电而无 ADB/显示输出，不存在公开 Root 或第三方刷机路径。当前官方与社区存在三条互不兼容的软件接入通道：
1. **Web Apps**：600×600 眼镜浏览器视口，仅获方向键+Enter，**无相机、无麦克风、无文本输入**。
2. **Meta DAT SDK（`mwdat-core` / `camera` / `display` / `inputs` / `speech` / `motion`）**：唯一可上架 Google Play / App Store / TestFlight 的官方授权管道，但设备密钥由 Meta 云端托管，无法替换内置语音助手（`"Hey Meta"`），不提供原始 sEMG 信号、提词器与完整自定义 Briefing 卡片。
3. **Visor + VDK（`visor_kit`）**：本地端到端协议接管方案，开放 1080p Wi-Fi Direct 视频流、任意自建 VLM/LLM 替换（OpenAI/Anthropic/Gemini/Ollama）、提词器、`display.cards.set`、完整 sEMG 手势与 `band.buzz` 震动，支持 `visor fake` 浏览器模拟、Pixel 8 Pro（`3A231FDJG0008A`）ADB 转发及 Network Door（`:7333`），但不可公开上架分发。

## 决定（Decision）

1. **采用“双栈演进、底座解耦”策略，而非单栈孤注一掷：**
   - **前沿研发与内部闭环期（Phase 1–3）主力使用 Visor + VDK**：所有需要本地 VLM、自定义大模型、AIRBOT/LeRobot 遥操作、4DGS 实时帧门控与 Mnesis Bee 零音频留存抽取的产品线，统一运行在 Visor/VDK 栈上。
   - **商业化上架期（Phase 4+）将已验证 PMF 的轻量化产品线迁移至 DAT SDK**：如计时器、参数比对、户外极简导航、合规工业 SOP 客户端等，按 `mwdat-*` 组件重写 UI 与媒体通道，保留同一套交互心智。
   - **Web Apps 仅作为零硬件 UI 评审与玻璃光学预览载体**（例如 `apps/design-showcase/`）。
2. **统一通过 `apps/shared/connector.py` 与 `apps/shared/ai_provider.py` 屏蔽连接与模型差异：**
   - 所有 Python 应用默认通过 `connect_auto` 支持 `fake`（`visor fake --port 8099`）、`adb`（`3A231FDJG0008A`）与 `network` 三模切换。
   - AI 能力采用可插拔接口，优先调用用户配置密钥的云端/本地模型（Ollama），无模型时自动回退至离线分析器，确保 CI 与无网环境可全链路验收。
3. **明确禁止事项：** 严禁任何模块以“Root/破解固件”为前提设计功能；严禁把 Visor APK 作为面向公众的商业分发渠道。

## 备选方案（Alternatives Considered）

- **仅走 DAT SDK：** 无法完成本地 Ollama 识物、4DGS 高频帧门控与零音频留存 Mnesis Bee 验证，研发受制于 Meta 云端黑盒与审核周期。
- **仅走 Visor/VDK：** 永远无法进入 App Store / Google Play，限制未来 C 端与标准 B 端客户的商业分发。

## 后果与约束（Consequences）

- **正向：** 极大压缩了 MVP 验证周期（FakeVisor `:8099` 浏览器即可端到端跑通）；核心算法与领域逻辑（`quality_gate.py`、`extractor.py`、`memory_store.py`）与传输通道解耦，未来向 DAT 迁移或向自研 **Mnesis Iris** 移植时可直接复用。
- **成本：** 未来从 Visor 迁往 DAT 的应用需要用 Kotlin/Swift 重写平台适配层，且必须在功能裁剪表内舍弃 DAT 不开放的原语（如提词器与原始 sEMG）。
