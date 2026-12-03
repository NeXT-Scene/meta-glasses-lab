# Vision Copilot — 第一视角识物与空间物品记忆库

面向 **Meta Ray-Ban Display**（600×600 右眼加色叠加屏）的轻量化视觉助手：抓拍或接收第一视角图像帧，提炼 **≤40 字三行高对比识物结果** 推送至眼镜 HUD 与 Briefing 卡片，并将物品位置线索写入 **SQLite FTS5 空间记忆库**，支持自然语言回溯（如 `"钥匙在哪"`、`"示波器探头在哪"`）。

## 核心特性

1. **SQLite FTS5 中英双语空间记忆 (`memory_store.py`)**
   - 内置 CJK 单字/双字切分索引与自然语言问句去噪，支持 `"示波器探头在哪"`、`"where are my keys"` 等口语检索。
   - 记录物体名称、空间线索、场景上下文、标签、置信度与时间戳。
2. **可插拔 VLM/LLM 适配器 (`app.py`)**
   - 自动按优先级探测：`OPENAI_API_KEY` → `ANTHROPIC_API_KEY` → 本地 `Ollama` → **零外部依赖高质量离线分析器**。
3. **Phidias 光学红线守卫**
   - 严格校验 `display.layout.show` 全屏字符数 **≤ 40 字**，纯黑 `#000000` 透明底 + 象牙白/赤陶/信号绿高对比三行呈现。
   - 同步推送 `display.cards.set` Briefing 卡片与可选 `voice.speak` 语音播报。

## 快速运行

```bash
# FakeVisor (:8099) 端到端演示（识物 + 记忆 + 自然语言找物回显）
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/python apps/vision-copilot/app.py --demo --port 8099

# 离线干跑（不连 FakeVisor）
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/python apps/vision-copilot/app.py --demo --dry-run

# 写入一条场景识物并语音播报
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/python apps/vision-copilot/app.py --scene "示波器探头 @ 实验台蓝色收纳盒" --port 8099 --speak

# 自然语言空间找物回显
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/python apps/vision-copilot/app.py --query "示波器探头在哪" --port 8099
```

## 运行测试

```bash
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/pytest apps/vision-copilot/test_vision_copilot.py -v
```
