# Mnesis Bee — 零原始音频留存的双语随身记忆体

对标并超越 [bee.computer](https://bee.computer/) 的眼镜原生随身记忆应用：实时流式监听 `voice.transcripts` 与 `assistant.turns`，**零原始音频落盘**，从日常中英双语对话中自动提炼 4 类高价值结构化记忆，并在触发识别后通过 **Neural Band 轻震 (`band.buzz`) + ≤40 字确认 HUD + Briefing Card** 实现无感归档（支持捏合确认与隐私静音区开关）。

## 4 类核心记忆抽取 (`extractor.py`)

1. **To-Do 承诺待办**：识别口头承诺与行动项（中英双语），自动记录负责人与截止提示。
2. **日程邀约与 `.ics` 导出**：识别相对时间/地点/参会人，生成标准 RFC 5545 `.ics` 日历文件。
3. **书籍 / 论文 / 硬件好物雷达**：捕获 `《...》` 书目、论文引用以及硬件设备（如 FLOW 8、SpatialForge 等）。
4. **人物偏好记忆 (CRM)**：沉淀联系人饮食、日程、沟通工具习惯（如“只喝燕麦拿铁”、“prefers async Slack”）。
5. **Daily Memory Digest**：输出结构化 Markdown 每日记忆简报。

## 交互与隐私设计 (`app.py`)

- **零原始音频落盘**：仅在内存环形缓冲区处理转写文本，提供 `purge_transcript_buffer()` 随时清空。
- **隐私静音区 (Mute Zone)**：`--mute` 或手势 `middle hold` 立即静默，停止一切抓取并在镜片显示 `🔇 隐私静音区`。
- **捏合确认归档**：`index tap` 或 Briefing 卡片按钮 `bee_confirm` 触发轻震反馈并将待确认记忆归档。

## 快速运行

```bash
# FakeVisor (:8099) 演示（含 4 类记忆、band.buzz、捏合归档、导出 .ics 与 digest.md）
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/python apps/mnesis-bee/app.py --demo --port 8099

# 注入自定义中英对话文本
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/python apps/mnesis-bee/app.py --port 8099 --transcript "明天上午10点在Room B和Alex同步，我今晚把测试报告发他，Alex只喝美式。"

# 开启隐私静音区测试
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/python apps/mnesis-bee/app.py --demo --mute --dry-run
```

## 运行测试

```bash
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/pytest apps/mnesis-bee/test_mnesis_bee.py -v
```
