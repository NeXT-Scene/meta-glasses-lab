# Fun Lab — 舞台 MIDI / 路演教练 / sEMG 专注反射实验室

面向 **Meta Ray-Ban Display + Neural Band** 的三大高频创意场景，统一通过 `app.py --mode stage|pitch|focus --demo --port 8099` 驱动，全部遵守 **单屏 ≤40 字高对比 HUD 红线**。

## 三大模式

1. **`stage_midi_hud.py` (`--mode stage`)**：
   - 自动探测本机 CoreMIDI / M-Audio Keystation / AKAI MPK Mini / Behringer FLOW 8，实时识别和弦与节拍并推送 **和弦 / BPM / 歌词提词 HUD** + Briefing Card。
2. **`pitch_coach_hud.py` (`--mode pitch`)**：
   - 路演自动提词 (`display.prompter.show`) 与实时中英双语 **WPM 语速 / 口头禅检测教练**，超速或口头禅偏多时触发 `band.buzz` 轻震提示。
3. **`semg_focus_reflex.py` (`--mode focus`)**：
   - Neural Band 呼吸番茄钟（吸气/屏息/呼气节拍震动）+ 肌电捏合反应速度标定（统计平均/最快/抖动与 S/A/B 评级）。

## 快速运行

```bash
# 舞台 MIDI HUD 演示
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/python apps/fun-lab/app.py --mode stage --demo --port 8099

# 路演 WPM 与口头禅教练演示
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/python apps/fun-lab/app.py --mode pitch --demo --port 8099

# Neural Band 呼吸番茄钟与反射标定演示
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/python apps/fun-lab/app.py --mode focus --demo --port 8099
```

## 运行测试

```bash
/Users/musofan/Documents/GitHub/meta-glasses-lab/.venv/bin/pytest apps/fun-lab/test_fun_lab.py -v
```
