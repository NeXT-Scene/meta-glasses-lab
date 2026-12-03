# Mnesis Ego-Capture

VDK 真机采集录制器与标准会话目录生成器，为 `apps/local-mps/` 提供统一的第一视角输入。

## 功能概览

1. **VDK Live 实时录制（默认模式）**
   - 通过 `apps/shared/connector.py` 的 `connect_auto` 连接（支持 `--adb --serial 3A231FDJG0008A` / `--fake --port 8099` / `--network`）。
   - 并发订阅 `camera.live`（Annex-B H.265/H.264 裸流保留 `config`/`key` 帧，结束时由 `ffmpeg` 无损封装为 `video.mp4` 并记录逐帧 `ptsUs`）、`glasses.motion`（支持 5/10/15/24/30/60 Hz）、`band.motion`、`band.gestures`。
   - 录制起止与进行中向眼镜推送 Phidias 合规（`<=40` 字、8% 安全边距）HUD 状态并触发 `band.buzz`。
2. **本地视频导入（`--from-video <mp4>`）**
   - 通过 `ffprobe` 解析逐帧 `pts_us`、`key` 标记与视频元数据，生成与真机录制完全一致的会话目录（支持附带 `--imu` / `--band-motion` / `--band-gestures`）。
3. **眼镜原生捕获导入（`--from-captures`）**
   - 通过 VDK `captures.list` → `captures.import`（Wi-Fi Direct 导入手机相册）→ `adb pull` 拉取视频并转换为标准会话目录。
4. **能力探测（`--probe`）**
   - 探测 FakeVisor 或真机 Visor 是否支持并实际推流 `camera.live` 与各传感器通道。
   - 实测注记：FakeVisor `:8099` 在 `welcome.feeds` 中声明支持 `camera.live` 并接受订阅，但默认不会自行推流（需测试代码主动调用 `FakeLive.play`），因此离线开发推荐搭配 `--from-video <mp4>`。

## 标准会话目录结构

```text
<session_dir>/
├── session.json            # 设备状态快照、时钟元数据、视频/流统计
├── video.mp4               # ffmpeg 无损封装的 MP4 视频
├── frames.jsonl            # 每帧 {"frame_idx", "pts_us", "recv_wall_ns", "recv_mono_ns", "key", "size_bytes", "codec", "width", "height"}
├── glasses_motion.jsonl    # glasses.motion 样本 + 主机接收时间戳
├── band_motion.jsonl       # band.motion 样本 + 主机接收时间戳
└── band_gestures.jsonl     # band.gestures 事件 + 主机接收时间戳
```

## 常用命令

```bash
# 1. 探测 FakeVisor :8099 能力
.venv/bin/python apps/ego-capture/app.py --probe --fake --port 8099

# 2. 真机录制 30 秒（Pixel 8 Pro ADB + Meta Ray-Ban Display）
.venv/bin/python apps/ego-capture/app.py --adb --serial 3A231FDJG0008A \
    --quality high --frame-rate 24 --glasses-motion-hz 30 --duration 30 \
    --output-dir /tmp/mnesis_session_live

# 3. 从本地 MP4 生成标准会话目录
.venv/bin/python apps/ego-capture/app.py --from-video /path/to/clip.mp4 \
    --output-dir /tmp/mnesis_session_video

# 4. 导入眼镜本地已录制视频（captures.list + captures.import + adb pull）
.venv/bin/python apps/ego-capture/app.py --from-captures --adb --serial 3A231FDJG0008A \
    --output-dir /tmp/mnesis_session_capture
```
