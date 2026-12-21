# Mnesis 空间助手 · 本地测试版 0.1

在电脑浏览器查看输入画面、检测框、相对深度图和镜片提示。可选连接已配对的 Visor 手机转发相机画面和 HUD。推理在电脑 CPU 上运行，默认只在电脑显示。无需 API 密钥、GPU、Android SDK 或眼镜。

## 启动

推荐 Python 3.12、Chrome 或 Edge。使用 64 位 Python 3.11–3.13、带 venv 和 pip 的标准发行版。将压缩包完整解压，在包含 start_spatial.py 的目录打开终端。

macOS / Linux

```sh
python3 start_spatial.py
```

Windows PowerShell

```powershell
py -3.12 start_spatial.py
```

首次启动需要联网从 PyPI 安装 Python 依赖，独立目录为 .venv-spatial。下载版自带经过 SHA-256 校验的模型与演示图片。从 Git 检出启动时将从 GitHub 下载缺少的资源，约 85 MB。安装后可以断网运行。等待终端显示 Uvicorn running，再在同一电脑打开 http://127.0.0.1:8770/ 。关闭网页会结束本次识别，在终端按 Ctrl+C 退出服务。

- 端口占用时加 `--port 8771`，浏览器端口同步改成 8771。
- 加 `--check` 可在启动前单独测试真实模型并退出。正常会输出杯子和猫两行 OK 及 depth 64x64。
- 加 `--install` 重新检查安装。若系统 Python 太旧，请安装 Python 3.12 后用 python3.12 运行。
- 只支持本机访问。麦克风不启用。视频、图像与记录都不会由本应用写入磁盘。关闭页面后浏览器与 OS 仍可能有独立缓存。不要将服务公开到网络。

### macOS 提示找不到 start_spatial.py

若终端提示 `can't open file ... [Errno 2]`，先检查终端当前目录。常见情况是 Finder 已经解压，终端仍在主目录。可把 Finder 中的 `start_spatial.py` 拖到输入了 `python3 `（末尾留空格）的终端窗口，再回车。脚本会切换到自己的目录。默认下载路径也可这样运行。

```sh
python3 "$HOME/Downloads/Mnesis-Spatial-AI/start_spatial.py" --check
python3 "$HOME/Downloads/Mnesis-Spatial-AI/start_spatial.py"
```

若目录名不同或重复下载产生编号，用 `find "$HOME/Downloads" "$HOME/Desktop" "$HOME/Documents" -name start_spatial.py 2>/dev/null` 定位。若从 GitHub 获取代码，确认当前提交包含启动器。只下载 GitHub 自动生成的源码包不会包含子模块和模型，使用 ADB 时请优先使用含子模块的 Git 检出或独立测试包。

## 三分钟验收

1. 在「内置样例」选择「咖啡桌」，点击「开始识别」。首帧预热，连续两帧匹配才显示物体。应可看到杯子和餐桌，勺子可能随解码器和画质变化。
2. 输入「杯子在哪？」点「查找」。观察杯子高亮框、置信度及方向。勺子可见时应提示杯子在勺子左侧。启用「叠加深度图」看相对远近。
3. 切换「猫咪」，重新开始。保持查找杯子时应显示「上次看到」及时间。点击「清空记录」后应切回寻找状态。选择「自动选择主体」可观察猫。
4. 选择「本地文件」，选 JPG/PNG/WebP 图片或浏览器能播放的视频，例如 H.264 MP4。视频按播放时钟抽帧，音频静音，结束时停止。切换标签页、切换来源或样例都会暂停识别。
5. 选择「摄像头」，开始并授权。对准杯子、鼠标、手机等目标。移走物体，当前提示应消失。停止后浏览器应释放摄像头。速度不够时取消「估计相对远近」。静态图有意限速到约 2.5 fps，视频路径上限约 15 fps。页面显示处理帧率与服务端推理耗时，镜片实际显示延迟需另测。

## 实验性眼镜接入

仅在已授权使用眼镜、手机和拍摄场景时操作。实机尚未验证，应用使用第三方 Visor/VDK。此包不含 Android APK，不能直接安装到眼镜。真机使用前应已在手机上完成 Visor 安装、配对、开发者模式和相关权限授权。

1. 用 USB 连接手机，安装 Android platform-tools。运行 `adb devices -l`，确认手机状态为 device。
2. 停止服务，macOS / Linux 在终端执行 `SPATIAL_ADB_SERIAL=你的手机序列号 python3 start_spatial.py`。Windows PowerShell 先执行 `$env:SPATIAL_ADB_SERIAL="你的手机序列号"`，再运行启动命令。
3. 先用咖啡桌作为输入，选择反馈至「ADB 真机」，检查镜片，再停止。接着切到「眼镜」输入，反馈选择「本机预览」测试视频。最后再同时使用眼镜输入与 ADB 输出。Visor 必须提供 camera.live 和 display.layout.show。未出帧或使用不支持的固件时会停止，可退回视频文件测试。眼镜视频解码支持 Annex-B AVC/HEVC，音频关闭。
4. 「FakeVisor」选项需要另外运行模拟器，默认端口 8099，可用 VISOR_PORT 调整。独立包包含 visor-kit Python 客户端，不包含 Java 模拟器。模拟器只接收 HUD，不产生相机输入。停止时应用会请求清空镜片布局。请避免多个应用同时控制同一镜片。

## 在完整仓库中使用 Mission Control

在已有 .venv 的仓库根目录执行下列命令，随后打开中控台的「空间识别与找物」或 /spatial/。独立启动器使用单独的虚拟环境。

```sh
.venv/bin/python -m pip install -r apps/spatial_ai/requirements.txt
.venv/bin/python -m apps.spatial_ai.assets
.venv/bin/python -m pytest -q apps/spatial_ai
.venv/bin/uvicorn apps.mission-control.server:app --host 127.0.0.1 --port 8765
```

## 能力与限制

- YOLOX-Tiny 检测 COCO 80 类，类别表见下拉框。查找通过中文类别和少量别名匹配。未支持钥匙、自定义类别、任意问答或身份识别。多个同类物体按短时跟踪编号区分，历史只记各类别最近一条。切换来源后历史仍在，刷新或清空可删除。
- 左右取相机图像坐标。深度来自 MiDaS Small，每帧独立归一化。蓝色偏远，黄色偏近。比较两个目标框中心区域的相对逆深度，差异不足时省略。近远可能受背景和反光干扰。不要用于行车、避障、测距或其他安全决策。
- 本版不做全局 6DoF 跟踪、跨房间定位或三维重建。仓库 Local MPS 的 DA3 与 COLMAP 管线独立运行。未使用 Apple SHARP 权重。
- 资源来源与 SHA-256 见 apps/spatial_ai/assets.py。YOLOX-Tiny 来自 Megvii-BaseDetection/YOLOX 0.1.1rc0（Apache-2.0），MiDaS 来自 isl-org/MiDaS v2_1（MIT），Visor Python 客户端为 NeXT-Scene/visor-kit 489d5fc（Apache-2.0）。scikit-image 0.22.0 咖啡照片由 Rachel Michetti 提供，猫咪照片由 Stefan van der Walt 提供，均为 CC0。独立版附上游许可文本。
