# Meta Ray-Ban Display 空间识别与反馈方案

本方案以 `1e5d667` 为调研基线。后续发布的 [v0.1 本地测试版](../spatial-ai-handoff.md) 使用电脑 CPU、YOLOX-Tiny 和 MiDaS Small。以下手机推理、在线位姿、VLM 与高斯场景均为规划，实际交付范围见 [ADR-0007](../decisions/0007-spatial-ai-cpu.md)。

最终希望支持「在桌上找钥匙」。当前模型没有钥匙类，先用杯子和勺子验证流程。用户发起一次寻找，眼镜收到“钥匙在蓝盒右侧”。转头后目标离开画面，就清掉方向。再次询问且当前看不到时，只回答“上次看到在蓝盒右侧”，附上时间。这个任务可以分别验收检测、空间关系、记忆和反馈。

## 部署边界

| 位置 | 工作 | 需要验证 |
|---|---|---|
| 眼镜 | 采集第一视角画面，显示短卡片，接受按键 | 权限、相机与显示同会话可用性、断线重连、持续工作温度 |
| Pixel 伴侣应用 | 管理 DAT 会话、时间戳、轻量检测跟踪、反馈限频、离线降级 | 先用 504×896、15 fps，再对比 7 和 24 fps。记录实际收到的分辨率和帧率 |
| 局域网工作站 | 关键帧深度、短窗口位姿、视觉语言模型问答、可选离线建图 | 测量网络往返、显存和结果时效。断网保留手机识别，停止发送空间定位 |
| 桌面浏览器 | 检查点云、相机轨迹、回放高斯场景 | 对照原图检查颜色、坐标、遮挡和比例 |

Android 参考 [BirdSpotter](https://github.com/NeXT-Scene/meta-wearables-dat-android/tree/73193a6faa0dcd651b12cd8ebb47b9e6dc14bfc4/samples/BirdSpotter) 的 DatGlassesSessionRepository.kt。等 DeviceSession 进入 STARTED 后启动相机，在 STREAMING 后挂载 Display、IMU 和输入。示例的识别是模拟逻辑。核对 [Meta DAT](https://wearables.developer.meta.com/docs/develop/dat/) 的设备、渠道和数据使用要求。若真机不能并发，改为按键抓拍后显示结果。仓库的 Visor/VDK 用于独立实验，保留不同的设备适配器。

按仓库 600×600、每屏 ≤40 字规范做固定位置 HUD，尽量只显示物品和参照物。没有验证头部位姿、相机到眼睛外参、光学投影和显示延迟前，不承诺把标记牢牢贴在真实物体上。

## 实时路径

1. **取帧**。复用 apps/ego-capture 的时间戳和传感器字段。直播 H.264/H.265 先按依赖顺序解码，再从解码结果只取最新帧。保留 frame_id、采集时间、接收时间、内参和姿态质量。用 apps/gsplat-scanner/quality_gate.py 过滤运动模糊和曝光异常。
2. **识别**。先做少量已知物体的检测与跟踪，给每个目标分配 track_id。用框或掩膜中心判断左右。看不清时提示“靠近一点”或请求确认。按键、目标变化或识别不确定时才调用多模态模型。apps/vision-copilot/app.py 的 analyze_frame 是同步调用，放进独立工作线程，禁止离线模拟结果写入真实物品库。
3. **几何**。先以 2–5 Hz 为实验目标，对少量有重叠的关键帧常驻运行 DA3-BASE。现有 apps/local-mps/geometry/da3.py 会将整批图片写成临时 PNG，需要另接内存输入并限制窗口大小。用目标掩膜内高置信深度中位数判断前后，剔除边界和遮挡。对齐缩放裁剪后的内参，由相机 Z 深度反投影，再用相机到世界变换融合。窗口间以重叠帧估计相似变换，低视差或跟踪失效时仅报告当前画面关系。米制距离需独立标定及实测。
4. **反馈**。结果携带 frame_id、track_id、参照物、观测时间、置信度及过期时间。连续多帧一致后更新，目标丢失、快速转头或结果过期就撤回。慢速问答返回后先核对当前目标。只在内容变化时发送 HUD，语音由用户选择。默认只在内存保留短时图像，保存位置记忆前征得同意，提供删除入口。未经允许不外发画面。
5. **离线**。用户主动保存扫描会话后，筛除动态物体，运行 DA3 初值、pycolmap 三角化和全局光束法平差（BA），再生成可回放地图。在线可估算局部相机运动，跨房间重定位和闭环需另行验证。新一帧的识别无需等待全局轨迹。

## 复现路径表

以下模型和三维步骤供具备相应设备、权重与使用许可的环境复现。本次云端仅验证了表内首行及模拟 HUD。

| 环节 | 输入和入口 | 产物与验收 |
|---|---|---|
| 视频会话 | 仓库根目录执行 `.venv/bin/python apps/ego-capture/app.py --from-video clip.mp4 --output-dir /tmp/cap01` | 核对 video.mp4、frames.jsonl、时间戳单调性和 valid。真机补充标定与 IMU |
| [DA3](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4) | 独立感知环境安装仓库锁定的 DA3 源码和 DA3-BASE 权重。用下方 da3 命令处理有视差的真实静态场景 | depth、conf、K、世界到相机外参。可另测 use_ray_pose=True。用 geometry/points.py 反投影并检查多视图重投影。BASE/SMALL 为相对深度，权重 Apache-2.0 |
| [COLMAP](https://github.com/colmap/colmap) | 同一会话改用 hybrid，固定相同的帧和内参，pycolmap 4.2.1 | 检查 geometry/colmap_baseline.py 中 ba_refined 为真以及 ba_points3d，失败会沿用初始位姿。另用 TUM 对照注册率、ATE、RPE 和尺度漂移 |
| [Apple ml-sharp](https://github.com/apple/ml-sharp) | 仅限非商业科研，独立 Python 3.13 环境按上游 requirements.txt 安装。对单张清晰照片执行 `sharp predict -i images -o splats` | 读取 PLY 头的 element vertex 核对约 118 万高斯，检查小幅平移下的遮挡伪影。单图生成的隐蔽面不作为物品存在的证据 |
| [gsplat](https://github.com/nerfstudio-project/gsplat) | CUDA 工作站用 `sharp render -i splats -o renders` 做科研渲染。独立多视角路线用实拍 RGB 和 COLMAP 稀疏模型训练 | 前者验证近视角回放，后者用留出视角评测。禁止直接拼接逐帧独立高斯。核对 [SHARP 模型许可](https://github.com/apple/ml-sharp/blob/main/LICENSE_MODEL)，明确排除产品开发和商业使用 |
| [Three.js + Spark](https://github.com/sparkjsdev/spark) | 在桌面端用 SplatMesh 加载兼容高斯 PLY。普通点云另用 THREE.Points | 从 OpenCV 相机系转到 Three.js 相机系时翻转 Y、Z，统一处理位置和旋转。用已知左右标志和原视角核验。测试加载时间、帧率和显存 |

已准备感知环境后从仓库根目录运行以下对照。tools/setup_perception.sh 安装基础包，DA3 源码和权重需另外准备。每次使用新的输出目录以免复用旧缓存。

```bash
.venv-perception/bin/python apps/local-mps/app.py --session /tmp/cap01 --stride 5 --max-frames 110 --backend da3 --output-dir /tmp/da3-01
.venv-perception/bin/python apps/local-mps/app.py --session /tmp/cap01 --stride 5 --max-frames 110 --backend hybrid --output-dir /tmp/hybrid-01
```

## 如何判断是否达到实时要求

仓库 docs/research/geometry-bakeoff.md 的 M2 Max、TUM fr1_desk、110 帧结果为 DA3-BASE 11.81 秒（9.31 帧/秒）、加 BA 20.85 秒（5.28 帧/秒）。Sim(3) 对齐后轨迹 RMSE 从 4.08 cm 降至 2.88 cm，尺度经过拟合，不能当作物体测距精度。SHARP 上游的单图低于 1 秒指 GPU 推理，实时渲染指已有场景换视角。两项数据均不能推导出联合推理每秒 10 帧。

| 里程碑 | 试验与建议验收目标，尚未真机测量 |
|---|---|
| P0 设备 | Pixel 和眼镜连续运行 15 分钟，记录实际帧率、断流、温度、电量、HUD 成功率。拍摄可见计时器并同步记录镜片显示，校验跨设备时钟与真实延迟 |
| P1 找物 | 5 种物品 × 4 种光照或遮挡条件 × 5 次，另加目标缺席样本。独立标注物体和左右关系。检测跟踪目标 ≥10 Hz，正确提示率 ≥90%，目标缺席误报率 ≤5%，采集至短提示 P95 ≤500 ms。另报无回答比例和首次提示耗时 |
| P2 空间 | 将二维基线与加深度版对比，统计前后关系正确率、转头后过期提示次数和耗电。若没有改善，保留二维默认模式。按需 AI 问答单独统计，目标 P95 ≤2 秒 |
| P3 建图 | 回到原位置评测重定位成功率，核对跟踪漂移与比例误差。仅在需要远程复盘或三维浏览时加入高斯渲染 |

## 调研阶段的云端实测

已核对三个子模块、Visor CLI 0.1.2 发布包 SHA-256，完成重复安装、模拟器重启、HTTP/RPC 检查、Mission Control 模拟 HUD 推送和 Vision Copilot 提示词演示。合成 504×896、15 fps、2 秒视频导入 30 帧，Local MPS 按步长 3 取得 10 帧。FakeVisor 默认无实时画面。调研时没有可见 NVIDIA GPU 或真机。后续 v0.1 已验证 CPU 视觉检测和相对深度，尚未在云端复测 DA3、三维渲染或真机延迟。
