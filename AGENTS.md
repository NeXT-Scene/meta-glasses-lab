# Meta Glasses Lab 开发入口

通用约定见 [Agent Guide](docs/agent-guide.md)。按任务查看 [架构](docs/architecture.md)、[开发环境](docs/environment.md)、[路线图](docs/roadmap.md) 与 [产品设计](docs/product-design.md)。

维护空间助手、`start_spatial.py` 或 Mission Control 的 `/spatial/` 时，先读 [空间助手交接](docs/spatial-ai-handoff.md)。其中列出已验证功能、测试命令和待验证的真机条件。使用当前云任务的检出目录，无需另建 worktree。模型通过脚本校验后获取，不提交权重、设备凭据或个人视频。

- 本机模型自检用 `python3 start_spatial.py --check`。
- Linux 云端完整环境用 `bash tools/setup_spatial_cloud.sh`，随后运行 `make fake-start`、`make fake-status` 和 `make check`。
- 报告时区分 CPU 测试、模拟器、真实硬件与未执行的重型感知测试。
