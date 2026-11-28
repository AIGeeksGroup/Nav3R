# 附录：I/O 位置调整（2026-10-05，全量启动前）

**原因**：冒烟测试中，P3+M5t09 分片在写 runner 与 worker 之间的临时交换文件 npz 时，正好遇到共享盘被其他用户写满，报错 `[Errno 28] No space left on device` 退出。E1 和 head_q_dec 的冒烟都已成功，navmesh 指纹与离线烘焙一致。

**处理**：
1. 用户确认后，删除了本项目自动生成的回放视频，共 39,626 个 mp4，腾出 287.8 GB；人工整理的视频保留。
2. 仅改 I/O 位置，不涉及行为：
   - runner 与 worker 交换的临时 npz 改写到 `/dev/shm/nav3r_navfix_20261005/<tag>`（内存盘，约 1 TB），分片结束后删除；
   - worker 的 stderr 日志改写到分片的 `rollout/` 目录，便于保留。

   对应文件：`navfix_runner_entry_v2.py` 和 `run_navfix_v2.py`，替换 v1。v1 保留不动。

**不变**：预注册中的其余内容全部不变，包括 navmesh 设置、回合、arm、指标、分析和有效性检查。
