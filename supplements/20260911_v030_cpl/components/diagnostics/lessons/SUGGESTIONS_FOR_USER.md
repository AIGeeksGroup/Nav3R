# 后续流程建议

1. 每次正式运行在启动时保存不可变源码快照、Git commit、环境 freeze 和全部外部权重 SHA，减少以后恢复历史版本的成本。
2. runner 在 quality gate fail-close 时额外保存最后一次重建拒绝原因、可信体素统计、CUDA 显存快照和可独立重放的最小输入。
3. 结果 schema 永久分开 `proximity_success` 与 `stop_success`，并在表头自动带上公式，避免后期口径混淆。
4. 下一轮在线扩展优先使用 scene-pristine selection；否则只能声称 episode-level 泛化。
5. 若做多种子在线测试，先把 seed admission 改成预注册的通用验收接口，再启动所有种子，不能事后绕过 seed123 限制。
