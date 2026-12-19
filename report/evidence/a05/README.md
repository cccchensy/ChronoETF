# A05 同口径比较归档

本目录收录 QuantForge 已归档的原表。交接文档为 `QuantForge/docs/chronoetf-a05-handoff.md`，比较入口为 `QuantForge/scripts/compare_chronoetf_a05.py`。以下配置使用项目相对路径，核验记录中的哈希对应脱敏前的原始归档。原运行目录是 `QuantForge/outputs/20261129T004022+0800-chronoetf-a05-71ffa29c`。正文按原组合的 145 周预测、683 日账户读取，覆盖 2024-01-02 至 2026-10-30 的已查看回放。

| 文件 | 正文复核口径 |
|---|---|
| [预测评分](forecast_scores.csv) | `phase=replay, subset=all`，取五个对照及附录的 `a05_raw`。 |
| [预测配对](forecast_intervals.csv) | `phase=replay, block_weeks=4`，差为候选减对照。 |
| [净回测](portfolio_metrics.csv) | `phase=replay, year=all, one_way_bps=5`，取 `matched_<模型键>_75`。 |
| [经济配对](economic_intervals_5bps.csv) | `phase=replay, block=20`，A05 与完整模型均用匹配 75 档。 |
| [风险匹配](risk_calibration.csv) · [训练折](train_folds.csv) | 核对开发期波动差、九个年度训练边界及回放收缩。 |
| [原配置](protocol.json) · [核验回执](verification.json) | 运行参数、源文件与结果文件 SHA-256。 |

除回执本身外，本目录的表与配置均与回执中的 SHA-256 一致，回执按原文件复制。原目录另保存 `forecast_losses.csv`、`daily_backtest_5bps.csv`、`weekly_forecasts.csv` 和模型权重。本次改稿直接使用前两个原表复算逐周 QLIKE 和四个回测指标，并核对配对差与校正 p 值。

原运行首次写回执时遇到 NumPy 整数序列化错误，随后补齐回执并修复入口。当前入口脚本的指纹与运行前记录不同。结果文件和行情指纹均与归档记录一致。
