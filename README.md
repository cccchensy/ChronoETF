# ChronoETF

研究 ETF 风险预测与动态仓位管理，分别检验预测误差、净回测和交易执行

[研究报告](report/ChronoETF.md) · [技术手册](report/ChronoETF_技术手册.md) · [五资产研究代码](chronoetf/README.md) · [七资产复现指南](replay/README.md)

## 五资产波动率预测与校准

[研究过程、对照结果与调仓实例](report/volatility-calibration.md)

在 145 个共同预测周中，先按年度校准传统方差预测，再用价格压力和已兑现的历史预测误差动态修正。完整 T-MAVE 相对校准后的 EWMA、GARCH 和 HAR 分别降低平均 QLIKE **8.00%、13.70% 和 16.28%**。三组配对差的 95% 区间均包含零。扣费后组合波动率均下降，净夏普也随之降低。

## 哪些场景更有用

| 研究问题 | 历史配对结果 | 样本与证据 |
|---|---|---|
| 风险记忆何时改善预测 | 在近期已确认低估的 11 周，完整 T-MAVE 相对同输入静态模型将 QLIKE 从 1.0218 降至 0.8818 | [全部 145 周及分组](report/evidence/replay/memory.csv) |
| 动态分配能否同时降低波动和回撤 | 固定混合改为动态分配，年化波动从 5.322% 降到 4.724%，最大回撤从 4.153% 降到 3.651%，净夏普从 1.675 升至 1.888 | [七资产单模块消融](report/evidence/replay/risk.csv) |
| 哪些持有期相对基准占优 | 高波动、弱方向的 67 期中跑赢 41 期，平均多 11.51 bp，高波动、强方向的 51 期平均少 9.86 bp | [四种状态](report/evidence/replay/state_summary.csv) |

五资产实验检验 T-MAVE 与相对减仓，七资产实验检验公开策略筛选、动态分配和执行约束。两组结果分别归因。历史数据参与过研究选择，分组区间为探索性估计。七资产主组合相对滚动基准的收益差经 96 组联合校正后 p = 0.0885

## 复现与审计

- [标准配置](replay/protocol.json)与[运行说明](replay/README.md)覆盖数据重建、非交易日拦截、成交容量、配对重采样及独立账本核验
- [跨平台核验](report/evidence/replay/verification.json)比较 Windows 与 Linux Docker 的 37 个账户、20,467 条订单及 28 种情景
- [五资产锁定后观察](report/ChronoETF_技术手册.md#s19-forward)截至 2026-12-18，已覆盖 10 个交易日和 1 个成熟五日预测周
- [报告源文件与图表](report/README.md) · [研究协议](RESIDUAL_RESEARCH_PROTOCOL.md) · [历史研究记录](RESEARCH_GOAL.md)
