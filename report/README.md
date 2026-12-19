# ChronoETF 报告源文件

- [ChronoETF.md](ChronoETF.md) 是六页宋体报告的正文，按五资产记忆、同敞口控仓和七资产模块消融组织。
- [ChronoETF_A05_五页版.md](ChronoETF_A05_五页版.md) 是后续五模型同口径对照稿。
- [ChronoETF_技术手册.md](ChronoETF_技术手册.md) 解释模型、交易账本和实测结果。
- [report_print.css](report_print.css) 控制字体、字号、间距和页边距。Markdown 中的 `<div class="page-break"></div>` 控制换页。
- `figures/` 存放两版的配图。
- [A05 归档说明](evidence/a05/README.md) 列出五模型对照表和配对检验的来源。

在 VS Code 打开此目录。修改后，在本目录的终端运行以下命令。首行只需在缺少依赖时执行，导出需要本机的 Edge。

```powershell
python -m pip install markdown playwright
python -B -X utf8 export_report.py --local-draft --output ChronoETF_风控整合版.pdf
```

实验代码和归档结果在上一级的 [chronoetf](../chronoetf/README.md) 中。

A05 对照稿用 `--source ChronoETF_A05_五页版.md --local-draft --output ChronoETF_A05_五页版.pdf` 导出。本地证据链接可从 Markdown 打开。该版图 2 至图 6 由 [绘图脚本](plot_a05_figures.py) 从归档的预测表和逐日账户生成，重绘时传入原运行目录的 `daily_backtest_5bps.csv` 路径。

在项目根目录运行 `python -B -X utf8 report/plot_a05_figures.py --memory-only` 可重绘主报告第 3 页的同输入消融图。

运行 `python -B -X utf8 plot_risk_comparison.py` 可重绘主报告的波动和回撤对照，并从冻结净值复算 [回撤区间](evidence/frozen_drawdown_paired.csv)。

图 9、10 的敞口配平可用 [match_a05_exposure.py](match_a05_exposure.py) 重算。把 [QuantForge 原运行目录](evidence/a05/README.md)的 `weekly_forecasts.csv` 路径传给脚本，可得到 [配平指标](evidence/matched_exposure_summary.csv) 和 [配对区间](evidence/matched_exposure_intervals.csv)。

<a id="nov-holdout"></a>
## 11 月新增历史留出的复算

保留 [原参数冻结记录](evidence/forward_qlike/frozen.json)。行情快照位于项目的 `chronoetf/results/forward-qlike-20261127/`，用 [汇总文件](evidence/forward_qlike/result.json) 中的各标的 SHA-256 核对。快照缺失时可用 `fetch` 取回同日期范围，再检查来源指纹。评估和绘图均可使用本地快照完成。

```powershell
python -B -X utf8 validate_short_memory.py evaluate
python -B -X utf8 plot_short_memory_validation.py
```

<a id="cash-anchors"></a>
## 多方差基线与 511880 复算

在项目根目录运行以下命令。使用原五只 ETF 与已归档的不复权 511880 价量及分红数据。结果输出至 [多基线实验归档](evidence/cash_anchors/PROTOCOL.md) 所在目录。

```powershell
python -B -X utf8 chronoetf/cash_anchor_study.py
python -B -X utf8 report/plot_cash_anchors.py
```

<a id="joint-controls"></a>
## 控波与回撤四臂的复算及前瞻续跑

在项目根目录执行。默认使用截至 2026-11-27 的已核验行情，生成 [五候选四臂归档](evidence/joint_controls/PROTOCOL.md) 和两张图。

```powershell
python -B -X utf8 chronoetf/joint_control_study.py
python -B -X utf8 chronoetf/relative_cap_diagnostic.py
python -B -X utf8 report/plot_joint_controls.py
```

锁定后续跑用 `--as-of` 指明已收盘截止日，`--market-dir` 指向该日单独的行情目录，`--download` 补齐五只后复权行情及 511880 不复权行情。用 `--sessions` 提供核对过的交易日历 CSV（`date` 列），12 月起用 `--announcements` 提供交易所分红核验 JSON。JSON 包含 `verified_through` 和 `events`，每个已公告事件记录 `announced`、`record`、`ex`、`paid`、`per_share`、`source`。用 `--output` 单独保存每次结果，再以同一路径传给绘图脚本的 `--archive`。续跑核对 [锁定指纹和开发期参数](evidence/joint_controls/forward_lock.json)。结果应按实际覆盖同步至两份 Markdown。

相对减仓脚本同样接收 `--as-of`、`--market-dir`、`--sessions` 和 `--announcements`。其 `--archive` 指向同截止日的原四臂输出，用 `--output` 单独存档，然后将该目录传给绘图脚本的 `--relative-archive`。[相对减仓补充协议](evidence/joint_controls/RELATIVE_CAP_DIAGNOSTIC.md)

以下演示重建 12 月 18 日批次。正式归档后保留原批次，对新行情使用新目录。需先准备原始五资产历史数据和银华日利存档，下载接口及原始行情可能发生修订。

```powershell
python -B -X utf8 report/advance_joint_forward.py --as-of 2026-12-18 --announcements chronoetf/results/joint-forward/2026-12-18/511880_announcements.json --output .local-cache/joint-check
```

入口复用原研究和补充臂的两套锁定代码。2026 年 11 月起的交易日历可按沪深交易所已公布的休市安排生成，更新年度日历时传入 `--sessions`。12 月起传入 `--announcements` 供现金账本核对。可以把核验过的六份行情 CSV 以 `--market-dir` 传入。两套研究成功且样本计数一致时，同批保存行情、日历、账本凭证、实测结果、Markdown 摘要及文件指纹。

用同一批次同步两份 Markdown 的前瞻区。脚本先校验批次所有文件指纹，并检查两份报告的已有截止日。前瞻开始后才绘制前瞻回撤图，达到门槛后再绘制两套配对区间图。历史图继续引用原回放。

```powershell
python -B -X utf8 report/sync_joint_forward.py chronoetf/results/joint-forward/2026-12-18
```

用 `python -B -X utf8 chronoetf/verify_joint_forward.py` 在临时目录演练跨年、样本门槛、敞口匹配和配对区间。演练用已知行情，仅保存核验回执，正式前瞻样本及锁定指纹以研究归档为准。[演练回执](evidence/joint_controls/forward_rehearsal.json)

## 分组分析、复现和证据范围

- [七资产复现](../replay/README.md)生成 37 个账户及配对诊断，[汇总脚本](replay_evidence.py)逐一比较两个环境的输出，并重画报告图 5、7、8
- [两读头核验](check_locked_readout.py)在本地完整行情批次中用冻结系数计算新成熟周。2026 年 12 月的公开批次保留输入指纹、日历、公告核验、账户及区间表，日行情由复算命令重新取得
- [旧结果索引](evidence/replay/archive_index.csv)从 17 个原始研究目录提取 362 组结果表行指纹，[整理程序](recover_archives.py)需原始本地存档。旧回测的选择过程只能追溯到现有记录
- [程序和数据指纹](evidence/replay/verification.json)关联本次研究输出，仓库提供汇总表，逐日账户、决策、委托和模拟路径由程序按需生成
