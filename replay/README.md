# 七资产策略池与执行复核

本目录从独立的七资产策略池研究整理而来，模型为月度筛选、90 日趋势分支及动态分配。五资产 T-MAVE 的训练和成交假设见[主报告](../report/ChronoETF.md)。全部成交均为模拟

## 复跑

在本目录使用现有 Python 3.13 环境，依赖版本见 [requirements.txt](requirements.txt)，工作目录可替换为任意有写权限的磁盘。下面的命令均在 replay 中执行，输出目录必须为空，每次试验使用新的目录。研究输入与账本不入库

```sh
python -B -X utf8 rebuild.py ../.local-cache/input
python -B -X utf8 source_check.py ../.local-cache/input
python -B -X utf8 faults.py ../.local-cache/input
python -B -X utf8 run.py --data ../.local-cache/input --out ../.local-cache/run01
```

[重建入口](rebuild.py)记录响应时间、URL、字节数和原始 SHA256 到 raw.tsv。腾讯财经提供未复权与后复权日线，天天基金提供分红表，新浪财经用于独立抽查。[主输入](sources.json)与[互斥组](disjoint_hash.json)固定 42 份 CSV 的换行规范化摘要。任何差异都中止复现，排查来源修订后另建快照。source_check.tsv 记录独立抽查的样本与容差，截面覆盖 14 只 ETF。公开接口遵守各自服务条款，仓库仅分发代码、元数据与研究输出。历史下载时间和实际行情送达时间分列，缺少原始推送凭据的时段按日线研究处理

### Docker

[Dockerfile](Dockerfile)固定基础镜像及依赖。已有运行镜像时复用其 Python 环境。以下为独立读者构建与离线启动示例，挂载路径为已存在的绝对路径

```sh
docker build -t chronoetf:research .
docker run --rm --network none --cpus 8 --read-only --tmpfs /tmp:rw,exec,size=1g -v /absolute/input:/data:ro -v /absolute/empty-output:/output chronoetf:research
```

本次 Linux 复核运行复用归档 Python 3.13 科学计算环境，将当前源码复制到独立工作目录，直接启动并关闭网络。[核验记录](../report/evidence/replay/verification.json)中的镜像标识对应这次本地构建。跨机器复跑以代码、配置、数据和经济结果核对，可用以下命令从两份完整输出提取公开汇总

```sh
python -B -X utf8 ../report/replay_evidence.py /absolute/docker-output /absolute/native-output IMAGE_ID
```

## 时间与交易

- [交易日历](sessions.py)独立于行情索引，覆盖 2021-12 至 2026-12，年度依据为上交所 [2022](https://www.sse.com.cn/disclosure/announcement/general/c/c_20211220_5662606.shtml)、[2023](https://www.sse.com.cn/disclosure/announcement/general/c/c_20221227_5714458.shtml)、[2024](https://www.sse.com.cn/disclosure/dealinstruc/closed/c/c_20231226_5733941.shtml)、[2025](https://www.sse.com.cn/disclosure/announcement/general/c/c_20241223_10767108.shtml)、[2026](https://www.sse.com.cn/disclosure/announcement/general/c/c_20251222_10802507.shtml) 休市通知。超出覆盖范围停止决策，跨年扩展需要先核对新日历并保留变更记录
- 资产顺序与参数见 [protocol.json](protocol.json)。核对[产品](archive/instruments.csv)、[制度](archive/exchange_rules.csv)和[分红公告](archive/notices.csv)的适用日期，历史时点证据以公告可证范围为限
- [决策](decision.py)核对角色、资产、日期、完整报价、交易状态、时区与时间先后。日线结束 ≤ 数据发布 ≤ 实际收到 ≤ 决策 < 下一周首个交易时点。每月训练只用已成熟五日标签。历史回测采用前收盘已可见的日线假设。开盘价用于计算委托份额，成交使用下一交易日收盘价加不利摩擦作为全天执行代理，成交区间为整日
- [撮合](market.py)按前日与执行日成交量较小值的 1% 限制成交，单次最多 100 万份，100 份取整。执行日量只在撮合时读取。现金不足缩单，剩余部分日终撤销。零量、冻结或一字行情禁止成交，极端上涨限制买入、极端下跌限制卖出。9.9% 是统一保守风险阈值，精细的历史涨跌停队列与开盘集合竞价需要逐笔证据
- 买卖双向各收佣金 3 bp，单笔最低 5 元。每边另计价差 2 bp、基础滑点 3 bp、冲击 2 bp × max(1, √(参与率 / 0.001))，按 0.001 元向不利方向取整。现金账户，除息确认应收，发放日入账。市价漂移使单资产开盘占比越过 30% 时仅允许减仓，记录在 drift.csv
- [独立复核](verify.py)重算现金、应收、持仓、净值及回撤，检查未来行情扰动、验证标签边界和成交量上限。[故障测试](faults.py)覆盖整日和单项缺失、标的缺失、休市、延迟送达、提前使用收盘、异常交易量、撤余、重放冲突和重启

## 日常操作

1. 准备从 2021-12-01 起的完整长表，字段为 date、role、asset_id、open、close、adj_open、adj_close、lots、locked、div、pay、available_at、received_at。role 从 0 到 6，lots 单位为手，locked 为当日交易受限标记，div 为每份红利，pay 为发放日期。时间戳应带时区，逐行记录真实来源与送达时间
2. 运行 `python -B decision.py --input quotes.csv --next NEXT_OPEN --asof AS_OF --db journal.sqlite --fee 1 --enabled --prospective`。以真实 ISO 时间替换占位值。事前模式要求决策时间距系统时间不超过 5 分钟且执行尚未开始。省略 --prospective 用于隔离演练
3. 停机时去掉 --enabled。检查 errors、decisions、stamps 三表，核查原始报价、交易日及事件哈希。修复数据后原库重启，相同事件幂等，冲突记录拒绝覆盖。该工具只写本地决策，不连接券商，事前独立证明还需要外部时间凭据
4. 前瞻按[技术手册](../report/ChronoETF_技术手册.md#s20)单列。七资产版本从本轮冻结后开始积累，五资产的早期锁定记录属于另一项研究

## 试验与审计

每月 21 个候选，先在最近 24 个月中用 12 个月初始化，后 12 个月划成 4 个季度验证段，滚动进行 36 个月评分。对照 B* 在每个月之前用前 18 个月选择训练赢家，再用 6 个月验证强基线。完整输出保留 validation_returns.csv.gz、selection_log.csv、search_records.csv、search_paths.csv.gz、events.jsonl、manifest.json，以及逐日账本、订单和仓位。研究区间为已接触历史，锁定方案复核采用原有风险比 2 和月内加仓阈值 0.015

[搜索记录一](archive/screen.csv)与[搜索记录二](archive/screen2.csv)保留旧成交口径的候选及当时结果。新程序只读取候选定义重放 96 条路径，固定主策略，不按新结果重新挑选。旧[历史目录](archive/history.csv)与[补查索引](../report/evidence/replay/archive_index.csv)保留能够定位的档案，未知的父项、人工判断与旧版本边界显式留空。研究者确定问题、投资范围及风险目标，AI 辅助代码实现、方案比较、异常测试、复核及报告整理
