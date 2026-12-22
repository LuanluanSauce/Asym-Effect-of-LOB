# Asymmetric Effects of the Limit Order Book — A-share reproduction

将 Cenesizoglu、Dionne、Zhou 的 *Asymmetric Effects of the Limit Order Book on Price Dynamics* 分析方法用于中国A股样本，研究近端与远端盘口信息的短期价格效应是否不同，以及即时效应是否随后回吐。

## 报告与公开范围

- [项目执行与论文复现报告](项目执行与论文复现报告.md)：研究过程、方法、结果和限制。
- [报告图片](docs/images/)：正文Fig.1–8、附录Fig.A.1及Fig.6另一口径，实际引用的10张PNG。
- [执行代码](lob-reproduction/)：Python源代码、命令行脚本、依赖、配置和测试。
- [互动教学网页](lob-learning-lab/)：下载 `dist/index.html` 后直接用浏览器打开；含方法讲解、图表和源码展开，网页中的订单/成交小表均为教学构造。

**不公开任何数据文件**：不含原始Order/Trade、CSV/Parquet、合成数据文件、中间特征、系数/协方差、信号、完整运行输出、notebook或第三方论文全文。报告中的汇总数值及静态研究图按报告一并公开。未分发的结果路径已标明，不能通过本仓库直接下载。

## 无数据环境：安装和验证

需要Python 3.10+，历史运行使用Python 3.11。在仓库目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r lob-reproduction/requirements.txt
cd lob-reproduction
python -B -m unittest discover -s tests -v
```

也可不激活环境，直接使用虚拟环境的Python。macOS/Linux激活命令为 `source .venv/bin/activate`。测试自行构造小型夹具并使用临时目录，不依赖未公开行情；运行时临时生成数据不等于将数据提交到仓库。

## 自备授权真实数据后运行

### 1. 文件结构与数据契约

```text
Asym-Effect-of-LOB/
  backtest_data_NEW/             # 自备，不提交
    orders/YYYYMMDD/*.csv
    trades/YYYYMMDD/*.csv
  lob-reproduction/
    configs/
    scripts/
    src/
    tests/
```

原始文件须符合当前提取器契约：订单主键 `(ChannelNo, OrigOrderNo)`；本批数据 `Side=3` 为买方、`Side=1` 为卖方；`OrdType=A/D/S` 分别新增/撤销/状态；整数价格按10,000缩放。供应商或格式变化必须重新确认语义。所需列以 `scripts/extract_backtest_lob.py` 为准。

### 2. 重建、检查和降频

以下命令在 `lob-reproduction/` 内执行，生成的数据和输出均被 `.gitignore` 排除：

```powershell
python scripts/extract_backtest_lob.py --input ../backtest_data_NEW --output data/raw/backtest_lob_20_month.parquet --pair-policy intersection
python scripts/validate_lob_parquet.py data/raw/backtest_lob_20_month.parquet
python scripts/resample_monthly.py --compare-only
```

重采样从完整事件流构建3秒和20,000股盘口，不是成交快照简单last。量条在整笔成交达到/超过阈值时封闭，不拆大单、不跨午休，尾段单独审计。

### 3. 月度与图表

```powershell
python scripts/run_pipeline.py --config configs/monthly_tick.yaml
python scripts/run_pipeline.py --config configs/monthly_time_3s.yaml
python scripts/run_pipeline.py --config configs/monthly_volume_20000.yaml
python scripts/build_paper_data.py
python scripts/run_pipeline.py --config configs/monthly_time_100ms.yaml
python scripts/build_hourly_panel.py
python scripts/build_paper_figures.py --phase all
python scripts/audit_paper_outputs.py
```

前述重建和降频输入齐备后，也可运行 `python scripts/run_paper_reproduction.py` 分阶段续跑；匹配的已完成实验会保留，不匹配时停止检查，而非静默覆盖。

**历史实验约束**：论文编排/审计针对10股、22日、220个配对和31,284,000个100 ms网格，保留相关核验。运行不同样本时，通用重建/单clock估计可用，但应另设配置与输出，并有意识调整论文编排的样本验收；不要为通过审计伪造样本数。配置采用JSON语法（YAML 1.2子集），不是任意YAML。

## 研究口径

| Clock | 研究角色 | 交易变量 |
|---|---|---|
| tick | 正文主基准 | 单笔方向±1 |
| time_3s | 并列稳健性 | 区间净成交股数 |
| volume_20000 | 并列稳健性 | 量条净成交股数 |
| time_100ms | 论文附录 | 区间净成交股数 |

`config.yaml` 操作默认仍为20k，不表示替代逐笔主基准。不同clock的五阶不代表相同日历期限。H2检验五个逐阶相等限制，不是仅比较累计和；H3拒绝不自动证明反转或过度反应。没有仓位、执行、成本和PnL系统，不构成盈利策略验证。

## 代码阅读顺序

`extract_backtest_lob.py` → `data_processing.py` → `variables.py` → `chunking.py` → `design_matrix.py` → `streaming_estimation.py` → `hypothesis_tests.py` → `paper_tables.py` → `event_sampling.py` / `paper_data.py` → `hourly_estimation.py` → `plot_data.py` / `plotting.py`。

源码中的历史输入/输出路径只是运行契约，不表示对应文件已公开。原始本地项目及数据不因公开发布而被删除。
