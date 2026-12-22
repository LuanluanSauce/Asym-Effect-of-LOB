"""Build an offline teaching page from source excerpts and aggregate outputs only."""
from pathlib import Path
import ast
import base64
import csv
import hashlib
import html
import json
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / 'lob-reproduction'

def source(path, name):
    file = ROOT / path
    raw = file.read_text(encoding='utf-8-sig')
    tree = ast.parse(raw)
    parts = name.split('.')
    body = tree.body
    node = None
    for part in parts:
        node = next(n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == part)
        body = node.body
    return dict(path='lob-reproduction/' + path, name=name, start=node.lineno, end=node.end_lineno,
                code='\n'.join(raw.splitlines()[node.lineno-1:node.end_lineno]), sha256=hashlib.sha256(file.read_bytes()).hexdigest())

def step(title, analogy, input_, process, output, path, names):
    return dict(title=title, analogy=analogy, input=input_, process=process, output=output,
                sources=[source(path, n) for n in names.split('|')])

routes = [dict(id='rebuild', title='① 从原始记录还原盘口', entry='scripts/extract_backtest_lob.py', note='这是前置准备；论文总入口不会替你重新清洗原始文件。', steps=[
    step('先配对，再排队', '像把收银小票和点菜单对齐：不能把不同日期、不同股票的两张表硬凑在一起。', 'Order 挂单表 + Trade 成交表', 'discover_pairs 按股票和日期配对；load_merged_events 按时间、业务序号和事件类型稳定排序。交集模式记录缺配文件，不悄悄丢掉审计记录。', '同一股票、同一天的有序事件流', 'scripts/extract_backtest_lob.py', 'discover_pairs|load_merged_events'),
    step('认准一笔订单，再增减数量', '订单号像房间号，通道号像楼号；“楼号＋房间号”才能避免认错人。通道是行情消息的逻辑分流标识，不是买卖方向。', '新增 / 撤单 / 成交事件', '用 (ChannelNo, OrigOrderNo) 做订单字典的键。新增增加该价位数量；撤单或成交只扣已有剩余量，订单耗尽才移除。它是记录回放，不是另造一套交易所撮合规则。', '仍在队列里的订单 + 每个价格的合计挂单量', 'scripts/extract_backtest_lob.py', '_apply_order_event|_apply_fill'),
    step('拍下买卖各 20 档', '把长队按愿意出的价格分组，拍一张“此刻还有多少人在等”的照片。', '更新后的买卖价位字典', '买价由高到低、卖价由低到高，各取 20 个有挂单的价位。集合竞价事件可参与状态维护，但只输出连续竞价区间内的成交后快照；午休和收盘集合竞价不进研究样本。', '按股票、日期写入的 Parquet 快照；Parquet 是按列压缩存储的表格文件', 'scripts/extract_backtest_lob.py', '_book_levels|rebuild_symbol'),
    step('检查照片有没有不可能的地方', '卖家最低要价若不高于买家最高出价，排队现场就需要复查；但“不交叉”不代表一定凑齐 20 档。', '每个文件块的盘口快照', '检查价格排序、深度缺失、买卖交叉等。600010 的部分远端档位确实不存在，不能填零假装存在；后续用无效标记跳过相关估计。', '质量报告；保留可追溯的异常原因', 'scripts/validate_lob_parquet.py', 'validate_row_group')]),
dict(id='monthly', title='② 从盘口到月度 Table 2–5', entry='scripts/run_pipeline.py --config configs/monthly_tick.yaml', note='每只股票合并整月信息估计，不是先每天回归再平均。VAR 的 5 阶和 HAC 的带宽 5 是两个不同参数。', steps=[
    step('一次只拿一只股票的一天', '不用把整座图书馆搬上桌：每次借一本，算好后归档。', '配置文件 + 整月快照路径', 'run_chunked_pipeline 调用 iter_symbol_days 按 (symbol, date) 读取；第一遍生成紧凑变量块和清单，避免一次读入全月 80 多列盘口。', '逐股票逐日的数据块和变量文件清单', 'src/chunking.py', 'iter_symbol_days|save_feature_chunk'),
    step('把盘口照片压缩成研究变量', '用少量指标给长队画像：中间价是否移动，近处和远处各有多厚。', '单日盘口；交易方向；上午/下午会话', 'compute_variables 算中间价对数收益率、四个斜率及其对数、凸性，还有同向连续笔数与持续时间。保留全部逐笔交易，不额外按持续时间删样本。斜率分母：近端是第 2–5 档数量之和，远端是第 6–20 档数量之和。', 'r、x、四个对数斜率及质量标记', 'src/variables.py', '_slope|compute_variables'),
    step('让“过去五步”排成一张表', '每一行是一道题：给你之前五张照片，解释现在发生了什么。', '变量块 + 会话边界 + 无效行标记', 'system_blocks 构造六个变量的 1–5 阶滞后。无效行先保留再移位；不能删掉坏行后把不相邻的时刻拼成连续历史。上午、下午、跨日分别重置。收益率及斜率方程还包含当前交易方向；方向方程不加自身当前值。', '解释变量矩阵 X 与目标向量 y', 'src/streaming_estimation.py', 'system_blocks|_continuous_run_ids'),
    step('第一遍：只保存够求系数的信息', '算全班平均数不必一直留着每份试卷；这里保留的是可用于回归的矩阵摘要。', '每一块 X 和 y', 'StreamingOLS.update_ols 用增量 QR 分解（将大矩阵压成较小的正交分解摘要）累计信息；solve 缩放列后求系数并检查秩。不是把每天系数简单平均，也不靠加惩罚偷偷救奇异矩阵。', '每只股票每个方程的一组月度回归系数', 'src/streaming_estimation.py', 'StreamingOLS.update_ols|StreamingOLS.solve'),
    step('第二遍：给系数配上可信程度', '同一天相邻记录会一起抖，不能把每条记录都当完全独立的投票。', '已求系数 + 重新读入的紧凑变量块', 'update_hac 计算残差和相关性修正。HAC 全称 Heteroskedasticity and Autocorrelation Consistent，意为允许误差大小不同、相邻误差相关的协方差估计；使用 Newey–West 方法，带宽 5，遇到会话或有效记录缺口断开。', '系数协方差、标准误和模型诊断', 'src/streaming_estimation.py', 'StreamingOLS.update_hac|StreamingOLS.results'),
    step('把回归翻译成论文的三道问题', '先问第一下是否不同，再问整段节奏是否不同，最后问后续是否抵消第一下。', '系数及其完整协方差', 'effect_table 提取首阶系数与 1–5 阶系数和；test_hypotheses 做 Wald 联合检验（比较一组系数限制是否与数据相容）。H2 是五个逐阶差异的联合限制，不是只比较两个累计和。', 'Table 2 效应；Table 3 H1；Table 4 H2；Table 5 H3', 'src/hypothesis_tests.py', 'effect_table|test_hypotheses'),
    step('保存表格与运行证据', '除了交答案，也留下用了哪本书、哪一页和哪套规则。', '所有股票的效应、检验、诊断', '总流水线完成两遍估计、汇总统计并调用 export_paper_tables；记录配置、清单和运行摘要，方便复核。', 'outputs 下的表格、系数、协方差、质量报告', 'src/streaming_pipeline.py', 'run_chunked_pipeline')]),
dict(id='sampling', title='③ 换观察时钟，再复现论文图', entry='scripts/run_paper_reproduction.py', note='前置：已经完成原始清洗，以及 3 秒 / 2 万股重采样。总入口会保护完成且配置一致的实验，不会自动覆盖不一致结果。', steps=[
    step('用同一事件流换两只时钟', '逐笔像每次有人结账就拍照；时间采样像定时拍照；等量采样像每卖够一筐就拍照。', '包括挂单、撤单和成交的完整有序事件流', 'replay_bars 做 3 秒时间条和 20,000 股成交量条。x 是区间内带方向成交股数之和，不是最后一笔方向。量条在一整笔成交达到或超过阈值时结束，不拆大单；超过部分仍留在该条，尾部不足条丢弃并审计。', '两种口径的最新盘口 + 区间交易流量', 'src/event_sampling.py', 'replay_bars'),
    step('另建 100 毫秒和精确事件时点', '回放同一段录像，用不同快门拍：定时照、成交前照、成交后照，不混用。', '原始事件流 + 查询时刻序列', 'query_event_states 取截至查询时刻的盘口，包含同一毫秒全部并列事件；build_event_day 生成 100 ms（毫秒）变量、成交前 1 ms / 后 1 ms 查询及绘图所需摘要。100 ms 用于论文附录，不替代正文逐笔基准。', '紧凑 100 ms 变量块及图表中间表', 'src/paper_data.py', 'query_event_states|build_event_day'),
    step('月度表与小时图分开算', '整月成绩单回答总体问题；分时段成绩单回答开盘和尾盘是否不同。', '四种采样的变量块', 'estimate_hourly_day 在每个小时窗口内重新构造收益率和滞后，并区分公式 (4) 与含当前方向的公式 (5)。至少 100 个有效回归观测且矩阵满秩；不合格的小时不填零。', '逐股票、日期、时段的系数和凸性', 'src/hourly_estimation.py', 'estimate_hourly_day|build_hourly_panel'),
    step('让每幅图有可追溯的数据和说明', '图不只要好看：还要知道横轴分组、阴影和取样时点到底是什么。', '事件摘要、小时系数、月度结果', '绘图数据层形成描述统计和事件分组；PaperPlotter 画论文对应图并保存清单。图 3 阴影是四分位区间，图 8 则是按日期重抽样的置信区间，二者不能混称。', 'Figure 1–8、附录 Figure A1、对应 CSV 与图注清单', 'src/plot_data.py', 'build_descriptive_data|build_event_plot_data'),
    step('用总入口串联并核查', '像排练总指挥：先确认已有结果，再依次补齐变量、小时估计和图表。', '各采样配置及已完成产物', 'main 依次复用/运行月度模型、构建论文数据、补全 100 ms、构建小时面板、分四阶段画图并运行审计。它不是从零自动申请数据的按钮。', '论文复现的表格、图和一致性审计', 'scripts/run_paper_reproduction.py', 'monthly|main')])]

routes.extend([
dict(id='forecast', title='④ 先做样本外预测', entry='scripts/run_day4_forecast.py', note='Day 4 只用过去数据训练；每一步的目标日期必须在训练日期之后。不是重新挑选最会赚钱的频率。', steps=[
    step('把旧题和新题分开', '先做练习题，再做老师从后面抽出的新题，不能提前偷看答案。', '已落盘变量块 + 交易日顺序', 'protocol 固定滚动训练、验证与 Holdout 日期；窗口估计只用当时之前的股票日。', '逐日可检查的训练/预测窗口', 'scripts/run_day4_forecast.py', 'protocol'),
    step('比较近处与远处是否真的帮忙', '只看队伍前面做一遍，再加远处队伍做一遍；对同一批新题比较谁错得少。', '同一股票日的共同有效预测行', 'run_stock 在共同样本上产生 M1、M2、M3 预测。M2 是近端模型，M3 再加远端；比较均方误差而非只看训练期系数。', '逐股票日预测表与样本外误差', 'scripts/run_day4_forecast.py', 'run_stock')]),
dict(id='execution', title='⑤ 锁规则、模拟交易、检查失败', entry='scripts/run_day7_backtest.py', note='Day 5 先锁规则；Day 6 建执行账户；Day 7 一次性评价 Holdout；Day 8 在同一规则上压力测试。', steps=[
    step('只用当时知道的预测', '考试时不能把答案写在草稿纸背面。', 'Day 4 预测文件 + 时间与分组标记', 'select_causal_input 只取不含未来标签的因果字段；后面的规则不能读到真正未来涨跌。', '可以交给信号模块的预测行', 'src/strategy/signals.py', 'select_causal_input'),
    step('先锁行动门槛', '说好“至少看到多大变化才动手”，以后不能看成绩再改规则。', '验证时段的预测分布与价差资料', 'lock_rules 固定预测门槛、冷却间隔和每日交易上限，Holdout 不参与调节。', '冻结交易规则文件', 'scripts/run_day5_signals.py', 'lock_rules'),
    step('下单意图还要过规则门', '想买东西不等于可以一直买；钱、仓位和当天能卖的股数都要检查。', '预测信号 + 当前持仓状态', 'decide_intent 根据模式和库存决定买、卖或不动，并记录拒绝原因。', '可执行意图或明确的阻挡原因', 'src/strategy/signals.py', 'decide_intent'),
    step('延迟后再看可用报价', '走到柜台时，刚才看见的标价可能已经换了。', '意图时间 + 毫秒盘口缓存', 'lookup_delayed_quote 在允许的未来时点查盘口，不拿之后才出现的报价提前成交。', '成交时可用的买一/卖一与一档数量', 'src/strategy/quotes.py', 'lookup_delayed_quote'),
    step('把成交记进 A 股账户', '每次买卖都要从钱包和持有的股票里记一笔，不能凭空造钱。', '可成交数量、报价、费用与账户状态', 'run_execution_day 把意图、报价、成交、费用和 T+1 账户串起来；账户检查现金与可卖股数。', '逐笔成交记录、拒单原因和期末资产', 'src/strategy/execution.py', 'run_execution_day'),
    step('同底仓对照，不挑好看的日子', '主动跑步的人要和同一起点、同样鞋子的“原地不动”对照。', '已冻结规则 + Holdout 股票日预测和盘口', 'run_all 逐股票日运行所有锁定方案；summarize_ashare 对照同本金、同底仓但不主动交易的账户。', '八日 Holdout 组合净主动超额', 'scripts/run_day7_backtest.py', 'run_all'),
    step('把交易条件调难，找出哪里坏了', '下雨、路滑、人多时再试一次，看“优势”是否只在理想条件才存在。', 'Day 7 锁定配置 + 成本/延迟/流动性情景', 'run_all 逐场景估计，failure_modes 记录零成交、集中亏损和输入覆盖缺口；不是重新搜索最优参数。', '十种情景的对照表与失败原因', 'scripts/run_day8_stress_audit.py', 'run_all|failure_modes')]),
dict(id='final', title='⑥ 最后只读总验收', entry='scripts/run_day9_synthesis.py', note='Day 9 不再估计新模型、不跑新回测；只读 Day 1–8 的 CSV/JSON、测试日志和历史冻结清单。', steps=[
    step('先确认以前每一关真通过', '老师先看前八次作业有没有缺页或被改过。', 'Day 1–8 验收文件和测试日志', 'verify_stage_chain 检查每一天 passed、测试数量和历史完整性。', '八天验收状态的可核查清单', 'scripts/run_day9_synthesis.py', 'verify_stage_chain'),
    step('把数字和来源贴在一起', '报告写了一个数字，就要能找到是哪张成绩单算出的。', '前八天已落盘的汇总 CSV/JSON', 'collect_evidence 读取和交叉核对指标，并为每个指标保存源路径与文件指纹。', '证据登记表与总指标表', 'scripts/run_day9_synthesis.py', 'collect_evidence'),
    step('确认原材料没被换掉', '做完报告后，再看看原来的试卷有没有被人偷偷替换。', '开始前的文件清单与 Day 1 原始基线', 'verify_integrity 比对冻结文件的大小与 SHA-256，同时检查原始文件基线。', '历史零改动或详细异常清单', 'scripts/run_day9_synthesis.py', 'verify_integrity')])
])

tables = ROOT / 'outputs/paper_figures/tables'
def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
rows = read_csv(tables / 'clock_summary.csv')
figures = []
notes = {
'figure01_book_snapshots': '先看一张真实盘口：横轴是累计挂单股数，纵轴是价格；连线只是形状示意，不是价格未来走势。',
'figure02_normalized_shape': '先把每张快照的价格和数量缩到可比尺度，再取平均。并不是先平均再标准化。',
'figure03_intraday_convexity': '这里的凸性是远端斜率 / 近端斜率 − 1。阴影是第 25–75 百分位，不是置信区间。',
'figure04_trade_size': '成交前 1 毫秒的盘口，对照该笔成交大小。按每只股票自己的成交量分位分组，重复值可能使部分组缺失。',
'figure05_daily_volatility': '已实现方差是日内 5 分钟对数收益率的平方和，不是标准差；每只股票仅 22 天，不能据此宣称稳定单调关系。',
'figure06_volume_spread_caption_shares': '这里的价差是买卖各 20 档深度加权均价之差，不是买一卖一价差；交易量按每笔平均股数解释原图注。',
'figure07_immediate_effects': '这些是分小时重新估计、主要采用公式 (4) 的首阶系数，不是月度 Table 2 的简单切片。',
'figure08_convexity_effects': '纵轴是远端减近端的有符号系数差；阴影采用按日期聚类重抽样的 95% 置信区间，是本项目的实现选择。很多区间跨零。',
'figureA1_signed_volume': '附录单独用 100 毫秒：带方向成交量对对数斜率的影响。累计是滞后 1–5 阶之和，不含当前项；目标不是价格收益率。'}
manifest = read_csv(ROOT / 'outputs/paper_figures/figure_manifest.csv')
for fid, explanation in notes.items():
    clock = 'time_100ms' if fid.startswith('figureA') else 'tick'
    match = next(r for r in manifest if r['figure'] == fid and r['clock'] == clock)
    img = ROOT / match['png'].replace('\\', '/')
    figures.append(dict(id=fid, clock=clock, caption=match['caption_zh'], explanation=explanation,
                        provenance='lob-reproduction/' + match['png'].replace('\\', '/'),
                        timing=match.get('timing',''), units=match.get('units',''),
                        image='data:image/png;base64,' + base64.b64encode(img.read_bytes()).decode()))
day9_dir = ROOT / 'outputs/day9_final'
registry = json.loads((day9_dir / 'master_evidence_registry.json').read_text(encoding='utf-8'))
acceptance = json.loads((day9_dir / 'day9_acceptance.json').read_text(encoding='utf-8'))
if not acceptance['passed'] or not all(stage['passed'] for stage in registry['stages']):
    raise RuntimeError('Day 9 evidence is not accepted')
metrics = {key: entry['value'] for key, entry in registry['metrics'].items()}
strategy_figure_info = [
    ('outputs/day9_final/figures/fig_summary_research_arc.png', '总览：发现差异 ≠ 预测增益 ≠ 成本后收益', '左图的统计拒绝率与预测改善率分母不同；右图显示现实买卖条件怎样吃掉理论收益。'),
    ('outputs/day7_backtest/figures/fig1_holdout_ashare_active_excess.png', 'Day 7：A 股账户的主动超额', '与同本金、同底仓的不交易基准相比；负数表示主动买卖反而落后。'),
    ('outputs/day7_backtest/figures/fig2_holdout_paper_friction_erosion.png', 'Day 7：论文式账户与可成交价格', '中间价不是实际可买卖的价格；论文双向一股账户也不是 A 股 T+1 实盘收益。'),
    ('outputs/day7_backtest/figures/fig3_holdout_cumulative_excess_curve.png', 'Day 7：八日累计路径', '只是已观察月份内部的 Holdout；不能包装为新月份盲测。'),
    ('outputs/day8_stress_audit/figures/fig1_stress_friction_ladder.png', 'Day 8：交易摩擦阶梯', '费用、延迟和滑点会改变实际成交路径；场景差不是同一笔交易的纯成本分解。'),
    ('outputs/day8_stress_audit/figures/fig2_stock_and_session_attribution.png', 'Day 8：亏损集中在哪里', '有些股票根本没有成交；不能把少数股票的亏损说成十只股票都在持续亏损。'),
]
strategy_figures = []
for relative, title, note in strategy_figure_info:
    file = ROOT / relative
    strategy_figures.append(dict(title=title, note=note, provenance='lob-reproduction/' + relative,
                                 image='data:image/png;base64,' + base64.b64encode(file.read_bytes()).decode()))
data = dict(clocks=rows, figures=figures, strategyFigures=strategy_figures,
            day9=dict(metrics=metrics, acceptance=acceptance),
            effects=read_csv(tables / 'comparison_table2_effects.csv'), snapshot='Day 9 final evidence')
serialized = json.dumps(data, ensure_ascii=False).replace('</', '<\\/')
template = (HERE / 'template.html').read_text(encoding='utf-8')
journey = (HERE / 'journey.html').read_text(encoding='utf-8')
notes = (HERE / 'stage_notes.html').read_text(encoding='utf-8')
visuals = (HERE / 'visual_examples.html').read_text(encoding='utf-8')
for number in range(1, 6):
    match = re.search(rf'<template data-stage="{number}">(.*?)</template>', notes, re.S)
    if not match:
        raise ValueError(f'Missing stage {number} method notes')
    marker = f'<!--STAGE_{number}_NOTES-->'
    assert journey.count(marker) == 1
    journey = journey.replace(marker, match.group(1).strip(), 1)
    picture = re.search(rf'<template data-stage="{number}">(.*?)</template>', visuals, re.S)
    if not picture:
        raise ValueError(f'Missing stage {number} visual example')
    visual_marker = f'<!--STAGE_{number}_VISUALS-->'
    assert journey.count(visual_marker) == 1
    journey = journey.replace(visual_marker, picture.group(1).strip(), 1)

def source_detail(match):
    entry = source(match.group(1), match.group(2))
    lines = ''.join(
        f'<div class="code-line"><span class="line-no">{entry["start"]+offset}</span>'
        f'<code>{html.escape(line) or " "}</code></div>'
        for offset, line in enumerate(entry['code'].splitlines())
    )
    label = html.escape(entry['name'])
    path = html.escape(entry['path'])
    return (f'<details class="code-detail"><summary>展开真实源码 · {label} · {path} : '
            f'{entry["start"]}–{entry["end"]}</summary><div class="code-wrap" tabindex="0">{lines}</div>'
            f'<div class="source-meta">构建时源码 SHA-256：{entry["sha256"]}</div></details>')

journey, source_count = re.subn(r'<!--SOURCE:([^|]+)\|([^>]+)-->', source_detail, journey)
assert source_count >= 12
start = template.index('<section id="chain"')
end = template.index('<section id="results"', start)
template = template[:start] + journey + '\n' + template[end:]
template = template.replace('<a href="#chain">04 真实调用链</a>', '<a href="#journey">04 五站路线与方法</a>', 1)
template = template.replace('建议阅读顺序：先在本页学完“00 从零开始”，再依次点开调用链 ① 到 ⑥。若要深入代码，从 run_pipeline.py 和 variables.py 开始，最后再读 strategy/ 与 Day 9 汇总脚本。', '建议阅读顺序：先学“00 从零开始”，再按五站路线读每个脚本；遇到 OLS、HAC、Wald 或回测指标，就在对应步骤下展开方法与真实源码。', 1)
js_start = template.index('let routeIndex=0;')
js_end = template.index("let metric='zero';", js_start)
template = template[:js_start] + template[js_end:]
template = template.replace('</head>', '<style>.journey-stage{border:1px solid var(--line);border-radius:15px;margin:20px 0;overflow:hidden;background:#fff}.journey-stage>summary{cursor:pointer;padding:18px 22px;background:#edf7f5;font-size:20px;font-weight:750}.journey-stage[open]>summary{border-bottom:1px solid var(--line)}.journey-body{padding:18px 22px}.journey-script{margin:16px 0;padding:18px 20px;border-left:4px solid var(--teal);background:#f6f9fb;border-radius:0 10px 10px 0}.journey-script h4{margin:0 0 7px}.journey-script p{margin:6px 0}.journey-script code{overflow-wrap:anywhere}.journey-key{display:inline-block;font-size:13px;color:#8b1e2d;font-weight:800;margin-right:8px}.journey-flow{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:18px 0}.journey-flow span{padding:8px 11px;border-radius:8px;background:#edf2f7}.journey-flow b{color:#8b1e2d}.journey-output{margin-top:13px;padding:12px 15px;background:#e9f5f1;border-radius:9px}@media(max-width:740px){.journey-body{padding:14px}.journey-stage>summary{padding:15px}}</style></head>', 1)
template = template.replace('</head>', '<style>.method-note{margin:16px 0;border:1px solid var(--line);border-radius:12px;overflow:hidden}.method-note>summary{padding:15px 18px;background:#f0f5fb;cursor:pointer;font-weight:700}.method-note[open]>summary{border-bottom:1px solid var(--line)}.method-body{padding:18px 20px}.method-body p{max-width:900px}.method-boundary{padding:15px 18px;background:#fff3ec;border-left:4px solid var(--orange);border-radius:0 9px 9px 0}.math-wrap{margin:18px 0;padding:16px;overflow-x:auto;background:#f4f7fb;border-left:4px solid var(--blue);border-radius:0 8px 8px 0}.math-wrap math{font-size:1.2rem;min-width:max-content}.lecture-table{width:100%;border-collapse:collapse;font-size:15px}.lecture-table th,.lecture-table td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}.lecture-table th{background:#edf4f8}.lecture-table td:first-child{white-space:nowrap;font-weight:700}.example-panel{margin:24px 0;padding:20px;border:1px solid #bdd4df;border-radius:14px;background:#f8fcff}.example-panel.toy{background:#fffdf7;border-color:#e7d9aa}.example-badge{display:inline-block;background:#dcebf6;color:#164163;padding:3px 9px;border-radius:6px;font-size:13px;font-weight:800;margin-bottom:9px}.toy .example-badge{background:#fff0c8;color:#6d4b00}.example-two{display:grid;grid-template-columns:1fr 1fr;gap:17px;margin:15px 0}.example-two>div{min-width:0}.mini-table{border-collapse:collapse;min-width:600px;width:100%;font-size:14px;background:white}.mini-table th,.mini-table td{padding:8px 10px;border:1px solid #d9e4ea;text-align:left;white-space:nowrap}.mini-table th{background:#e9f1f6}.mini-table .gap-row td,.gap-row{background:#fff0e7}.mini-table .focus-row td,.focus-row{background:#e4f6eb;font-weight:700}.example-arrow,.example-flow{display:flex;flex-wrap:wrap;align-items:center;gap:10px;background:#eef5f9;padding:12px 15px;border-radius:8px;margin:16px 0}.example-arrow span,.example-flow b{color:#8b1e2d;font-size:20px}.example-flow span{padding:6px 9px;border:1px solid #d3e2e8;border-radius:6px;background:white}.example-warning{color:#702e2f;background:#fff0ed;padding:12px 15px;border-radius:8px}@media(max-width:1000px){.example-two{grid-template-columns:1fr}}@media(max-width:740px){.method-body{padding:14px}.math-wrap math{font-size:1rem}.lecture-table{font-size:13px}.example-panel{padding:14px}.mini-table{font-size:12px}}</style></head>', 1)
template = template.replace('</head>', '<style>.example-two{grid-template-columns:1fr}</style></head>', 1)
# Keep chart distances proportional to quantities on one fixed horizontal scale.
template = template.replace('x0=55,x1=95,x2=95+150*f/4', 'x0=55,x1=82,x2=82+101.25*f')
template = template.replace('x="${x2+10}" y="${y2}"', 'x="${Math.min(x2+10,430)}" y="${y2}"')
template = template.replace('<div class="tree">', '<details class="small" style="margin-bottom:18px"><summary>文件格式与英文标识，先认识一下</summary><p>YAML = YAML Ain’t Markup Language，是配置文件格式；JSON = JavaScript Object Notation，是用键值对组织数据的文本格式。CSV = Comma-Separated Values，即逗号分隔表格。PNG = Portable Network Graphics，即便携式网络图形；PDF = Portable Document Format，即便携式文档格式。HTML = HyperText Markup Language，即超文本标记语言，定义网页结构。Python 是编程语言名称，不是缩写；src 表示 source（源码），scripts 表示可运行脚本。SHA-256 = Secure Hash Algorithm 256-bit，即 256 位安全散列算法，用于核对文件版本。</p></details><div class="tree">', 1)
page = template.replace('/*__PROJECT_DATA__*/null', serialized)
assert '/*__PROJECT_DATA__*/' not in page
(HERE / 'dist/index.html').write_text(page, encoding='utf-8')
print(json.dumps({'bytes':len(page.encode()), 'visual_examples':journey.count('class="example-panel'),
                  'real_raw_rows_embedded':0, 'integrated_method_notes':journey.count('class="method-note"'),
                  'inline_source_excerpts':source_count,
                  'figures':len(figures)}, ensure_ascii=False))
