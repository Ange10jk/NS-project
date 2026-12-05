# 时间偏好与风险偏好项目

初版用同一批人的时间选择与风险选择，估计两个偏好指标，并检验它们的关联。先核对数据，再检查模拟参数恢复与留出预测，最后查看探索性关联；只有测量检查充分后，才能形成课程报告中的实质结论。实现集中在一个主分析脚本，沿用既有数据和筛选脚本，不引入包目录或多层配置。指数折扣、反应时筛选敏感性和分半可靠性已提供运行选项；DDM 等扩展保留具体接入要求，尚未实现。

**2026-12-04 已按用户确认的交叉核对证据采用：等待天数 = 200 − CSV.delay，仅用于时间任务。** 风险任务继续使用原始 prob，choice=2 仍表示可变选项。此映射是根据公开数据、题目指南及论文图 2 交叉核对得出的推断，并非已找回作者的预处理脚本。已解除原有编码保护限制；结果仍须通过恢复、预测与可靠性检查。

## 文件结构

```text
project/
  analysis.py                 主入口：核对、模型、验证、关联和出图
  test_analysis.py            数值与数据检查
  requirements.txt           分析依赖
  README.md                   使用方法和扩展边界
  plans/2026-12-03-time-risk-design.md  研究设计
  guo_2025_time_and_risk/     既有论文、数据、来源记录
    filter_choice_data.py    既有筛选入口，保持原有用途
  outputs/                   每次运行独立目录，不覆盖旧结果
```

项目内 Python 文件共三个，主分析本身只有一个模块。根目录 `docs/` 当前为空；以 `project/plans/2026-12-03-time-risk-design.md` 为设计依据。其他论文、Amasino 数据和课程作业保持原位。

## 运行

在课程根目录执行。现有 `.venv-psychopy` 环境已包含所需分析依赖；也可以在自己的环境中执行 `python -m pip install -r project/requirements.txt`。下面的输出目录必须不存在或为空，重跑时更换名称，或不传 `--output` 自动生成新目录。

```powershell
# 复核原始数据与已有筛选副本
.\.venv-psychopy\Scripts\python.exe project\analysis.py audit

# 用 12 人跑通全流程，验证程序连接，不用于研究结论
.\.venv-psychopy\Scripts\python.exe project\analysis.py all --diagnostic-only --limit 12 --recovery-n 12 --recovery-repeats 1 --bootstrap 100 --split-repeats 1

# 参数恢复：每个相关场景模拟 60 人，重复 3 次；后续可扩大重复数
.\.venv-psychopy\Scripts\python.exe project\analysis.py recovery --output project\outputs\recovery-main

# 全样本拟合、留出预测、探索性关联及五次分半
.\.venv-psychopy\Scripts\python.exe project\analysis.py fit --split-repeats 5 --output project\outputs\fit-main

# 验证代码
.\.venv-psychopy\Scripts\python.exe -m unittest discover -s project -v
```

`fit` 独立运行不会自动执行恢复检验；`all` 按恢复、拟合的顺序执行。`--diagnostic-only` 仅保留作诊断运行标签，不再是拟合的必要条件。模拟恢复可以独立运行，它验证程序能否恢复自定义模型参数，不能证明原始字段语义正确。程序完成只表示运算结束，不表示模型已通过科学验证。默认随机种子固定，所有运行记录参数、输入与代码哈希、依赖版本和完成状态。

## 数据如何进入模型

主分析从 `raw_combined_choices.csv` 重算筛选，同时逐行比较已有 `filtered_exact_choices.csv`，不改动原始数据或既有筛选产物。身份使用 `source_block + sub_num`，保留每条记录的原始 CSV 行号。两份指南的题目属性必须相同，否则中止并要求先解决版本映射。

| 字段 | 含义及处理 |
|---|---|
| `task` | `itc_risk=1` 为时间，`0` 为风险 |
| `y` | `choice=2` 编为 1，表示选择可变选项；`choice=1` 为固定 5 欧元 |
| `amount_a / amount_b` | 固定 5 欧元 / 原始 `reward` |
| `delay_a / delay_b` | A 为 0 天；时间题 B 为 `200 - delay` 天；风险题 B 设 0 |
| `prob_a / prob_b` | A 为确定；风险题 B 用原始 `prob`；时间题 B 设 1 |
| `loss_b` | 风险未中奖收益按 0 欧元建模；CSV 没有单独的失败收益列 |
| `rt` | 秒，用于主筛选；目前不进入选择似然 |
| `source_block` | 合并文件的来源区块，不直接等同于实验版本 |

原始 CSV 同时保存 `prob` 和 `delay`，不能把时间题的 `prob` 当成真实获奖概率，也不能把风险题的 `delay` 当成等待时间。规范化字段之外的原始字段仍保留，方便核查。

已核查公开 [Stan 模型](https://osf.io/7us8y)：其注释确认 `choice=2` 为可变选项、`itc_risk=1` 为时间任务，模型也将传入的 delay 放入双曲折扣。但该文件未提供 CSV 进入 Stan 前的转换过程；两份指南只确认 `raw delay = Probability × maxD`，结合用户提供的论文图 2 与数据交叉核对，项目采用补数映射，并保留其推断性质。`condition_choice_rates.csv` 保留分来源、分金额的按实际等待天数转换后的选择趋势，供复核。

主口径：全部 14 道检查题中错误不少于 2 次，排除该参与者；保留明确条件的普通试次；反应时保留闭区间 `[0.3, 10]` 秒。现有原始数据重算得到 1,049 人、126,091 条选择。公开记录人数、检查题排除人数与论文不同，详情自动写入 `data_audit.json`，不能称为论文样本的精确复现。

## 模型和拟合

| 部分 | 初版实现 | 来源与解释 |
|---|---|---|
| 时间价值 | `V_B=(A/5)/(1+kD)`，`V_A=1` | 双曲折扣，线性金额效用；`k` 单位为每天 |
| 风险价值 | `V_B=p*(A/5)^alpha`，`V_A=1` | 幂效用期望效用；客观概率，失败收益 0 |
| 选择概率 | `P(B)=sigmoid(beta*(V_B-V_A))` | 本项目采用的 choice-only 简化，两个任务各估计 beta |

价值函数可参照 [Guo 等论文的模型部分](https://pmc.ncbi.nlm.nih.gov/articles/PMC12627198/)；论文以 DDM 连接价值、选择与反应时。本项目的 logistic 选择规则和固定金额尺度是课程项目的实现选择，不能写成复现了原论文的完整模型。

金额共同除以 5 只是固定价值尺度：时间模型的 `k` 不因此改变，beta 的单位会改变。两任务的 beta 不直接比较。`k` 仍依赖线性金额效用，alpha 仍依赖客观概率假定；两个参数的关联不能直接解释为人格或神经机制的关联。

每人每任务拟合两个参数，在对数参数空间使用六个起点和有界最大似然。范围为 `log(k)=[-11.5,2.3]`、`alpha=[0.05,5]`、`log(beta)=[-4.6,4.6]`；这些是数值实现边界。距对数范围边缘不足 1% 标记为边界。保存所有人的失败、边界、恒定选择和近等价最优解跨度，不将这些诊断当成精确置信区间。

## 检查与产物

| 产物 | 回答的问题 |
|---|---|
| `sample_flow.csv`、`data_audit.json` | 每一步保留多少人和试次，编码是否一致 |
| `analysis_trials.csv`、`participant_counts.csv` | 本次真正进入分析的是哪些人、哪些题 |
| `behavior.png` | 不同金额下，选择随延迟或概率如何变化 |
| `recovery_parameters.csv`、`recovery_summary.csv`、`recovery.png` | 真实题目数量下，偏好与噪声参数能否被恢复 |
| `recovery_correlations.csv` | 人群零相关及正负相关能否被恢复 |
| `heldout_predictions.csv`、`heldout_scores.csv`、`calibration.png` | 模型是否优于只按训练集总体选择率预测 |
| `parameters.csv`、`fit_summary.json` | 每个人的拟合值、诊断及预测表现 |
| `associations_exploratory.csv`、`association_exploratory.png` | log(k) 与 alpha 的探索性关联和参与者 bootstrap 区间 |
| `split_half_parameters.csv`、`split_half_reliability.csv` | 开启分半后，个体偏好排名是否稳定 |
| `manifest.json` | 本次参数、版本、哈希和完成状态 |

留出集约占一半：按金额分层后打乱条件，将相同金额、时间、概率的重复题目放在同一侧，避免重复题目泄漏。完整样本参数只用于关联，留出预测只用训练参数。基线用训练集的选择比例并作平滑。对数损失越小越好，`improvement>0` 表示优于基线；失败的训练拟合保留并标记，汇总不能掩盖它们。

参数恢复覆盖 beta 为 0.5、2、8，及人群 Spearman 相关 0、-0.5、0.5。每个模拟人使用一个真实参与者的两任务题目集合。报告模拟样本实际相关与恢复相关，不能要求小模拟样本的实际相关恰好等于总体设定。模拟分布是初版检查设置，正式分析还应覆盖实际拟合参数的范围和边界。

关联按参与者 bootstrap，报告全部收敛个体、无诊断标记个体和分来源区块结果。所有被筛掉的拟合仍在 `parameters.csv`；无标记子集是敏感性分析，不能替代全体结果。Bootstrap 只反映参与者抽样不确定性，尚未传播个体参数误差。若边界多、恢复差或分半不稳定，应先改进估计，不能直接将探索性相关写成主结论。

## 可选择加入的扩展

| 扩展 | 当前状态及入口 | 加入后的检查 |
|---|---|---|
| 指数折扣 | 已可运行：`--discount exponential` | 同一数据重做恢复、预测与关联；不能只比较显著性 |
| 不按 RT 排除试次 | 已可运行：`--no-rt-filter` | 保持检查题规则，比较人和试次数及结果；输出独立目录 |
| 反复分半 | 已可运行：`--split-repeats 5` | 输出每次分半原始参数与排名相关，不把一次分半当可靠性定论 |
| 金额效用敏感性 | 待实现，改动集中在 `value_difference` 和参数边界 | 可先用固定的若干金额效用指数；若借用风险 alpha，须明确这是跨任务共享效用假设并传播不确定性 |
| 概率加权 | 待实现，扩展风险价值函数及拟合参数 | 先验证效用曲率和概率加权可被区分，再讨论关联 |
| 参数测量误差与层级模型 | 待实现，替换 `fit_model` 的估计方式 | 进行模拟重拟合或联合后验分析，检查关联衰减及部分汇聚影响 |
| 选择与 RT 的 DDM | 待实现，沿用标准化数据和价值函数 | 核对 `change_mind` 编码、首次点击与最终选择关系；在相同试次上重跑 choice-only 与 DDM，比较恢复、留出选择和 RT 分布 |

DDM 没有伪装成可运行选项，也没有简单用 RT 倒数替代漂移率。当前三个代码文件足以容纳初版及已实现选项；需要 DDM 时优先选成熟实现，在同一主入口接入，不为扩展预先建立空模块。

下一步运行足量恢复与全样本拟合，检查边界比例和留出损失，决定是否需要部分汇聚或缩小研究结论。

## 初版验证记录

2026-12-03 完成 7 项自动检查：真实筛选复核、任务字段隔离、价值计算、梯度与极端值稳定性、充足模拟试次下的参数恢复、重复条件不跨训练与留出集、未核实时间编码时阻止正式拟合。恒定选择的诊断标记也在检查中覆盖。

| 本地运行 | 检查结果 | 使用限制 |
|---|---|---|
| `outputs/framework-smoke/` | 12 人、1,399 条真实选择；两任务拟合、三种相关场景模拟、留出预测、一次分半、bootstrap 和出图完成 | 只验证程序流程；24 组真实拟合中 9 组偏好参数触边，不能解释跨任务关联 |
| `outputs/framework-extensions-smoke/` | 6 人，指数折扣与不按 RT 排除同时运行完成 | 扩展选项的软件检查，不是稳健性结论 |
| `outputs/framework-guard-check/` | 未指定诊断模式时按预期停止，并保留数据核对和失败原因 | `manifest` 的 `failed` 是此项保护检查的预期结果 |

以上为映射修复前的历史运行，代码哈希不再代表当前版本；旧时间参数与关联输出不得作为修复后的结果。尚未执行全样本正式估计；风险模型在这 12 人中的留出表现也没有优于固定选择率基线，须在后续验证中检查，不能仅凭优化收敛认定模型合适。


2026-12-04 映射回归检查覆盖时间题 `6.D.1`（10 → 190 天）和 `7.D.3`（190 → 10 天），以及风险概率、选择编码和筛选总量不变。新结果保存到独立的 `outputs/mapping-fixed-smoke/`，不覆盖历史输出。
