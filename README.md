# 等待与冒险：时间偏好与风险偏好

本课程项目用同一批参与者的两组选择，估计他们对等待和风险的偏好。主分析使用 1,049 人的 126,091 道合格题。正则化模型的全样本 Spearman ρ 为 −0.258（95% 参与者 bootstrap 区间 [−0.317, −0.195]）。在本任务中，越不愿等待的参与者平均越偏向确定奖励。四种预设的时间金额效用曲线给出的关联方向和大小相近。

## 从哪里看起

- [课程报告](report.md) 汇总研究问题、模型、主要结果和解释边界。
- [研究设计](plans/2026-12-03-time-risk-design.md) 解释任务、建模顺序以及待实施的 DDM 扩展。
- [原始数据来源](guo_2025_time_and_risk/data_sources.json)、[论文 PDF](guo_2025_time_and_risk/guo_2025_time_and_risk_paper.pdf) 和 [筛选摘要](guo_2025_time_and_risk/filtering_summary.json) 可供核查数据出处及样本口径。

| 分析 | 结果入口 | 重点产物（在各自输出目录内） |
|---|---|---|
| 第一轮，逐人无惩罚拟合 | [第一轮结果解读](outputs/full-sample-20261204/结果解读.md) | `manifest.json`、`heldout_scores.csv`、`split_half_reliability.csv` |
| 第二轮，正则化主分析 | [第二轮验证报告](outputs/regularization-20261205/验证报告.md) | `config.json`、`split.csv`、`outer_comparison.csv`、`full_association.csv` |
| 金额效用敏感性 | [敏感性分析报告](outputs/amount-utility-20261205/敏感性分析报告.md) | `config.json`、`comparison.csv`、`full_time_parameters.csv` |
| 选择与反应时联合建模（DDM） | [DDM 扩展报告](outputs/ddm-20261207/DDM扩展报告.md) | `config.json`、`association.csv`、`outer_comparison.csv`、`recovery_summary.csv` |

第一轮检验参数排名与预测表现。第二轮在一套新的共同留出题上比较原模型、正则化模型和固定选择率基线。敏感性分析沿用第二轮的划分，固定风险模型，只改变时间金额效用。两轮留出题和训练比例不同，预测改善幅度以第二轮同表对照为准。DDM 扩展只保留单次点击试次（870 人），在同一留出划分上并排比较"只拟合选择"与"联合拟合选择+反应时"：两种模型的时间折扣与风险厌恶负相关方向一致、大小接近（v2 ρ=−0.281，DDM ρ=−0.258，Δρ=+0.024，95% 区间 [−0.009, +0.056]）。

## 如何复跑

以下命令在 **`project` 目录内**执行。使用 Python 3.11，建议在独立虚拟环境内安装依赖。保存的运行配置中记录了实际使用的依赖版本。已随项目提供原始数据、题目指南和筛选后的副本，正常复跑从这些本地文件读取。

```powershell
python -m pip install -r requirements.txt
python -B -m unittest discover -s . -v
python -B analysis.py audit
```

数据核对会重算筛选并逐行校验已有筛选副本。时间任务用 `200 - CSV.delay` 得到等待天数，风险任务保留原始概率，`choice=2` 表示选可变选项。时间映射来自公开数据、题目指南和论文图表的交叉核对，作者的 CSV 预处理脚本未取得。公开文件与论文的样本口径差异见第一轮的 [数据核对记录](outputs/full-sample-20261204/data_audit.json)。

归档运行按 Windows CRLF 换行计算 `analysis.py` 和 `guo_2025_time_and_risk/raw_combined_choices.csv` 的 SHA-256。从 Git 重新检出时可用 `core.autocrlf=true` 保持这一口径。如果收到的是 LF 文件且遇到哈希校验失败，先在复跑副本中将这两个文件的换行恢复为 CRLF，再重试。随交付工作目录打包时应保留文件的原始字节。

### 第一轮：从数据重跑拟合与验证

```powershell
python -B analysis.py all --limit 12 --recovery-n 12 --recovery-repeats 1 --bootstrap 100 --split-repeats 1
python -B analysis.py all --split-repeats 5 --output outputs/rerun-full-sample
```

第一条是 12 人的流程检查，第二条重跑全样本模拟恢复、留出预测、分半和关联。两条命令各自产生新的运行目录。指定的 `--output` 必须是新目录或空目录。想单独运行某一步时，可用 `analysis.py --help` 查看 `audit`、`fit`、`recovery` 和 `all` 的选项。

### 第二轮和敏感性分析：核验归档或复跑

```powershell
python -B outputs/regularization-20261205/verify_outputs.py

New-Item -ItemType Directory outputs/rerun-regularization
Copy-Item outputs/regularization-20261205/validate.py outputs/rerun-regularization/
python -B outputs/rerun-regularization/validate.py

New-Item -ItemType Directory outputs/rerun-amount-utility
Copy-Item outputs/amount-utility-20261205/sensitivity.py outputs/rerun-amount-utility/
python -B outputs/rerun-amount-utility/sensitivity.py
```

第一条核验随项目提供的第二轮划分、调参结果、留出分数、关联和模拟恢复。其余命令把脚本复制到 `outputs` 下同级的新目录再运行。第二轮脚本读取归档的 `full-sample-20261204`，金额敏感性脚本读取归档的 `regularization-20261205`，所以可以分别复跑。若复跑目录已存在，请换一个新名称。第一轮源码哈希用于第二轮的版本校验，建议按交付版保留 `analysis.py` 和原归档目录。

### DDM 扩展：复跑与自检

```powershell
cd outputs/ddm-20261207
python -B -m unittest test_ddm -v
python -B ddm.py all
python -B make_figures.py
python -B sensitivity_strength.py
```

DDM 脚本读取归档的 `regularization-20261205`（划分与训练侧先验）和本地筛选数据；全量约十几分钟。小样本流程检查用 `python -B ddm.py all --limit 30 --output _smoke`。数值自检覆盖首次触边密度的归一化、选择概率恒等式和模拟选择率。

## 交付范围

`analysis.py` 是首轮入口，`test_analysis.py` 用于核查数据和数值计算。两轮验证及敏感性分析的脚本和结果按上表分目录归档。数据目录提供完成这些分析所需的输入。作者 Stan 实现是 DDM 计划的参考，可从 [OSF 的 gs_hyp.stan](https://osf.io/7us8y) 获取。
