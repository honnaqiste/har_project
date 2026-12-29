# 原始证据与结果字典

所有结果文件位于 [results](results/)。数值真值在 CSV 或 NPZ 中保留，报告中的百分比和差值分别四舍五入，可能相差 0.01 个百分点。标签依次为 1 步行、2 上楼、3 下楼、4 静坐、5 站立、6 躺卧。输入数组采用 0 起始列号，特征表和报告列号从 1 开始。

## 如何定位

| 字段 | 含义 |
|---|---|
| track | raw3 为 UCI 341 稳定六类的 150 点重提路线，uci 为 UCI 240 原表路线 |
| split | cv 为 21 人外折合并，review 为 9 人历史复核 |
| fold | 1–5 为外折编号，0 为历史复核 |
| row | 对应 split 内从 1 开始的窗口行号。主键是 track、split、row |
| experiment、start0、stop0 | 仅 raw3 有。原始实验序号、零基开始位置、右端不含的结束位置。segment_start 和 segment_end 为原始标注边界 |
| subject_f1 或 person_f1 | 每人单独算六类 Macro-F1，再等权平均 |
| acc、f1 | 以当前组全部窗口合并计算准确率和 Macro-F1。无该类别预测时使用零分母返回 0 的约定 |
| low、high | 整人配对 Bootstrap 的 2.5% 和 97.5% 分位，种子 2303，抽样 10,000 次 |
| up、same、down | 数值增、平、减的人数。损失变小代表改善 |

## 按研究问题查表

| 报告章节 | 建议先打开 | 精细核查 |
|---|---|---|
| 数据口径 | audit.json、sources.json、source_match.json | annotations.csv、raw3_features.csv、uci_features.csv、env.json |
| 独立性 | fits.csv、label_audit.csv | inputs/subject_folds.csv 与 PROTOCOL.md |
| 全量识别 | models.csv、contrasts.csv | people.csv、class_metrics.csv、sensitivity.csv、sensitivity_people.csv |
| 固定子集与消融 | subsets.csv、removal.csv | overlap.csv、parameters.csv、internal_selection.csv |
| 校准 | calibration.csv、reliability.csv | cal_people.csv |
| 错误预警 | detection.csv、risk_curve.csv | detection_people.csv |
| 暂缓代价 | policies.csv、thresholds.csv | coverage_groups.csv、blind.csv、blind_windows.csv |
| 传感器压力 | stress_summary.csv、stress_contrasts.csv | perturbations.csv、stress_cases.csv、stress_people.csv、stress_classes.csv、stress_alarms.csv |
| 追加检验 | guard_cases.csv、recovery.csv、strong.csv | guard_params.csv、recovery_people.csv、recovery_windows.csv、strong_pairs.csv、strong_params.csv、net_robustness.csv |
| 上游衔接 | replication.csv、historical.csv | inputs/predictions.csv |

### 逐窗字段

`raw3_windows.csv`、`uci_windows.csv` 与同路线的 `*_layers.npz` 行顺序一致，先 cv 后 review。NPZ 文件均可用 `numpy.load(path, allow_pickle=False)` 读取。

- `h_*` 代表六分类输出。SVM、LR、LGB、RF、KNN 为五个基分类器。Hard 为过半投票，Soft 为等权平均，Weighted 为按 NLL 优化的非负权重，Stack 为逻辑回归堆叠，Chosen 为内层按逐人 F1 选子集。来自归档的旧标签只存于 inputs。
- `b_p` 的形状为窗口 × 5 × 6，成员顺序固定为 SVM、LR、LGB、RF、KNN。`b_h` 存原生硬决策。SVM 的多类判分经过 softmax，若出现并列，最大分与原生硬投票可能不同。表中单成员软子集和基分类器概念分开。
- `q_Soft`、`q_Temp`、`q_Sigmoid`、`q_Iso` 为原均值和三类校准输出。`temp_conf` 是温度校准后的最高分。`votes` 是最高硬票数。
- `s_*` 是风险分数，越大越不可信。Max 为 1 减最高分，Gap 为 1 减前二分差，Entropy 为归一化熵，Vote 为 1 减最高票占比，JS 为归一化 Jensen-Shannon 散度，SVMgap 仅看 SVM 分数的前二间隔，Learned 为学习式风险。它们都预测 Soft 是否出错。
- `k_方法_目标` 为锁定规则，1 输出，0 暂缓。ByClass 使用预测类对应的 Gap 阈值。Risk 表的 risk90 是排名诊断，policies 的 target=90 是折内设定的目标，两者的分母通常不同。capture 为原有错误中被截住的比例，missed 为放行错窗占全部窗口的比例，risk 为放行错窗占实际放行数的比例。没有错误时 capture 留空。单人没有正或负例时 AP 与 AUROC 留空。
- `*_lgb.npz` 中 q、keep、gap 是强单模单独标定的概率、决策掩码和排序风险。strong 表比较两套系统各自的风险，不能直接当作相同错例的检测任务。

### 受扰字段

- `stress_predictions.npz` 中 scenario 是 37 个场景名称，第二维与 raw3_windows 行顺序相同。soft 是五模初始均值，gap 为对应间隔风险，lr 最后一维依次为原 LR、仅旋转、仅噪声、联合增强。场景含 1 份干净信号、18 份旋转、9 份噪声、6 份失轴、3 份斜轴与噪声。321,641 条记录来自 8,693 个相关原始窗口。
- `stress_summary` 每格先在每位被试内对方向或随机种子等权平均，再对人平均。interaction = joint − noise − rotation + plain，是四种 LR 的二因素交互差。stress_contrasts 中除 interaction 外均减 plain。net_robustness 再减同一人的干净增益。噪声 level 以千分之一 g 为单位，角速度标准差数值为加速度标准差的两倍，单位 rad/s。噪声与斜轴扰动按窗口生成，不模拟连续整段的随机过程。
- `guard.npz` 的 dist 和 hybrid 为跨人姿态距离和合并风险，keep 最后一维为 Gap、Support、Hybrid。盲点统计仅限干净场景。recovery_windows 每个 lost 列为对应备用 LR 在该单轴模拟下的分类输出，clean_flag 为原始通道故障识别结果。

## 三个快速复查例子

在本目录进入 Python 后运行以下代码。

```python
import pandas as pd
from pathlib import Path
r = Path("results")
w = pd.read_csv(r / "raw3_windows.csv").query("split == 'cv'")
e = w.y != w.h_Soft
answer = w.k_Gap_90 == 1
print(len(w), e.sum(), answer.sum(), (answer & e).sum())  # 6191 291 5658 103
print(w.loc[(w.votes == 5) & e].groupby(["y", "h_Soft"]).size())
v = pd.read_csv(r / "stress_people.csv")
p = v.query("split=='cv' and kind=='rotation' and level==30")
f = p.groupby(["subject", "model"]).f1.mean().unstack()
print((f.joint - f.plain).mean(), (f.joint > f.plain).sum())  # 约 0.0636，21 人
```

## 实现导航

- `prepare.py`、`features.py`、`provenance.py` 负责数据和来源核验。连续标注从给出的 start 作为零基起点，到 end 前停止。这样避免对原标注闭区间及索引基准的不同理解导致跨界。
- `base.py` 中的 ex12 表示基模型训练排除第 1、2 折，同时为这两折评分。二级模型在外折 1 时仅取其中第 2 折的分数作为训练数据。三级排除同理，ex0 仅对固定 9 人评分。
- `layers.py`、`measures.py`、`evaluate.py` 处理折外学习与前三模块。训练与预测的基特征矩阵为 561 维，二级模型从基模型输出构造输入，不加真值、样本行号或人员 ID。
- `stress_inputs.py`、`stress.py`、`explore.py`、`recover.py`、`supplement.py` 分别实现信号干预、扰动评价、姿态与稳健性检查、失轴恢复、强对照与标签替换检查。
- `plots*.py`、`plot_strong.py`、`dashboard.py`、`paper.py` 生成静态图、交互页和本版报告。`verify.py` 从逐窗证据独立核表。
