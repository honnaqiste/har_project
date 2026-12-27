# 数据、结果与模型索引

## 从一条记录追到原始信号

所有编号均以 CSV 头为准。raw3 为连续标注主线，bridge 是只用 2013 信号的复核线。cv 为 21 人外折结果，review 为 9 人历史复核。不同来源或分区的 row 不通用。

1. 从 [主线开发逐窗表](results/raw3_cv_windows.csv) 选择一行。row 从 1 开始，subject 是人，fold 为验证组，0 代表历史复核。y 为真值，模型列保存 1–6 预测。入口不读取这些元数据。
2. 主线对应 UCI 341 的 RawData 目录，按 experiment 与 subject 确定 acc 和 gyro 两个文件，在各自的零基 [start0, stop0) 取 150 行，合成六列。segment_start、segment_end 表示标注边界。offset_index 是段内序号。
3. 2013 路线的 row 与 next_row 指向 UCI 240 对应分区的 Inertial Signals。按 total_acc、body_gyro 各 XYZ 取六列。先验证同人同类、64 点六轴重叠和前缀唯一。第一行后拼接下一行从零计的 [64,86)。
4. 四个 *_scores.npz 的矩阵行顺序等于同名 *_windows.csv 的物理顺序，列顺序为步行、上楼、下楼、静坐、站立、躺卧。bridge 有被剔除的断点，不能用 row 减 1 当矩阵索引。归一化决策分数只用于判类。*_errors.csv 为三个核心模型中至少一个错分的窗口并集。
5. *_mechanism.csv 给出重力 X 均值、角速度 X 的中位绝对偏差、动态分支的多轴权重。后者只用于 Final 的动态分支。门限由各轮训练动态样本确定。门限 JSON 中第一项是零基列号，其他三项为训练中位数、偏差下界与上界。

## 表格

| 路径（均在 results 下） | 统计口径 |
|---|---|
| summary.csv | acc 为窗口正确率，pooled 为汇总六类宏 F1，person 为每人宏 F1 再平均，worst 为最低个人 F1，sd 为个人 F1 样本标准差。比率为 0 到 1。dynamic 按真值为动态计错，sitstand 只计 4 与 5 互判，余错为 other。 |
| classes.csv | 每个模型每一真实类别的精确率、召回率、F1。h1 至 h6 为各预测列的计数。 |
| people.csv、folds.csv | 按人和按验证折汇总。复核组编号为 0。 |
| pairs.csv | model 减 baseline。delta 为逐人 F1 差，lo、hi 为百分位区间。correct、hurt 分别为纠正与新增。relative 为错误相对降幅。loo_min/max 只移除一人已有预测。sign_p 为平局剔除后的双侧符号检验，探索项未作多重检验校正。 |
| raw3_loso.csv | 真正逐人留一重训的预测。与上行的逐人剔除不同。 |
| sensitivity.csv、sensitivity_windows.csv | 每个随机数组合一列，改变训练增强，保持验证信号不变。 |
| *_inner.csv、*_lock.json | 首轮 primary 和扩展 extended 的内层逐人条件 F1、候选顺序、胜出分支与代码散列。outer=0 表示为复核做全开发池选择。 |
| partitions.csv | 每路线 5 个外折、10 个双排除训练池、1 个复核池。例 ex12 同时排除第 1、2 折。开发时双排除池可服务两个方向。 |
| curves.csv | 神经网络外折与复核拟合的逐轮训练目标，含随机失活。各损失的绝对值不可横比，不用于早停。 |
| gate_by_group.csv | 真实动态窗按多轴权重等于 0、介于 0 至 1、等于 1 分组。比较同一组内的错数。 |
| annotations.csv、bridge_join.json、audit.json、sources.json | 主线标注、重接断点、输入矩阵与来源校验。 |
| raw3_features.csv、bridge_features.csv | 实际输入 561 列的有序名称。uci_features.csv 只用于记录官方原表列名。 |

## 模型与组合规则

- **LGB** 为第三阶段最强单模型。400 轮，学习率 0.1，每树最多 7 叶，叶最少样本 40，列采样 0.6，L2 系数为 1，随机种子 42。其他均独立重训。Flat 前缀表示不分层，六类共享同一表示与超参数。FlatPerson 为按人和类别平衡的树，FlatET 为极端随机树，FlatRBF 为秩变换 RBF，FlatClean、FlatGravity、FlatAug、FlatAlign 是按人和类别平衡的完整 2×2 对照，分别对应无附加处理、组合距离、多轴增强、两者兼有。
- **Tree、Extra、Z、Rank、LR** 依次表示两支使用树、极端随机树、截尾标准化核、经验秩核、加权逻辑回归。Rank 按训练列中相同取值的左右边界均值换算分位数，截在 0.003 到 0.997 之间，再用正态分位函数映射。原模型各组总分与独立专家的组内分数相乘。D_ 或 S_ 仅替换动态或坐站分支。
- **Person、Stable、Smooth** 依次加入人和类别组合的逆频率权重、类间与同类跨人方差比、较平滑参数。权重合计归一到训练窗数。按列方差比的权重截在平均值 10 倍后归一化，再取平方根乘以该列。首轮 Rank 的核是 exp(−0.45 × 各列差平方的均值)，C=5。Smooth 改为系数 0.12 和 C=2。SVM 用一对其余间隔，动态用 softmax(2 × 间隔)，坐站用一个二分类间隔及其相反数。所有规则仅运算单窗。
- **CE、Sup、Cross** 是分类、加监督对比、加跨人对比。按种子后缀分别记录，去掉后缀时用三个种子得分的简单平均。输入和隐层随机失活率 0.18、0.25。网络用 NumPy 实现。若 P(i) 为合法同类集、A(i) 为合法非自身集，对比项为对锚点 i 平均，再对 p∈P(i) 平均的 −log[exp(uᵢ·uₚ/0.2) / Σⱼ∈A(i) exp(uᵢ·uⱼ/0.2)]。Cross 要求 A(i) 和 P(i) 均剔除同人，空正对锚点不参与均值。训练损失为交叉熵加 0.35 倍该项。AdamW 式更新，初始步长 0.0018，余弦衰减，权重衰减 0.01。三组种子 23、67、109。
- **Trees、Domain、Neural、Blend、Experts、Pair** 表示首轮的固定均分组合。逐项清单见 src/selectors_har.py 的 MIXES 字典。每个模型分支都可以独立保留原 LGB。
- **Clean、Gravity、Aug、Align** 是分支独立版本的 2×2 对照。C=5，核系数 0.35。Gravity 与 Align 从单窗 561 列内部生成方向投影、模长统计、能量和特征值。组合距离为原空间和该表示按 0.4、0.6 加权的各列差平方均值。Invariant 只用后者。Ratios 为相对波动，Shapes、Cov 为不同视图的固定加权。Moderate 和 Strong 抑制同类各人质心差异最大的方向。Tilt、Gyro、Motion、Sway 为试探性列组对照，两个分支的具体列不同，以 geometry.py 的 views 为准。例如 Gyro 只在坐站分支表示角速度，动态分支使用模长。
- **Pitch、Amp、AugStable、Focus** 为围绕 Y 轴 ±15°、绕各窗均值缩放振幅、多轴旋转与稳定权重、针对分支的表示对照。多轴旋转以旋转向量定义，三个独立正态分量的标准差为 6°、12°、6°。每窗同一旋转作用于两个传感器，先旋转后提取同序 561 列。生成的副本只供对应人员处于训练侧时使用。
- **GX900** 的 X 是重力 X 分量，90 是插值终点的分位数，最后的 0 是 Pitch 与 AugStable 的配对。尾号 1 则为 Stable 与 Focus。字母 Z 表示改用 Z 分量。起点低 20 个百分位。MixPA 等四组是固定平均的动态基线。见 src/advance.py。**Final 和 GX900 是同一预测**。OnlyD、OnlyS 分别只替换一个最终分支。NoGate、Fixed、SimpleMix 在相同坐站专家下改用 Pitch、AugStable 和两者平均。NoAug 使用动态 Clean 与坐站 Gravity。NoMetric 等同两支 Aug。重复列用于区分研究问题，不能当作独立重复。
- **Primary 与 Nested2** 分别为首轮和扩展后的整套选模策略。先用相应分支的条件分类指标选边界，再按完整六分类评分。不同外层人员可能得到不同分支。
