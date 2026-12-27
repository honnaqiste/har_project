# 查阅和复算索引

## 快速定位

[摘要与运行方法](README.md) · [答辩提纲](DEFENSE.md) · [列位和推断规则](FEATURES.md) · [验收记录](VALIDATION.md)

每次比较都先选来源和分区。raw3 表示连续原始数据，bridge 表示 2013 公开片段重接。cv 是 21 人分组五折的折外结果，review 是在 21 人上训练、在另外 9 人上计算的历史复核结果。train / test 是源数据与特征表对应的分区。row 是该分区的标识，不能跨来源或跨分区直接关联。

| 要回答的问题 | 数据证据 |
|---|---|
| 谁是基准，谁有提升 | [总体](results/summary.csv)、[同窗配对](results/pairs.csv)、[两方向净纠正](results/changes.csv) |
| 错在哪些人、哪些类 | [逐人](results/people.csv)、[逐类及混淆矩阵](results/classes.csv)、[逐折](results/folds.csv) |
| 窗口怎样构成 | [标注段及计数](results/annotations.csv)、[精确重接审计](results/bridge_join.json)、[样本检查](results/audit.json)、[原始来源及校验值](results/sources.json) |
| 是否泄漏外折标签 | [分组](inputs/subject_folds.csv)、[52 份分区](results/partitions.csv)、[外层标签替换](results/label_probe.csv) |
| 哪个配置在何时锁定 | [主线锁](results/raw3_lock.json)、[重接锁](results/bridge_lock.json)、[主线内折](results/raw3_inner.csv)、[重接内折](results/bridge_inner.csv) |
| 哪些机制真正有用 | [三组全因子分摊](results/factorial.csv)、[四成员消融](results/mechanism.csv)、[主线消融逐窗](results/raw3_knockouts.csv)、[重接消融逐窗](results/bridge_knockouts.csv) |
| 占用的 561 个位置 | [基础到 S561](results/raw3_train_spectrum.csv)、[S561 到两种新输入](results/raw3_train_slots.csv)、[数值与不变性](results/input_check.csv) |
| 改变划分或增强会怎样 | [种子和留一](results/stress.csv)、[对应配对区间](results/repeated_pairs.csv)、[绝对准确率区间](results/accuracy_interval.csv)、[互不重叠子集](results/nonoverlap.csv) |
| 共享错误集中在哪里 | [段内与首尾](results/boundary.csv)、[主线逐段](results/raw3_cv_segments.csv)、[主线坐站窗](results/raw3_cv_static.csv) |
| 微运动证据如何复查 | [中位数方向](results/signal.csv)、[逐人方向](results/signals_by_person.csv)、[角度相近配对](results/matched.csv)、[逐人配对](results/matched_people.csv)、[频谱曲线](results/spectrum_profile.csv) |
| 换传感器噪声会怎样 | [模拟结果](results/noise.csv)、[各扰动逐窗](results/noise_windows.csv) |
| 重训基准及实际推断是否一致 | [基准重训](results/baseline.csv)、[七种输出回放](results/replay.csv)、[清空缓存后的独立导出](validation/clean_export.txt) |

## 每窗文件

四个分区的重点表为 [主线开发](results/raw3_cv_windows.csv)、[主线复核](results/raw3_review_windows.csv)、[重接开发](results/bridge_cv_windows.csv)、[重接复核](results/bridge_review_windows.csv)。其中 y 为真值，模型名列为预测。主线 start0、stop0 是从零开始的原始索引，右开。重接 row、next_row 是从 1 开始的 UCI 原始分区行号。

- 同前缀的 _all.csv 与 _windows.csv 严格逐行对齐。前者只存所有被比较的类别列，后者含元数据和重点模型。两个表按文件行位置合并，勿把不连续的 row 直接当作重接表数组下标。
- _errors.csv 只取重点基准、首轮及主要新方案中至少有一项出错的行。交互页使用可视模型的错例并集，再按当前两项动态筛选。
- _scores.npz 保存有连续分数的重点模型数组。列序为六类标签 1 至 6。请用 numpy.load 的 allow_pickle=False 读取。
- _static.csv 针对真实静坐和站立窗。change 的 fixed、added、shared、unchanged 分别为相对 Spectrum 的纠正、新增、同错、同对。
- _repeated.csv 记录每个增强种子和逐人留一的所有逐窗预测。_shift.csv 是补充训练窗的来源，未进入评估分母。

## 理解结果表

summary.csv 的 acc 是按窗准确率，pooled 是全体混淆矩阵的六类宏 F1，person 是先分人再平均的六类宏 F1，worst 是个人最小宏 F1。above99 统计准确率严格高于 99% 的人数。limit 是严格过线允许的最大错误数。sitstand 专指 4↔5 互判，ss_acc 的分母是真实 4 和 5 的所有窗口，还会计入被分到其他类的错误。

pairs.csv 中 delta 的单位为比例，乘 100 才是百分点。lo、hi 是按人重抽的分位数，omit_low、omit_high 是在已有预测中去掉任意一人后差值的范围。sign_p 是忽略平手后的双侧符号检验原始值，存在重复选择和多重比较，未作确认性解释。mechanism.csv 的 recovered 与 regressed 以完整 Quartet 为参照。

候选名称中的 Probe_ 为 37 组特征试探，K_ 为距离和核扫描，Lag_ 为间隔敏感性。首轮、域泛化、单模型、采样与融合由 family 区分。同一算法可因重构验证而在多个家族出现。每个来源开发 355 列，历史复核 197 列。数量不能解释为相互独立的模型数。

## 源代码入口

- 数据与输入位于 src/prepare.py、features.py、spectrum.py、micro.py、delta.py、shift.py。
- 首轮和搜索位于 first.py、third.py、extras.py、screen.py、scales.py、domain.py、tune.py、resample.py、selection.py。
- 主模型和基准位于 system6.py、predict.py、baseline.py、plain.py、qflat.py、single.py。推断入口是 serve.py，正式导出入口是 export.py。
- 稳健性与分析位于 repeat.py、ablation.py、noise.py、analysis.py、diagnostics.py、matched.py、validation.py。独立核验位于根目录 audit.py。
- 可视化与版式位于 plots.py、dashboard.py、dashboard.html、paper.py、paper.css、print_report.py 和 webtest.py。在 figures 中按图号提供 PNG 和矢量 SVG。
