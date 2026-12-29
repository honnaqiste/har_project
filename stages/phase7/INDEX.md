# 结果与文件导航

如已在本地生成报告和交互页，先读 `REPORT.pdf` 第 1、4、5、17–20、23 页。然后打开 `EXPLORE.html`，选择主线逐人留一、S6、静坐与站立，切换「纠正」和「新增」查看不同片段。再转到 2013 重接、三人共同留出、S7，查看改进的代价。

## 问题到证据

| 想核实什么 | 证据 |
|---|---|
| 过线、宏 F1、动态错误 | [汇总](results/summary.csv)、[逐类与完整混淆计数](results/classes.csv) |
| 受益者、退步者与最低表现 | [逐人](results/people.csv)、[三人与其余人](results/focus.csv) |
| 谁被纠正、哪些是新错 | [全部错误](results/errors.csv)、[配对区间](results/pairs.csv)、[间隔分箱](results/margin.csv) |
| 是否严格分人、怎样重选 | [外层分区](results/partitions.csv)、[内层选择](results/choices.csv)、[锁](results/lock.json) |
| 随机种子与分组敏感性 | [各轮](results/stress.csv)、[逐人](results/stress_people.csv)、[逐窗错误频次](results/frequency.csv) |
| 哪些旧模型被重训 | [实验设计和选择记录](EXPERIMENTS.md)、[训练和验收](VALIDATION.md) |
| 信号来源差异 | [跨来源对位](results/paired_sources.csv)、[波形样例](results/wave.csv)、[物理检查](results/physical_check.csv) |
| 受试者的学习权重 | [重力姿态差](results/pose_gap.csv)、[跨人原型](results/subjects_scores.csv) |
| 训练人员构成的影响 | [加回组合](results/addback.csv)、[贡献分解](results/contributions.csv)、[等人数对比](results/delete_one.csv) |
| 稳定性之外的额外扰动 | [佩戴角度及处理敏感性](results/challenge.csv)、[历史九人预测回放](results/replay.csv) |
| 精确 561 列与计算公式 | [特征说明](FEATURES.md)、[各阶段还原误差](results/input_check.csv) |
| 原始数据来源与标注区间 | [来源](SOURCES.md)、[重接审计](results/bridge_join.json)、[标注](results/annotations.csv) |
| 选择前试验是否保留 | [初筛](results/probe_scores.csv)、[最终候选](results/panel_scores.csv)、[强度](results/strength_scores.csv)、[逐列复算](results/screen_check.csv) |

## 读表约定

- raw3 指 UCI 341 连续主线，bridge 指 2013 真实片段重接。cv 是原五折，loso 是每人留一，hard 同时留出 S5、S6、S7，review 是九人历史复核。
- [主线留一逐窗](results/raw3_loso_windows.csv) 和 [重接留一逐窗](results/bridge_loso_windows.csv) 为主结果。同样的命名适用于其他分区。row 是该数据来源原分区的一基行号。主线 start0 从 0 开始，stop0 不包含在内。重接保留第一窗原行号和第二窗 next_row。开发和复核行号各自开始计数。
- y 和预测列使用 1 至 6 的公开类号。QSmooth、Quartet 是两项基准，Flex 代表最终 Flex_Far，Nested 是外层内重选。Neutral、Mid、Near、Q 和 S 为同一向量上的消融。Compass 和 OldGait 仅开发五折有值。margin 是坐站判别间隔，仅分入坐站时生效。routed 在坐站分支应用之前，两类分数相同，取首列 4 表示将进入该分支。
- change 取 correct、shared、fixed、added，分别是两者均正确、两者均错、第七阶段纠正、第七阶段新增。参照固定为 Quartet。每窗每项重复试验在对应 repeat.csv 中另存。
- 汇总表 acc、person、macro、tail、worst 都在 0 到 1 之间。依次代表按窗准确率、逐人宏 F1 平均、合并宏 F1、最低五人宏 F1 平均和最低宏 F1。hard 列是三人错误数，在九人复核中没有对应受试者。动态错窗根据真值分组。ss 是真值为坐站的所有错误，含路由到其他类别的错误。仅 sit_stand 和 stand_sit 指两类之间的互混。
- 置信分析中 delta、lo、hi 为两个准确率相减，乘 100 后单位为百分点。signflip 按人净纠正数计算对称符号翻转尾部比例，属于补充描述，不进行模型选择。net_without_best 仅从已计分人群中除去最大净收益，模型不重训。delete_one.csv 则真的排除训练者重拟合。
- figures 目录有 20 套同名 SVG 和 PNG。文件名前缀是绘图程序的稳定编号，报告图号按排版先后顺序另排。截图、训练缓存和临时图像不进入压缩包。

## 代码入口

[run.py](run.py) 管理重建顺序。[audit.py](audit.py) 使用标准库核对归档。[src/serve7.py](src/serve7.py) 只处理推断。[src/external.py](src/external.py) 负责严格内外层划分。[src/addback.py](src/addback.py) 与 [src/influence.py](src/influence.py) 负责训练人组合诊断。模型和真实信号的使用方法见 [README](README.md)。
