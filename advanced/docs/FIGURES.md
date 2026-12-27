# 在两份报告中查找同一幅图

[完整报告](../reports/REPORT.md)的 20 幅图和[小组章节](../reports/TEAM.md)的 7 幅图各按正文出现顺序编号。小组章节的图 1 对应完整报告的图 2，两处都取自 `03_shared.svg`。文件沿用原先的编号，面板字母只在一幅图内有效。

| 完整报告 | 小组章节 | 图示内容与 SVG 原图 | 作图数据或代码 |
|---:|---:|---|---|
| 1 | — | [五个原始模型的误判构成](../figures/01_work.svg) | [第二阶段预测，取 archive_ 列](../results/evidence/windows.csv.gz) |
| 2 | 1 | [26 个共同错例的后续判断](../figures/03_shared.svg) | [原测试集行号与重接结果](../results/matched/shared5.csv) |
| 3 | 2 | [固定起点后的误判率与次数](../figures/04_matched.svg) | [同起点对照](../results/matched/summary.csv) |
| 4 | — | [连续窗上各阶段的误判](../figures/06_evolution.svg) | [模型汇总](../results/evidence/models.csv) |
| 5 | — | [Flex_Far 的分类过程](../figures/02_arch.svg) | [推断过程](../src/serve7.py)与[训练设置](../src/fit7.py) |
| 6 | 3 | [站立与静坐时的角速度](../figures/08_signal.svg) | [每人的中位数](../results/mechanism/paired.csv) |
| 7 | — | [固定核函数后的特征比较](../figures/05_factorial.svg) | [特征与核函数组合](../results/factorial/summary.csv) |
| 8 | 4 | [六类活动的混淆矩阵](../figures/09_matrix.svg) | [连续窗五折预测](../results/evidence/windows.csv.gz) |
| 9 | — | [准确率差及其 95% 区间](../figures/07_intervals.svg) | [同窗配对结果](../results/evidence/pairs.csv) |
| 10 | — | [逐人留一的误判数变化](../figures/10_people.svg) | [个人结果](../results/evidence/people.csv) |
| 11 | — | [S6 的两段静坐](../figures/11_segments.svg) | [第 12 次实验中的窗口](../results/mechanism/s6.csv) |
| 12 | 5 | [更换随机种子与人员分组](../figures/12_stability.svg) | [重复训练记录](../results/evidence/stress.csv) |
| 13 | 6 | [概率校准与高置信度误判](../figures/13_calibration.svg) | [校准结果](../results/calibration/summary.csv) |
| 14 | — | [覆盖率与接纳后的错误率](../figures/14_risk.svg) | [逐窗分数](../results/calibration/windows.csv.gz)与[同分处理](../src/calibrate.py) |
| 15 | — | [各活动的暂缓比例](../figures/15_coverage.svg) | [各类接纳及暂缓数](../results/calibration/policy_class.csv) |
| 16 | — | [传感器扰动下的模型比较](../figures/16_stress.svg) | [准确率](../results/stress/summary.csv)与[宏 F1 差值区间](../results/stress/paired.csv) |
| 17 | 7 | [加速度计与陀螺仪分别加噪后的误判](../figures/17_noise.svg) | [两次重复](../results/noise/seeds.csv)与[真实类别计数](../results/evidence/windows.csv.gz) |
| 18 | — | [原阈值在受扰信号上的表现](../figures/18_transfer.svg) | [覆盖率及接纳后的错误率](../results/transfer/summary.csv) |
| 19 | — | [单轴全零的六种情形](../figures/19_fault.svg) | [分轴结果](../results/stress/scenarios.csv) |
| 20 | — | [两轮计时与准确率](../figures/20_cost.svg) | [首次测量](../results/cost/summary.csv)与[复测](../results/cost_repeat/summary.csv) |

封面曲线来自[连续窗第 981 行](../inputs/s6_981.csv)。150 个采样点的时刻从 0 到 2.98 秒，间隔 0.02 秒，右端的 3 秒是窗口边界。曲线保留原物理单位，未按峰值缩放。

## 读图时需区分的指标

- **图 3 与图 8**　前者的两组窗口数量不同，按误判率定位，另列次数。后者比较同一批窗口，格内为实际次数，非对角格的色深按该真实类别的窗口总数换算，两个模型共用色标。
- **图 9 与图 16**　方形和横线分别为差值与按人配对重抽样的 95% 区间。图 9 比较窗口准确率，图 16 右侧比较逐人宏 F1。两种差值都用百分点表示。
- **图 14、15 与 18**　暂缓比例的分母是原有窗口数，接纳后的错误率只以接纳数为分母。图 15 的静坐一行共暂缓 130 / 1,090 = 11.93%，条长按横轴 0–15% 换算。图 18 分开作图，避免把两个分母不同的比例堆叠。
- **图 17 与图 20**　图 17 两种误判方向共用 0–35% 的横轴。图 20 两轮耗时差异较大，分别标出毫秒刻度，并在完整报告第 27 页列出原值。计时使用 108 个窗口，准确率使用 2,502 个窗口。

## 制图与复用

插入中文报告时，建议整图宽度约为 16.5–17.4 cm。SVG 中的文字可选取、编辑，优先使用本机的 Arial 与苹方等无衬线字体。缺少中文字体时可使用随交付包提供的 2,000 像素宽 PNG。更换数据表后，请按[复现说明](../README.md)重建图和报告，并重新核对图注与正文中的数值。

版式参考 [Nature 的图件规范](https://www.nature.com/nature/for-authors/final-submission)及[科研插图指南](https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/)，采用可编辑文字、细轴线和分图字母，同时用颜色和形状区分类别。区间图参考 [BMJ Medicine 原创研究制图示例，第 6 页](https://bmjmedicine.bmj.com/bmjmedicine/wp-content/uploads/sites/66/2023/06/BMJMED-style-formatting-checklist-for-original-research-pre-acceptance-1.pdf#page=6)中的点估计、水平区间与数值并列方式。为便于中文 A4 打印，图内主要文字约 8–9 磅。所有图形均由[本项目代码](../src/figures.py)生成。

在 `advanced/` 下执行 `python tests/check_publication.py`，可从预测表重算混淆矩阵的 72 个数值、各类暂缓比例和单轴失效时的最低个人宏 F1，核对图号、图注、条形长度及 Word 内的图表和脚注。若解压后保留了同级的 `png/` 目录，可加 `--png ../png` 逐字节对照 Word 中的 7 张图片。
