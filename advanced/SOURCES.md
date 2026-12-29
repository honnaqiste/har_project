# 数据来源、方法与小组分工

## 小组实验

本研究以 [honnaqiste/har_project 的提交 24d1b1c](https://github.com/honnaqiste/har_project/tree/24d1b1cac7c00d6570cec17a5f08ab8599708e2a) 为复现依据。以下分工按仓库提交和各阶段实验记录整理。

| 成员 | 已完成的工作 | 在本次验证中的用途 |
|---|---|---|
| pzjs | [五个模型的基准实验](https://github.com/honnaqiste/har_project/tree/1fa8e9edbae3a9dad43a9a72032ecc91b715a22f/experiments)，包括分类器参数和官方特征表上的测试结果 | 沿用六分类任务及模型设置，按原参数重训线性 SVM |
| MuxxPedri | [特征分析、错误分析与降维实验](https://github.com/honnaqiste/har_project/blob/24d1b1cac7c00d6570cec17a5f08ab8599708e2a/analysis/REPORT.md)，保存受试者分组和五个模型的逐窗预测 | 沿用受试者分组，按原行号追踪五个模型都判错的窗口 |
| 第三位成员 | 第三至第七阶段比较模型融合、三秒窗特征和分层分类，检验不同受试者分组下的表现 | 重建最终模型，比较相同起点和固定核函数下的结果，检验置信度与信号扰动的影响，测量耗时和内存，整理综合报告 |

定位旧错例时，以第二阶段的 `analysis/results/predictions.csv` 为准。训练集和测试集分别从第 1 行开始编号。受试者分组来自 `analysis/results/subject_folds.csv`。这两份文件与第三阶段保留的副本逐字节一致。[33 份输入文件清单](results/evidence/sources.csv) 记录各自的来源、行数和 SHA-256。保留了旧工程的读者还可核对 [9 份原始压缩包的 SHA-256](validation/original_archives.sha256)。

项目在编程、数据分析、制图和撰稿中使用了 AI 辅助。原仓库和前期材料保留原有署名及许可说明。

## UCI 数据集

1. J. Reyes-Ortiz、D. Anguita、A. Ghio、L. Oneto、X. Parra，2013。[Human Activity Recognition Using Smartphones（UCI 240）](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)，[DOI 10.24432/C54S4K](https://doi.org/10.24432/C54S4K)。官方特征表实验使用原有特征和标签。构造重接三秒窗时，从 `total_acc` 与 `body_gyro` 中读取六轴信号，核对相邻窗口重叠部分的采样值，只重接同一受试者、同一活动的连续片段。
2. J. Reyes-Ortiz、D. Anguita、L. Oneto、X. Parra，2015。[Smartphone-Based Recognition of Human Activities and Postural Transitions（UCI 341）](https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions)，[DOI 10.24432/C54G7M](https://doi.org/10.24432/C54G7M)。连续三秒窗取自 `RawData` 的六轴信号。按活动起止标注截取完整窗口，排除姿势转换片段。

UCI 将两份数据集的许可列为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。离线包保留了两个原始 ZIP，下载地址及文件校验值见[数据清单](validation/sources.json)。本项目重新截取或拼接窗口，计算统计特征，并据此生成样例、预测、分析表和图形。数据集原作者未参与本项目，文中分析与结论仅代表项目组。

封面展示的是[第 981 个连续三秒窗](inputs/s6_981.csv)，取自开发集受试者 S6 的一段静坐记录。两条曲线分别表示加速度（g）和角速度（rad/s）沿估计重力方向的分量，各自减去了窗口内的均值。

## 方法参考

- Anguita 等，2013，[A Public Domain Dataset for Human Activity Recognition Using Smartphones](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf)。三秒窗沿用了其中的时域和频域统计思路。滤波方式、离散频点与替换列见[特征计算说明](docs/BASE_FEATURES.md)。
- Guo 等，2017，[On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)。本项目参考温度缩放方法，先给各类别分数设定正的下限，归一化后取对数，再按受试者等权拟合温度。分支温度和均匀概率混合是本次补充比较的方法。
- Geifman 与 El-Yaniv，2017，[Selective Classification for Deep Neural Networks](https://arxiv.org/abs/1705.08500)。本项目采用选择性分类中的风险和覆盖率指标。判断阈值来自训练集内部的经验分位数，不能据此保证新用户的错误率。
- 第七阶段还参考了 [Chevyrev 与 Kormilitzin 对轨迹统计方法的介绍](https://arxiv.org/abs/1603.03788)，以及 [Gulrajani 与 Lopez-Paz 对模型选择与泛化评价的讨论](https://arxiv.org/abs/2007.01434)。

报告中的实验数值来自团队保存的逐窗记录或本次计算。前期的探索结果与固定模型后的验证结果分开报告。
