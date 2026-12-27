# 来源与使用范围

## 数据

- J. Reyes-Ortiz、D. Anguita、A. Ghio、L. Oneto、X. Parra，2013，[Human Activity Recognition Using Smartphones，UCI 240](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)，[DOI 10.24432/C54S4K](https://doi.org/10.24432/C54S4K)。使用 train、test 的受试者、活动标签、total_acc 与 body_gyro。保留原行号，将首尾完全匹配的相邻片段拼成 150 点。
- J. Reyes-Ortiz、D. Anguita、L. Oneto、X. Parra，2015，[Smartphone-Based Recognition of Human Activities and Postural Transitions，UCI 341](https://doi.org/10.24432/C54G7M)。使用 RawData 目录中的传感器文本与活动起止标注，按原开发人员名单重切三秒窗口。未纳入过渡类型。
- UCI 数据标注 [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)。完整包中保留所下载的两个 ZIP，URL 和 SHA-256 见 [sources.json](results/sources.json)。重切窗、统计量、信号诊断、模型、图和预测为本项目加工所得。原作者没有为本分析背书。所有示例与查看器内的波形都来自上述公开文件。

## 方法与前期项目

- Anguita 等，[A Public Domain Dataset for Human Activity Recognition Using Smartphones](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf)，ESANN 2013。沿用统计量家族。本实验的 150 点实现和原始 128 点窗口存在定义差异。
- Chevyrev 与 Kormilitzin，[A Primer on the Signature Method in Machine Learning](https://arxiv.org/abs/1603.03788)。本项目检验二维有向面积和若干积分轨迹统计，没有声称实现完整路径签名。
- Gulrajani 与 Lopez-Paz，[In Search of Lost Domain Generalization](https://arxiv.org/abs/2007.01434)。参考跨域评估中模型选择应与泛化评价分开的讨论。项目的分层验证与具体核为本地实现。
- [honnaqiste/har_project](https://github.com/honnaqiste/har_project) 与同工作区第三至第六阶段实验材料。第七阶段保留历史分组、基准逐窗表、第六阶段锁及运行基准所需的兼容实现。输入恢复、分折、重训、结果展示部分沿用前期代码。第七阶段的 11 列分配、训练权重、筛选、逐人内层重选和训练人员组合诊断在本阶段实现。

本地结果始终以本次逐窗文件为准。报告没有采用论文或他人仓库的准确率充当本次实测。
