# UCI HAR 人体活动识别分析

[阅读完整报告](REPORT.md) · [查看六张图](figures/) · [查看结果数据](results/)

基于 [1fa8e9e 版基线](https://github.com/honnaqiste/har_project/tree/1fa8e9edbae3a9dad43a9a72032ecc91b715a22f/experiments) 复跑五种模型，研究六类活动的特征差异、分类错误、特征冗余和降维效果。每个样本仅使用 UCI HAR 提供的 561 个统计特征。被试编号用于划分和分析，不参与分类。

| 研究问题 | 主要发现 | 对应结果 |
|---|---|---|
| 同一活动在不同人身上有多一致？ | 下楼的人内和人间波动均最大。静坐与站立的特征中心最接近。 | [类内波动](results/variation.csv) · [两两差异](results/pairs.csv) |
| 模型为什么容易分错？ | SVM 的 119 个错例中有 77 个是坐站互判。两个方向的主要判分贡献组不同。 | [逐行预测](results/predictions.csv) · [判分分解](results/svm_margin_groups.csv) |
| 哪些特征可以互相补偿？ | 联合移除重力加速度与夹角后，逻辑回归的五折平均 Macro-F1 下降 3.08 个百分点。 | [单列置换](results/feature_importance.csv) · [整组消融](results/group_importance.csv) |
| 保留多少维合适？ | 逻辑回归保留 128 列后，表示维数减少 77.2%，测试准确率由 95.42% 变为 94.60%。 | [五折对照](results/compression.csv) · [测试结果](results/compression_test.csv) |

![线性 SVM 的混淆矩阵和五个基线的错误构成](figures/03_confusion.png)

## 运行

从仓库根目录执行。数据来自 `data/raw` 下的 X、y 与 subject 文件。基线核对还需要 `experiments/` 下五份 `notes.md` 和已有的两份特征重要性 CSV。程序不会下载数据，也不会覆盖原有基线。

```bash
python -m pip install -r analysis/requirements.txt
python analysis/check.py
python analysis/run_all.py
```

`check.py` 单独运行时核对仓库内保存的结果，不需要重训。`run_all.py` 会顺序运行下列脚本，重新生成本目录的结果表和图。文字报告记录本次实验，运行脚本不会改写报告。建议用独立的 Python 3.13 环境，版本见 [本次运行环境](results/environment.csv)。绘图需要微软雅黑、苹方、思源黑体、Noto Sans CJK SC 或黑体之一。

| 脚本 | 用途 |
|---|---|
| [study.py](study.py) | 在训练集上计算各类统计量，按基线参数复跑五个模型，核对混淆矩阵并保存测试集预测 |
| [margin.py](margin.py) | 用线性 SVM 的两两判分，分解同一被试的正确样本与错误样本之间的差异 |
| [compression.py](compression.py) | 完成按被试分组的五折验证、置换、删除重训、特征筛选及 PCA 对照 |
| [check.py](check.py) | 检查分折、预测、指标、判分贡献之和及压缩结果 |
| [figures.py](figures.py) | 用已保存的统计表和训练特征重画六张图 |

## 实验设置

[common.py](common.py) 按原参数创建估计器。官方训练集包含 21 人、7,352 个窗口，测试集包含另外 9 人、2,947 个窗口。补充实验固定逻辑回归，按 [训练被试分折表](results/subject_folds.csv) 划分数据。每折单独拟合标准化、特征筛选、PCA 和分类器。筛选及压缩方案按验证折 Macro-F1 选择，再用官方测试集评估。

置换重要性按逻辑回归各列对六个判分的贡献增量计算。每折随机种子为 42 加折号，每列或每组打乱 5 次。特征组按 UCI 编号划分，时域为 1–40、41–80、81–120、121–160、161–200、201–265，频域为 266–344、345–423、424–502、503–554，夹角为 555–561。联合删除实验同时移除 41–80 和 555–561。

## 数据索引

- 表格使用 UTF-8 编码，特征编号和测试行号从 1 开始。标签 1 至 6 依次为步行、上楼、下楼、静坐、站立、躺卧。
- 在 [predictions.csv](results/predictions.csv) 中筛选 `wrong_models = 5` 可定位五个模型都错的 26 个窗口。在 [confusions.csv](results/confusions.csv) 中用 `source` 区分仓库记录和本次复跑。
- [selected_features.csv](results/selected_features.csv) 中 `fold = final` 的 128 行是官方训练集上拟合得到的最终列清单。[redundant.csv](results/redundant.csv) 记录相关筛选时保留和删除的列。
- [错例对照表](results/svm_window_contrasts.csv) 按真实类别和误判目标配对。同一正确窗口可出现在多组比较中，统计窗口数时请使用逐行预测表。
- 四张较大的中间表由脚本本地生成。运行 `study.py` 可得 activity_features、pair_features 和 subject_means，随后运行 `margin.py` 可得 svm_margin_features。使用 `python analysis/check.py --full` 可以把这四张表纳入校验。

数据来源为 [UCI Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K) 及 Anguita 等人发表于 ESANN 2013 的 *A Public Domain Dataset for Human Activity Recognition Using Smartphones*。
