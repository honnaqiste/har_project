# 三秒窗实验记录

[小组课程报告](../report/HAR23.pdf) · [最终验证方法](../advanced/README.md) · [跨阶段结果表](../advanced/results/evidence/models.csv) · [逐窗对照](../advanced/results/evidence/matched.csv)

10tenet10 从原仓库的[五个分类器预测](../analysis/results/predictions.csv)和[受试者分组](../analysis/results/subject_folds.csv)出发，逐步检验了窗长、特征、分类方法和人员划分对误判的影响。每个目录保留当时的实验方案、运行代码、输入记录、预测、指标和插图。各阶段使用过同一批受试者，后期复查不能当作独立新测试。

| 阶段 | 主要问题 | 代码 | 结果 | 图表 |
|---|---|---|---|---|
| [三](phase3/) | 将官方特征与连续三秒窗分开比较后，融合、校准与暂缓判断分别有什么作用？ | [训练与评估](phase3/src/) | [模型比较](phase3/results/models.csv) · [全部结果](phase3/results/) | [13 张图](phase3/figures/) |
| [四](phase4/) | 把静坐和站立交给专门的分类器，能减少多少误判？ | [分层分类](phase4/src/) | [指标](phase4/results/summary.csv) · [全部结果](phase4/results/) | [12 张图](phase4/figures/) |
| [五](phase5/) | 保持 561 维，改变部分特征的定义后，哪些动作最受益？ | [特征与模型对照](phase5/src/) | [指标](phase5/results/summary.csv) · [全部结果](phase5/results/) | [14 张图](phase5/figures/) |
| [六](phase6/) | 对困难窗口加权、平移采样和组合模型的效果各有多大？ | [消融与组合](phase6/src/) | [指标](phase6/results/summary.csv) · [全部结果](phase6/results/) | [19 张图](phase6/figures/) |
| [七](phase7/) | 逐人留一、重新分组和改变训练样本后，准确率还能稳定超过 99% 吗？ | [重训与复核](phase7/src/) | [指标](phase7/results/summary.csv) · [全部结果](phase7/results/) | [20 张图](phase7/figures/) |

## 从逐窗预测复算报告中的比较

在仓库根目录运行，使用 Python 3.10 及以上版本的标准库。无需联网、安装训练依赖或下载权重。

```bash
python3 stages/verify.py
```

脚本先检查五个阶段和 `advanced/` 的文件校验值，再读取[来源清单](../advanced/results/evidence/sources.csv)对应的 33 张表，其中两张来自原仓库。脚本在临时目录重建逐窗对齐、按人配对重抽样、活动段计分和去除重叠窗口的结果，逐一核对 [evidence](../advanced/results/evidence/) 和 [sensitivity](../advanced/results/sensitivity/) 中的 23 份文件。压缩表按解压后的内容比较。此过程不会重新拟合模型或改写结果。

要核对后续的校准、暂缓判断、特征消融和传感器扰动实验，另运行 `python3 advanced/run.py verify`。安装 [advanced 的依赖](../advanced/README.md)后，`python3 advanced/run.py evaluate` 还会从保存的分数、预测与计时记录复算指标。

## 单独检查或重训某一阶段

在相应目录操作。各阶段依赖分别列在本目录的 `requirements.txt` 和 README 中。需要全量重训时，使用新目录或工作副本，保留原有结果供对照。

| 目录 | 本阶段结果检查 | 额外条件 |
|---|---|---|
| [phase3](phase3/README.md) | `python run.py test` 和 `python run.py verify` | 后者会核对两份 UCI 压缩包。装好依赖后，可在该目录运行 `python -c "import sys; sys.path.insert(0, 'src'); from prepare import download; download()"` 下载并校验。 |
| [phase4](phase4/README.md) | `python run.py verify` | 使用本阶段科学计算环境，重算分组、指标和选择过程。 |
| [phase5](phase5/README.md) | `python run.py check` 和 `python audit.py` | 核对表格无需权重。重跑神经网络和 TabPFN 对照需要单独的环境与相应权重。 |
| [phase6](phase6/README.md) | `python run.py check` 和 `python audit.py` | 归档保留第五阶段传入的分数和选模记录。 |
| [phase7](phase7/README.md) | `python run.py verify` | `python run.py check` 另做单元测试。没有训练生成的模型时会跳过预测测试。 |

## 归档范围

各阶段取自[原交付包校验清单](../advanced/validation/original_archives.sha256)中的第三阶段原包及第四至第七阶段轻量包。各目录的 `SHA256SUMS` 对应仓库实际收录的文件。实验方案、输入表、结果文件及图表沿用原始内容。各阶段的 `validation/` 记录的是当时的运行环境和检查情况。

仓库未重复收录 UCI 下载包、缓存、训练好的权重及各阶段独立的 PDF 和交互网页。阶段文档中提到的独立报告或网页沿用当时的文件名。当前小组定稿在 [report/](../report/)，综合验证的[详细报告](../advanced/reports/REPORT.pdf)和[离线错例查看器](../advanced/EXPLORE.html)保留在 `advanced/`。
