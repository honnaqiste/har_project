# 第 23 题 · 第五阶段实验

[各阶段复核方法](../README.md) · [训练代码](src/) · [结果文件](results/) · [图表](figures/) · [课程报告](../../report/HAR23.pdf)

> 这里保留第五阶段的实验记录。下文的独立报告、交互网页和模型文件指当时的交付包，仓库保留实验代码、输入说明、结果和插图。

同一位受试者的窗口始终一起划分。每次推断读一段三秒六轴信号或对应的 561 项统计量。输出步行、上楼、下楼、静坐、站立、躺卧之一。覆盖全部合格窗。

## 从这里开始

- [答辩提纲](DEFENSE.md)、[字段与代码索引](INDEX.md)、[特征表说明](FEATURES.md)、[首轮约定](PROTOCOL.md)、[后续探索](SECOND_ROUND.md)、[验收](VALIDATION.md)。
- [主要指标](results/summary.csv)、[逐窗主表](results/raw3_cv_windows.csv)、[配对比较](results/pairs.csv)、[选择清单](results/raw3_lock.json)。图表在 figures 中，每图一份 PNG 和一份 SVG。

| 21 人开发集 | 连续标注 6,191 窗 | 2013 重接 6,752 窗 |
|---|---:|---:|
| 阶段四 FlatAlign | 96.62% | 96.10% |
| 阶段四 Final | 97.42% | 97.07% |
| 原列固定 Fixed | 98.05% | 97.14% |
| 原列嵌套 Nested | 97.56% | 97.08% |
| 等维六分类 VFlat | 98.26% | 97.88% |
| 等维固定 Spectrum | 98.69% | 98.42% |
| 等维嵌套 VNested | **98.64%** | **98.40%** |

**解读边界**　如果必须用第四阶段的具体 561 列，原列方案没有稳过 98%。若允许按题意在三秒窗内设计 561 维统计输入，等维版保留 492 个位置，另外 69 个放同一窗重新计算的频谱和耦合信息。它需要三秒信号，无法从旧统计表凭空恢复新增信息。模型内部的多视图运算只依赖一份向量。没有收到单独的课程精简数据包。公开 2013 原表每行 128 点，不能直接当三秒。两条路线共享人员，不能把成绩汇总。9 人历史复核已在早期阶段用过。

首轮异人多核对齐错了 184 窗，比 Final 多 24 个。后续结果有开发探索性质。每个分区保存 192 列输出，其中包含分支消融、单种子与等价项，不应作为 192 次独立实验。全开发池固定参数仅用于 9 人复核和导出模型。嵌套成绩不能用一份全量模型重现。

## 两分钟核查

完整包有两份 UCI 数据源压缩包及四份训练好的 NPZ 模型。轻量包去掉原包和模型，保留代码、例子、预测和可视化，二者均不含中间缓存及 TabPFN 参数。先在解压目录执行以下命令。只需 Python 3 标准库。

```sh
python3 run.py check
python3 audit.py
```

第一条验证归档内的 SHA256SUMS。第二条不导入训练代码，按逐窗整数重算 768 行的准确率、合并和逐人 F1、最低个人 F1，重新计数全部配对纠正与新增并核对模型锁。不要用 Python 的 -O 模式。重训或重排文档会生成新文件，建议在单独的解压副本执行，保存原有对照。无需改写阶段三、四。

## 本机预测和重训

默认 CPU。记录环境为 Apple Silicon、Python 3.12.11 的数值与树模型环境，以及 Python 3.11.15 的 PyTorch 环境。建议用两个隔离环境，示例使用 uv。其他系统使用 requirements.txt，跨 BLAS 或架构可能有边界差异。

```sh
uv venv --python 3.12 .core
uv pip install --python .core/bin/python -r requirements-mac-arm64-py312.txt
.core/bin/python run.py test
.core/bin/python src/predict.py --track raw3 --window examples/raw3_150x6.csv
.core/bin/python src/predict.py --track raw3 --features examples/raw3_s561.csv
.core/bin/python src/predict.py --track raw3 --original --features examples/raw3_original.csv
```

前三个预测示例读同一复核窗，分别应为类别 4、4、5。对应真值为 4，最后一个是刻意保留的错例。原始 CSV 为 150 行 6 列，顺序是加速度 XYZ（g）与角速度 XYZ（rad/s），逗号分隔、无表头、50 Hz。特征 CSV 可给多行。原列和 S561 形状相同，不能自动区分，切勿混用。bridge 用对应路线的模型与数据。输出为类别号、中文名和六类归一化决策分数。分数未做概率校准。

轻量包需要先运行 prepare 和 export 才可直接调用预测器。两种固定式都无需神经网络或外部权重。首次训练主线和 2013 线会读取两份数据，若缺失则从 UCI 下载并校验 SHA-256。

```sh
.core/bin/python run.py prepare
.core/bin/python run.py export
```

完整复现实验时另装神经网络依赖。TabPFN-2.5 为独立预训练对照，权重来源和适用范围见 [模型卡](https://huggingface.co/prior-labs/tabpfn_2_5)。本实验用于非商业课程研究，权重不随包分发。weights 命令从锁定的官方版本取文件并校验，已有副本可设置 PFN_DIR 指向其目录。权重与数据下载只需在计算前进行，推断全部在本机完成。

```sh
uv venv --python 3.11 .nets
uv pip install --python .nets/bin/python -r requirements-neural-lock.txt
export HAR_NEURAL_PYTHON="$PWD/.nets/bin/python"
.core/bin/python run.py weights
.core/bin/python run.py all --workers 2
```

all 依次运行 prepare、dev、review、repeat、export、analysis、test、publish。分步用对应词替换 all。仅复查既有结果无需重训。dev 生成训练池、双排除预测及两个锁。review 先核对散列再评估。repeat 对两种固定式重训留一和种子实验。analysis 汇总并重放四份导出模型。publish 重建图、报告 HTML 与离线浏览页。完整实验在本地分批运行，独立入口亦已逐项验证，未在交付压缩包上再从头完整训练第二遍。

数值后端各限单线程，TabPFN 另设 2–3 线程。运行器会在 macOS 子进程中优先加入 scikit-learn 自带的 libomp 目录，避免改变系统设置。若改用其他构建且缺少 libomp，需要提供兼容运行库。为尽量复现本次结果，主环境固定使用 requirements-mac-arm64-py312.txt 中的 NumPy 构建。缓存按步骤命名，若改动代码或输入应使用新的解压副本，避免跨配置复用缓存。不得把自定义课程数据直接覆盖到公开源名下。

## 排版

图表需要中文字体，默认查找冬青黑体简体中文、Noto Sans CJK SC 等，可设置 HAR_FONT。报告为本次实验撰写的快照，数值表格与图来自结果文件，若更换数据或参数也要检查定稿文字。PDF 与交互检查使用独立 Playwright 环境和本地 Chrome，若路径不同设置 HAR_CHROME。离线阅读无此依赖。

```sh
uv venv --python 3.12 .print
uv pip install --python .print/bin/python playwright
export HAR_PRINT_PYTHON="$PWD/.print/bin/python"
.core/bin/python run.py pdf
.print/bin/python src/webtest.py
```

## 数据与署名

Reyes-Ortiz 等的 [UCI 240](https://doi.org/10.24432/C54S4K) 和 [UCI 341](https://doi.org/10.24432/C54G7M)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。改动含按三秒重切窗、重接、旋转增强、特征计算及模型输出。原始项目见 [honnaqiste/har_project](https://github.com/honnaqiste/har_project)。本阶段继承本地阶段四的切窗、统计函数、分组、秩变换和核实现，另建多核、神经、提升树、预训练对照、等维替换、复核与分析代码。阶段四的历史逐窗表、留一表和种子表作为只读对照复制到 inputs，未用作拟合标签。
