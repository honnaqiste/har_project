# 题 23　手机传感器人体活动识别

[小组报告章节](reports/TEAM.md) · [Word 编辑稿](reports/TEAM.docx) · [7 页 PDF](reports/TEAM.pdf) · [29 页完整报告](reports/REPORT.pdf) · [完整报告 Markdown](reports/REPORT.md) · [离线查看器](EXPLORE.html) · [答辩提纲](DEFENSE.md) · [复现记录](VALIDATION.md) · [来源与分工](SOURCES.md)

题目要求根据手机记录的三秒加速度和角速度信号，用 561 维统计特征区分步行、上楼、下楼、静坐、站立和躺卧。按 50 Hz 采样，三秒应有 150 个点。原仓库使用的官方特征表每行只对应 128 个点，即 2.56 秒。为此，我们保留了官方特征表上的实验，另用两种方法构造三秒窗。

## 五个模型都判错的 26 个窗口

pzjs 比较了五个分类器。MuxxPedri 逐行检查[五个模型在原测试集上的误判](figures/01_work.svg)，发现线性 SVM 的 119 次误判中有 77 次混淆了静坐和站立。五个模型共同判错的 26 个窗口，改用软投票后仍然全部判错。

第三位成员沿用原窗口编号，回查 2013 年的传感器记录。25 个窗口能从相邻记录中补足三秒。重新提取特征后，最终模型 Flex_Far **判对了其中 23 个**。另 2 个都来自同一名受试者，模型把下楼判成了上楼。第 1092 行与下一行的信号不连续，未纳入比较。

![五个模型均判错的 26 个原测试窗口中，重接后判对 23 个，仍判错 2 个，无法重接 1 个。](figures/03_shared.svg)

在原测试集[所有可重接的窗口](results/evidence/matched.csv)中，SVM 判错了 109 个，Flex_Far 纠正了其中 95 个。SVM 原本判对的 2,581 个窗口中，也有 8 个被 Flex_Far 判错。

## 起点相同时，哪一步减少的错误最多？

开发集有 6,752 个起点可以重接成三秒窗，原测试集有 2,690 个。下表每列都在同一批起点上统计误判数。开发集采用按受试者分组的五折交叉验证。表中的线性 SVM 统一取 C = 100。

| 训练样本与特征 | 分类器 | 开发集 | 原测试集复核 |
|---|---|---:|---:|
| 全部训练窗口，官方特征表 | 线性 SVM | 496 | 109 |
| 只用可重接的训练窗口，保留官方特征 | 线性 SVM | 492 | 126 |
| 用相同起点的三秒信号重算基础特征 | 线性 SVM | 443 | 151 |
| 三秒窗保持不变，换用 Flex561 特征 | 线性 SVM | 264 | 90 |
| 继续使用 Flex561 特征 | 分层分类器 Flex_Far | 80 | 22 |

调整训练样本、重算三秒基础特征后，开发集的误判减少，原测试集的误判却增加了。前两步在开发集上的准确率差值区间均包含零。

换用 Flex561 特征后，开发集误判减少 179 次。改用分层分类器后又减少 184 次。两步在原测试集上也都减少了误判。各步结果与替换顺序有关。第三行同时改变了窗长和特征算法，无法单独估计多采 22 个点的作用。[同起点分析](docs/MATCHED.md) 还列出了采用径向基函数核（RBF）的结果。

## 跨受试者验证

我们没有拿到课程专用的精简文件，实验沿用原仓库数据和两个公开的 UCI 数据集。下表列出误判窗口数与窗口总数。第一行计入官方特征表的全部窗口，因此分母与上表不同。

| 数据与模型 | 单窗信号 | 开发集五折（21 人） | 逐人留一（21 人） | 原测试集复核（9 人） |
|---|---|---:|---:|---:|
| 官方特征表 `uci`，线性 SVM | 128 点，UCI 240 | 539 / 7,352 | — | 119 / 2,947 |
| 连续三秒窗 `raw3`，Flex_Far | 连续 150 点，UCI 341 | 53 / 6,191 | 56 / 6,191 | 15 / 2,502 |
| 重接三秒窗 `bridge`，Flex_Far | 128 + 22 个实测点，UCI 240 | 80 / 6,752 | 89 / 6,752 | 22 / 2,690 |

连续三秒窗直接截自传感器记录。2013 年数据重接时，先根据标注确认相邻窗口来自同一人、同一活动，再逐点核对重叠部分，符合条件才能补足三秒。重接三秒窗的结果只适用于这类稳定片段。

两种三秒窗都要重算 561 个特征，列的含义与官方特征表不同。若课程要求沿用官方特征列，可引用 `uci` 的分类和融合结果。若要求每个窗口满三秒，可用连续三秒窗的结果，并列出重接三秒窗的复核数据。

连续三秒窗的五折验证中，LightGBM 判错 288 个窗口，Flex_Far 判错 53 个。**准确率提高了 3.796 个百分点**，其中包含特征和分类器两方面的变化。以受试者为单位做 20,000 次配对重抽样，差值的 95% 描述性区间为 [1.858, 6.201] 个百分点。21 人中，17 人的误判减少，2 人不变，2 人增加。

逐人留一时，每次用 20 人的数据训练，留 1 人做验证。固定 Flex_Far 后，连续三秒窗的准确率为 99.0955%，重接三秒窗为 98.6819%。若每次都在训练集内部从六个方案中重新选择，连续三秒窗的准确率为 98.9985%。两组数据来自同一批人，原测试集的 9 人也已在前期评估过。现有结果不足以说明新用户的准确率能稳定超过 99%。

## 暂缓判断的代价

在连续三秒窗上，分支校准以 95% 覆盖率为目标，实际对 5,925 个窗口给出判断（覆盖率 95.70%），其中 11 个判错。暂缓的 266 个窗口里，42 个原本会判错，224 个原本能判对。六分类成绩仍按全部 6,191 个窗口计算。模拟传感器故障时，部分错误预测仍能超过正常信号下选定的阈值。

## 实验方法与结果表

| 实验 | 方法 | 结果 |
|---|---|---|
| 第三至第七阶段的模型比较 | [按窗口和活动段计分](docs/EVIDENCE.md) | [模型表现](results/evidence/models.csv) · [配对差值及区间](results/evidence/pairs.csv) · [按活动段统计](results/sensitivity/summary.csv) · [去除窗口重叠的复核](results/sensitivity/subsets.csv) |
| 原测试集错例追踪 | [同一起点的四步对照](docs/MATCHED.md) | [五个模型均判错的窗口](results/matched/shared5.csv) · [配对差值](results/matched/pairs.csv) |
| 特征与分类器的关系 | [561 个特征的定义及分类方法](docs/FEATURES.md) | [两种核函数下的特征比较](results/factorial/summary.csv) · [各受试者的微运动统计](results/mechanism/paired.csv) |
| 预测置信度 | [校准与暂缓判断](docs/CALIBRATION.md) | [校准前后的差异](results/calibration/contrasts.csv) · [各覆盖率下的误判与暂缓](results/calibration/policy.csv) |
| 信号质量 | [27 种信号条件](docs/STRESS.md) · [分别考察两种传感器的噪声](docs/NOISE.md) | [扰动结果](results/stress/summary.csv) · [沿用原阈值时的表现](results/transfer/summary.csv) |
| 计算开销 | [交错计时与内存测量](docs/COST.md) | [首次测量](results/cost/summary.csv) · [逐次计时](results/cost/timings.csv) · [复测](results/cost_repeat/summary.csv) |

## 复算已有结果

以下命令均在 `advanced/` 目录中执行。只想阅读报告和查看错例，可以直接下载[完整版 HTML](reports/REPORT.html)、[小组章节 HTML](reports/TEAM.html) 或 [EXPLORE.html](EXPLORE.html)，再用本地浏览器打开。三个文件都已内嵌图表，GitHub 的代码预览无法操作交互页面。

用 Python 3.10 或更高版本的标准库即可离线核对文件和主要结果。校验会逐项比对 `SHA256SUMS`，离线包还会检查 `OFFLINE.sha256`。如需改稿，请另存一份副本，保留原文件供校验。

```bash
python3 run.py verify
```

运行测试、数值复算、推断或重训，建议新建 Python 3.12 虚拟环境。若在 Apple Silicon Mac 上复现本次实验，请将下方的 `requirements.txt` 换成 `requirements-mac-arm64-py312.txt`，以使用相同的 OpenBLAS 构建版本。Linux 需安装 LightGBM 可用的 OpenMP 运行库。Windows 命令提示符下用 `.venv\Scripts\activate` 激活环境。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py test
python run.py evaluate
```

`test` 检查输入格式、窗口配对、训练集和验证集是否包含同一受试者，以及程序如何处理异常信号。`evaluate` 先执行 `verify`，再从逐窗预测、分类分数和两轮计时记录复算结果。两项都可离线运行，无需重新训练。

## 从原始数据重训

```bash
python run.py reproduce --out runs/full -j 2
python run.py compare --work runs/full
```

1. 每次运行请给 `--out` 指定一个**尚不存在的目录**。完整实验约需 2 GiB 空间存放中间文件。内存有限时可改用 `-j 1`。程序将常用的 BLAS 和 OpenMP 库设为单线程。
2. 程序优先读取 `inputs/uci240.zip` 和 `inputs/uci341.zip`。缺少文件时会从 UCI 下载并[校验 SHA-256](validation/sources.json)。如果两份 ZIP 已保存在其他目录，可给 `reproduce` 添加 `--data /path/to/inputs`。该目录必须同时包含两份文件。
3. `reproduce` 从原始信号构造两组三秒窗，按不同的受试者分组拟合最终分类器，共 32 次，随后完成校准、微运动分析、固定核函数对照、同起点比较、信号扰动和计算开销测量。
4. `compare` 另外在官方特征表上重训线性 SVM，逐行核对预测，再比较新旧分数和结果表。合入原仓库后，可给 `compare` 添加 `--upstream ..`，直接核对特征值、受试者、标签、分组及每个窗口上判错的模型数。不同机器的耗时、内存占用及浮点数值可能有差异。

第三至第七阶段的候选模型搜索、逐人留一和重新分组实验沿用已保存的预测，只重新计分。重训程序不加载原仓库权重，也不把旧预测或受试者编号作为分类特征。若需从各阶段原工程重新提取预测，见[归档导出方法](docs/EVIDENCE.md)。

只需重建最终分类器和校准器时，给 `reproduce` 和 `compare` 都加上 `--models-only`。

```bash
python run.py reproduce --out runs/core --models-only -j 2
python run.py compare --work runs/core --models-only
python run.py predict --work runs/core --track raw3 --window examples/raw3_window.csv --method branch --target 95
```

## 预测单个窗口

使用含权重的离线包时，可直接运行下列示例。使用仓库代码时，请先重训，然后在命令中加上 `--work runs/core` 或 `--work runs/full`，使模型权重和置信度阈值来自同一次训练。

```bash
python run.py predict --track raw3 --window examples/raw3_window.csv
python run.py predict --track raw3 --vector examples/raw3_vector.csv
python run.py predict --track bridge --window examples/bridge_window.csv --method branch --target 95
```

`--window` 读取无表头的 CSV，共 150 行、6 列，每列都是有限数值。前三列是含重力的 X、Y、Z 轴加速度（g），后三列是 X、Y、Z 轴角速度（rad/s）。若任意一列全为零，程序会报错并停止。针对缺轴情况训练的逻辑回归只用于模拟故障实验。

`--vector` 读取一行按 [Flex561 列定义](docs/schema/raw3_train_columns.csv) 计算的 561 个特征。官方特征表的列数相同，程序无法凭长度识别两者，请勿将官方特征行用作输入。示例目录提供了同一窗口的信号和特征向量。

程序输出类别编号 `label`（1–6）、中文活动名称 `activity` 和校准后各类概率中的最大值 `confidence`。默认采用全局温度缩放（`--method temp`），也可选择分支校准（`--method branch`）。`--target` 支持 90、95、98、99、100，默认为 100，即每个有效窗口都给出判断。`accept=false` 表示暂缓判断，输出中仍保留原预测标签，便于复核。

## 重新生成图表和报告

脚本读取仓库中已发布的结果表。若更换数据，还需核对报告正文和图注中的数字。

```bash
python run.py figures --out runs/figures
python run.py dashboard --out runs/viewer
python run.py reports --out runs/text
python tests/check_publication.py
python -m pip install -r requirements-publish.txt
python run.py reports --out runs/print --pdf
python src/render.py figures runs/png
python tests/check_viewer.py EXPLORE.html --results results
```

渲染 PDF、PNG 及运行查看器测试需要 Playwright、Chrome 或 Chromium 和中文字体。可用 `python -m playwright install chromium` 安装浏览器。渲染程序可通过环境变量 `HAR_CHROME` 指定可执行文件。测试脚本使用 `--chrome /path/to/chromium`。

两份报告各按正文中首次出现的顺序编号。完整报告为图 1–20，小组章节为图 1–7。小组章节的 Word 编辑稿单独排版，图号与该章节的 Markdown、HTML 和 PDF 一致。SVG 文件名保留原编号，可查[图号与文件名对照表](docs/FIGURES.md)。[离线查看器说明](docs/VIEWER.md) 给出了筛选错例和导出表格的操作步骤。
