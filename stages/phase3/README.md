# 第三阶段　手机何时能认准动作，何时应该暂缓判断？

[各阶段复核方法](../README.md) · [训练代码](src/) · [结果文件](results/) · [图表](figures/) · [课程报告](../../report/HAR23.pdf)

> 这里保留第三阶段的实验记录。下文的独立报告、交互网页和模型文件指当时的交付包，仓库保留实验代码、输入说明、结果和插图。

[答辩提纲](DEFENSE.md) · [实验计划](PROTOCOL.md) · [补充分析记录](EXPLORATION.md) · [结果索引](INDEX.md) · [核验记录](VALIDATION.md)

项目承接 [honnaqiste/har_project 的 24d1b1c](https://github.com/honnaqiste/har_project/tree/24d1b1cac7c00d6570cec17a5f08ab8599708e2a)。沿用 pzjs 的模型参数和 MuxxPedri 的分析口径、五折人员表与归档预测。本目录可以独立使用，也可作为原仓库根目录下的 `phase3/`。未改动前两阶段。研究材料包含 AI 辅助开发和分析，请按课程要求注明来源。

## 先看结论

主实验为严格 3 秒、561 维、稳定六类，使用 21 名开发被试的嵌套留人预测，合计 6,191 窗。个人 Macro-F1 先对每人内部六类等权，再对人等权。所有置信区间用人作重采样单位，基于 10,000 轮配对重采样，仅描述固定预测的不确定性。

| 研究问题 | 预先指定的比较 | 估计值 | 95% 区间 |
|---|---|---:|---:|
| 融合能否改进分类 | 软投票减 SVM，逐人 F1 百分点 | +1.35 | +0.30 至 +2.76 |
| 置信度能否校准 | 温度缩放减原均值，逐人 NLL | −0.0900 | −0.1076 至 −0.0686 |
| 怎样挑出困难窗口 | 前二间隔减投票分歧，逐人 AURC | −0.01163 | −0.01943 至 −0.00537 |
| 旋转下是否更稳健 | 30° 六方向，联合增强减原 LR，逐人 F1 百分点 | +6.36 | +4.98 至 +8.19 |

![效果与区间](figures/12_intervals.png)

- **全量六分类**的软投票答对 5,900/6,191 窗，准确率 95.30%。训练内以覆盖 90% 为目标，实际回答 5,658 窗，答对 5,555 窗，已答正确率 98.18%。暂缓 533 窗中有 188 个原本错误。暂缓没有变成第七个训练类别。
- **强对照**为 LightGBM。软投票较它仅高 0.005 个逐人 F1 百分点，区间覆盖零。在同为 90% 的回答预算下，两者已答错误率分别为 1.56% 和 2.37%。全曲线上的个体优势并不一致。
- **负结果**包括加入姿态支持距离反而使拒识效果变差、单独加噪不能替代旋转增强，以及联合增强在整轴失效时平均退步。针对单轴严格全零的备用 LR 达到 92.92% 逐人 F1，尚未验证真实故障。
- **历史复核**使用另外 9 人。严格 3 秒软投票全量准确率 96.08%，原表软投票为 96.71%。两者同源，且在早期工作中已被观察，不能当作全新外部盲测。上游归档硬投票为 96.81%，本轮重训为 96.71%，差异见报告第 15 页。

## 双击即可查看

- `REPORT.pdf` 和 `REPORT.html` 是固定版本，包含 13 张矢量研究图与参考链接。需要单图时从 `figures/` 取 PNG 或 SVG。
- `EXPLORE.html` 是自包含页面，无需联网或启动服务。可手选 31 个非空组合、切换校准器、按人查看暂缓代价，或切换全部 37 个传感器场景。初始页面为严格 3 秒开发集。手动阈值仅作教学，不参与论文选模。
- `results/` 含逐窗预测、错例、阈值、增强与故障结果。逐人结果请用 `people.csv`，不要把重叠窗当独立抽样。

## 环境与运行

使用 CPython 3.12。实测 macOS Apple Silicon，NumPy 使用 OpenBLAS 构建，scikit-learn 自带 OpenMP。其他平台使用通常的 PyPI 轮子。若系统没有可用 OpenMP 运行库，需先满足 LightGBM 的运行依赖。重新画图需系统有苹方、冬青黑体、思源黑体或其他完整中文字体，可用环境变量 `HAR_FONT` 指定 Matplotlib 能识别的字体族名。

从本目录执行。任选适合平台的依赖文件。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

在 Apple Silicon 的 Python 3.12 环境中，如需与本次运行的数值后端一致，把最后一行换为 `python -m pip install -r requirements-mac-arm64-py312.txt`。在 Windows 可直接用 `.venv\Scripts\python.exe` 代替激活后的 python。具体依赖与实际运行记录见 [env.json](results/env.json)。

```bash
python run.py test
python run.py verify
python run.py all --jobs 4
```

- `test` 运行合成数据单元测试。`verify` 只读核对已打包的原始数据、归档预测和汇总表，不需要训练缓存。
- `all` 从原始数据重建两个特征矩阵、52 组基模型、二级预测、扰动、故障、补充实验、校验、交互页和图。默认在 `runs/时间戳/` 新建一套结果。可用 `--out 新目录` 指定不存在的路径。原报告、原始结果表不被覆盖。工作进程数默认 4，内层数值库每进程 1 线程。每次完整复跑建议预留 3 GB 空间，低内存机器用 `--jobs 1`。
- 独立 ZIP 附两份原始 UCI 数据，不需要重新下载。如果只把 Git 可跟踪的文件移到其他机器，`inputs/*.zip` 默认被忽略，可运行 `python run.py all` 自动下载到新运行目录，再在新目录执行 `verify`。压缩包在读入前校验 SHA-256。两份上游 CSV 必须保留原始字节。
- `python run.py figures` 从保存的结果重新画图，`python run.py dashboard` 重制交互页，会更新对应派生文件。人工撰写的报告与本轮数值绑定，复跑不会把原文自动套用到新结果。报告生成源为 `src/paper.py` 和 `src/paper.css`。如需重排本版，可在本目录运行 `python src/paper.py`，再用装有 Playwright 及 Chrome 的环境运行 `python src/print_report.py`。可用 `HAR_CHROME` 指定 Chrome 或 Chromium 可执行文件路径。报告导出不影响实验。
- 各步骤可从 `run.py` 的 full 函数查到。分类和概率评估都使用 CPU。库版本、底层矩阵运算和浮点并列处理可能影响部分预测。复现检查记录了本机同环境二次运行的结果。

## 输入一个新窗口

```bash
python run.py predict --input examples/answer.csv
python run.py predict --input examples/defer.csv
python run.py predict --input examples/accX.csv
```

CSV 无表头，150 行 × 6 列，采样 50 Hz。先三轴加速度计（g，保留重力），再三轴角速度（rad/s）。例子依次取严格 3 秒历史复核第 1、14 窗以及第 1 窗人工屏蔽加速度 X 轴。首个示例为站立，第二个会暂缓，第三个走缺轴模型。输入顺序、单位与安装坐标必须一致。

这是可检验的推理原型。每次用本机环境重拟合，不加载外部模型文件。首次运行会产生本地特征缓存。正常输入采用五模等权、温度与间隔规则。单轴零值输入采用相应备用 LR，多轴全零则暂缓。压力实验的干净对照为 LR，推理示例的无故障路径使用五模，不能将两者描述为同一条端到端部署评估。对新数据须在对应环境重训并校验阈值。没有实时设备接口。

## 数据与既有工作的界限

- [源仓库模型定义](https://github.com/honnaqiste/har_project/blob/24d1b1cac7c00d6570cec17a5f08ab8599708e2a/analysis/common.py)提供固定配置，[人员表](https://github.com/honnaqiste/har_project/blob/24d1b1cac7c00d6570cec17a5f08ab8599708e2a/analysis/results/subject_folds.csv)及[归档预测](https://github.com/honnaqiste/har_project/blob/24d1b1cac7c00d6570cec17a5f08ab8599708e2a/analysis/results/predictions.csv)以快照保存在 inputs。归档预测只作历史比较，未输入训练。未给原仓库附加新许可。
- 提取器和数据准备来自此前为本题独立完成的 HAR23 本地实现，本次适配为独立路径。统计量定义见 [FEATURES.md](FEATURES.md)。第 41 至 43 列在重提路线对应三轴重力均值。三秒特征与原表不能混用。
- Reyes-Ortiz、Anguita 等的 [UCI 240，2013](https://doi.org/10.24432/C54S4K) 与 [UCI 341，2015](https://doi.org/10.24432/C54G7M) 按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 标注来源。保留原始包，派生工作包括切窗、特征、模拟扰动和结果表。数据提供者未为本项目背书。下载地址和散列见 [sources.json](results/sources.json)。
