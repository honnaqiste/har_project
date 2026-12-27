# 人体活动识别 · 第六阶段

[各阶段复核方法](../README.md) · [训练代码](src/) · [结果文件](results/) · [图表](figures/) · [课程报告](../../report/HAR23.pdf)

> 这里保留第六阶段的实验记录。下文的独立报告、交互网页和模型文件指当时的交付包，仓库保留实验代码、输入说明、结果和插图。

**单个三秒窗，561 项统计量，六类全覆盖。** 显式区分固定模型、嵌套选择、独立留人重训和历史复核。前期材料只作为设计参照、分组依据和预测核对来源。程序无需访问原仓库及第三至第五阶段目录。

[答辩提纲](DEFENSE.md)　[复核记录](VALIDATION.md)　[结果索引](INDEX.md)　[列定义](FEATURES.md)

## 最关键的结果

| 模型与角色 | 主线五折 6191 窗 | 其中坐站互判 | 2013 重接五折 6752 窗 | 主线历史九人 2502 窗 |
|---|---:|---:|---:|---:|
| 第五阶段 VFlat，直接六分类 | 98.26% · 108 错 | 80 | 97.88% | 98.56% |
| 第五阶段 Spectrum，固定方案 | 98.69% · 81 错 | 76 | 98.42% | 99.28% |
| 第五阶段 VNested，嵌套方案 | 98.64% · 84 错 | 78 | 98.40% | 99.28% |
| 第六阶段 ABC，首轮指定 | 98.69% · 81 错 | 76 | 98.40% | 99.12% |
| 第六阶段 QSmooth，直接六分类 | 98.30% · 105 错 | 66 | 97.90% | 98.12% |
| **Quartet，开发筛选后固定** | **99.0632% · 58 错** | **53** | **98.59%** | **99.24%** |
| Compact，嵌套选 9 项 | 99.0309% · 60 错 | 55 | 98.52% | 99.28% |
| Nested，嵌套选 182 项 | 98.9339% · 66 错 | 61 | 98.53% | 99.24% |

**最值得展示的是坐站互判减少了 30.3%。** 主线固定式对 Spectrum 纠正 32 窗，新增 9 错。动态 5 错未变。按人配对重抽 2 万次，准确率差为 +0.372 个百分点，描述性 95% 区间为 +0.203 至 +0.554。主线 5 个增强种子各错 58、59、58、60、58 窗。独立重训的逐人留一为 6129 / 6191，即 98.9985%，严格计算离过线差一窗。

**结论范围**　主线沿用第五阶段从 UCI 341 连续标注重取的三秒窗。另在 UCI 240 公开的 128 点六轴片段间核对完全连续后重接到 150 点。保留了两个来源原有的 21 位开发人与 9 位复核人，两条路线涉及同一批人。未取得老师另发的精简包。按“561 维统计特征”允许重算等维表示的解释做实验，Q561 与官方预制 561 列并不通用。固定第五阶段 S561 的 OldNested 错 83 窗。若指定只能用课程固定列，不能把 Q561 的 99.0632% 当作该条件成绩。

**研究顺序**　先看 [开发前约定](PROTOCOL.md)，再看 [后续探索](EXPLORATION.md) 和 [模型锁定后对照](MECHANISM.md)。首轮 ABC 的预设比较持平。后来才决定采用 Quartet。Compact 和 Nested 分别在每一外折的训练人中重新选择。候选池设计受开发观察影响。九人是已被前期工作评估过的历史人群。全开发模型对主线九人比 Spectrum 多错 1 窗，重接九人少错 1 窗。没有以这些复核数字重选模型。

## 如何复查

轻量包和完整包均可离线打开报告和交互页。用支持 DecompressionStream 的现代浏览器打开 EXPLORE.html，选中“静坐与站立”，再对比“纠正”“新增”“两者都错”。点击受试者可以追查错误集中在哪些人。列表按可见的两个模型筛选，保留每类发生错误的窗口。交互页含 14 个模型、两个来源及两个分区，可导出逐窗 CSV 或原始 150 × 6 时序。

解压后先在目录内运行以下两项，只需 Python 3.12 标准库。勿用 -O。所有实验证据均随包保存。

```sh
python3 run.py check
python3 audit.py
```

第一项逐文件核对 SHA-256。第二项直接从每窗类别重新计算 1,104 行指标、464 个配对比较，检查复验、列位、分折、选择锁和扰动统计。锁定部分文件及日期是本地记录，没有第三方可信时间戳。需要重训时解压一份新的副本。运行会更新结果和清单中已列出的产物，原始清单用于检查未重写的交付版本。

## 推断与环境

实验使用 Python 3.12、CPU 和 scikit-learn，无需 GPU、外部预训练模型或第五阶段环境。下列命令在 macOS Apple Silicon 上使用带校验的 NumPy wheel。其他平台改用 requirements.txt。若使用标准 venv，等价地用环境内的 pip 安装相同清单即可。

```sh
uv venv --python 3.12 .core
uv pip install --python .core/bin/python -r requirements-mac-arm64-py312.txt
.core/bin/python run.py test
```

完整包已含四个 NPZ 模型和两份 UCI 源数据。轻量包省去这些文件，可先运行以下两行补齐。只有源数据缺失时才访问 UCI，下载内容按散列值核对。两条路由只用各自的开发人员拟合。

```sh
.core/bin/python run.py prepare
.core/bin/python run.py export
```

导出统一使用 run.py export。它调用 src/export.py，以锁定训练计算中相同的矩阵顺序写出支持向量。保留在锁定快照里的旧导出入口仅供追溯。随后可用以下命令验证三秒窗和预计算特征得到相同类别。

```sh
.core/bin/python src/serve.py --track raw3 --window examples/raw3_150x6.csv
.core/bin/python src/serve.py --track raw3 --features examples/raw3_Q561.csv
.core/bin/python src/serve.py --track bridge --window examples/bridge_150x6.csv
.core/bin/python src/serve.py --track bridge --features examples/bridge_Q561.csv
```

原始输入为无表头 CSV，恰好 150 行，列顺序为加速度 x/y/z（g）及角速度 x/y/z（rad/s），50 Hz。特征模式接受无表头的 N × 561 行 CSV，必须使用本阶段 Q561 的列顺序、定义及单位。输出为编号、活动和六个决策分数，按 1 步行、2 上楼、3 下楼、4 静坐、5 站立、6 躺卧排列。分数未做概率校准。样例来自两个来源的首个坐站纠正窗，真值均为站立，见 [expected.csv](examples/expected.csv)。

默认预测 Quartet。可选 --model Compact、Nested、SplitHard、QuietHard、HybridSplitHard、HybridQuietSoft。Compact 与 Nested 此时使用在 21 人上最终选择的方案。五折成绩只能用每个外折单独训练得到。

## 复现实验

建议在新解压的副本执行。计算量大时用 --workers 1 降低内存占用。全套默认不包含可选的 PDF 打印和浏览器测试。

```sh
.core/bin/python run.py all --workers 2
.core/bin/python audit.py
```

| 子命令，按 all 的顺序 | 工作内容 |
|---|---|
| prepare | 校验输入、构造三秒窗、计算开发特征、增强与训练位置 |
| dev | 重训基准与单模型，生成单排除、双排除、三排除预测。写入每折选择表和两份锁 |
| review | 验证新锁，在九人上产生全部指定复核结果 |
| ablation | 锁定后重算两条路线四成员的机制消融 |
| noise | 对选择器做外层标签替换检查，模拟主线三档陀螺仪噪声 |
| repeat | 两条路线分别按 5 个种子与逐人留一重训 |
| export | 生成两条路线的全开发模型 |
| analysis | 聚合指标、配对重抽、残余诊断、条件配对、核验输入和模型回放 |
| test | 执行单元测试，其中一项需要随包附带或 dev 生成的选择锁 |
| publish | 生成 19 张图的 PNG 与 SVG、REPORT.html、EXPLORE.html |

使用各子命令可分步复现，例如 `.core/bin/python run.py dev --workers 2`。缓存只在当前目录 cache/ 下，个别步骤会复用已有缓存。不要跨版本复制缓存。首次运行 publish 需要 prepare 生成的原始窗口和有效中文字体。可用 HAR_FONT 指定系统可见的 Matplotlib 字体名。报告是这次记录的中文研究稿，图与部分表从结果计算，解释段落针对交付版本，参数或数据变动后需重新审核文字。

PDF 和网页验收额外使用本机 Chrome 或 Playwright Chromium。非默认位置通过 HAR_CHROME 指定。无 Chrome 时，可另安装 Playwright 的 Chromium。

```sh
uv venv --python 3.12 .print
uv pip install --python .print/bin/python playwright
export HAR_PRINT_PYTHON="$PWD/.print/bin/python"
.core/bin/python run.py pdf
.print/bin/python src/webtest.py
```

## 来源与署名

原项目 [honnaqiste/har_project](https://github.com/honnaqiste/har_project)。第五阶段 S561、旧分组和参考预测随包保留，新增第六阶段的建模、诊断、复验与报告。使用下列两份公开数据，依 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名。UCI 压缩包原样保留。本文的改动包括重新切窗、重接、特征提取、训练增强、诊断扰动与结果汇总。

- Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository.
- Reyes-Ortiz, J., Anguita, D., Oneto, L., & Parra, X. (2015). [Smartphone-Based Recognition of Human Activities and Postural Transitions](https://doi.org/10.24432/C54G7M). UCI Machine Learning Repository.

原论文的统计族可参照 [Anguita 等，ESANN 2013](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf)。分组风险与错窗重加权分别借鉴 [Sagawa 等](https://arxiv.org/abs/1911.08731) 和 [Liu 等](https://arxiv.org/abs/2107.09044)，具体实现采用本实验的线性模型与支持向量机。
