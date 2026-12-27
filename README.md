# 题 23　智能手机传感器的人体活动识别

[课程报告（PDF）](report/HAR23.pdf) · [可编辑版（Word）](report/HAR23.docx?raw=1) · [报告与复核材料（ZIP）](report/HAR23-course.zip?raw=1)

根据手机记录的三轴加速度和三轴角速度，在步行、上楼、下楼、静坐、站立和躺卧六类活动中作出判断。每个窗口用 561 个统计特征表示。

| 成员 | 研究问题 | 实验与结果 |
|---|---|---|
| [honnaqiste](https://github.com/honnaqiste) | 五个分类器在官方特征表上表现如何？ | [基准实验](experiments/README.md) · [模型代码](src/) |
| [MuxxPedri](https://github.com/MuxxPedri) | 哪些活动最容易混淆？筛选或压缩特征后，结果有什么变化？ | [分析报告](analysis/REPORT.md) · [复现方法](analysis/README.md) |
| [10tenet10](https://github.com/10tenet10) | 重新提取三秒窗特征能纠正哪些误判？更换受试者或扰动信号后，改善能否保持？ | [第三至第七阶段](stages/) · [综合验证](advanced/) · [结果表](advanced/results/) |

署名与课程报告第 24 页一致。早期实验记录中的 `pzjs` 对应 honnaqiste，“第三位成员”指 10tenet10。

## 从原测试集追踪共同错例

在线性 SVM 判错的 119 个窗口中，有 77 个混淆了静坐和站立。五个模型共同判错的 26 个窗口里，25 个可以按原始起点补足三秒。重新提取特征并采用分层分类器后，模型判对了其中 23 个。其余两个窗口相邻，均来自同一名受试者下楼时的记录。

[离线查看器](advanced/EXPLORE.html)可以查到原测试文件的行号、各模型的判断和重新切窗的结果。下载 HTML 后用浏览器打开即可。图表数据和文件名见[插图索引](advanced/docs/FIGURES.md)。

## 官方表和三秒窗的区别

采样率为 50 Hz，官方特征表每行对应 128 点，即 2.56 秒。第三部分从六轴信号中提取 150 点，并重新计算 561 个统计量。两类输入的维度相同，列定义不同。比较准确率时请同时核对受试者、窗口起点和验证方式。

## 如何核对实验结果

在仓库根目录用 Python 3.10 或更高版本运行以下命令。两项检查只用标准库，无需重新训练。

```bash
python3 stages/verify.py
python3 advanced/run.py verify
```

第一条命令从前两部分留下的记录及第三至第七阶段的预测复算跨阶段结果。第二条命令核对综合验证中的逐窗判断、暂缓策略与扰动实验。课程报告中的图表和误判计数可按 [report/ 的说明](report/README.md)复核。

各部分使用独立的训练环境。重训三秒窗模型见[综合验证的运行说明](advanced/README.md)，各阶段的实验方案、图表、输入要求和重训步骤见[阶段索引](stages/README.md)。
