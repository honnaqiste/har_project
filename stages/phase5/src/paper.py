"""Chinese authored snapshot, with computed charts and tables for the recorded run."""

from pathlib import Path
import base64
import pandas as pd
from html import escape

root = Path(__file__).resolve().parents[1]
src = root / "src"


def rd(n):
    return pd.read_csv(root / "results" / f"{n}.csv")


def subset(name="summary", route="raw3", split="cv"):
    d = rd(name)
    return d[(d.track == route) & (d.split == split)]


def tab(head, rows, mark=(), kind=""):
    h = "".join(f"<th>{s}</th>" for s in head.split("|"))
    body = ""
    for i, row in enumerate(rows):
        if isinstance(row, str):
            row = row.split("|")
        cl = "em" if i in mark else ""
        body += f'<tr class="{cl}">' + "".join(f"<td>{s}</td>" for s in row) + "</tr>"
    return f'<table class="{kind}"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'


def pct(q):
    return f"{100 * q:.2f}"


def methods(ab, mark=(), route="raw3", split="cv"):
    a = subset("summary", route, split).set_index("model")
    rows = []
    for k, label in ab:
        v = a.loc[k]
        rows.append(
            [label, v.errors, pct(v.acc), pct(v.person), pct(v.worst), v.dynamic, v.sitstand]
        )
    return tab("模型|总错|准确率|逐人 F1|最低 F1|动态错|坐站错", rows, mark, "dense")


def fig(n, cap, short=False):
    path = next((root / "figures").glob(f"{n:02}_*.svg"))
    data = base64.b64encode(path.read_bytes()).decode()
    cl = "short" if short else ""
    return f'<figure class="{cl}"><img alt="{escape(cap)}" src="data:image/svg+xml;base64,{data}"><figcaption>图 {n}　{cap}</figcaption></figure>'


def blocks(x, tag="pair"):
    return f'<div class="{tag}">' + "".join(f"<div><b>{a}</b>{b}</div>" for a, b in x) + "</div>"


def metrics(*items):
    return (
        '<div class="metrics">'
        + "".join(f"<div><strong>{a}</strong><span>{b}</span></div>" for a, b in items)
        + "</div>"
    )


pages = []


def page(tag, title, lead, *contents):
    body = "".join(contents)
    i = len(pages) + 1
    pages.append(f"""<section class="{"cover" if i == 1 else ""}"><header><div><i></i> HAR　/　23　<span>第五阶段　跨人活动识别</span></div><div>3 s　·　561 维　·　6 类</div></header>
    <main><div class="tag">{tag}</div><h1>{title}</h1><div class="lead">{lead}</div>{body}</main>
    <footer><div>人体活动识别问题　　实验报告　　2026.12.24</div><div>跨人验证　 /　{str(i).zfill(2)}　—　TOTAL</div></footer></section>""")


a = subset().set_index("model")
cv = rd("raw3_cv_windows")
pair = subset("pairs")


def no(k):
    return int(a.loc[k, "errors"])


def conf(k, base="Final"):
    return pair[(pair.model == k) & (pair.baseline == base)].iloc[0]


def detail(p):
    return f"{100 * p.delta:+.2f} [{100 * p.lo:+.2f}, {100 * p.hi:+.2f}]"


def paired(k):
    p = conf(k)
    return f"纠正 {int(p.correct)} 窗，新增 {int(p.hurt)} 错"


def close():
    html = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>HAR 23 · 第五阶段 · 三秒窗口的跨人识别</title><style>'
        + (src / "paper.css").read_text()
        + "</style><body>"
        + "".join(pages).replace("TOTAL", str(len(pages)))
        + "</body></html>"
    )
    (root / "REPORT.html").write_text(html, encoding="utf8")


page(
    "结果摘要　/　未见受试者的六分类",
    "三秒活动识别<br><span>哪些提升能跨过 98%？</span>",
    "在相同的 6,191 个跨人验证窗口上，保持 561 维、重写 69 个冗余位置后，嵌套选择比第四阶段最终方案少错 76 个。原列方案只在开发集固定式中越线。",
    metrics(
        ("98.64%", "等维替换 · 嵌套选择"),
        ("97.56%", "原列 · 嵌套选择"),
        ("97.42%", "第四阶段最终方案"),
    ),
    fig(
        1,
        "主线窗口错误数。虚线左侧达到挑战目标。固定式在看过开发结果后确定，嵌套结果把每一外折的选模也计入。",
    ),
    """<h2>判断取决于题目怎样限定 561 维</h2>
<p>如果允许从当前三秒自行构造统计量，推荐等维替换版。固定式错 81 个，逐人留一重训也错 81 个。只用一个六分类 SVM，错 108 个。若要求逐列沿用第四阶段的定义，原列固定式错 121 个，嵌套选择却错 151 个，证据不足以支持稳定超过 98%。</p>
<aside><b>结论范围</b>　未收到课程专用精简包。两条路线均由公开信号重建，主线采用连续标注，另用 2013 信号复核。旧 9 人结果在早期阶段已知，不能作为首次盲测。所有模型对合格窗口逐一给出六类之一。</aside>""",
)
page(
    "01　/　数据契约与来源",
    "原表每窗只有 2.56 秒，怎样做到三秒？",
    "2013 年 UCI HAR 以 50 Hz 记录，每个原窗包含 128 点。题目要求每窗 150 点。主分析与 2013 复核都要求真实的 150 个采样时刻。[1–3]",
    fig(2, "示意为零基索引，右端不含。2013 线只从确认重叠的同一条信号取所缺的 22 点。")
    + tab(
        "数据与用途|开发人数|开发窗|复核人数|复核窗|步长",
        [
            "连续标注 · UCI 341|21|6,191|9|2,502|75 点",
            "精确重接 · UCI 240|21|6,752|9|2,690|原表 64 点",
            "原表 · 仅核验划分|21|7,352|9|2,947|64 点",
        ],
        [0],
    )
    + """<h2>主线如何截取</h2><p>在连续记录中仅取六类稳定活动，过渡段、跨界和不足一窗的尾部都不计入。标注首尾可能使用不同计数起点，按两种闭区间解释的交集取零基 [start, end)。每窗按加速度 XYZ（g）、角速度 XYZ（rad/s）组织。末点在 2.98 秒，采样区间长 3 秒。</p>
<h2>2013 复核怎样控制断点</h2><p>对同人同类的相邻原窗，逐点核对 total_acc、body_gyro 六轴的 64 点重叠，并要求后窗前缀唯一。开发有 7,072 对同人同类候选，320 对未连通。复核有 2,827 对候选，137 对未连通。两边均无歧义匹配。信号已经过发布方预处理，不能逆推未发布的采样细节。</p>
<aside>真值只用于构造稳定窗、训练与评分。两条路线共享人员，数据量和成绩均不能合并。识别任务以已切好的稳定片段为条件，没有检验连续流中的活动切换检测。</aside>""",
)
folds = cv.groupby("fold")
page(
    "02　/　评估设计",
    "让每一名外折受试者同时避开拟合与选择",
    "训练池含 21 人，沿用第四阶段人员分组。每次外层排除一整组，内层再排除一组。从输入归一化到超参数，均只用当轮训练人员。",
    fig(
        3,
        "以外折 1 为例。内层的四组折外预测合起来选配置，再用其余 4 组重训。交换外、内组时复用双排除拟合，始终只取指定验证组的行。",
    )
    + tab(
        "外折|留出受试者|窗数|阶段四最终|原列嵌套|等维嵌套",
        [
            [
                i,
                "、".join(map(str, sorted(z.subject.unique()))),
                len(z),
                *[int((z[k] != z.y).sum()) for k in ("Final", "Nested", "VNested")],
            ]
            for i, z in folds
        ],
        (),
        "dense",
    )
    + """<h2>用端到端错误数选模型</h2><p>每条路线有 5 个外层训练池、10 个双排除训练池、1 个全开发池。内层先最小化合并窗口错误数，平手时按逐人 Macro-F1 再按固定次序。原列池有 62 个动态、362 个坐站候选，含代数等价项。等维池各有 5 与 16 个。硬分组确定后，各支可改变的预测类别互斥，因此各支对错误数及各类 F1 的影响可分开优化。</p>
<aside><b>防泄漏边界</b>　不使用受试者号、时间、顺序、相邻窗或目标人分布来预测。旋转只增加拟合侧样本，预测不拒识。候选设计受到历史错例启发，嵌套验证能约束折内选择，仍无法消除研究者历次探索的影响。</aside>""",
)
page(
    "03　/　四组模型实验",
    "按相同窗口比较，先看模型在哪类动作失分",
    "同一条主线、相同受试者分组、100% 覆盖。四方向均已实跑。单模型、分支方案、外部预训练与改列方案保留各自身份。",
    fig(
        4,
        "按真实动态三类、静坐与站立互判、其余错分拆账。首轮多核、两项固定式采用多个分支。TabM 与 FT 取三种子分数均值，预训练项目在本地独立推断。",
    )
    + """<h2>两条基准都重新训练</h2><p>阶段四单模型 FlatAlign 使用统一的六分类核，错 209 个。最终方案 Final 以树分配组间分数，再独立区分动态三类、坐站两类，错 160 个。两者共同错 125 窗，其中 88 个涉及坐站互判。主线与 2013 线的旧模型均按原行号、人员、真值和预测核对。</p>
<aside>保持原列时，旋转增强的 TabM 是新神经与提升树对照中主线错误最少者，仍比 FlatAlign 多错 51 个。改列后，直接六分类 SVM 错 108 个，说明相当部分收益可脱离复杂分支保留。</aside>""",
)
page(
    "04　/　方向一 · 自适应多核",
    "跨人核对齐为什么没有降低错误数",
    "首轮只换 Final 的坐站专家。异人对齐多核错 184 个，比 Final 多 24 个。它还比简单等权多错 11 个。这个负结果保留为首轮主要比较。",
    fig(
        5,
        "各特征组在五个外折的权重。圆点为各折取值，横线为范围，右侧为均值。约 2.08% 是预设等权收缩产生的下限。",
    )
    + methods(
        [
            ("sBestGroup", "训练内最大权重单组"),
            ("sSparse", "取消等权收缩"),
            ("sAllPairs", "允许同人配对"),
            ("sCross", "异人配对 · 首轮"),
            ("sEqual", "等权多核"),
            ("Final", "阶段四最终"),
        ],
        [3],
    )
    + """<p>将 11 组原列及 1 组投影表示分别建 RBF 核。每名训练者每类抽 20 窗，取异人对，用同类 +1、异类 −1 作目标。相似度和目标分别中心化，非负最小二乘加岭项，系数为 Gram 平均对角的 0.08 倍。归一化后混入 25% 等权，核相加再交给 C=5 的 SVM。[4]</p>
<aside>夹角与重力合占约 57%。S16 的静态错误从 18 增至 37，而 S6 从 20 降到 16。训练人群上的相似度目标与新人的实际错误数并不一致。这里检验的是对齐加权实现，不能据此否定所有多核方法。</aside>""",
)
page(
    "05　/　方向二 · 表格神经网络",
    "训练损失持续下降，跨人错误仍有差距",
    "用同样的秩变换与受试者和类别的联合权重，比较普通 MLP、共享参数的 TabM 和按特征建词元的 FT-Transformer。轮数固定，外折从未用于早停。[5–6]",
    fig(
        6,
        "左图为带训练失活的交叉熵，纵轴为对数刻度，阴影覆盖 5 折 × 3 种子范围。右图三点分别表示单种子跨人错数，菱形为分数均值后的错数。",
    )
    + tab(
        "模型|可训练参数|轮数|三个种子分别错|均分错|准确率 %",
        [
            [
                title,
                f"{int(subset('learning').loc[subset('learning').model == k + '2305', 'parameters'].iloc[0]):,}",
                20 if k == "FT" else 28,
                " / ".join(str(no(k + str(i))) for i in (2305, 3305, 4305)),
                no(k),
                pct(a.loc[k, "acc"]),
            ]
            for k, title in [
                ("MLP", "MLP"),
                ("FT", "FT-Transformer"),
                ("TabM", "TabM"),
                ("TabMRot", "TabM + 旋转"),
            ]
        ],
        [3],
    )
    + """<h2>训练条件与成本</h2>
<p>MLP 为 192、128 两层。TabM 用 3 个宽度 192 的块和 8 条共享参数的预测路径，训练时平均每条路径的损失，推理取概率均值。FT 用完整 561 个连续特征词元，1 个宽度 32 的块、4 个头，键值长度压缩为原来的约 5.5%。这是紧凑配置。</p>
<p>三组种子为 2305、3305、4305。AdamW 配余弦衰减，初始学习率分别为 0.0015、0.0015、0.002，权重衰减 0.01，梯度范数截断 2。批量为 256、256、128。旋转组每轮看到两倍训练行，效果包含更多优化步数。</p>
<aside>给 TabM 加旋转后净少错 62 窗。原模型在 S16 错 41 个，增强后错 33 个。仅以训练损失或网络规模排序，都无法回答能否适应陌生受试者。</aside>""",
)
q = subset("pretrain")
page(
    "06　/　方向三与四 · 提升树和预训练",
    "提升树有收益，预训练没有夺回领先",
    "分开回答两个问题。轴方向扰动能否帮助树模型跨人泛化？在相同上下文预算下，预训练表格模型更适合主成分还是原始列子集？",
    "<h2>CatBoost 与 XGBoost 的成对对照</h2>"
    + methods(
        [
            ("Cat", "CatBoost"),
            ("CatRot", "CatBoost + 旋转"),
            ("XGB", "XGBoost"),
            ("XGBRot", "XGBoost + 旋转"),
            ("FlatAlign", "阶段四单模型"),
        ],
        [1, 3],
    )
    + """<p>两者按训练人及类别的联合频数倒数赋权。CatBoost 用 360 棵深度 6 的树，学习率 0.115，列采样 0.33。XGBoost 用 270 棵深度 4 的树，学习率 0.12，行、列采样为 0.86、0.4。均固定轮数和种子 2305，不读取验证集早停。[7–8]</p>
<p>旋转让两者分别少错 54 与 32 窗。CatBoost 的动态错误从 102 降至 78，静态错误从 246 降至 216。增强后的两者只差一窗，无法据此宣称哪种树结构占优。即使取较好的 293 错，与 FlatAlign 仍相差 84 窗。</p>
<h2>TabPFN-2.5 的两个固定上下文</h2>"""
    + methods([("PFN48", "训练内 PCA 48"), ("PFNSel", "训练内选 48 列")], [0])
    + f"""<p>561 项先经训练内秩变换。PCA 白化保留的方差为 {100 * q.pca_variance.min():.1f}% 至 {100 * q.pca_variance.max():.1f}%。选列版按六类轮换提名，每次降低与已选列高度相关的变量分数。两版均从每个训练人每类无放回抽 10 窗，每外折 960 或 1,020 行，两个估计器。所有待测行均评分，未按难度抽样。</p>
<p>两版使用本地相同检查点。抽取逆序小批与单窗复算，开发集最大分数差为 {q.max_diff.max():.2g}。主成分版少错 96 窗。PCA 与筛选利用全训练人员的合法信息，分类上下文只有抽取的行，两者应分开理解。</p>
<aside>检查点的预训练材料与该公开任务能否完全排除重叠，无法确认。结果单列，没有混入从零拟合方案。此处只评价这两种 48 维内部处理和上下文预算，不能外推至全量上下文。[9]</aside>""",
)
page(
    "07　/　原列扩展",
    "从 160 错到 121 错，筛选代价有多大？",
    "在开发集调低坐站核的复杂度，单这一项就把错误降到 143。随后加入姿态路由和方向、频率表示。全部候选放回内层后，最终只保留 9 个净纠正。",
    fig(
        7,
        "两条独立消融路径。蓝色与绿色分别为动态错、坐站互判，金色为其余。左右两列的新特征使用条件不同，不能跨栏拼接。",
    )
    + """<h2>先分动静，再判细类</h2><p>两条路线共用 492 个未变的列训练二分类核。判为静态后，以平均重力与设备 X 轴的夹角大于等于 67.5° 判躺卧，其他交给坐站专家。该经验阈值在观察开发倾角后确定，依赖手机佩戴方式。端到端评分计入误路由。</p>
<p><b>动态三类</b>　依训练动态窗的重力 X 与中位数之差，在第 70 至 90 百分位线性过渡。接近中间姿态时，用绕 Y 轴 ±15° 增强，加入 X 与 YZ 频带强度比。偏离较大时，用多轴增强和按跨人稳定性调整的特征，加入协方差沿重力方向的投影比。新增距离各占一半。</p>
<p><b>静坐与站立</b>　将包含方向频带与谱形的平滑高斯核同拉普拉斯型核的两组分数取均值。具体参数见模型索引。保留原路由、只改两个专家会错 126 个，仍未过线。</p>
<aside>固定原列版比 Final 少错 39 个。第一外折的内层选到单一俯仰增强动态专家，外折总错误反而从 34 增到 45。广泛搜索的最优点对训练人群很敏感。</aside>""",
)
page(
    "08　/　等维统计设计",
    "用 69 个冗余位置记录跨传感器关系",
    "三秒内，垂直加速度与水平转动在不同频率上怎样共同变化？原有统计量主要分别描述传感器。把可由其他列重算的统计量换掉，单窗输入仍严格为 561 维。",
    fig(
        8,
        "开发集实验 28 的 [8843, 8993) 点。真值为步行，Final 与原列固定式均判上楼，等维固定与嵌套均判步行。此例展示原信号，不能单凭肉眼确立机制。",
    )
    + tab(
        "可还原项|位置数|还原关系",
        [
            "模长信号的绝对均值|9|模长非负，等于同列序列均值",
            "时频信号能量|33|均方 = 均值² + 总体标准差²",
            "每套分带首块|27|75 × 频域均方 − 其余各块能量和",
            "合计|69|保留 492 列，69 个位置逐一替换",
        ],
        [3],
        "method dense",
    )
    + """<h2>新增列怎样得到</h2><p>用当前窗加速度均值的单位方向 u 估计重力方向。六通道分别去均值、乘 Hann 窗、计算 150 点实数 FFT 并按窗权之和缩放。沿 u 投影得到纵向分量，余量为横向分量。只取正频率的第 1–3、4–7、8–18 个频点，范围分别为 0.33–1、1.33–2.33、2.67–6 Hz。</p>
<aside>每带 6 个幅值、9 个比值和 8 个复相干分量，共 3 × 23 项。原列与新列没有拼成更宽的输入。模型内部可由同一个向量构造多个距离。两条路线四个分区的还原最大绝对差均小于 10⁻¹²。</aside>""",
)
page(
    "09　/　信号消融",
    "哪些信息帮助区分步行与上下楼？",
    "保持原有距离和核参数，分别用不同子集构成权重为 35% 的新距离。加入全部统计后动态错 5 个。去掉 24 个显式复相干分量，动态错增至 24 个，坐站互判只增加 3 个。",
    fig(
        9,
        "各行重新构造距离并拟合。子集表现不满足简单加法。首行完全不用新频谱距离。所有计数含模型路由带来的影响。",
    )
    + """<p>各带内两组复谱的归一化内积为 Σ⟨A, B⟩ / (‖A‖‖B‖)，取实部和虚部。计算横向加速度与横向角速度、横向加速度与 u × ω、纵向加速度与纵向角速度，以及残差与 u × ω 的关系。残差从横向加速度减去 (u × ω)/(i2πf)，只是小角度近似构造的统计量。</p>
<p>相位相关分量可反映两种运动的同步与领先关系。只看频带幅值时，动态错误反而高于不用新增距离。加入复相干项的联合表示对动态更有帮助。去掉高频带仅多 2 个动态错误，去掉低频带多 23 个。</p><h2>坐站的证据不同</h2><p>坐站只用低、中、高三个频带之一时分别错 111、109、114 个，均比完全不加新距离的 99 错更多。三带联合时降到 76 个。只用复相干项仍错 91 个，提示幅值和比值为静态动作提供了互补信息。</p>
<aside>删掉显式复相干项后，残差幅值仍可能隐含相位关系。因此结论只指这 24 列有增量贡献，无法证明相位是唯一原因。这里的“相干”是带内归一化复内积，未估计跨窗口的统计相干函数。</aside>""",
)
classes = subset("classes")
tabclass = []
for label, z in classes.groupby("label", sort=False):
    u = z.set_index("model")
    f, s = u.loc["Final"], u.loc["Spectrum"]
    tabclass.append(
        [
            label,
            int(s.n),
            pct(f.f1),
            pct(s.precision),
            pct(s.recall),
            pct(s.f1),
            f"{(s.f1 - f.f1) * 100:+.2f}",
        ]
    )
page(
    "10　/　分类错误结构",
    "动态类别接近满分，坐站仍占 76 个错例",
    "保持相同人员、窗数及类别顺序。等维固定式的合并 Macro-F1 达到 98.80%，逐人等权 Macro-F1 为 98.66%。模型只用当前窗口输出一个类别。",
    fig(
        10,
        "行是真值，列是预测，格内为窗口数，点为零。红色深浅按错分计数变化。躺卧一列中原有的 5 个静坐错例被消除。",
    )
    + tab("类别|样本|原 F1|新精确率|新召回率|新 F1|F1 变化", tabclass, [3, 4], "dense")
    + """<p class="small">表中指标为百分数，变化为百分点。六类按原顺序排列。静坐和站立合计 2,283 窗。</p>
<h2>错误究竟去了哪里</h2><p>真值为动态的错例从 39 降至 5，坐站互判从 116 降至 76，其他静态错误从 5 降至 0。剩余的 5 个动态错中，有 1 个步行窗在动静路由时就被错分。其余 4 个出现在步行、上下楼之间。</p>
<aside>第 4,529 行，S25、实验 51、[10643, 10793) 是重要反例。Final 判对了步行，两种新固定式都判成站立。只按真实类别把数据送入正确分支，会漏掉这种错误。</aside>""",
)
page(
    "11　/　个体差异",
    "总体提高了，仍有四名受试者错得更多",
    "在 21 名开发集受试者中，等维固定式相对 Final 改善 14 人、持平 3 人、退步 4 人。超过 98% 个体准确率的人数从 12 增至 17。",
    fig(
        11,
        "同一行表示同一个人，右侧按净纠正数排序。左图两个点重叠表示持平。人员编号从原始资料继承，并非连续的实验序号。",
    )
    + """<p>改善最多的是 S6、S16 和 S14，分别少错 16、14 和 13 个，合计占净改善的 54%。S15 多错 2 个，S1、S22、S29 各多错 1 个。总量提升没有覆盖到所有人。</p>
<p>等维固定式最低的个人 Macro-F1 为 S5 的 93.70%。S5 仍有 16 个错误，S6 有 15 个，S7 有 11 个。这三人合计占 81 个错例的一半以上。</p>
<aside>最终得分无法回答佩戴角度、设备固定松紧或动作风格究竟导致了多少错误。受试者差异是观察到的现象。查明原因需要独立测量佩戴位置，或让同一人按多种佩戴条件重复采集。</aside>""",
)
pairs_rows = []
for k, label in [
    ("Fixed", "原列固定"),
    ("Nested", "原列嵌套"),
    ("VFlat", "等维单模型"),
    ("Spectrum", "等维固定"),
    ("VNested", "等维嵌套"),
]:
    prev_model, r = conf(k, "FlatAlign"), conf(k)
    pairs_rows.append(
        [
            label,
            f"{prev_model.correct} / {prev_model.hurt}",
            f"{100 * prev_model.delta:+.2f}",
            f"{r.correct} / {r.hurt}",
            f"{100 * r.delta:+.2f}",
            f"{100 * r.relative:.1f}%",
        ]
    )
page(
    "12　/　配对不确定性",
    "比哪条基准好，区间有多宽？",
    "同一受试者的相邻窗口高度相关。以人为簇有放回重抽 20,000 次，每次保留其全部窗口，两个模型共享同一组人及重复次数。",
    fig(
        12,
        "横线为配对准确率差的 2.5% 和 97.5% 分位数。每轮用抽到的总窗数作分母。区间表达相对基准的不确定性，不能用作准确率必然高于 98% 的保证。",
    )
    + tab("方案|对单模 改/增|差值|对最终 改/增|差值|相对减错", pairs_rows, [4], "dense")
    + """<p class="small">“改/增”依次是改对原本判错的窗数和新增错数。差值为准确率百分点。相对减错以阶段四最终方案的 160 个错误为分母。</p>
<h2>改善是否只靠个别人</h2><p>等维嵌套方案净减少 76 错。逐次移除一人的已有预测，准确率差仍处在 +1.05 至 +1.32 个百分点。逐人 Macro-F1 的平均差为 +1.19 个百分点。原列嵌套方案的准确率差区间跨过零，逐人 F1 改善也只有约 0.01 个百分点。</p>
<aside>以上计算固定了已训练模型的折外预测。不同折复用了部分训练者，模型家族又受早期结果启发。区间不含整套搜索与重训的全部不确定性，也没有为大量探索比较校正。首轮预定方法的区间同样覆盖零。</aside>""",
)


def stresspage():
    v = rd("stress").set_index("model")
    rows = []
    for k, label in [("Final", "阶段四最终"), ("Fixed", "原列固定"), ("Spectrum", "等维固定")]:
        vals = [
            v.loc[f"seed_{410 + i}_{659 + i}" if k == "Final" else f"{k}_{410 + i}"]
            for i in range(5)
        ]
        g = subset("nonoverlap")
        q = g[g.model == k].sort_values("parity")
        rows.append(
            [
                label,
                " / ".join(str(int(j.errors)) for j in vals),
                pct(v.loc[k, "acc"]),
                *[pct(n) for n in q.acc],
            ]
        )
    page(
        "13　/　压力测试",
        "把随机旋转、受试者划分和窗口重叠分开检查",
        "一次只改变一个条件。两个新固定式分别进行 21 次逐人留一重训，以及 5 组旋转种子 × 5 个外折重训。重复实验不参与候选筛选。",
        fig(
            13,
            "模拟训练时设备方向的随机变化。A 到 E 的多轴种子为 410–414，俯仰种子为 659–663。右图每次从头拟合 20 人，在被留出的一人上评估。",
        )
        + tab("模型|五种子错误数|留一准确率|偶数窗 %|奇数窗 %", rows, [2], "dense")
        + """<h2>留一人重新拟合</h2><p>阶段四的 FlatAlign 与 Final 在该协议下分别错 197 和 153 个。原列固定式错 129 个，且五组种子中仅两组过线。等维固定式错 81 个，恰好等于五折总错。两个训练方案中发生错误的窗口可以不同，不能据此认定模型不受分折影响。</p>
    <h2>对半重叠的影响</h2><p>每个标注段的位置从 0 计。分别只取偶数和奇数窗口得到 3,251 窗与 2,940 窗，核验每个子集在同一实验内的起点间距至少 150 点。等维嵌套方案两组分别错 47 与 37 个，均通过 98%。两组彼此仍会重叠，不当作独立复现实验。</p>
    <aside>额外四组种子没有取代默认 A。等维固定式错误数范围为 73 至 84。旋转可改变边界附近的判定，但这五次均未改变是否过线的结论。</aside>""",
    )


stresspage()


def multi():
    z = [
        subset("summary", t, s).set_index("model")
        for t, s in [("raw3", "cv"), ("bridge", "cv"), ("raw3", "review"), ("bridge", "review")]
    ]
    rows = []
    for key, lab in [
        ("FlatAlign", "FlatAlign"),
        ("FlatAug", "FlatAug"),
        ("Final", "阶段四最终"),
        ("Fixed", "原列固定"),
        ("Nested", "原列嵌套"),
        ("VFlat", "等维单模型"),
        ("Spectrum", "等维固定"),
        ("VNested", "等维嵌套"),
    ]:
        rows.append([lab] + [f"{pct(m.loc[key, 'acc'])} / {int(m.loc[key, 'errors'])}" for m in z])
    return tab("方法|主线开发|2013 开发|主线复核|2013 复核", rows, [6, 7], "dense")


page(
    "14　/　同源复核",
    "2013 重接信号也支持等维替换",
    "第四阶段 2013 线上，按逐人 F1 领先的是 FlatAug，按窗口准确率领先的是 FlatAlign。两者都列出。每条路线独立重训，未把同一个人的信号算作两名受试者。",
    fig(
        14,
        "四个分区各有独立分母，点为窗口准确率。图中平面核统一取 FlatAlign。两组“21 人”以及两组“9 人”分别来自同一人群。",
    )
    + multi()
    + """<p class="small">每格为准确率 % / 错误窗数。四列样本量分别为 6,191、6,752、2,502 和 2,690。复核栏的“嵌套”表示由全开发池内层选出的固定配置，仅评估一次。</p>
<p>2013 开发线上，等维固定式比阶段四最终方案减少 91 个错误，动态少错 49 个，坐站互判少错 37 个。等维单模型为 97.88%，未达到目标。原列嵌套只比阶段四最终少错 1 个，原列固定式在 2013 线同样未过线。</p>
<aside>在两种来源下，等维嵌套对开发集的识别率均超过目标。信号预处理、起点、步长及合格窗集合同时变化，不能把两条路线之间的数值差归因于其中一个因素。</aside>""",
)
re = rd("raw3_review_windows")
row = []
for u, z in re.groupby("subject"):

    def err(k):
        return int((z[k] != z.y).sum())

    row.append(
        [
            f"S{u}",
            len(z),
            err("FlatAlign"),
            err("Final"),
            err("Fixed"),
            err("Spectrum"),
            f"{err('Final') - err('Spectrum'):+}",
        ]
    )
page(
    "15　/　九人历史复核",
    "每人都有改善，收益仍有集中性",
    "在本轮复核前记录了模型与选择文件的散列。21 人上重新训练，冻结后在 9 人上推断。原列固定式表现回落。等维固定式相对阶段四最终净减少 47 错。",
    metrics(
        ("99.28%", "主线等维 · 18 / 2,502 错"),
        ("97.12%", "主线原列 · 72 / 2,502 错"),
        ("99.11%", "重接等维 · 24 / 2,690 错"),
    )
    + tab("人员|窗口|四期单模错|四期最终错|原列错|等维错|净纠正", row, [2, 3], "dense")
    + """<p class="small">上表为连续标注主线。净纠正是阶段四最终的错误数减去等维固定式的错误数。S9 与 S10 合计贡献 32 个净纠正。</p>
<h2>窗口与人两个尺度</h2><p>相对 Final，改对 57 个，新增 10 个，同错 8 个。窗口准确率差为 +1.88 个百分点，按人配对重抽的 95% 区间为 +0.68 至 +3.56。去掉任意一人的已有预测后，差值在 +1.28 至 +2.07 之间。最低个人 F1 为 98.22%。</p>
<p>相对 FlatAlign，改对 50 个，新增 9 个。原列固定式比 FlatAlign 多错 13 个。这与开发集的相对排序相反。主线的内层胜者与对应固定式一致，复核时两列相同不构成两次独立成功。</p>
<aside>这 9 人曾被前期工作反复分析。冻结只能防止本轮再按复核结果改动，不能让它们重新成为盲测数据。若要声称能迁移到不同设备或新人群，仍需另采受试者并在测试前登记模型和分析方法。</aside>""",
)
page(
    "16　/　复现与结论边界",
    "答辩时应当把哪一个结果放在最前面？",
    "先说明 561 维是否逐列固定，再说明切窗规则和选模方式。数据来源、输入定义、开发评估与历史复核四个条件应与每个数字同时出现。",
    """<h2>建议口径</h2><p><b>允许自行设计 561 项统计量</b>　先报 21 人嵌套 98.64%，再报固定式 98.69%、9 人历史复核 99.28%。新表示是本阶段最重要的创新。单模型 98.26% 说明在主线上可用较简单的结构保留大部分收益。</p>
<p><b>只能沿用第四阶段各列</b>　先报 21 人嵌套 97.56%，将 98.05% 标为开发筛选结果。若教师另行指定课程精简包，需在指定包上按实际列名和采样长度重做。不能把上述数字移植到官方 128 点原表。</p>
<h2>复查一个结论</h2><p>先在 EXPLORE.html 选人员与错例，再用导出的无表头 150 × 6 CSV 调用 src/predict.py。发布模型使用全部 21 人训练，逐窗复现请选历史复核区。开发区是折外成绩，应使用对应折重训练。结果表和输入位置见 INDEX.md，完整环境与执行入口见 README.md。</p>
<h2>数据与方法来源</h2>
<ol class="refs">
<li>Reyes-Ortiz 等，2013。<a href="https://doi.org/10.24432/C54S4K">UCI 240 · Human Activity Recognition Using Smartphones</a>。官方分组、128 点原窗及惯性信号。</li>
<li>Reyes-Ortiz 等。<a href="https://doi.org/10.24432/C54G7M">UCI 341 · Smartphone-Based Recognition of Human Activities and Postural Transitions</a>。连续记录和标注。两数据源均按 <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> 署名，本研究重新切窗、增强、生成统计量及预测。</li>
<li>Anguita 等，2013。<a href="https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf">A Public Domain Dataset for Human Activity Recognition Using Smartphones</a>。原始统计设计参照表 2、3，三秒版实现自行定义。</li>
<li>Rakotomamonjy 等，2008。<a href="https://www.jmlr.org/papers/v9/rakotomamonjy08a.html">SimpleMKL</a>。提供多核背景，本研究使用异人配对的独立对齐实现。</li>
<li>Gorishniy 等。<a href="https://arxiv.org/abs/2410.24210">TabM</a>。使用 <a href="https://github.com/yandex-research/tabm">官方实现</a>，配置与论文全量调参结果区分。</li>
<li>Gorishniy 等，2021。<a href="https://arxiv.org/abs/2106.11959">Revisiting Deep Learning Models for Tabular Data</a>。FT-Transformer。</li>
<li>Prokhorenkova 等。<a href="https://arxiv.org/abs/1706.09516">CatBoost</a>。使用数值特征上的多分类提升树。</li>
<li>Chen 与 Guestrin，2016。<a href="https://arxiv.org/abs/1603.02754">XGBoost</a>。使用直方图算法。</li>
<li>Prior Labs。<a href="https://arxiv.org/abs/2511.08667">TabPFN-2.5</a> 及<a href="https://huggingface.co/prior-labs/tabpfn_2_5">检查点与许可说明</a>。本地课程研究，归档不含预训练参数。</li></ol>""",
)
close()
