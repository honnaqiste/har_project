"""Rebuild all twenty SVGs from the published prediction and evaluation tables.

The plot width is 1,000 drawing units. At a final width of 165 mm one unit is
0.47 pt. Text stays editable. Shape, position and labels duplicate colour cues.
"""

from pathlib import Path
import html
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
INK, SUB, TICK, LIGHT = "#1b2229", "#48505a", "#919ba4", "#dce1e5"
BLUE, RED, GREEN = "#14649B", "#B24A21", "#00826b"
BLACK, WHITE = "#18202a", "#ffffff"
ACT = ["步行", "上楼", "下楼", "静坐", "站立", "躺卧"]
FILES = (
    "01_work 02_arch 03_shared 04_matched 05_factorial 06_evolution 07_intervals "
    "08_signal 09_matrix 10_people 11_segments 12_stability 13_calibration 14_risk "
    "15_coverage 16_stress 17_noise 18_transfer 19_fault 20_cost"
).split()


def read(k):
    return pd.read_csv(R / k)


def number(v):
    return f"{v:g}".replace("-", "−")


def linear(start, stop, left, right):
    def scale(v):
        return left + (right - left) * (v - start) / (stop - start)

    return scale


class Chart:
    """Common primitives and labelled axes. Coordinates reference the type baseline."""

    def __init__(self, key, title, h):
        self.key = key
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="{html.escape(title)}" '
            f'viewBox="0 0 1000 {h}" width="1000" height="{h}" '
            'font-family="Arial, PingFang SC, Noto Sans CJK SC, Microsoft YaHei, sans-serif">'
            f"<title>{html.escape(title)}</title>",
        ]
        self.rect(0, 0, 1000, h, WHITE)

    def text(self, x, y, s, align="start", size=18, bold=False, c=INK):
        self.parts.append(
            f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{c}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{align}">'
            f"{html.escape(str(s))}</text>"
        )

    def head(self, x, y, s, align="start"):
        self.text(x, y, s, align, 19, True)

    def panel(self, x, y, letter, title):
        self.text(x, y, letter, size=23, bold=True)
        self.head(x + 29, y, title)

    def line(self, x, y, u, v, c=TICK, w=1.2, dash="none"):
        self.parts.append(
            f'<line x1="{x:g}" y1="{y:g}" x2="{u:g}" y2="{v:g}" '
            f'stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>'
        )

    def rect(self, x, y, w, h, col, stroke="none", weight=1.2):
        if h < 0 or w < 0:
            raise ValueError("Negative area")
        self.parts.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" '
            f'fill="{col}" stroke="{stroke}" stroke-width="{weight}"/>'
        )

    def mark(self, x, y, c=BLUE, kind="circle", r=5.6):
        if kind == "circle" or kind == "open":
            self.parts.append(
                f'<circle cx="{x:g}" cy="{y:g}" r="{r:g}" fill="{c if kind == "circle" else WHITE}" stroke="{c}" stroke-width="1.9"/>'
            )
        elif kind == "square":
            self.rect(x - r, y - r, 2 * r, 2 * r, c)
        elif kind == "diamond":
            self.parts.append(
                f'<polygon points="{x - r - 1:g},{y:g} {x:g},{y - r - 1:g} {x + r + 1:g},{y:g} {x:g},{y + r + 1:g}" fill="{c}"/>'
            )
        elif kind == "cross":
            self.line(x - r, y - r, x + r, y + r, c, 3.4)
            self.line(x - r, y + r, x + r, y - r, c, 3.4)
        elif kind == "triangle":
            self.parts.append(
                f'<polygon points="{x - r - 1:g},{y + r:g} {x:g},{y - r - 2:g} {x + r + 1:g},{y + r:g}" fill="{c}"/>'
            )
        else:
            raise ValueError(kind)

    def curve(self, pts, col, w=2.6, dash="none"):
        points = " ".join(f"{x:.3f},{y:.3f}" for x, y in pts)
        self.parts.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="{w}" '
            f'stroke-dasharray="{dash}" stroke-linejoin="round" points="{points}"/>'
        )

    def xaxis(self, scale, ticks, y, gridtop=None, fmt=number):
        self.line(scale(ticks[0]), y, scale(ticks[-1]), y, INK)
        for v in ticks:
            x = scale(v)
            if gridtop is not None:
                self.line(x, gridtop, x, y - 1, LIGHT, 1)
            self.line(x, y, x, y + 6, INK)
            self.text(x, y + 27, fmt(v), "middle", 17)

    def yaxis(self, scale, ticks, left, right, fmt=number):
        for v in ticks:
            y = scale(v)
            self.line(left - 6, y, left, y, INK)
            self.line(left, y, right, y, LIGHT, 1)
            self.text(left - 11, y + 5.5, fmt(v), "end", 17)
        self.line(left, scale(ticks[0]), left, scale(ticks[-1]), INK)

    def ci(self, scale, y, row, color=BLUE):
        lo, hi = scale(row.low_pp), scale(row.high_pp)
        self.line(lo, y, hi, y, INK, 1.8)
        for x in (lo, hi):
            self.line(x, y - 5, x, y + 5, INK, 1.5)
        self.mark(scale(row.delta_pp), y, color, "square", 4.8)

    def save(self):
        (OUT / (FILES[self.key - 1] + ".svg")).write_text(
            "\n".join(self.parts) + "\n</svg>\n", encoding="utf8"
        )


def origin():
    a = Chart(1, "原测试集上五个基准模型的错误构成", 345)
    # Use the predictions archived by the second contributor, not the later refits.
    d = read("evidence/windows.csv.gz").query("track=='uci' and split=='review'")
    x = linear(0, 300, 162, 686)
    a.xaxis(x, range(0, 301, 50), 275, 65)
    a.text(424, 332, "误判窗口数", "middle")
    for j, (name, c) in enumerate(
        [("坐站互判", BLUE), ("动态活动间误判", "#8c9ca8"), ("其他", RED)]
    ):
        u = [160, 316, 544][j]
        a.rect(u, 12, 18, 15, c)
        a.text(u + 27, 26, name)
    for x0, tag in [(779, "坐站"), (885, "动态"), (992, "总计")]:
        a.head(x0, 26, tag, "end")
    for i, (key, label) in enumerate(
        [
            ("SVM", "线性 SVM"),
            ("LR", "逻辑回归"),
            ("LGB", "LightGBM"),
            ("RF", "随机森林"),
            ("KNN", "K 近邻"),
        ]
    ):
        y = 78 + i * 44
        p = d["archive_" + key]
        wrong = p != d.y
        ns = int((wrong & d.y.isin([4, 5]) & (p + d.y == 9)).sum())
        nd = int((wrong & (d.y <= 3) & (p <= 3)).sum())
        total = int(wrong.sum())
        a.text(6, y + 6, label)
        start = 0
        for n, c in [(ns, BLUE), (nd, "#8c9ca8"), (total - ns - nd, RED)]:
            a.rect(x(start), y - 10, x(start + n) - x(start), 20, c)
            start += n
        for x0, val in [(779, ns), (885, nd), (992, total)]:
            a.text(x0, y + 6, val, "end", 18, x0 == 992)
    a.save()

    a = Chart(2, "Flex_Far 的单窗分类路径", 380)

    def arrow(x1, y1, x2, y2):
        a.line(x1, y1, x2 - 9, y2, SUB, 1.65)
        a.parts.append(f'<path d="M{x2 - 10} {y2 - 5}l10 5-10 5Z" fill="{SUB}"/>')

    def box(x1, cy, width, t1, t2="", strong=False):
        h = 68 if t2 else 48
        a.rect(
            x1, cy - h / 2, width, h, "#eff5fa" if strong else WHITE, BLUE if strong else TICK, 1.45
        )
        a.text(x1 + width / 2, cy + (-5 if t2 else 6), t1, "middle", 18, True)
        if t2:
            a.text(x1 + width / 2, cy + 21, t2, "middle", 17, False, SUB)

    box(4, 171, 147, "六轴信号", "150 × 6")
    arrow(151, 171, 182, 171)
    box(182, 171, 142, "Flex561", "单窗统计量", True)
    arrow(324, 171, 355, 171)
    box(355, 171, 128, "动静分类", "SVM")
    a.line(483, 171, 516, 171, SUB, 1.65)
    a.line(516, 61, 516, 241, SUB, 1.65)
    for base, category in [(61, "动态"), (241, "静态")]:
        arrow(516, base, 581, base)
        a.text(548, base - 10, category, "middle", 17)
    box(581, 61, 178, "步态与频谱", "三分类", True)
    box(581, 241, 178, "重力方向", "区分躺卧")
    arrow(759, 61, 818, 61)
    box(818, 61, 176, "步行、上楼、下楼")
    a.line(759, 241, 785, 241, SUB, 1.65)
    a.line(785, 156, 785, 276, SUB, 1.65)
    arrow(785, 156, 818, 156)
    box(818, 156, 176, "躺卧")
    arrow(785, 276, 818, 276)
    box(818, 276, 176, "坐站分类", "微运动与姿态", True)
    a.line(906, 310, 906, 337, SUB, 1.65)
    a.parts.append(f'<path d="M901 332l5 10 5-10Z" fill="{SUB}"/>')
    a.head(906, 367, "静坐、站立", "middle")
    a.text(4, 336, "训练时，对加速度与角速度信号施加相同的旋转。")
    a.text(4, 365, "分类时仅读取当前窗口，不使用受试者编号或相邻窗口。")
    a.save()

    a = Chart(3, "原测试集上五个基准模型共同判错的 26 个窗口", 319)
    d = read("matched/shared5.csv").query("split=='review'").sort_values("row")
    assert len(d) == 26
    vals = [
        ("linear_Base", "基础特征 + SVM"),
        ("linear_Flex", "Flex561 + SVM"),
        ("Flex_Far", "Flex_Far"),
    ]
    for k, (lab, color, mark) in enumerate(
        [("正确", BLUE, "circle"), ("错误", RED, "cross"), ("无法重接", SUB, "open")]
    ):
        u = [511, 651, 805][k]
        a.mark(u, 16, color, mark, 6)
        a.text(u + 16, 22, lab)
    a.head(6, 22, "原测试集行号")
    for part in range(2):
        top = 56 + 135 * part
        subset = d.iloc[13 * part : 13 * part + 13]
        a.line(4, top + 9, 993, top + 9, TICK)
        for i, (key, lab) in enumerate(vals):
            a.text(6, top + 38 + 30 * i, lab)
        for j, row in enumerate(subset.itertuples()):
            x = 192 + 64.2 * j
            a.text(x, top, row.row, "middle", 17, True)
            for i, (key, _) in enumerate(vals):
                good = getattr(row, key) == row.y
                c, g = (BLUE, "circle") if good else (RED, "cross")
                if not row.eligible:
                    c, g = SUB, "open"
                a.mark(x, top + 32 + 30 * i, c, g, 5.9)
    a.save()


def matched():
    a = Chart(4, "同一起点的五组对照，误判率与错误数", 362)
    names = ["linear_Uall", "linear_Ukeep", "linear_Base", "linear_Flex", "Flex_Far"]
    labels = [
        "官方特征，全部训练窗",
        "官方特征，可重接训练窗",
        "三秒基础特征",
        "Flex561 + 线性 SVM",
        "Flex561 + 分层分类器",
    ]
    x = linear(0, 8, 249, 703)
    a.xaxis(x, [0, 2, 4, 6, 8], 289, 55)
    a.text(477, 350, "误判率（%）", "middle")
    a.head(4, 23, "训练条件")
    for i, (split, title, c, shape) in enumerate(
        [("cv", "开发五折", BLUE, "circle"), ("review", "原测试集", RED, "diamond")]
    ):
        x0 = [265, 475][i]
        a.mark(x0, 17, c, shape)
        a.text(x0 + 15, 23, title + ["（6,752 窗）", "（2,690 窗）"][i], size=17)
        a.head(844 + 144 * i, 23, ["五折错窗数", "测试错窗数"][i], "end")
    a.line(4, 40, 993, 40, TICK)
    d = read("matched/summary.csv").set_index(["split", "model"])
    for j, (name, label) in enumerate(zip(names, labels)):
        y = 68 + 47 * j
        a.text(6, y + 6, label)
        p, q = [d.loc[(s, name)] for s in ("cv", "review")]
        u, v = x(100 * p.errors / p.n), x(100 * q.errors / q.n)
        a.line(u, y, v, y, SUB, 1.7)
        a.mark(u, y, BLUE, "circle", 6)
        a.mark(v, y, RED, "diamond", 6)
        for k, row in enumerate((p, q)):
            a.text(844 + k * 144, y + 6, int(row.errors), "end", 19, j == 4)
    a.save()

    a = Chart(5, "四种特征在两种固定核下的五折错误数", 374)
    d = read("factorial/summary.csv")
    y = linear(0, 500, 300, 70)
    for i, t in enumerate(["raw3", "bridge"]):
        u = 5 + 500 * i
        a.panel(u, 23, "ab"[i], ["连续三秒窗", "重接三秒窗"][i])
        a.text(u + 7, 58, "错误数", size=17)
        a.yaxis(y, [0, 100, 200, 300, 400, 500], u + 62, u + 482)
        a.line(u + 62, 300, u + 482, 300, INK)
        for j, (col, shape, title, kernel) in enumerate(
            [(BLUE, "circle", "线性核", "linear"), (RED, "diamond", "RBF 核", "rbf")]
        ):
            q = d.query("track==@t and kernel==@kernel").set_index("view")
            pts = [
                (u + 107 + 109 * k, y(q.loc[v].errors))
                for k, v in enumerate(["Base", "S561", "Q561", "Flex561"])
            ]
            a.curve(pts, col, 2.2, "7 5" if j else "none")
            for k, (xx, yy) in enumerate(pts):
                a.mark(xx, yy, col, shape)
                if not j:
                    a.text(xx, 330, ["基础", "S561", "Q561", "Flex561"][k], "middle")
            z = u + 241 + j * 129
            a.line(z, 17, z + 30, 17, col, 2.3, "7 4" if j else "none")
            a.mark(z + 15, 17, col, shape)
            a.text(z + 40, 23, title, size=17)
    a.text(508, 366, "输入特征（均为 561 维）", "middle")
    a.save()


def progress():
    d = read("evidence/models.csv").query("track=='raw3' and split=='cv'").set_index("model")
    a = Chart(6, "各阶段模型在相同的 6,191 个窗口上发生的错误", 411)
    x = linear(0, 300, 145, 674)
    a.xaxis(x, range(0, 301, 50), 344, 49)
    a.text(409, 402, "误判窗口数", "middle")
    for j, (title, c) in enumerate([("静坐与站立互判", BLUE), ("其他误判", "#99a6b0")]):
        a.rect(146 + j * 215, 11, 19, 16, c)
        a.text(175 + j * 215, 26, title)
    for u, v in [(766, "坐站"), (860, "总计"), (991, "准确率")]:
        a.head(u, 26, v, "end")
    a.line(5, 41, 995, 41, TICK)
    for j, name in enumerate(
        ["LGB", "Weighted", "FlatAlign", "Final", "Spectrum", "Quartet", "Flex_Far"]
    ):
        r = d.loc[name]
        y = 66 + j * 42
        a.text(
            6,
            y + 6,
            ["LightGBM", "加权融合", "FlatAlign", "分层模型", "Spectrum", "Quartet", "Flex_Far"][j],
        )
        a.rect(x(0), y - 10, x(r.sitstand) - x(0), 20, BLUE)
        a.rect(x(r.sitstand), y - 10, x(r.errors) - x(r.sitstand), 20, "#99a6b0")
        for u, v in [(766, int(r.sitstand)), (860, int(r.errors)), (991, f"{r.acc:.2%}")]:
            a.text(u, y + 6, v, "end", 18, j == 6)
    a.save()

    a = Chart(7, "连续三秒窗的准确率差及按受试者配对重抽样的 95% 区间", 422)
    tab = read("evidence/pairs.csv")
    setting = [
        ("cv", "LGB", "Flex_Far", "LightGBM → Flex_Far"),
        ("cv", "VReg", "Spectrum", "VReg → Spectrum"),
        ("cv", "Spectrum", "Quartet", "Spectrum → Quartet"),
        ("cv", "NoIncrement", "Quartet", "Quartet 加入多尺度增量"),
        ("cv", "Quartet", "Flex_Far", "Quartet → Flex_Far"),
        ("loso", "Quartet", "Flex_Far", "Quartet → Flex_Far"),
    ]
    a.head(5, 24, "模型或特征变化")
    a.head(279, 24, "验证", "middle")
    a.head(991, 24, "准确率差 [95% 区间]", "end")
    a.line(5, 40, 995, 40, TICK)
    x = linear(-1, 7, 336, 742)
    a.xaxis(x, [-1, 0, 1, 2, 3, 4, 5, 6, 7], 350)
    a.line(x(0), 48, x(0), 349, SUB, 1.4, "6 4")
    for j, (sp, m, n, label) in enumerate(setting):
        r = tab.query("track=='raw3' and split==@sp and base==@m and model==@n").iloc[0]
        y = 71 + j * 49
        a.text(5, y + 6, label)
        a.text(279, y + 6, "五折" if sp == "cv" else "留一", "middle")
        a.ci(x, y, r)
        a.text(
            990,
            y + 6,
            f"{r.delta_pp:+.3f}  [{r.low_pp:.3f}, {r.high_pp:.3f}]".replace("-", "−"),
            "end",
            17,
        )
    a.text(539, 410, "准确率差（百分点）", "middle")
    a.save()


def mechanism():
    d = read("mechanism/paired.csv")
    a = Chart(8, "21 名受试者站立与静坐时的特征中位数之比", 376)
    for j, (m, label) in enumerate(
        [
            ("vertical_rms", "绕重力轴角速度 RMS"),
            ("horizontal_rms", "水平角速度 RMS"),
            ("quiet_ratio", "低波动时段的角速度比"),
        ]
    ):
        x0 = 4 + j * 332
        a.panel(x0, 23, "abc"[j], label)
        y = linear(-2, 4, 269, 55)
        a.yaxis(
            y,
            [-2, -1, 0, 1, 2, 3, 4],
            x0 + 43,
            x0 + 312,
            fmt=lambda v: ["¼", "½", "1", "2", "4", "8", "16"][v + 2],
        )
        a.line(x0 + 43, y(0), x0 + 312, y(0), INK, 1.4, "5 5")
        data = d[d.measure == m].copy()
        data["logratio"] = np.log2(data.stand / data.sit)
        frame = data.pivot(index="subject", columns="track", values="logratio")
        assert len(frame) == 21
        for i, r in enumerate(frame.itertuples()):
            px = x0 + 54 + 12.25 * i
            a.line(px - 2.5, y(r.raw3), px + 2.5, y(r.bridge), TICK, 1.35)
            a.mark(px - 2.5, y(r.raw3), BLUE, "circle", 3.4)
            a.mark(px + 2.5, y(r.bridge), RED, "diamond", 3.7)
        a.line(x0 + 43, 269, x0 + 312, 269, INK)
        for i in [0, 5, 10, 15, 20]:
            xx = x0 + 54 + 12.25 * i
            a.line(xx, 269, xx, 274, INK)
            a.text(xx, 294, str(frame.index[i]), "middle", 16)
    a.mark(32, 338, BLUE, "circle", 5)
    a.text(46, 344, "连续窗")
    a.mark(140, 338, RED, "diamond", 5)
    a.text(154, 344, "重接窗")
    a.line(249, 338, 290, 338, INK, 1.5, "5 4")
    a.text(301, 344, "站立与静坐相等")
    a.text(990, 344, "横轴为受试者编号，纵轴为站立 / 静坐（对数刻度）", "end", 17)
    a.save()

    a = Chart(9, "行是真实活动，列是预测活动。数字为窗口数，色深表示该行的误判比例。", 455)
    m = read("evidence/windows.csv.gz").query("track=='raw3' and split=='cv'")

    # The diagonal is neutral. One linear scale is shared across all off-diagonal cells.
    def tint(rate):
        w = min(rate / 0.10, 1)
        return "#" + "".join(f"{round(255 * (1 - w) + n * w):02x}" for n in [21, 92, 145])

    for j, k in enumerate(["LGB", "Flex_Far"]):
        x = 81 + 502 * j
        cm = pd.crosstab(m.y, m[k]).to_numpy()
        assert cm.shape == (6, 6) and cm.sum() == 6191
        a.panel(x - 77, 23, "ab"[j], ["LightGBM", "Flex_Far"][j])
        a.text(x + 392, 23, f"误判 {cm.sum() - cm.trace()} 窗", "end")
        for i, name in enumerate(ACT):
            a.text(x + 33 + 66 * i, 62, name, "middle", 17)
            a.text(x - 11, 107 + 51 * i, name, "end")
            for col, n in enumerate(cm[i]):
                xx, yy = x + 66 * col, 74 + 51 * i
                rate = n / cm[i].sum()
                a.rect(xx, yy, 66, 51, "#e3e6e9" if i == col else tint(rate), LIGHT, 1)
                a.text(
                    xx + 33,
                    yy + 32,
                    str(n) if n else "0",
                    "middle",
                    18,
                    i == col,
                    (WHITE if i != col and rate > 0.062 else INK) if n else "#89939d",
                )
    a.rect(12, 411, 21, 17, "#e3e6e9")
    a.text(44, 427, "正确分类")
    a.text(333, 427, "误判数占该行的比例", "end", 17)
    for j in range(100):
        a.rect(356 + 3.75 * j, 412, 4, 15, tint((j + 0.5) / 1000))
    for j in range(6):
        a.text(356 + j * 75, 449, str(2 * j) + "%", "middle", 16)
    a.text(987, 426, "行：真实类别　列：预测类别", "end", 17)
    a.save()


def people():
    v = read("evidence/people.csv").query("split=='loso'")
    a = Chart(10, "逐人留一时，Quartet 与 Flex_Far 的误判数之差", 426)
    x = linear(0, 20, 106, 970)
    for k, t in enumerate(["raw3", "bridge"]):
        d = v.query("track==@t").pivot(index="subject", columns="model", values="errors")
        base = 12 + 187 * k
        y = linear(-4, 8, base + 155, base + 35)
        a.panel(4, base + 9, "ab"[k], ["连续三秒窗", "重接三秒窗"][k])
        a.yaxis(y, [-4, 0, 4, 8], 80, 994)
        a.line(80, y(0), 994, y(0), INK)
        for i, (s, val) in enumerate((d.Quartet - d.Flex_Far).items()):
            if val:
                c = BLUE if val > 0 else RED
                a.rect(x(i) - 10, min(y(val), y(0)), 20, abs(val) * 10, c)
            else:
                a.mark(x(i), y(0), TICK, "open", 2.8)
            if k:
                a.text(x(i), 382, s, "middle", 17)
    a.text(523, 415, "受试者编号", "middle")
    a.text(991, 21, "误判数之差（Quartet − Flex_Far），正值表示错误减少", "end", 17)
    a.save()

    a = Chart(11, "第 6 号受试者两段静坐的逐窗判断", 349)
    cases = read("mechanism/s6.csv")
    for j, (start, g) in enumerate(cases.groupby("segment_start")):
        yy = 21 + 148 * j
        a.panel(5, yy, "ab"[j], f"片段起点 {int(start):,}，共 {len(g)} 个窗口")
        for i, method in enumerate(["Quartet", "Flex_Far"]):
            y = yy + 67 + 34 * i
            a.text(8, y + 6, method)
            for m, row in enumerate(g.itertuples()):
                x = 145 + 67.5 * m
                if not i:
                    a.text(x, yy + 36, row.row, "middle", 16)
                ok = getattr(row, method) == 4
                a.mark(x, y, BLUE if ok else RED, "circle" if ok else "cross", 6.3)
        a.line(6, yy + 46, 992, yy + 46, LIGHT)
    a.mark(642, 15, BLUE, "circle", 6)
    a.text(657, 21, "静坐")
    a.mark(767, 15, RED, "cross", 6)
    a.text(783, 21, "误判为站立")
    a.text(7, 328, "列号为开发集窗口编号。相邻窗口相隔 1.5 秒，各覆盖 3 秒。", size=17)
    a.save()

    a = Chart(12, "更换增强种子和人员分组后，Flex_Far 的五折准确率", 342)
    d = read("evidence/stress.csv").query("model=='Flex_Far'")
    for i, t in enumerate(["raw3", "bridge"]):
        u = 3 + i * 500
        a.panel(u, 22, "ab"[i], ["连续三秒窗", "重接三秒窗"][i])
        a.text(u + 475, 22, "准确率（%）", "end", 17)
        y = linear(98.2, 99.4, 243, 46)
        a.yaxis(y, [98.2, 98.6, 99, 99.4], u + 63, u + 475, fmt=lambda x: f"{x:.1f}")
        a.line(u + 63, y(99), u + 475, y(99), SUB, 1.5, "7 4")
        xs = [u + 105 + j * 82 for j in range(5)]
        for x, j in zip(xs, range(5)):
            a.text(x, 269, str(j + 1), "middle", 17)
        a.line(u + 63, 243, u + 475, 243, INK)
        for k, s in enumerate(["seed", "group"]):
            tab = d[(d.track == t) & d.check.str.startswith(s)].sort_values("check")
            assert len(tab) == 5
            for xp, r in zip(xs, tab.itertuples()):
                a.mark(
                    xp - 6 + 12 * k, y(r.acc * 100), [BLUE, RED][k], ["circle", "diamond"][k], 5.3
                )
    for x0, kind, col, label in [
        (20, "circle", BLUE, "更换随机种子"),
        (236, "diamond", RED, "重新划分受试者"),
    ]:
        a.mark(x0, 310, col, kind)
        a.text(x0 + 15, 316, label)
    a.line(480, 310, 515, 310, SUB, 1.5, "6 4")
    a.text(528, 316, "99%")
    a.text(990, 316, "横轴为各自的重复试验序号", "end", 17)
    a.save()


def calibration():
    a = Chart(13, "连续三秒窗的概率校准及高置信度误判", 336)
    d = read("calibration/summary.csv").query("track=='raw3' and split=='cv'").set_index("method")
    for j, (title, col, high, fmt) in enumerate(
        [
            ("逐人 NLL", "person_nll", 0.06, lambda v: f"{v:.4f}"),
            ("ECE（%）", "ece15", 1.8, lambda v: f"{v:.2f}"),
            ("高置信度误判数", "wrong99", 12, lambda v: f"{int(v)}"),
        ]
    ):
        u = 3 + 333 * j
        a.panel(u, 23, "abc"[j], title)
        y = linear(0, high, 250, 55)
        a.yaxis(y, [k * high / 3 for k in range(4)], u + 58, u + 319)
        a.line(u + 58, 250, u + 319, 250, INK)
        for i, (key, label, c) in enumerate(
            [("Raw", "原始", "#98a3ad"), ("Temp", "全局", RED), ("BranchMix", "分支", BLUE)]
        ):
            x = u + 105 + 84 * i
            v = d.loc[key, col] * (100 if j == 1 else 1)
            a.rect(x - 23, y(v), 46, 250 - y(v), c)
            a.text(x, y(v) - 10, fmt(v), "middle", 17)
            a.text(x, 277, label, "middle", 17)
    a.text(502, 323, "高置信度误判指最高置信度达到 99% 且预测类别错误的窗口。", "middle", 17)
    a.save()
    # Use every observed order statistic, including ties, in the empirical risk curves.
    d = read("calibration/windows.csv.gz").query("track=='raw3' and split=='cv'")
    errors = (d.y != d.pred).to_numpy()
    a = Chart(14, "不同置信度排序规则下的风险与覆盖率", 418)
    lines = [
        ("raw_conf", "原始分数", INK, "none"),
        ("gap", "前两名分差", GREEN, "3 4"),
        ("temp_conf", "全局温度", RED, "9 4"),
        ("branch_conf", "分支校准", BLUE, "none"),
    ]
    from calibrate import risk

    curves = [risk(d[k].values, errors) for k, *_ in lines]
    for j, (xlim, title) in enumerate([(0, "全部覆盖率"), (0.85, "高覆盖率区间")]):
        u = j * 502
        a.panel(u + 5, 23, "ab"[j], title)
        a.text(u + 475, 23, "已接纳窗口的错误率（%）", "end", 17)
        x = linear(xlim, 1, u + 65, u + 469)
        y = linear(0, 1, 273, 54)
        a.yaxis(y, [0, 0.2, 0.4, 0.6, 0.8, 1], u + 65, u + 469)
        ticks = [0, 0.2, 0.4, 0.6, 0.8, 1] if j == 0 else [0.85, 0.9, 0.95, 1]
        a.xaxis(x, ticks, 273, fmt=lambda v: str(round(100 * v)))
        a.text(u + 266, 333, "覆盖率（%）", "middle")
        for i, (_, label, c, dash) in enumerate(lines):
            v = curves[i]
            pts = [(x(z / len(v)), y(r * 100)) for z, r in enumerate(v, 1) if z / len(v) >= xlim]
            a.curve(pts, c, 2.5, dash)
            if j == 0:
                xx = 50 + i * 238
                a.line(xx, 383, xx + 54, 383, c, 3, dash)
                a.text(xx + 63, 389, label)
    a.save()

    d = (
        read("calibration/policy_class.csv")
        .query("track=='raw3' and split=='cv' and method=='branch' and target==95")
        .sort_values("label")
    )
    a = Chart(15, "各活动类别中暂缓判断的比例与数量", 353)
    x = linear(0, 15, 107, 667)
    a.xaxis(x, [0, 3, 6, 9, 12, 15], 287, 41)
    a.text(383, 346, "暂缓比例（%）", "middle")
    a.head(8, 23, "活动")
    a.rect(109, 10, 19, 14, RED)
    a.text(136, 24, "原来误判")
    a.rect(300, 10, 19, 14, "#8aabbe")
    a.text(328, 24, "原来判对")
    a.head(855, 24, "暂缓数 / 总数", "end")
    a.head(991, 24, "暂缓比例", "end")
    for i, r in enumerate(d.itertuples()):
        y = 61 + i * 39
        n = r.n - r.kept
        caught = n - r.deferred_correct
        rate = 100 * n / r.n
        a.text(8, y + 6, ACT[r.label - 1])
        edge = x(100 * caught / r.n)
        a.rect(x(0), y - 9, edge - x(0), 18, RED)
        a.rect(edge, y - 9, x(rate) - edge, 18, "#8aabbe")
        a.text(855, y + 6, f"{n:,} / {r.n:,}", "end")
        a.text(991, y + 6, f"{rate:.2f}%", "end", 18, i in [3, 4])
    a.save()


def stress():
    scenarios = dict(
        clean="无扰动",
        rot30="旋转 ±30°",
        noise2="噪声 2 mg",
        noise10="噪声 10 mg",
        noise50="噪声 50 mg",
        jitter8="抖动 ±8 ms",
        hold25="缺 25 点，前值",
        linear25="缺 25 点，插值",
        dead="单轴归零",
    )
    a = Chart(16, "两种模型受扰动后的准确率和逐人宏 F1 差值", 434)
    x = linear(86, 100, 168, 449)
    z = linear(-6, 9, 517, 768)
    a.panel(6, 24, "a", "窗口准确率（%）")
    a.panel(492, 24, "b", "逐人宏 F1 的平均差（百分点）")
    a.head(994, 61, "估计值 [95% 区间]", "end")
    for xx, m, k, c in [(170, "LightGBM", "open", SUB), (319, "Flex_Far", "circle", BLUE)]:
        a.mark(xx, 54, c, k)
        a.text(xx + 15, 60, m)
    a.text(517, 60, "Flex_Far 减 LightGBM", size=17)
    a.line(5, 75, 995, 75)
    a.xaxis(x, [86, 88, 90, 92, 94, 96, 98, 100], 395, 78)
    a.xaxis(z, [-6, -3, 0, 3, 6, 9], 395, 78)
    a.line(z(0), 76, z(0), 395, INK, 1.3, "5 4")
    d = read("stress/summary.csv").pivot(index="group", columns="model", values="acc")
    e = read("stress/paired.csv").query("comparison=='Flex_Far-LGB'").set_index("group")
    for i, (k, t) in enumerate(list(scenarios.items())[:-1]):
        y = 100 + i * 39
        a.text(5, y + 6, t)
        u, v = x(100 * d.loc[k, "LGB"]), x(100 * d.loc[k, "Flex_Far"])
        a.line(u, y, v, y, SUB, 2.2)
        a.mark(u, y, SUB, "open", 5)
        a.mark(v, y, BLUE, "circle", 4.5)
        r = e.loc[k]
        a.ci(z, y, r, BLUE if r.delta_pp > 0 else RED)
        a.text(
            994,
            y + 6,
            f"{r.delta_pp:+.2f}  [{r.low_pp:.2f}, {r.high_pp:.2f}]".replace("-", "−"),
            "end",
        )
    a.save()

    d = read("noise/seeds.csv")
    truth = read("evidence/windows.csv.gz").query("track=='raw3' and split=='cv'")
    a = Chart(17, "Flex_Far 在两种传感器受扰时的坐站误判率", 329)
    settings = [
        ("clean", "无扰动"),
        ("acc_only", "仅加速度计"),
        ("gyro_only", "仅陀螺仪"),
        ("joint", "两者同时"),
    ]
    for i, (_, s) in enumerate(settings):
        a.text(5, 83 + i * 51, s)
    a.head(5, 25, "Flex_Far")
    for j, (lab, col, title, c) in enumerate(
        [(4, "sit_to_stand", "静坐误判为站立", BLUE), (5, "stand_to_sit", "站立误判为静坐", RED)]
    ):
        n = int((truth.y == lab).sum())
        left = 139 + 437 * j
        x = linear(0, 35, left, left + 318)
        a.panel(left - 9, 25, "ab"[j], f"{title}（每次 {n:,} 窗）")
        a.xaxis(x, list(range(0, 36, 5)), 258, 48)
        a.text(left + 159, 317, "误判率（%）", "middle")
        for i, (key, _) in enumerate(settings):
            y = 77 + 51 * i
            r = 100 * d.loc[d.condition == key, col].mean() / n
            a.rect(left, y - 9, x(r) - left, 18, c)
            a.text(left + 410, y + 6, f"{r:.2f}%", "end", 18, r >= 15)
    a.save()

    d = read("transfer/summary.csv").query("rule=='branch'").set_index("group")
    a = Chart(18, "冻结阈值后，扰动条件下的实际覆盖率与接纳窗口错误率", 347)
    rows = ["clean", "jitter8", "linear25", "noise10", "rot30", "dead"]
    for i, k in enumerate(rows):
        a.text(5, 73 + i * 42, scenarios[k])
    for j, (col, label, ticks, c, kind) in enumerate(
        [
            ("coverage", "覆盖率（%）", [80, 85, 90, 95, 100], BLUE, "circle"),
            ("risk", "已接纳窗口的错误率（%）", [0, 5, 10, 15, 20, 25, 30], RED, "diamond"),
        ]
    ):
        left = 180 + 420 * j
        a.panel(left - 15, 24, "ab"[j], label)
        x = linear(ticks[0], ticks[-1], left, left + 292)
        a.xaxis(x, ticks, 306, 43)
        if j == 0:
            a.line(x(95), 42, x(95), 306, SUB, 1.6, "5 4")
        for i, k in enumerate(rows):
            y = 67 + i * 42
            v = 100 * d.loc[k, col]
            a.line(left, y, left + 292, y, LIGHT)
            a.mark(x(v), y, c, kind)
            a.text(left + 393, y + 6, f"{v:.2f}%", "end")
    a.save()

    d = (
        read("stress/scenarios.csv")
        .query("group=='dead'")
        .pivot(index="scenario", columns="model", values="acc")
    )
    a = Chart(19, "已知单个故障轴时三种模型的准确率", 393)
    a.head(6, 26, "归零轴")
    a.head(364, 26, "窗口准确率（%）", "middle")
    x = linear(0, 100, 158, 571)
    a.xaxis(x, [0, 20, 40, 60, 80, 100], 351, 47)
    names = [
        ("LGB", "LGB", SUB, "open"),
        ("Flex_Far", "Flex_Far", BLUE, "square"),
        ("SpareLR", "SpareLR", GREEN, "triangle"),
    ]
    a.line(4, 46, 997, 46)
    for j, (_, title, c, kind) in enumerate(names):
        xx = 645 + j * 124
        a.mark(xx - 19, 20, c, kind)
        a.head(xx - 4, 26, title)
    for i, s in enumerate(("aX", "aY", "aZ", "gX", "gY", "gZ")):
        y = 72 + i * 50
        a.text(6, y + 6, ("加速度计 " if i < 3 else "陀螺仪 ") + s[1])
        a.line(158, y, 571, y, LIGHT)
        if i == 3:
            a.line(4, y - 25, 997, y - 25, TICK)
        for j, (k, _, c, kind) in enumerate(names):
            v = d.loc["dead_" + s, k] * 100
            a.mark(x(v), y + (j - 1) * 10, c, kind, 5)
            a.text(698 + j * 124, y + 6, f"{v:.2f}", "end", 18, j == 2)
    a.save()


def cost():
    a = Chart(20, "相同 2,502 个窗口上两次单线程计时的准确率与端到端中位延迟", 396)
    for j, (file, title, ticks) in enumerate(
        [
            ("cost", "首次测量", [0, 5, 10, 15, 20, 25]),
            ("cost_repeat", "重复测量", [0, 2, 4, 6, 8, 10, 12]),
        ]
    ):
        d = read(file + "/summary.csv").sort_values("total_p50_ms")
        u = j * 497
        a.panel(u + 6, 24, "ab"[j], title)
        a.text(u + 475, 24, "窗口准确率（%）", "end")
        left = u + 61
        right = u + 473
        x = linear(0, ticks[-1], left, right)
        y = linear(94, 100, 318, 46)
        a.yaxis(y, list(range(94, 101)), left, right)
        a.xaxis(x, ticks, 318)
        a.text((left + right) / 2, 383, "单窗端到端延迟中位数（ms）", "middle")
        a.curve([(x(r.total_p50_ms), y(r.acc * 100)) for r in d.itertuples() if r.pareto], BLUE, 2)
        for r in d.itertuples():
            xx, yy = x(r.total_p50_ms), y(r.acc * 100)
            a.mark(xx, yy, BLUE if r.pareto else RED, "circle" if r.pareto else "square", 3.4)
            dx, dy = {
                "LR": (-15, -4),
                "SVM": (16, 7),
                "LGB": (-12, -7),
                "FlexRBF": (14, 26),
                "Flex_Far": (-13, -7),
            }[r.model]
            a.text(xx + dx, yy + dy, r.model, "start" if dx > 0 else "end", 17)
    a.save()


def main(root):
    global OUT
    OUT = Path(root)
    OUT.mkdir(parents=True, exist_ok=True)
    origin()
    matched()
    progress()
    mechanism()
    people()
    calibration()
    stress()
    cost()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
