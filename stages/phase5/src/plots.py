"""Rebuild publication figures from saved evidence, no models or network required."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
INK = "#132F43"
TEAL = "#00776B"
RED = "#C3472E"
BLUE = "#3658A6"
GOLD = "#B77C1B"
MUTE = "#526B7B"
GRAY = "#96ABB6"
GRID = "#D8E3E7"
LITE = "#EDF4F5"
COLOR = [TEAL, BLUE, RED, GOLD, INK]
font = next(
    (
        n
        for n in (
            os.environ.get("HAR_FONT"),
            "Hiragino Sans GB",
            "Noto Sans CJK SC",
            "Microsoft YaHei",
            "PingFang SC",
            "SimHei",
            "Heiti TC",
        )
        if n in {f.name for f in font_manager.fontManager.ttflist}
    ),
    None,
)
if not font:
    raise RuntimeError("Install a CJK font and set HAR_FONT to its family name")
plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans", font],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.axisbelow": True,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titlepad": 12,
        "axes.titleweight": "bold",
        "axes.labelcolor": MUTE,
        "axes.titlecolor": INK,
        "text.color": INK,
        "axes.labelpad": 7,
        "xtick.color": MUTE,
        "ytick.color": MUTE,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.unicode_minus": False,
        "legend.frameon": False,
        "legend.fontsize": 10.5,
        "svg.fonttype": "path",
        "svg.hashsalt": "p5",
        "lines.linewidth": 2.1,
    }
)
LAB = ["步行", "上楼", "下楼", "静坐", "站立", "躺卧"]


def read(k):
    return pd.read_csv(RES / f"{k}.csv")


def pick(k, t="raw3", s="cv"):
    d = read(k)
    return d[(d.track == t) & (d.split == s)].copy()


def summary(t="raw3", s="cv"):
    return pick("summary", t, s).set_index("model")


def finish(fig, key):
    fig.savefig(FIG / f"{key}.svg", bbox_inches="tight", pad_inches=0.10, metadata={"Date": None})
    fig.savefig(FIG / f"{key}.png", bbox_inches="tight", pad_inches=0.10, dpi=190)
    plt.close(fig)


def plot0():
    a = summary()
    keys = ["FlatAlign", "Final", "Fixed", "Nested", "VFlat", "Spectrum", "VNested"]
    names = [
        "阶段四 · 单模型",
        "阶段四 · 最终",
        "原列 · 固定",
        "原列 · 嵌套",
        "等维 · 单模型",
        "等维 · 固定",
        "等维 · 嵌套",
    ]
    y = [7, 6, 4.7, 3.7, 2.4, 1.4, 0.4]
    fig, ax = plt.subplots(figsize=(8.5, 3.65))
    ax.axvspan(0, 123, color="#ecf6f1")
    ax.axvline(123.5, color=TEAL, ls="--", lw=1.4)
    for k, h, c in zip(keys, y, [GRAY, INK, BLUE, BLUE, TEAL, TEAL, TEAL]):
        n = int(a.loc[k, "errors"])
        ax.barh(h, n, height=0.6, color=c)
        ax.text(n + 4, h, str(n), ha="left", va="center", color=INK, fontweight="bold", size=11.5)
        ax.text(
            259,
            h,
            f"{100 * a.loc[k, 'acc']:.2f}%",
            ha="right",
            va="center",
            color=c if c != GRAY else INK,
            fontweight="bold",
            size=12,
        )
    ax.text(119.5, 7.87, "超过 98% 需 ≤ 123 错", color=TEAL, ha="right", size=10.5)
    ax.text(259, 7.87, "准确率", color=MUTE, ha="right", size=10.5)
    ax.set(
        xlim=(0, 260), ylim=(-0.25, 8.3), yticks=y, yticklabels=names, xticks=[0, 50, 100, 150, 200]
    )
    ax.set_xlabel("错误窗口数  ·  共 6,191 窗", loc="left", fontsize=10)
    finish(fig, "01_overview")


def timeline():
    fig, ax = plt.subplots(figsize=(8.5, 3.5))

    def interval(y, x, w, c, txt, color="white"):
        ax.barh(y, w, left=x, color=c, height=0.6)
        ax.text(x + w / 2, y, txt, ha="center", va="center", color=color, size=11, weight="bold")

    interval(4, 0, 150, TEAL, "150 点  /  3.00 秒")
    interval(3, 75, 150, "#337f8f", "75 点重叠  /  75 点新增")
    interval(1.65, 0, 128, INK, "原窗 128 点")
    interval(0.65, 64, 64, "#dfe9ef", "核对 64 点", INK)
    interval(0.65, 128, 22, RED, "22")
    interval(0.65, 150, 42, "#dfe9ef", "舍去", INK)
    for x in [0, 150]:
        ax.axvline(x, ls="--", lw=1, color=MUTE)
    ax.set(
        yticks=[4, 3, 1.65, 0.65],
        yticklabels=["主线 · 第 1 窗", "主线 · 第 2 窗", "2013 · 当前窗", "2013 · 后继窗"],
        xlim=(-2, 227),
        ylim=(0, 4.72),
    )
    ax.set_xticks(
        [0, 64, 75, 128, 150, 192, 225], ["0", "64", "75", "128", "150", "192", "225"], fontsize=10
    )
    ax.set_xlabel("沿信号起点的偏移量  /  点", loc="left", fontsize=10)
    ax.axhline(2.3, c=GRID, lw=1)
    finish(fig, "02_windows")


def outer():
    fig, ax = plt.subplots(figsize=(8.4, 3.1))
    ax.set(xlim=(-0.04, 6.38), ylim=(-0.2, 5.25))
    for r in range(5):
        for j in range(5):
            va = j == 0
            val = j == r + 1 and r < 4
            ax.barh(
                4.3 - r,
                0.965,
                left=j,
                height=0.79,
                color="#f6dbcc" if va else BLUE if val else "#dae9e9",
            )
            ax.text(
                j + 0.48,
                4.3 - r,
                "排除" if va else "验证" if val else "拟合",
                color="#8e351d" if va else "white" if val else INK,
                va="center",
                ha="center",
            )
    ax.text(
        5.13,
        2.8,
        "汇总四次验证\n选参数与分支",
        va="center",
        color=BLUE,
        fontweight="bold",
        fontsize=11,
    )
    ax.text(5.13, 0.3, "外折评分一次", va="center", color=RED, fontweight="bold", fontsize=11)
    ax.plot([-0.02, 6.3], [0.8, 0.8], c=GRAY, lw=1.2)
    ax.set_xticks(np.arange(5) + 0.48, ["第 1 折", "第 2 折", "第 3 折", "第 4 折", "第 5 折"])
    ax.set_yticks(4.3 - np.arange(5), ["内层 1", "内层 2", "内层 3", "内层 4", "重训"])
    ax.xaxis.tick_top()
    finish(fig, "03_nested")


def compare_models():
    a = summary()
    keys = [
        "PFNSel",
        "PFN48",
        "Cat",
        "XGB",
        "MLP",
        "FT",
        "TabM",
        "CatRot",
        "XGBRot",
        "TabMRot",
        "FlatAlign",
        "sCross",
        "Final",
        "Fixed",
        "VFlat",
        "Spectrum",
    ]
    order = sorted(keys, key=lambda k: a.loc[k, "errors"], reverse=True)
    labels = {
        "FlatAlign": "阶段四单模型",
        "Final": "阶段四最终",
        "VFlat": "等维六分类",
        "sCross": "首轮多核",
        "Spectrum": "等维固定",
        "Fixed": "原列固定",
        "PFN48": "TabPFN · PCA",
        "PFNSel": "TabPFN · 选列",
        "FT": "FT-Transformer",
    }
    fig, ax = plt.subplots(figsize=(8.45, 5.4))
    ax.grid(axis="x")
    for j, k in enumerate(order):
        q = a.loc[k]
        offset = 0
        for v, c in zip([q.dynamic, q.sitstand, q.other], [BLUE, TEAL, GOLD]):
            ax.barh(j, v, left=offset, color=c, height=0.65)
            offset += v
        ax.text(offset + 7, j, str(int(offset)), va="center", size=10, color=MUTE)
    ax.set_yticks(
        range(len(order)), [labels.get(k, k.replace("Rot", " + 旋转")) for k in order], fontsize=10
    )
    ax.set(xlim=(0, 570), ylim=(len(order) - 0.3, -0.85))
    ax.set_xlabel("错误窗口数", loc="right", fontsize=10)
    ax.legend(
        [Line2D([0], [0], c=c, lw=8) for c in (BLUE, TEAL, GOLD)],
        ["动态真值", "坐站互判", "其余"],
        ncol=3,
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.0),
    )
    finish(fig, "04_methods")


def alignment():
    a = pick("kernel_weights")
    labs = [
        "身体加速度",
        "重力",
        "加速度变化率",
        "角速度",
        "角加速度",
        "模长",
        "加速度频域",
        "加速度变化率频域",
        "角速度频域",
        "模长频域",
        "夹角",
        "重力投影",
    ]
    z = (
        a[a.model == "sCross"]
        .pivot_table(index="view", columns="fold", values="weight")
        .reindex(a.view.unique())
        .to_numpy()
        * 100
    )
    order = np.argsort(-z.mean(1))
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.grid(axis="x")
    ax.axvline(100 / 12, ls="--", lw=1.5, color=RED)
    for j, i in enumerate(order):
        ax.hlines(j, z[i].min(), z[i].max(), color="#91bdb7", lw=4)
        ax.scatter(z[i], np.full(5, j), s=23, color=TEAL, alpha=0.68)
        ax.text(
            z.max() + 6.4, j, f"{z[i].mean():.1f}%", ha="right", va="center", size=10, color=INK
        )
    ax.set(
        ylim=(11.8, -0.8),
        xlim=(0, z.max() + 7),
        yticks=range(12),
        yticklabels=[labs[i] for i in order],
    )
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_xlabel("核权重（%）  ·  竖虚线表示 12 个视图等权", loc="left", fontsize=10)
    finish(fig, "05_alignment")


def learning():
    a = pick("learning")
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.4), gridspec_kw={"wspace": 0.38})
    tab = summary()
    for i, (n, c) in enumerate([("MLP", GRAY), ("FT", GOLD), ("TabM", BLUE), ("TabMRot", TEAL)]):
        b = a[a.model.isin([n + str(s) for s in [2305, 3305, 4305]])]
        u = b.groupby("epoch").loss
        m = u.mean()
        axs[0].plot(m.index, m.values, c=c, label=n, lw=2)
        axs[0].fill_between(m.index, u.min().values, u.max().values, color=c, alpha=0.1)
        r = tab.loc[b.model.unique(), "errors"].values
        axs[1].hlines(i, r.min(), r.max(), color=GRAY, lw=1.5)
        axs[1].scatter(r, [i] * 3, edgecolor=c, facecolor="white", s=55)
        axs[1].scatter([tab.loc[n, "errors"]], [i], marker="D", color=c, s=45)
    axs[0].set_yscale("log")
    axs[0].set_title("训练损失 · 五折与三种子", loc="left")
    axs[0].set_xlabel("训练轮数")
    axs[0].legend(ncol=2, fontsize=8, loc="upper right")
    axs[0].grid(axis="y")
    axs[1].set_yticks(range(4), ["MLP", "FT", "TabM", "TabMRot"])
    axs[1].grid(axis="x")
    axs[1].set_title("跨人错误数", loc="left")
    axs[1].set_xlabel("圆点为单个种子，菱形为均分", size=10)
    axs[1].set_ylim(3.65, -0.65)
    finish(fig, "06_training")


def decomp():
    a = summary()
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5), gridspec_kw={"wspace": 0.42})
    for ax, title, keys, labels in [
        (
            axes[0],
            "沿用原列",
            ["Final", "Gate", "OnlyD", "OnlyS", "Fixed", "Nested"],
            ["阶段四最终", "更换路由", "再换动态", "再换坐站", "同时替换", "嵌套选择"],
        ),
        (
            axes[1],
            "等维替换",
            ["VBase", "VReg", "VOnlyD", "VOnlyS", "Spectrum", "VNested"],
            ["还原原列", "平滑坐站", "再换动态", "再换坐站", "同时替换", "嵌套选择"],
        ),
    ]:
        for j, k in enumerate(keys):
            q = a.loc[k]
            for n, c, left in [
                (q.dynamic, BLUE, 0),
                (q.sitstand, TEAL, q.dynamic),
                (q.other, GOLD, q.dynamic + q.sitstand),
            ]:
                ax.barh(j, n, left=left, color=c, height=0.64)
            ax.text(q.errors + 4, j, str(int(q.errors)), va="center", color=INK, size=10.2)
        ax.axvline(123.5, c=RED, lw=1.15, ls="--")
        ax.set(yticks=range(6), yticklabels=labels, xlim=(0, 185), ylim=(5.55, -0.65))
        ax.set_title(title, loc="left")
        ax.tick_params(labelsize=10.2)
    fig.legend(
        [Line2D([0], [0], c=c, lw=8) for c in (BLUE, TEAL, GOLD)],
        ["动态真值", "坐站互判", "其余"],
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.47, -0.1),
    )
    finish(fig, "07_branches")


def signal():
    w = pd.read_csv(RES / "raw3_cv_windows.csv")
    x = w[
        (w.subject == 14) & (w.y == 1) & (w.Final == 2) & (w.Spectrum == 1) & (w.VNested == 1)
    ].iloc[0]
    raw = np.load(ROOT / "cache/windows_train.npy")[x.name]
    fig, axs = plt.subplots(2, 1, figsize=(8.45, 3.5), sharex=True, gridspec_kw={"hspace": 0.35})
    for i, ax in enumerate(axs):
        for j, c in enumerate([TEAL, RED, BLUE]):
            ax.plot(np.arange(150) / 50, raw[:, 3 * i + j], color=c, lw=1.35, label="XYZ"[j])
        ax.set_xlim(0, 3)
        ax.grid()
        ax.set_ylabel(["加速度（g）", "角速度（rad/s）"][i], fontsize=10)
        ax.tick_params(labelsize=10)
    axs[0].legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1))
    axs[0].set_title(f"S14  ·  第 {int(x.row)} 窗  ·  步行", loc="left", fontsize=12)
    axs[1].set_xlabel("时间（秒）", loc="right", fontsize=10)
    finish(fig, "08_signal")


def heat():
    a = summary()
    order = [
        "VReg",
        "BlockEnergy",
        "BlockRatios",
        "BlockPhase",
        "BlockNoPhase",
        "BlockLow",
        "BlockStep",
        "BlockFast",
        "BlockNoLow",
        "BlockNoFast",
        "Spectrum",
    ]
    names = [
        "不加新频谱距离",
        "仅频带幅值",
        "仅幅值比",
        "仅复相干项",
        "不含复相干项",
        "仅低频带",
        "仅中频带",
        "仅高频带",
        "去掉低频带",
        "去掉高频带",
        "完整 69 项",
    ]
    fig, axs = plt.subplots(1, 2, figsize=(8.3, 4.75), gridspec_kw={"wspace": 0.21})
    for j, (ax, col, bound) in enumerate(zip(axs, ["dynamic", "sitstand"], [50, 132])):
        for i, k in enumerate(order):
            q = a.loc[k, col]
            ax.barh(
                i,
                q,
                height=0.62,
                color=(BLUE if j == 0 else TEAL) if i in (3, 4, 10) else "#a6b9c6",
            )
            ax.text(q + bound * 0.018, i, str(q), va="center", fontsize=10.5)
        ax.grid(axis="x")
        ax.set(
            ylim=(10.63, -0.74),
            xlim=(0, bound),
            yticks=range(11),
            yticklabels=names if not j else [],
        )
        ax.tick_params(labelsize=10)
        ax.set_title(["动态错（窗）", "坐站互判（窗）"][j], loc="left")
    finish(fig, "09_ablation")


def confusion():
    a = pick("classes")
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.55), gridspec_kw={"wspace": 0.27})
    for ax, k, name in zip(axs, ["Final", "Spectrum"], ["阶段四最终", "等维固定式"]):
        m = a[a.model == k][[f"h{j}" for j in range(1, 7)]].values
        ax.set_title(f"{name}  ·  {m.sum() - np.trace(m)} 错", fontsize=12, loc="left")
        mat = np.zeros((6, 6, 3))
        for i, j in np.ndindex(m.shape):
            v = m[i, j]
            d = i == j
            col = np.array([0, 117, 107] if d else [192, 63, 40]) / 255
            alpha = 0.87 if d else (0.12 + 0.8 * np.sqrt(v / 85) if v else 0.035)
            mat[i, j] = np.clip(alpha * col + 1 - alpha, 0, 1)
            ax.text(
                j,
                i,
                str(v) if v else "·",
                fontsize=10,
                color="white" if d or alpha > 0.62 else INK if v else GRAY,
                va="center",
                ha="center",
                weight="bold" if v else "normal",
            )
        ax.imshow(mat)
        ax.set_xticks(range(6), LAB, fontsize=9.1)
        ax.set_yticks(range(6), LAB, fontsize=9.3)
        ax.set_xticks(np.arange(6) - 0.5, minor=True)
        ax.set_yticks(np.arange(6) - 0.5, minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", bottom=False, left=False)
    finish(fig, "10_confusion")


def people():
    a = pick("people")
    frame = a.pivot(index="subject", columns="model", values="errors")
    frame = frame.assign(delta=frame.Final - frame.Spectrum).sort_values("delta", ascending=True)
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(8.45, 5.6), gridspec_kw={"width_ratios": [1.1, 1], "wspace": 0.13}
    )
    for j, (i, q) in enumerate(frame.iterrows()):
        ax.hlines(j, q.Final, q.Spectrum, color=GRAY, lw=1.3)
        ax.scatter([q.Final], [j], c=INK, s=35, zorder=4)
        ax.scatter([q.Spectrum], [j], s=29, facecolor="white", edgecolor=TEAL, lw=1.6, zorder=5)
        bx.barh(j, q.delta, color=TEAL if q.delta >= 0 else RED, height=0.62)
        bx.text(
            q.delta + (0.45 if q.delta >= 0 else -0.4),
            j,
            f"{q.delta:+d}" if q.delta else "0",
            ha="left" if q.delta >= 0 else "right",
            va="center",
            fontsize=9.5,
            color=INK,
        )
    ax.set_yticks(range(len(frame)), [f"S{i:02}" for i in frame.index], fontsize=9.5)
    ax.set_xlim(-1, 34)
    bx.set_xlim(-4.5, 19.5)
    bx.set_yticks([])
    bx.axvline(0, color=GRAY, lw=1)
    for c in [ax, bx]:
        c.grid(axis="x")
        c.set_ylim(-0.85, len(frame) - 0.15)
        c.tick_params(axis="x", labelsize=9.5)
    ax.set_title("总错  ·  实心为基准，空心为等维", loc="left", fontsize=11.5)
    bx.set_title("净纠正数  ·  正值表示改善", loc="left", fontsize=11.5)
    finish(fig, "11_people")


def pairs():
    a = pick("pairs")
    a = a[a.baseline == "Final"].set_index("model")
    keys = ["sCross", "Fixed", "Nested", "VFlat", "Spectrum", "VNested"]
    fig, ax = plt.subplots(figsize=(8.45, 3.17))
    ax.axvline(0, c=INK, lw=1.3)
    ax.grid(axis="x")
    for i, (k, c) in enumerate(zip(keys, [RED, BLUE, BLUE, TEAL, TEAL, TEAL])):
        q = a.loc[k]
        ax.plot([q.lo * 100, q.hi * 100], [i, i], lw=2.5, c=c)
        ax.scatter(q.delta * 100, i, s=51, edgecolor="white", facecolor=c, zorder=4)
        ax.text(
            2.34,
            i,
            f"{100 * q.delta:+.2f}   [{100 * q.lo:+.2f}, {100 * q.hi:+.2f}]",
            va="center",
            fontsize=10.2,
            color=INK,
        )
    ax.set_yticks(
        range(6), ["首轮多核", "原列固定", "原列嵌套", "等维单模型", "等维固定", "等维嵌套"]
    )
    ax.set(xlim=(-1.4, 4), ylim=(5.5, -0.7), xticks=[-1, -0.5, 0, 0.5, 1, 1.5, 2])
    ax.tick_params(labelsize=10.5)
    ax.set_xlabel("相对阶段四最终方案的准确率变化（百分点）", loc="left", fontsize=10.5)
    finish(fig, "12_uncertainty")


def pressure():
    a = read("stress").set_index("model")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.5, 3.5), gridspec_kw={"wspace": 0.33})
    for name, kind, col in [
        ("阶段四最终", "Final", INK),
        ("原列固定", "Fixed", BLUE),
        ("等维固定", "Spectrum", TEAL),
    ]:
        vals = [
            a.loc[f"seed_{410 + j}_{659 + j}" if kind == "Final" else f"{kind}_{410 + j}", "errors"]
            for j in range(5)
        ]
        ax.plot(np.arange(5), vals, "o-", c=col, label=name, lw=1.6, markersize=5)
        ax.text(
            4.13,
            vals[-1] + (5 if kind == "Fixed" else 0),
            str(vals[-1]),
            va="center",
            c=col,
            size=10,
        )
        n = a.loc[kind, "errors"]
        bx.barh(name, n, color=col, height=0.47)
        bx.text(n + 4, name, str(n), va="center", c=col, weight="bold")
    ax.set_xticks(range(5), ["A", "B", "C", "D", "E"])
    ax.axhline(123.5, ls="--", color=RED, lw=1.1)
    ax.set(ylim=(60, 180), xlim=(-0.25, 4.75))
    ax.set_title("训练旋转种子 · 错误数", loc="left", fontsize=12)
    ax.grid(axis="y")
    ax.set_xlabel("五组配对随机种子", fontsize=10)
    bx.axvline(123.5, ls="--", color=RED, lw=1.1)
    bx.set(xlim=(0, 185), ylim=(2.59, -0.75))
    bx.set_title("逐人留一重训 · 错误数", fontsize=12, loc="left")
    bx.grid(axis="x")
    for c in [ax, bx]:
        c.tick_params(labelsize=10)
    finish(fig, "13_pressure")


def transfer():
    fig, ax = plt.subplots(figsize=(8.45, 3.6))
    labels = ["连续 21 人", "2013  21 人", "连续 9 人", "2013  9 人"]
    mats = [summary(t, s) for s in ["cv", "review"] for t in ["raw3", "bridge"]]
    ax.axhline(98, ls="--", lw=1.3, c=RED)
    ax.grid(axis="y")
    for i, (k, c, name) in enumerate(
        [
            ("FlatAlign", GRAY, "阶段四平面核"),
            ("Final", INK, "阶段四最终"),
            ("Fixed", BLUE, "原列固定"),
            ("Spectrum", TEAL, "等维固定"),
        ]
    ):
        a = np.array([m.loc[k, "acc"] * 100 for m in mats])
        x = np.arange(4) * 1.2 + (i - 1.5) * 0.257
        ax.scatter(x, a, s=68, color=c, label=name, edgecolor="white", lw=0.8, zorder=4)
        if i == 3:
            for j, value in enumerate(a):
                ax.text(
                    x[j],
                    value + 0.13,
                    f"{value:.2f}",
                    va="bottom",
                    ha="center",
                    fontsize=10,
                    weight="bold",
                    color=c,
                )
    ax.set_xticks(np.arange(4) * 1.2, labels)
    ax.set(ylim=(95.4, 100), xlim=(-0.67, 4.27), yticks=[96, 97, 98, 99, 100])
    ax.axvline(1.8, c=GRAY, lw=1)
    ax.legend(loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    ax.set_ylabel("准确率（%）")
    finish(fig, "14_routes")


if __name__ == "__main__":
    for f in [
        plot0,
        timeline,
        outer,
        compare_models,
        alignment,
        learning,
        decomp,
        signal,
        heat,
        confusion,
        people,
        pairs,
        pressure,
        transfer,
    ]:
        f()
