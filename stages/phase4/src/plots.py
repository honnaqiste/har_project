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
TEAL = "#00796F"
RED = "#C3472E"
BLUE = "#3763A8"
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
        "svg.hashsalt": "p4",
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


def labelbar(ax, y, x, v, col=INK, dx=2):
    ax.text(x + dx, y, v, va="center", ha="left", color=col, fontweight=600, fontsize=11)


def bars():
    fig, ax = plt.subplots(figsize=(9.4, 3.0))
    d = summary()
    for j, (k, lab, col) in enumerate(
        [
            ("LGB", "第三阶段最强单模型", MUTE),
            ("Primary", "首轮嵌套选模", BLUE),
            ("FlatAlign", "本轮最强平面模型", GOLD),
            ("Nested2", "扩展候选嵌套选模", BLUE),
            ("Final", "探索后固定方案", TEAL),
        ]
    ):
        y = 4 - j
        e = d.loc[k, "errors"]
        ax.barh(y, e, 0.55, color=col)
        ax.text(-5, y, lab, ha="right", va="center", fontsize=12)
        labelbar(ax, y, e, str(e), col, 5)
        ax.text(
            371,
            y,
            f"{d.loc[k, 'person'] * 100:.2f}%",
            ha="right",
            va="center",
            color=col,
            fontsize=13,
            fontweight=600,
        )
    ax.text(0, 4.78, "错误窗口数  /  6,191", color=MUTE)
    ax.text(371, 4.78, "逐人 F1", color=MUTE, ha="right")
    ax.set(xlim=(0, 373), ylim=(-0.55, 5.05), xticks=[], yticks=[])
    finish(fig, "01_results")


def signal():
    raw = np.load(ROOT / "examples/plot_windows.npz")
    d = read("raw3_cv_windows")
    fig, axes = plt.subplots(2, 3, figsize=(10, 3.45), sharex=True)
    for i, ax in enumerate(axes.flat):
        q = d[(d.subject == 1) & (d.y == i + 1)]
        assert raw["row"][i] == q.row.iloc[len(q) // 2]
        w = raw["values"][i]
        for j, c in enumerate([TEAL, BLUE, RED]):
            ax.plot(np.arange(150) / 50, w[:, 3 + j], lw=1.15, color=c)
        ax.set_title(LAB[i] + f"    ·    窗 {q.row.iloc[len(q) // 2]}", fontsize=11, pad=5)
        ax.set(xlim=(0, 3), xticks=[0, 1, 2, 3])
        ax.tick_params(labelsize=9)
        ax.grid(axis="y")
    fig.subplots_adjust(hspace=0.5, wspace=0.27)
    fig.legend(
        [Line2D([], [], color=c) for c in [TEAL, BLUE, RED]],
        ["陀螺仪 X", "陀螺仪 Y", "陀螺仪 Z"],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=3,
    )
    finish(fig, "02_signals")


def structure():
    fig, ax = plt.subplots(figsize=(8.6, 3.75))
    d = summary()
    keys = ["LGB", "Tree", "Rank", "OnlyD", "OnlyS", "Final", "FlatAlign"]
    tags = [
        "原 LightGBM",
        "双树专家",
        "秩核专家",
        "仅替换动态",
        "仅替换坐站",
        "两支同时替换",
        "增强平面核",
    ]
    y = np.arange(len(keys))
    x = np.zeros(len(keys))
    for k, c, t in [
        ("dynamic", BLUE, "动态真值错分"),
        ("sitstand", TEAL, "坐站互判"),
        ("other", GOLD, "其余错分"),
    ]:
        v = d.loc[keys, k].values
        ax.barh(y, v, 0.61, left=x, label=t, color=c)
        for j, n in enumerate(v):
            if n > 25:
                ax.text(
                    x[j] + n / 2, j, str(n), color="white", ha="center", va="center", fontweight=600
                )
        x += v
    for j, n in enumerate(x):
        labelbar(ax, j, n, f"{n:.0f}", dx=5)
    ax.set(xlim=(0, 318), yticks=y, yticklabels=tags, xticks=[])
    ax.invert_yaxis()
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.99), ncol=3)
    finish(fig, "03_branches")


def physics():
    a = read("raw3_cv_mechanism")
    fig, axes = plt.subplots(2, 1, figsize=(9.6, 4.2), sharex=True)
    for j, (key, label) in enumerate(
        [
            ("gravity_x", "重力在 X 轴的均值  /  g"),
            ("gyro_mad_x", "角速度 X 轴的中位绝对偏差  /  rad·s⁻¹"),
        ]
    ):
        ax = axes[j]
        p = a[a.y.isin([4, 5])].groupby(["subject", "y"])[key].median().unstack()
        z = np.arange(len(p))
        ax.vlines(z, p[4], p[5], color=GRAY, lw=2)
        for k, c, t in [(4, BLUE, "静坐"), (5, TEAL, "站立")]:
            ax.scatter(z, p[k], s=38, color=c, edgecolor="white", linewidth=0.7, label=t, zorder=3)
        ax.set_xticks(z, [str(u) for u in p.index])
        ax.grid(axis="y")
        ax.set_title(label, loc="left", fontsize=12, pad=5)
        if j == 0:
            ax.legend(ncols=2, loc="lower right", bbox_to_anchor=(1, 0.97))
        else:
            ax.set_xlabel("开发被试编号")
    fig.subplots_adjust(hspace=0.38)
    finish(fig, "04_motion")


def gate():
    fig, (ax, b) = plt.subplots(1, 2, figsize=(10.4, 3.15), gridspec_kw={"width_ratios": [1, 1.2]})
    import json

    q = json.loads((RES / "raw3_gate_review.json").read_text())["0"]
    grid = np.linspace(0, 0.125, 1000)
    w = np.clip((grid - q[2]) / (q[3] - q[2]), 0, 1)
    ax.plot(grid, w, color=TEAL, lw=3, label="多轴增强与稳定权重")
    ax.plot(grid, 1 - w, color=BLUE, lw=3, label="单轴增强")
    for v, t in zip(q[2:], ["P70", "P90"]):
        ax.axvline(v, color=GRAY, ls=":", lw=1.4)
        ax.text(v + 0.002, 0.53, t, color=MUTE, fontsize=10)
    ax.set(
        ylim=(-0.08, 1.12),
        xlim=(0, 0.125),
        yticks=[0, 0.5, 1],
        xlabel="距训练中位数的绝对偏差  /  g",
    )
    ax.grid(axis="y")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        fontsize=10,
        handlelength=1.3,
        ncol=2,
        columnspacing=1,
    )
    a = pick("gate_by_group")
    for i, (k, t, c) in enumerate(
        [("Pitch", "单轴", BLUE), ("AugStable", "多轴加权", TEAL), ("Final", "动态换权", INK)]
    ):
        x = np.arange(3) + (i - 1) * 0.244
        b.bar(x, a[k], width=0.22, color=c, label=t)
        for u, h in zip(x, a[k]):
            b.text(u, h + 0.65, str(h), ha="center", color=c, fontsize=10)
    b.set(
        xticks=np.arange(3),
        xticklabels=[f"{t}\n{n:,} 窗" for t, n in zip(["低偏差", "过渡区", "高偏差"], a.n)],
        ylim=(0, 37),
        ylabel="错分窗数",
    )
    b.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1),
        fontsize=10,
        ncol=3,
        columnspacing=1,
        handlelength=1.2,
    )
    b.grid(axis="y")
    fig.subplots_adjust(wspace=0.33)
    finish(fig, "05_gate")


def metric():
    fig, (ax, b) = plt.subplots(1, 2, figsize=(9.5, 3.1), gridspec_kw={"width_ratios": [1, 1.2]})
    d = summary()
    for j, seed in enumerate([23, 67, 109]):
        ks = [k + str(seed) for k in ["CE", "Sup", "Cross"]]
        ax.plot(
            [0, 1, 2],
            100 * d.loc[ks, "person"],
            "o-",
            ms=6,
            color=[BLUE, RED, TEAL][j],
            label=f"{seed}",
        )
    ax.set(
        xticks=[0, 1, 2],
        xticklabels=["分类损失", "监督对比", "跨人对比"],
        xlim=(-0.25, 2.25),
        ylabel="逐人 F1  /  %",
    )
    ax.grid(axis="y")
    ax.legend(
        ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), handlelength=1.3, columnspacing=1.1
    )
    for j, k in enumerate(["CE", "Sup", "Cross"]):
        z = d.loc[k]
        b.barh(2 - j, z.dynamic, 0.54, color=BLUE)
        b.barh(2 - j, z.sitstand, 0.54, left=z.dynamic, color=TEAL)
        b.barh(2 - j, z.other, 0.54, left=z.dynamic + z.sitstand, color=GOLD)
        for v, h in [(z.dynamic / 2, z.dynamic), (z.dynamic + z.sitstand / 2, z.sitstand)]:
            b.text(v, 2 - j, str(int(h)), ha="center", va="center", color="white", fontweight=600)
        labelbar(b, 2 - j, z.errors, str(int(z.errors)), dx=4)
    b.set(
        yticks=[2, 1, 0], yticklabels=["分类损失", "监督对比", "跨人对比"], xticks=[], xlim=(0, 317)
    )
    b.set_title("三种子均分后再判类  ·  错误窗口", fontsize=11)
    fig.subplots_adjust(wspace=0.4)
    finish(fig, "06_metric")


if __name__ == "__main__":
    bars()
    signal()
    structure()
    physics()
    gate()
    metric()


def confusion():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.12))
    d = pick("classes")
    for ax, k, name in zip(axes, ["LGB", "Final"], ["原 LightGBM", "探索后固定方案"]):
        a = d[d.model == k][["h" + str(i) for i in range(1, 7)]].to_numpy()
        c = np.zeros((6, 6, 3))
        for (r, j), v in np.ndenumerate(a):
            col = "white"
            if r == j:
                c[r, j] = [0.04, 0.40, 0.40]
            else:
                col = INK if v else GRAY
                c[r, j] = (
                    [1, 0.97 - 0.36 * np.sqrt(v / 100), 0.94 - 0.51 * np.sqrt(v / 100)]
                    if v
                    else [0.95, 0.97, 0.98]
                )
            ax.text(
                j,
                r,
                str(v) if v else "·",
                va="center",
                ha="center",
                color=col,
                fontsize=11 if v else 14,
                fontweight=600,
            )
        ax.imshow(c)
        ax.set_xticks(np.arange(6), LAB)
        ax.set_yticks(np.arange(6), LAB)
        ax.tick_params(labelsize=10)
        for v in np.arange(0.5, 5.9):
            ax.axhline(v, color="white", lw=1)
            ax.axvline(v, color="white", lw=1)
        ax.set_title(name, fontsize=12)
        ax.set_xlabel("预测类别")
    axes[0].set_ylabel("真实类别")
    fig.subplots_adjust(wspace=0.25)
    finish(fig, "07_confusion")


def persons():
    a = pick("people")
    z = a.pivot(index="subject", columns="model", values="errors")
    fig, (left_ax, r) = plt.subplots(1, 2, figsize=(9.2, 6.0), sharey=True)
    z = z.loc[(z.LGB - z.Final).sort_values(ascending=False).index]
    ys = np.arange(len(z))
    for j, (ax, key, lab) in enumerate(
        [(left_ax, "LGB", "相对原 LightGBM"), (r, "FlatAlign", "相对增强平面核")]
    ):
        v = (z[key] - z.Final).values
        ax.axvline(0, lw=1, color=MUTE)
        ax.barh(ys, v, 0.62, color=[TEAL if n > 0 else RED for n in v])
        ax.set_yticks(ys, [f"S{i:02d}" for i in z.index])
        ax.set_xlim((-18, 56) if not j else (-11, 19))
        ax.set_ylim(len(ys) - 0.4, -0.6)
        ax.set_title(lab, fontsize=12)
        ax.tick_params(labelsize=10)
        ax.grid(axis="x")
        for h, i in zip(v, ys):
            ax.text(
                h + (0.9 if j == 0 else 0.45) * (-1 if h < 0 else 1),
                i,
                f"{h:+}" if h else "0",
                color=TEAL if h > 0 else RED if h < 0 else GRAY,
                va="center",
                ha="right" if h < 0 else "left",
                fontsize=10,
            )
    fig.subplots_adjust(wspace=0.14)
    finish(fig, "08_people")


def forest():
    a = read("pairs")
    fig, ax = plt.subplots(figsize=(8.45, 3.95))
    labels = []
    for j, (split, k, base, tag) in enumerate(
        [
            ("cv", "Primary", "LGB", "首轮嵌套 / 原模型"),
            ("cv", "Nested2", "LGB", "扩展嵌套 / 原模型"),
            ("cv", "Final", "LGB", "固定方案 / 原模型"),
            ("cv", "Final", "FlatAlign", "固定方案 / 增强核"),
            ("loso", "Final", "LGB", "逐人留一 / 原模型"),
            ("loso", "Final", "FlatAlign", "逐人留一 / 增强核"),
            ("review", "Final", "LGB", "历史复核 / 原模型"),
            ("review", "Final", "FlatAlign", "历史复核 / 增强核"),
        ]
    ):
        v = a[
            (a.track == "raw3") & (a.split == split) & (a.model == k) & (a.baseline == base)
        ].iloc[0]
        x, lo, hi = 100 * v.delta, 100 * v.lo, 100 * v.hi
        c = TEAL if base == "LGB" else BLUE
        ax.hlines(j, lo, hi, lw=2.4, color=c)
        ax.plot([lo, hi], [j, j], "|", ms=8, color=c)
        ax.scatter(x, j, s=55, color=c, edgecolor="white", zorder=3)
        ax.text(
            1.03,
            j,
            f"{x:+.2f}    [{lo:+.2f}, {hi:+.2f}]",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=10.5,
            color=c,
        )
        labels.append(tag)
    ax.axvline(0, color=MUTE, ls="--", lw=1.3)
    ax.grid(axis="x")
    ax.set(
        yticks=range(len(labels)),
        yticklabels=labels,
        ylim=(len(labels) - 0.5, -0.5),
        xlabel="逐人 Macro-F1 的配对差值  /  百分点",
    )
    fig.subplots_adjust(right=0.72)
    finish(fig, "09_intervals")


def review():
    fig, (ax, b) = plt.subplots(1, 2, figsize=(10.3, 3.85), gridspec_kw={"width_ratios": [1.1, 1]})
    a = pick("people", "raw3", "review").pivot(index="subject", columns="model", values="errors")
    y = np.arange(len(a))
    ax.hlines(
        y,
        a[["LGB", "FlatAlign", "Final"]].min(1),
        a[["LGB", "FlatAlign", "Final"]].max(1),
        color=GRAY,
        lw=1.4,
    )
    for j, (k, lab, c, mark) in enumerate(
        [
            ("LGB", "原模型", MUTE, "s"),
            ("FlatAlign", "增强核", GOLD, "^"),
            ("Final", "固定方案", TEAL, "o"),
        ]
    ):
        ax.scatter(a[k], y + (j - 1) * 0.13, s=44, c=c, label=lab, marker=mark, zorder=3)
    ax.set(
        yticks=y,
        yticklabels=[f"S{i:02d}" for i in a.index],
        xlabel="错分窗口数",
        ylim=(len(a) - 0.4, -0.6),
    )
    ax.legend(
        ncols=3, loc="lower left", bbox_to_anchor=(-0.04, 1), columnspacing=0.8, handlelength=1.1
    )
    ax.grid(axis="x")
    d = pick("classes", "raw3", "review")

    def errors(k):
        z = d[d.model == k]
        return z.n.values - np.diag(z[["h" + str(i) for i in range(1, 7)]].values)

    diff = errors("FlatAlign") - errors("Final")
    b.barh(np.arange(6), diff, 0.6, color=[TEAL if v > 0 else RED for v in diff])
    b.axvline(0, color=MUTE, lw=1)
    b.set(
        yticks=range(6),
        yticklabels=LAB,
        xlim=(-15, 11),
        ylim=(5.55, -0.55),
        xlabel="净减少的错误数",
    )
    b.set_title("固定方案相对增强核", fontsize=12)
    b.grid(axis="x")
    for j, h in enumerate(diff):
        b.text(
            h + (0.45 if h >= 0 else -0.45),
            j,
            f"{h:+}",
            ha="left" if h >= 0 else "right",
            va="center",
            color=TEAL if h > 0 else RED,
        )
    fig.subplots_adjust(wspace=0.31)
    finish(fig, "10_review")


def routes():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.15), sharex=True)
    for ax, t, base, name in zip(
        axes,
        ["raw3", "bridge"],
        ["FlatAlign", "FlatAug"],
        ["连续标注  ·  150 点", "2013 信号重接  ·  150 点"],
    ):
        for i, s in enumerate(["cv", "review"]):
            a = summary(t, s)
            for j, (k, lab, c) in enumerate(
                [("LGB", "原模型", MUTE), (base, "较强平面核", GOLD), ("Final", "固定方案", TEAL)]
            ):
                h = 100 * a.loc[k, "person"]
                y = (1 - i) * 4 + 2 - j
                ax.hlines(y, 92, h, color=c, lw=2)
                ax.scatter(h, y, color=c, s=54)
                ax.text(h + 0.13, y, f"{h:.2f}", va="center", color=c, fontsize=10.5)
        ax.set(
            xlim=(92, 100),
            xticks=[92, 94, 96, 98, 100],
            yticks=[1, 5],
            yticklabels=["9 人复核", "21 人开发"],
            ylim=(-0.65, 6.65),
            xlabel="逐人 Macro-F1  /  %",
        )
        ax.grid(axis="x")
        ax.set_title(name, fontsize=12)
    fig.subplots_adjust(wspace=0.34)
    fig.legend(
        [Line2D([], [], color=c, marker="o") for c in [MUTE, GOLD, TEAL]],
        ["原 LightGBM", "各路线开发集较强平面核", "探索后固定方案"],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.21),
        ncols=3,
    )
    finish(fig, "11_routes")


def selection():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.8, 3.35), gridspec_kw={"width_ratios": [1.0, 1.08]})
    v = pick("folds")
    for i, (k, label, c) in enumerate(
        [("LGB", "原模型", MUTE), ("Nested2", "扩展嵌套", BLUE), ("Final", "固定方案", TEAL)]
    ):
        t = v[v.model == k]
        a.bar(t.fold + 0.25 * (i - 1), t.errors, 0.24, label=label, color=c)
    a.set(xlabel="外层验证折", ylabel="错分窗数", xticks=[1, 2, 3, 4, 5])
    a.grid(axis="y")
    a.legend(
        ncols=3, loc="lower left", bbox_to_anchor=(-0.12, 1.02), handlelength=1.1, columnspacing=0.7
    )
    s = summary()
    for key, label, c in [("GX", "重力 X", TEAL), ("GZ", "重力 Z", BLUE)]:
        for side, style in [("0", "-"), ("1", "--")]:
            q = [50, 80, 90, 95]
            b.plot(
                q,
                [s.loc[f"{key}{u}{side}", "dynamic"] for u in q],
                style + "o",
                color=c,
                label=label + " · " + ("A" if side == "0" else "B"),
                ms=5,
            )
    b.set(xlabel="插值终点的训练分位数  /  %", ylabel="动态错分窗数", xticks=q)
    b.grid(axis="y")
    b.legend(loc="lower center", bbox_to_anchor=(0.52, 1), ncols=2, columnspacing=0.9, fontsize=9.4)
    fig.subplots_adjust(wspace=0.36)
    finish(fig, "12_selection")


if __name__ == "__main__":
    confusion()
    persons()
    forest()
    review()
    routes()
    selection()
