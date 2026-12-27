"""Rebuild publication figures from saved evidence, no models or network required."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from sklearn.metrics import precision_recall_curve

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
        "svg.fonttype": "none",
        "svg.hashsalt": "p3",
        "lines.linewidth": 2.1,
    }
)
LAB = ["步行", "上楼", "下楼", "静坐", "站立", "躺卧"]
M = ["SVM", "LR", "LGB", "RF", "KNN"]


def rd(k):
    return pd.read_csv(RES / (k + ".csv"))


def cv(k):
    df = rd(k)
    return df.query("track=='raw3' and split=='cv'").copy()


def pair(h=3.8, w=(1, 1)):
    fig, ax = plt.subplots(
        1, 2, figsize=(10.6, h), layout="constrained", gridspec_kw={"width_ratios": w}
    )
    fig.get_layout_engine().set(wspace=0.07)
    return fig, ax


def save(fig, name):
    for ext in ["svg", "png"]:
        fig.savefig(
            FIG / (name + "." + ext),
            dpi=210,
            bbox_inches="tight",
            pad_inches=0.09,
            facecolor="white",
            metadata={"Date": None} if ext == "svg" else None,
        )
    plt.close(fig)


def title(ax, s):
    ax.set_title(s, loc="left")


def heat(ax, mat, cols, rows, fmt=".0f", vmin=None, vmax=None, scheme=None):
    cmap = LinearSegmentedColormap.from_list("p3", scheme or ["#F0F6F6", "#87CEC1", "#00655D"])
    im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(cols)), cols)
    ax.set_yticks(np.arange(len(rows)), rows)
    for (i, j), x in np.ndenumerate(np.asarray(mat)):
        r, g, b, _ = cmap(im.norm(x))
        ax.text(
            j,
            i,
            format(x, fmt),
            ha="center",
            va="center",
            fontsize=10.4,
            color="white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.53 else INK,
        )
    return im


def fusions():
    fig, (a, b) = pair(3.7, (1, 1.22))
    t = cv("overlap").pivot(index="a", columns="b", values="phi").loc[M, M]
    heat(a, t, M, M, ".2f", 0, 1)
    title(a, "A    同一窗口上，谁和谁一起出错？")
    a.set_xlabel("错误指示量的相关系数")
    d = cv("subsets")
    for n, p in d.groupby("size"):
        y = p.subject_f1.to_numpy() * 100
        x = np.arange(len(p)) * 0.052 + n - (len(p) - 1) * 0.026
        b.scatter(
            x,
            y,
            c=np.where(p.combo.str.contains("LGB"), TEAL, GRAY),
            s=43,
            edgecolor="white",
            lw=0.7,
            zorder=3,
        )
    b.axhline(float(d.query("size==5").subject_f1.iloc[0]) * 100, c=BLUE, ls="--", lw=1)
    b.set(
        xticks=range(1, 6),
        xlabel="参与等权融合的模型数",
        ylabel="逐人 Macro-F1 均值（%）",
        ylim=(90.6, 96.2),
        xlim=(0.5, 5.5),
    )
    b.grid(axis="y")
    b.legend(
        handles=[
            Line2D([], [], marker="o", ls="", c=c, label=s)
            for c, s in [(TEAL, "含 LightGBM"), (GRAY, "其余组合")]
        ],
        loc="lower right",
    )
    title(b, "B    31 个固定子集的留人表现")
    save(fig, "01_complement")


def people():
    fig, a = plt.subplots(figsize=(10.6, 3.45), layout="constrained")
    d = cv("people").pivot(index="subject", columns="model", values="f1") * 100
    d = d.assign(diff=d.Soft - d.SVM).sort_values("diff")
    x = np.arange(len(d))
    a.vlines(x, d.SVM, d.Soft, color=np.where(d["diff"] < 0, RED, TEAL), lw=2.8)
    a.scatter(x, d.SVM, marker="o", s=36, fc="white", ec=INK, lw=1.3, label="线性 SVM", zorder=3)
    a.scatter(
        x,
        d.Soft,
        marker="D",
        s=38,
        c=np.where(d["diff"] < 0, RED, TEAL),
        label="五模软投票",
        zorder=4,
    )
    a.set(
        xticks=x,
        xticklabels=d.index,
        ylabel="个人 Macro-F1（%）",
        ylim=(72, 102),
        xlim=(-0.7, len(x) - 0.3),
        xlabel="被试编号，按软投票相对 SVM 的变化排序",
    )
    a.grid(axis="y")
    a.legend(loc="lower left", ncol=2)
    a.text(19.55, 80.7, "+12.7", color=TEAL, ha="right", weight="bold")
    a.text(0.4, 95.2, "-3.3", color=RED, ha="left", weight="bold")
    save(fig, "02_people")


def confusion_plot():
    fig, (a, b) = pair(3.65, (1, 1))
    d = cv("class_metrics")
    for ax, k, t in [(a, "SVM", "A    线性 SVM"), (b, "Soft", "B    五模软投票")]:
        z = d[d.model == k][["to" + str(i + 1) for i in range(6)]].to_numpy()
        heat(ax, z, LAB, LAB, ".0f", 0, 125)
        for j in range(6):
            ax.add_patch(plt.Rectangle((j - 0.5, j - 0.5), 1, 1, fc=INK, zorder=1.5))
        ax.set_xlabel("预测活动")
        ax.set_ylabel("真实活动")
        title(ax, t)
    save(fig, "03_confusions")


def reliability():
    fig, (a, b) = pair(3.7)
    z = cv("reliability")
    a.plot([20, 100], [20, 100], ls="--", c=GRAY, lw=1.3)
    for k, c, n in [("Soft", RED, "原始均值"), ("Temp", TEAL, "温度缩放")]:
        t = z[z.method == k]
        a.plot(100 * t.confidence, 100 * t.accuracy, c=c, lw=1.6, label=n)
        a.scatter(
            100 * t.confidence,
            100 * t.accuracy,
            s=12 + np.sqrt(t.n) * 2,
            color=c,
            zorder=4,
            edgecolor="white",
            lw=0.6,
        )
    a.set(
        xlabel="分箱平均置信度（%）",
        ylabel="实际正确率（%）",
        xticks=[20, 40, 60, 80, 100],
        xlim=(20, 103),
        ylim=(-3, 105),
    )
    a.grid()
    a.legend(loc="lower right")
    title(a, "A    预测概率与正确率")
    d = cv("cal_people").query("method=='Temp'").copy()
    d["bias"] = 100 * (d.confidence - d.accuracy)
    d = d.sort_values("bias")
    x = np.arange(len(d))
    b.bar(x, d.bias, color=np.where(d.bias > 0, RED, TEAL), width=0.72)
    b.set(
        xticks=x,
        xticklabels=d.subject,
        ylim=(-7, 15),
        ylabel="平均置信度减准确率（百分点）",
        xlabel="被试编号",
    )
    b.tick_params(axis="x", labelsize=8.2)
    b.axhline(0, lw=0.8, color=INK)
    b.grid(axis="y")
    title(b, "B    校准后仍有个体偏差")
    save(fig, "04_calibration")


def risk():
    fig, (a, b) = pair(3.75)
    z = cv("risk_curve")
    w = rd("raw3_windows").query("split=='cv'")
    err = (w.y != w.h_Soft).astype(int)
    for k, c, s in [
        ("Vote", RED, "投票分歧"),
        ("Learned", GOLD, "预警器"),
        ("Max", BLUE, "最高分"),
        ("Gap", TEAL, "前二间隔"),
    ]:
        pr, re, _ = precision_recall_curve(err, w["s_" + k])
        a.step(re * 100, pr * 100, where="post", c=c, lw=1.5, label=s)
        t = z[z.method == k]
        b.plot(t.coverage * 100, t.risk * 100, label=s, c=c)
    a.axhline(err.mean() * 100, ls="--", c=GRAY, lw=1.1)
    a.set(
        xlim=(0, 100),
        ylim=(0, 101),
        xlabel="已捕获的错误比例（%）",
        ylabel="预警中真有错误的比例（%）",
    )
    a.legend(loc="upper right")
    a.grid()
    b.axhline(err.mean() * 100, ls="--", c=GRAY, lw=1.1)
    b.set(xlim=(50, 100), ylim=(-0.12, 5), xlabel="覆盖率（%）", ylabel="已答错误率（%）")
    b.grid()
    b.legend(loc="upper left", ncol=2, columnspacing=0.9)
    title(a, "A    错误检测的精确率与召回率")
    title(b, "B    同一覆盖预算下的风险")
    save(fig, "05_risk")


def fairness():
    fig, (a, b) = pair(3.6)
    d = cv("coverage_groups").query("target==90")
    z = d.query("group=='true'").pivot(index="id", columns="method", values="coverage") * 100
    y = np.arange(6)
    a.hlines(y, z.Gap, z.ByClass, color=GRAY, lw=2)
    a.scatter(z.Gap, y, c=TEAL, s=50, label="统一阈值", zorder=4)
    a.scatter(z.ByClass, y, c=BLUE, s=50, marker="D", label="预测类别阈值", zorder=4)
    a.axvline(90, ls="--", color=GRAY, lw=1)
    a.set(
        yticks=y, yticklabels=LAB, xlim=(82, 101), ylim=(6.5, -0.7), xlabel="真实活动的覆盖率（%）"
    )
    a.legend(loc="lower center", ncol=2)
    a.grid(axis="x")
    title(a, "A    暂缓判断影响了哪些动作？")
    z = d.query("group=='subject' and method=='Gap'")
    b.scatter(
        z.coverage * 100,
        z.risk * 100,
        s=z.errors * 2 + 35,
        color=TEAL,
        alpha=0.83,
        ec="white",
        lw=0.8,
    )
    for row in z.itertuples():
        if row.id in [5, 14, 16, 28, 25]:
            b.annotate(
                "S" + str(row.id),
                (row.coverage * 100, row.risk * 100),
                xytext=(5, 6),
                textcoords="offset points",
                fontsize=10,
            )
    b.set(xlim=(68, 102), ylim=(-0.65, 13.9), xlabel="个人覆盖率（%）", ylabel="已答错误率（%）")
    b.grid()
    title(b, "B    统一阈值下的 21 位使用者")
    save(fig, "06_coverage")


def cases():
    m = rd("raw3_windows")
    fig, axs = plt.subplots(2, 1, figsize=(10.6, 4.5), layout="constrained", sharey=True)
    for a, (s, e, b, label) in zip(
        axs,
        [
            (16, 33, 420, "S16   站立片段，主要误判为静坐"),
            (28, 56, 7545, "S28   静坐片段，主要误判为站立"),
        ],
    ):
        d = m[(m.subject == s) & (m.experiment == e) & (m.segment_start == b)]
        x = d.offset_index * 1.5
        ok = d.y == d.h_Soft
        a.plot(x, d.temp_conf * 100, c=GRAY, lw=1.2)
        for ask, mark, name in [(1, "o", "输出"), (0, "x", "暂缓")]:
            ix = d.k_Gap_90 == ask
            a.scatter(
                x[ix],
                100 * d.temp_conf[ix],
                marker=mark,
                color=np.where(ok[ix], TEAL, RED),
                s=45,
                zorder=4,
            )
        bv = d.votes == 5
        a.scatter(
            x[bv], 100 * d.temp_conf[bv], marker="o", fc="none", ec=INK, s=112, lw=0.9, zorder=3
        )
        a.set(
            ylim=(40, 105),
            yticks=[50, 70, 90, 100],
            xlim=(-1, 31),
            xticks=np.arange(0, 31, 3),
            ylabel="置信度（%）",
        )
        a.grid()
        title(a, label)
    axs[-1].set_xlabel("相对片段首窗的起始时间（秒）")
    save(fig, "07_cases")


if __name__ == "__main__":
    for fn in [fusions, people, confusion_plot, reliability, risk, fairness, cases]:
        fn()
