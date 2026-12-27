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
TEAL = "#007566"
RED = "#C3472E"
BLUE = "#3759A5"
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
        "svg.hashsalt": "p6",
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


def grid(a, axis="y"):
    a.grid(axis=axis, lw=0.8, color=GRID)
    a.tick_params(axis="both", labelsize=10.5)


def label(a, x, y, text, col=INK, **kw):
    return a.text(
        x,
        y,
        text,
        color=col,
        fontsize=kw.pop("size", 11),
        va="center",
        ha=kw.pop("ha", "center"),
        **kw,
    )


def key(items):
    return [Line2D([0], [0], marker="o", ms=7, ls="", mfc=c, mec="none", label=n) for n, c in items]


def dots(a, labels, nums, base=None, colors=None, pad=None):
    z = np.arange(len(nums))[::-1]
    cols = colors or [TEAL] * len(z)
    lo, hi = (min(nums), max(nums)) if pad is None else pad
    step = hi - lo
    a.set(xlim=(lo - 0.06 * step, hi + 0.22 * step), ylim=(-0.6, len(z) - 0.4))
    if base is not None:
        a.axvline(base, ls="--", color=MUTE, lw=1.2)
    for i, n, c in zip(z, nums, cols):
        a.hlines(i, lo - 0.06 * step, n, color=GRID, lw=1.1)
        a.scatter(n, i, s=74, color=c, zorder=4, edgecolor="white")
        label(a, n + step * 0.045, i, str(n), c, ha="left", weight="bold")
    a.set_yticks(z, labels)
    grid(a, "x")


def overview():
    q = summary()
    ks = ["VFlat", "VNested", "Spectrum", "ABC", "Nested", "Compact", "Quartet"]
    names = [
        "五 · VFlat",
        "五 · VNested",
        "五 · Spectrum",
        "六 · 首轮 ABC",
        "六 · 嵌套 182 项",
        "六 · 嵌套 9 项",
        "六 · 固定 Quartet",
    ]
    fig, a = plt.subplots(figsize=(8.5, 3.5))
    y = np.arange(len(ks))[::-1]
    a.axvspan(50, 61.5, facecolor="#E3F4EC")
    a.axvline(61.5, color=TEAL, ls="--", lw=1.1)
    for k, j in zip(ks, y):
        n = q.loc[k, "errors"]
        c = TEAL if n <= 61 else (BLUE if j < 4 else MUTE)
        a.hlines(j, 50, n, color=c, lw=8, alpha=0.8)
        a.scatter(n, j, s=60, color=c, zorder=4, edgecolor="white")
        label(a, n + 1.5, j, f"{n} 错", c, ha="left", weight="bold")
        label(a, 127, j, f"{q.loc[k, 'acc']:.2%}", c, weight="bold", ha="right", size=12)
    label(a, 61, 6.82, "最多 61 错", TEAL, ha="right", size=10)
    a.set(
        xlim=(50, 128),
        ylim=(-0.6, 7.1),
        yticks=y,
        yticklabels=names,
        xticks=[50, 60, 70, 80, 90, 100, 110],
        xlabel="21 人开发池  ·  错误窗口数，越少越好",
    )
    grid(a, "x")
    finish(fig, "01_overview")


def concentration():
    d = pick("people")
    p = d.pivot(index="subject", columns="model", values="sitstand").sort_values(
        ["VNested", "Spectrum"], ascending=False
    )
    fig, a = plt.subplots(figsize=(9, 3.35))
    x = np.arange(len(p))
    for k, off, c in [("VNested", -0.19, BLUE), ("Quartet", 0.19, TEAL)]:
        a.bar(x + off, p[k], 0.36, color=c, label=k)
        for i, n in enumerate(p[k]):
            if n > 0:
                label(a, i + off, n + 0.65, str(n), c, size=9)
    a.axvspan(-0.5, 2.5, color="#FBF0E8", zorder=-1)
    a.set(
        xticks=x,
        xticklabels=[str(j) for j in p.index],
        yticks=range(0, 19, 4),
        ylim=(0, 18.4),
        xlabel="受试者编号  ·  按第五阶段 VNested 坐站错误数排序",
        ylabel="静坐、站立互判数",
        xlim=(-0.65, len(p) - 0.35),
    )
    a.legend(ncol=2, loc="upper right")
    grid(a)
    finish(fig, "02_concentration")


def signals():
    d = pick("signals_by_person")
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.48), gridspec_kw={"wspace": 0.4})
    for a, k, n in zip(
        axes,
        ["rms", "diff", "floor"],
        ["角速度 RMS  ·  rad/s", "一步差分 / RMS", "局部下四分位  ·  rad/s"],
    ):
        b = d[d.feature == k]
        up = (b.stand > b.sit).sum()
        a.set_title(n, fontsize=11.8, loc="center")
        for _, q in b.iterrows():
            a.plot([0, 1], [q.sit, q.stand], lw=1.3, color="#A5BBC9", alpha=0.7, zorder=1)
        a.scatter(np.zeros(len(b)), b.sit, s=24, color=BLUE, zorder=2, alpha=0.7)
        a.scatter(np.ones(len(b)), b.stand, s=24, color=TEAL, zorder=2, alpha=0.7)
        a.set(xticks=[0, 1], xticklabels=["静坐", "站立"], xlim=(-0.16, 1.16))
        a.set_xlabel(
            f"{max(up, len(b) - up)} / 21 人" + ("升高" if up > 10 else "降低"),
            color=TEAL,
            labelpad=8,
        )
        grid(a)
    finish(fig, "03_axis")


def segment():
    from micro import signal

    a = read("raw3_cv_static")
    chosen = []
    for y in (4, 5):
        d = a[(a.y == y) & (a.change == "fixed")]
        chosen.append(d.iloc[np.argmin(abs(d.rms - d.rms.median()))])
    x = np.load(ROOT / "cache/windows_train.npy", mmap_mode="r")
    fig, axes = plt.subplots(2, 1, figsize=(8.9, 3.95), gridspec_kw={"hspace": 0.55})
    for ax, k, c in zip(axes, chosen, [BLUE, TEAL]):
        w = x[int(k.row) - 1 : int(k.row)]
        v = signal(w)[3].ravel()
        ss = v.reshape(6, 25).std(1)
        for i in range(6):
            ax.axvspan(i / 2, (i + 1) / 2, color=LITE if i % 2 == 0 else "#F2F5FA")
            label(
                ax,
                (i + 0.5) / 2,
                0.89,
                f"{ss[i]:.3f}",
                c,
                size=9.5,
                transform=ax.get_xaxis_transform(),
            )
        ax.plot(np.arange(150) / 50, v, lw=1.5, color=c)
        mag = np.max(np.abs(v))
        ax.set(xlim=(0, 3), ylim=(-mag * 1.12, mag * 1.54), ylabel="rad/s")
        ax.set_title(
            f"S{int(k.subject)}   ·   第 {int(k.row)} 窗   /   真值{LAB[int(k.y) - 1]}，Spectrum 判作{LAB[int(k.Spectrum) - 1]}，Quartet 纠正",
            fontsize=11.6,
            loc="left",
        )
        grid(ax)
    axes[1].set_xlabel("窗内时间  /  秒")
    finish(fig, "04_temporal")


def factors():
    k = ["Rebuilt", "A", "B", "C", "AB", "AC", "BC", "ABC"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.45), gridspec_kw={"wspace": 0.48})
    for a, t, title in zip(
        axes, ["raw3", "bridge"], ["连续标注  ·  6,191 窗", "2013 重接  ·  6,752 窗"]
    ):
        v = summary(t).loc[k].errors.to_numpy()
        dots(
            a,
            ["原距离", *k[1:]],
            v,
            v[0],
            [MUTE if i == v[0] else TEAL if i < v[0] else RED for i in v],
        )
        a.set_title(title, fontsize=12)
        a.set_xlabel("六分类总错误数")
    finish(fig, "05_factorial")


def paired_dots(name, keys, labels, subtitle, source="summary", metric="errors", size=3.6):
    fig, axes = plt.subplots(1, 2, figsize=(9, size), gridspec_kw={"wspace": 0.56})
    for a, t, title in zip(axes, ["raw3", "bridge"], ["连续标注", "2013 重接"]):
        df = read(source)
        d = df[df.track == t]
        if "split" in d:
            d = d[d.split == "cv"]
        v = d.set_index("model").loc[keys][metric].tolist()
        dots(a, labels, v, v[0], [MUTE if i == v[0] else TEAL if i < v[0] else RED for i in v])
        a.set_title(title, fontsize=12)
        a.set_xlabel(subtitle)
    finish(fig, name)


def diffcurve():
    d = summary()
    lags = [
        "Short",
        "Fast",
        "Paired",
        "Base",
        "Mid",
        "Long",
        "Prime",
        "Stride",
        "Deep",
        "Sparse",
        "Slow",
    ]
    from scales import LAGS

    fig, ax = plt.subplots(figsize=(8.8, 3.7))
    xs = np.arange(len(lags))
    for suffix, c, n in [("StdEqual", BLUE, "按人、按类均衡"), ("Std", TEAL, "另给困难窗双倍权重")]:
        y = [d.loc["Lag_" + k + suffix, "errors"] for k in lags]
        ax.plot(xs, y, "o-", label=n, color=c, lw=1.8)
        if suffix == "Std":
            label(ax, 3.36, y[3] - 1.1, str(y[3]), c)
    ax.set(
        xticks=xs,
        xticklabels=["/".join(map(str, LAGS[k])) for k in lags],
        ylabel="错误窗口数",
        xlabel="差分间隔组合  ·  单位为采样点，每点 20 毫秒",
    )
    ax.axhspan(56.8, 61.5, color=LITE)
    ax.set_ylim(56.8, max(80, ax.get_ylim()[1] + 4))
    grid(ax)
    ax.tick_params(axis="x", rotation=30, labelsize=9.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
    finish(fig, "08_lags")


def matrix():
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.95), gridspec_kw={"wspace": 0.32})
    for a, name in zip(axes, ["Spectrum", "Quartet"]):
        d = pick("classes")
        z = d.loc[d.model == name, [f"h{i}" for i in range(1, 7)]].values
        for (i, j), n in np.ndenumerate(z):
            c = TEAL if i == j else (RED if n > 5 else "#F8DED4") if n else LITE
            a.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fc=c, ec="white", lw=2))
            label(
                a,
                j,
                i,
                str(n) if n else "·",
                "white" if c in [RED, TEAL] else INK if n else GRAY,
                size=11.5 if n else 9,
            )
        a.set(
            xlim=(-0.5, 5.5),
            ylim=(5.5, -0.5),
            xticks=range(6),
            xticklabels=LAB,
            yticks=range(6),
            yticklabels=LAB,
            xlabel="预测活动",
        )
        a.set_title(f"{name}   ·   {z.sum() - z.trace()} 错")
        a.set_aspect("equal")
    axes[0].set_ylabel("真实活动")
    finish(fig, "11_confusion")


def who():
    d = read("raw3_cv_windows")
    ids = sorted(d.subject.unique())
    p = d.Spectrum != d.y
    q = d.Quartet != d.y

    def counts(g):
        return g.groupby(d.subject).sum().loc[ids].to_numpy()

    f = counts(p & ~q)
    h = counts(q & ~p)
    i = np.argsort(h - f, kind="stable")
    x = np.arange(len(ids))
    fig, a = plt.subplots(figsize=(8.9, 3.3))
    a.bar(x, f[i], color=TEAL, width=0.62, label="纠正")
    a.bar(x, -h[i], color=RED, width=0.62, label="新增")
    a.scatter(
        x, (f - h)[i], marker="D", color=INK, edgecolors="white", label="净纠正", zorder=5, s=49
    )
    a.axhline(0, color=GRAY, lw=1)
    grid(a)
    a.set(
        xticks=x,
        xticklabels=np.array(ids)[i],
        ylabel="窗口数",
        xlabel="受试者编号  ·  从左至右按净纠正数排列",
        xlim=(-0.6, len(x) - 0.4),
        ylim=(-max(h) - 0.7, max(f) + 1.1),
    )
    a.legend(loc="upper right", ncol=3)
    finish(fig, "12_people")


def paired():
    ks = [
        ("Quartet", "VFlat"),
        ("Quartet", "VNested"),
        ("ABC", "Spectrum"),
        ("B", "Spectrum"),
        ("OldNested", "Spectrum"),
        ("Nested", "Spectrum"),
        ("Compact", "Spectrum"),
        ("Quartet", "Spectrum"),
    ]
    d = pick("pairs").set_index(["model", "baseline"])
    fig, a = plt.subplots(figsize=(8.6, 3.55))
    a.axvline(0, color=INK, lw=1.1)
    x = np.arange(len(ks))[::-1]
    for j, k in zip(x, ks):
        r = d.loc[k]
        c = TEAL if r.lo > 0 else MUTE
        a.hlines(j, r.lo * 100, r.hi * 100, color=c, lw=2.5)
        a.scatter(r.delta * 100, j, s=69, color=c, zorder=4, edgecolor="white")
        label(a, 1.39, j, f"{r.delta * 100:+.2f}", c, size=11.6, ha="right", weight="bold")
    a.set(
        yticks=x,
        yticklabels=[k + "  −  " + b for k, b in ks],
        xlabel="准确率差  ·  百分点",
        xticks=[-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8, 1, 1.2],
        xlim=(-0.43, 1.43),
        ylim=(-0.55, len(x) - 0.45),
    )
    grid(a, "x")
    finish(fig, "13_paired")


def stability():
    d = read("stress")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.12), gridspec_kw={"wspace": 0.3})
    for a, t, title in zip(axes, ["raw3", "bridge"], ["连续标注", "2013 重接"]):
        b = d[d.track == t]
        x = np.arange(6)
        limit = b.limit.iloc[0]
        a.axhspan(limit - 7, limit + 0.5, color="#DEF3EC", zorder=-1)
        a.axvline(4.5, color=GRAY, lw=1, ls=":")
        for model, c, off in [
            ("Spectrum", BLUE, 2.6),
            ("Quartet", TEAL, -3.9 if t == "bridge" else 2.6),
        ]:
            v = (
                b[b.model == model]
                .sort_values("check", key=lambda col: col.replace("LOSO", "z"))
                .errors.to_numpy()
            )
            a.plot(x[:5], v[:5], color=c, lw=1.8)
            a.scatter(x, v, c=c, s=47, label=model, zorder=4)
            for j, n in zip(x, v):
                label(a, j, n + off, str(n), c, size=10.5)
        a.set(
            xticks=x,
            xticklabels=["410", "411", "412", "413", "414", "留一"],
            xlim=(-0.43, 5.48),
            ylim=(limit - 8, limit + 51 if t == "bridge" else limit + 31),
            ylabel="六类总错窗数",
            xlabel="训练增强随机种子     /     逐人留一",
        )
        a.set_title(title, fontsize=12)
        grid(a)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.16)
    )
    finish(fig, "14_stability")


def folds():
    v = pick("folds")
    names = ["Spectrum", "Quartet", "Compact", "Nested"]
    x = np.arange(5)
    fig, a = plt.subplots(figsize=(8.9, 3.16))
    for j, (k, c) in enumerate(zip(names, [MUTE, TEAL, BLUE, GOLD])):
        r = v[v.model == k].sort_values("fold")
        dx = x + (j - 1.5) * 0.19
        a.bar(dx, r.errors, width=0.176, label=k, color=c)
        for i, n in zip(dx, r.errors):
            label(a, i, n + 1, str(n), c, size=10)
    a.set(
        xticks=x,
        xticklabels=["第 %d 折   n=%d" % (h.fold, h.n) for _, h in r.iterrows()],
        ylabel="错窗数",
        ylim=(0, v[v.model.isin(names)].errors.max() + 4),
    )
    grid(a)
    a.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.24))
    finish(fig, "15_folds")


def transfer():
    d = read("pairs")
    fig, a = plt.subplots(figsize=(8.6, 2.8))
    a.axvline(0, color=INK, lw=1)
    a.set(
        xlim=(-0.43, 0.95),
        ylim=(-0.65, 3.65),
        yticks=[3, 2, 1, 0],
        yticklabels=["主线 · 21 人", "主线 · 9 人", "重接 · 21 人", "重接 · 9 人"],
        xticks=[-0.4, -0.2, 0, 0.2, 0.4, 0.6],
        xlabel="Quartet 相对 Spectrum 的准确率差  ·  百分点",
    )
    for i, (t, s) in enumerate(
        [("raw3", "cv"), ("raw3", "review"), ("bridge", "cv"), ("bridge", "review")]
    ):
        u = d.loc[
            (d.model == "Quartet") & (d.baseline == "Spectrum") & (d.track == t) & (d.split == s)
        ].iloc[0]
        c = BLUE if s == "review" else TEAL
        a.hlines(3 - i, u.lo * 100, u.hi * 100, color=c, lw=2.5)
        a.scatter(u.delta * 100, 3 - i, s=76, color=c, zorder=4, edgecolor="white")
        label(a, 0.92, 3 - i, f"净 {int(u.net):+d} 窗", c, ha="right", size=11, weight="bold")
    grid(a, "x")
    finish(fig, "16_transport")


def stress_noise():
    d = read("noise")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.05), gridspec_kw={"wspace": 0.32})
    for a, metric, title in zip(axes, ["errors", "sitstand"], ["六类总错误", "静坐与站立互判"]):
        for k, c in [("Spectrum", BLUE), ("Quartet", TEAL)]:
            w = d[d.model == k].groupby("mrad")[metric].agg(["mean", "min", "max"])
            a.plot(w.index, w["mean"], "o-", color=c, label=k)
            a.fill_between(w.index, w["min"], w["max"], color=c, alpha=0.13)
        a.set(xticks=w.index, ylabel="错窗数", xlabel="每轴噪声标准差  ·  mrad/s")
        a.set_title(title, fontsize=12)
        grid(a)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.16)
    )
    finish(fig, "17_noise")


def residual():
    d = read("raw3_cv_static")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.75), sharey=True, gridspec_kw={"wspace": 0.15})
    for a, y, title in zip(axes, [4, 5], ["真实静坐", "真实站立"]):
        u = d[d.y == y]
        for k, c, m, n in [
            ("unchanged", GRAY, "o", "均正确"),
            ("shared", INK, "x", "均错"),
            ("fixed", TEAL, "^", "纠正"),
            ("added", RED, "D", "新增"),
        ]:
            z = u[u.change == k]
            a.scatter(
                z.rms * 1000,
                z["diff"],
                color=c,
                alpha=0.24 if k == "unchanged" else 0.91,
                s=10 if k == "unchanged" else 44,
                marker=m,
                label=n,
                linewidth=0.9,
            )
        a.set(
            xlabel="重力轴角速度 RMS  ·  mrad/s",
            xscale="log",
            xlim=(2.4, 1480),
            xticks=[3, 10, 30, 100, 300, 1000],
            xticklabels=["3", "10", "30", "100", "300", "1000"],
        )
        a.set_title(title, fontsize=12)
        grid(a)
    axes[0].set_ylabel("一步差分 RMS / 原信号 RMS")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 1.13),
    )
    finish(fig, "18_residual")


def profile():
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), gridspec_kw={"wspace": 0.34})
    a = axes[0]
    d = read("matched")
    for k, c, n in [
        ("rms", TEAL, "角速度幅度"),
        ("diff", BLUE, "差分比值"),
        ("floor", GOLD, "局部下四分位"),
        ("high_low", RED, "高低频比"),
    ]:
        v = d[d.feature == k].sort_values("angle", ascending=False)
        a.plot(range(4), v.avg * 100, label=n, color=c, marker="o")
    a.set(
        xticks=range(4),
        xticklabels=["全部", "≤ 5°", "≤ 2°", "≤ 1°"],
        ylabel="同人坐站配对排序正确率  /  %",
        xlabel="手机倾角之差",
        ylim=(60, 100),
    )
    grid(a)
    a.legend(loc="lower left", ncol=2, fontsize=9.5, columnspacing=0.9, handlelength=1.6)
    b = axes[1]
    d = read("spectrum_profile")
    for y, c in [(4, BLUE), (5, TEAL)]:
        for k, ls in [("all", "-"), ("shared", "--")]:
            v = d[(d.y == y) & (d.change == k)]
            b.plot(
                v.freq,
                100 * v["mean"],
                color=c,
                ls=ls,
                lw=1.7,
                label=LAB[y - 1] + ("全部" if k == "all" else "同错"),
            )
    b.set(
        ylabel="平均功率占比  /  %，对数轴",
        xlabel="重力轴角速度频率  /  Hz",
        yscale="log",
        xlim=(0, 25),
    )
    b.legend(loc="upper right", fontsize=9.4)
    grid(b)
    finish(fig, "19_matched")


def main():
    profile()
    overview()
    concentration()
    signals()
    segment()
    factors()
    paired_dots(
        "06_controls",
        ["B", "OnlyT15", "OnlyT50", "OnlyT75", "OnlyPermB", "C", "OnlyShiftC"],
        [
            "局部 0.5 秒",
            "局部 0.3 秒",
            "局部 1 秒",
            "局部 1.5 秒",
            "局部打乱",
            "跨轴同步",
            "跨轴错位",
        ],
        "六分类总错窗数",
    )
    paired_dots(
        "07_person",
        [
            "Spectrum",
            "B",
            "LocalERM",
            "LocalDRO",
            "LocalMax",
            "LocalPair",
            "LocalHard2",
            "LocalHard5",
            "Gate",
            "Stack20",
        ],
        [
            "旧方案",
            "局部核",
            "均值风险",
            "分组风险",
            "强化分组",
            "同人排序",
            "错窗 × 2",
            "错窗 × 5",
            "条件门控",
            "逻辑堆叠",
        ],
        "六分类总错窗数",
        size=4.0,
    )
    diffcurve()
    paired_dots(
        "09_views",
        [
            "Spectrum",
            "K_Delta",
            "K_DAcc",
            "K_DGyro",
            "K_DFast",
            "K_DMid",
            "K_DSlow",
            "K_Soft",
            "Quartet",
        ],
        [
            "旧方案",
            "全增量",
            "仅加速度",
            "仅角速度",
            "仅 20 ms",
            "仅 100 ms",
            "仅 300 ms",
            "改变核参数",
            "Quartet",
        ],
        "六分类总错窗数",
        size=3.85,
    )
    paired_dots(
        "10_ablate",
        [
            "FullCheck",
            "NoShift",
            "NoLocal",
            "NoHard",
            "NoExtraGyro",
            "NoIncrement",
            "NoNew",
            "OldOnly",
        ],
        [
            "完整重训",
            "去平移",
            "去局部",
            "去加权",
            "去陀螺加权",
            "去增量",
            "去新增距离",
            "完全旧列",
        ],
        "六分类总错窗数",
        source="mechanism",
    )
    matrix()
    who()
    paired()
    stability()
    folds()
    transfer()
    residual()
    if (RES / "noise.csv").exists():
        stress_noise()


if __name__ == "__main__":
    main()
