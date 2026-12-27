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
        "svg.hashsalt": "p7",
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


TR = ["raw3", "bridge"]
TITLES = ["连续标注主线", "2013 重接"]


def twin(height=3.9, w=0.29):
    fig, ax = plt.subplots(1, 2, figsize=(10.1, height), gridspec_kw={"wspace": w})
    for i, a in enumerate(ax):
        a.set_title(TITLES[i], loc="left")
    return fig, ax


def overview():
    fig, ax = twin(3.55, 0.34)
    names = ["QSmooth", "Quartet", "Nested", "Flex"]
    for i, (t, a) in enumerate(zip(TR, ax)):
        v = summary(t, "loso").loc[names]
        cap = int(v.max_allowed.iloc[0])
        dots(
            a,
            ["六 · 单模型", "六 · Quartet", "七 · 内层重选", "七 · 固定方案"],
            v.errors.tolist(),
            cap + 0.5,
            [MUTE, BLUE, GOLD, TEAL],
            pad=(38, 150),
        )
        a.set_title(f"{TITLES[i]}   /   至多 {cap} 错", loc="left")
        a.set_xlabel("逐人留一的总错窗数")
    finish(fig, "01_target")


def person():
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.1), gridspec_kw={"hspace": 0.7})
    for a, t, title in zip(axes, TR, TITLES):
        d = pick("people", t, "loso").pivot(index="subject", columns="model", values="errors")
        x = np.arange(len(d))
        a.axvspan(1.6, 4.4, color="#FCF0E4")
        a.bar(x - 0.17, d.Quartet, 0.33, color=BLUE, label="Quartet")
        a.bar(x + 0.17, d.Flex, 0.33, color=TEAL, label="Flex_Far")
        for j, u in enumerate(d.Flex):
            if u:
                label(a, j + 0.17, u + 1.4, str(u), TEAL, size=9.7)
        a.set_title(title, loc="left")
        a.set_ylabel("错窗数")
        a.set_ylim(0, 21)
        a.set_xticks(x, [f"S{j}" for j in d.index])
        a.set_xlim(-0.6, len(x) - 0.4)
        grid(a)
    axes[0].legend(loc="upper right", ncols=2)
    finish(fig, "02_by_person")


def joint():
    f, ax = twin(3.95, 0.27)
    for i, (t, a) in enumerate(zip(TR, ax)):
        v = pick("people", t, "hard")
        d = v.pivot(index="subject", columns="model", values="errors")
        x = np.arange(3)
        for l, (name, color) in enumerate(zip(["QSmooth", "Quartet", "Flex"], [GRAY, BLUE, TEAL])):
            u = x + (l - 1) * 0.23
            a.bar(u, d[name], 0.215, color=color, label=name if name != "Flex" else "Flex_Far")
            for j, y in zip(u, d[name]):
                label(a, j, y + 1.3, str(y), color if name != "QSmooth" else MUTE, size=10.5)
        a.set_xticks(x, ["S5", "S6", "S7"])
        a.set_ylim(0, 32)
        a.set_ylabel("错窗数")
        grid(a)
    f.legend(
        *ax[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.085),
        ncols=3,
    )
    finish(f, "03_joint")


def paired():
    p = read("pairs").query("model=='Flex' and baseline=='Quartet'")
    f, ax = twin(3.6, 0.29)
    for t, a in zip(TR, ax):
        d = p[p.track == t].set_index("split").loc[["cv", "loso", "hard", "review"]]
        y = np.arange(4)[::-1]
        a.barh(y, -d.added, height=0.46, color=RED, label="新增")
        a.barh(y, d.fixed, height=0.46, color=TEAL, label="纠正")
        for j, (_, v) in zip(y, d.iterrows()):
            label(a, -v.added - 1, j, str(v.added), RED, ha="right")
            label(a, v.fixed + 1, j, str(v.fixed), TEAL, ha="left")
        a.set_yticks(y, ["按人五折", "逐人留一", "三人同留", "九人复核"])
        a.set_xlim(-23, 32)
        a.axvline(0, color=INK, lw=1)
        a.set_xticks([-20, -10, 0, 10, 20, 30], ["20", "10", "0", "10", "20", "30"])
        a.set_xlabel("新增错窗    ←                 →    纠正错窗")
        grid(a, "x")
    finish(f, "04_paired")


def band():
    f, ax = twin(3.3, 0.32)
    for t, a in zip(TR, ax):
        u = read(t + "_scales")
        u = u[u["mode"] == "Original"]
        for j, (c, txt) in enumerate(
            zip(["av", "ah", "gv", "gh"], ["垂直加速", "水平加速", "轴向角速", "水平角速"])
        ):
            b = u[u.component == c].pivot(index="subject", columns="label", values="rough")
            for _, v in b.iterrows():
                a.plot([j - 0.18, j + 0.18], v, color=GRAY, alpha=0.53, lw=0.9)
            for y, k, color in [(j - 0.18, 4, BLUE), (j + 0.18, 5, TEAL)]:
                a.scatter(np.full(len(b), y), b[k], s=10, color=color, alpha=0.65)
                a.hlines(b[k].median(), y - 0.09, y + 0.09, color=INK, lw=2)
        a.set_xticks(range(4), ["垂直加速", "水平加速", "轴向角速", "水平角速"])
        a.set_ylim(0.05, 1.44)
        a.set_ylabel("20 ms 差分 RMS / 原 RMS")
        grid(a)
    f.legend(
        handles=key([("静坐", BLUE), ("站立", TEAL)]),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncols=2,
    )
    finish(f, "05_passband")


def smallpair(df, keys, labs, tag, measure, anchor=None):
    f, ax = twin(3.85, 0.43)
    v = df.pivot(index="model", columns="track", values="errors").loc[keys]
    lo, hi = v.min().min(), v.max().max()
    for t, a in zip(TR, ax):
        x = v[t]
        dots(
            a,
            labs,
            x.tolist(),
            x.loc[anchor] if anchor else None,
            [
                MUTE
                if k == anchor
                else TEAL
                if j <= (x.loc[anchor] if anchor else x.median())
                else RED
                for k, j in x.items()
            ],
            pad=(lo - 2, hi + 2),
        )
        a.set_xlabel(measure)
    finish(f, tag)


def parts():
    p = read("probe_scores")
    v = p[p.branch == "s"].rename(columns={"block": "model"})
    smallpair(
        v,
        ["Anchor", "L11", "Signed", "AreaV", "AbsArea", "HAreaInt", "TraceGH", "DriftGV"],
        [
            "无新量",
            "变化比",
            "有向时滞",
            "有向面积",
            "面积绝对值",
            "积分路径",
            "时间重心组",
            "轴向漂移",
        ],
        "06_motion",
        "坐站错窗数 · 初筛",
        "Anchor",
    )
    v = read("stride_scores")
    smallpair(
        v,
        ["Base90", "Phase90", "Impact90", "Step90", "Hiprot", "Hippitch", "Hip90"],
        ["原双路", "谐波相位", "冲击偏度", "水平周期", "仅旋转", "仅俯仰", "轴向周期双路"],
        "07_walk",
        "动态错窗数 · 按人五折",
        "Base90",
    )
    u = read("subjects_scores")
    smallpair(
        u,
        ["Quiet", "Style6", "Match1_2", "Mix3_8Plus", "Twin3_8Plus", "Soft"],
        ["困难加权", "抑制人间差", "近邻配对", "多原型融合", "同人原型对", "取消加倍"],
        "08_prototypes",
        "坐站错窗数 · 按人五折",
        "Quiet",
    )


def power():
    d = read("strength_scores")
    from matplotlib.colors import LinearSegmentedColormap

    f, ax = twin(3.8, 0.34)
    cm = LinearSegmentedColormap.from_list("calm", ["#05796c", "#d4edea", "#f0f3f5", "#fae1d2"])
    for t, a in zip(TR, ax):
        v = d[d.track == t].pivot(index="scale", columns="alpha", values="errors")
        a.imshow(v, aspect="auto", cmap=cm)
        for (i, j), n in np.ndenumerate(v.to_numpy()):
            label(
                a,
                j,
                i,
                str(n),
                "white" if n <= v.min().min() + 0.18 * (v.max().max() - v.min().min()) else INK,
                weight="bold" if (i, j) == (2, 2) else "normal",
            )
        a.add_patch(plt.Rectangle((1.53, 1.53), 0.94, 0.94, edgecolor="#E89F23", lw=3, fill=False))
        a.set_yticks(range(6), [f"{j:.3f}" for j in v.index])
        a.set_xticks(range(4), [f"{j:.0%}" for j in v.columns])
        a.set_xlabel("七项新坐站特征的核距离权重")
        a.set_ylabel("训练受试者的加权系数")
    finish(f, "09_response")


def shifts():
    f, ax = twin(3.4, 0.33)
    for t, a in zip(TR, ax):
        v = read("pose_gap").query("track==@t")
        for _, r in v.iterrows():
            sel = r.subject in (5, 6, 7)
            a.scatter(r.degrees, r.weight, c=RED if sel else TEAL, s=52 if sel else 32)
            if sel:
                a.annotate(
                    "S" + str(int(r.subject)),
                    (r.degrees, r.weight),
                    xytext=(5, 7) if r.subject != 7 else (6, -9),
                    textcoords="offset points",
                    color=RED,
                )
        a.axhline(1, color=MUTE, ls="--", lw=1)
        grid(a, "both")
        a.set_ylabel("训练总权重 / 等人权重")
        a.set_xlabel("坐站重力方向中心夹角（度）")
        a.set_ylim(0.05, 2.8)
    finish(f, "10_weight")


def confusion():
    f, ax = twin(4.0, 0.22)
    for t, a in zip(TR, ax):
        d = pick("classes", t, "loso")
        v = d[d.model == "Flex"].sort_values("label")[[f"pred{i}" for i in range(1, 7)]].values
        for (i, j), x in np.ndenumerate(v):
            if i == j:
                co = TEAL
            elif x == 0:
                co = "#f1f5f7"
            else:
                co = "#f8ceba" if x < 10 else "#e9996b"
            a.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, color=co))
            label(
                a,
                j,
                i,
                str(int(x)) if x else "·",
                "white" if i == j else (INK if x else GRAY),
                size=10.4,
            )
        a.set_xlim(-0.5, 5.5)
        a.set_ylim(5.5, -0.5)
        a.set_xticks(range(6), LAB)
        a.set_yticks(range(6), LAB)
        a.set_xlabel("模型预测")
        a.set_ylabel("真实活动")
    finish(f, "11_matrix")


def uncertainty():
    d = read("pairs")
    d = d[(d.baseline == "Quartet") & (d.model == "Flex")]
    fig, a = plt.subplots(figsize=(9.8, 3.7))
    for i, (t, n) in enumerate(zip(TR, TITLES)):
        u = d[d.track == t].set_index("split").loc[["cv", "loso", "review"]]
        for j, (_, r) in enumerate(u.iterrows()):
            y = 5 - (3 * i + j)
            co = TEAL if i == 0 else BLUE
            a.hlines(y, 100 * r.lo, 100 * r.hi, lw=3, color=co)
            a.plot(r.delta * 100, y, "o", color=co, ms=9, mec="white")
            label(a, 0.76, y, f"{r.delta * 100:+.3f}", co, weight="bold", size=10)
    a.axvline(0, color=INK, ls="--", lw=1)
    a.set_yticks(
        range(6)[::-1],
        [s + "  /  " + m for s in ["主线", "重接"] for m in ["五折", "留一", "九人"]],
    )
    a.set_xlim(-0.4, 0.84)
    a.set_ylim(-0.6, 5.6)
    a.set_xlabel("相对 Quartet 的准确率变化（百分点）")
    grid(a, "x")
    finish(fig, "12_uncertainty")


def stress():
    fig, ax = twin(3.65, 0.25)
    for t, a in zip(TR, ax):
        d = read("stress").query("track==@t")
        v = d.pivot(index="check", columns="model", values="errors")
        names = [f"seed{i}" for i in range(410, 415)] + [f"group{i}" for i in range(1, 6)]
        v = v.loc[names]
        cap = int(d.max_allowed.iloc[0])
        x = np.r_[0:5, 6:11]
        a.axvspan(5.35, 10.6, color=LITE)
        a.axhline(cap + 0.5, ls="--", color=RED, lw=1.4)
        for k, col, m in [("Quartet", BLUE, "o"), ("Flex", TEAL, "D")]:
            for idx in [slice(None, 5), slice(5, None)]:
                a.plot(x[idx], v[k].values[idx], marker=m, color=col, ms=5.3, lw=1.6)
        a.set_ylabel("错窗数")
        a.set_xticks(x, list(map(str, range(410, 415))) + list("12345"))
        a.set_xlabel("增强种子                              重新分组")
        a.set_xlim(-0.6, 10.6)
        a.set_ylim((48, 85) if t == "raw3" else (60, 121))
        grid(a)
    fig.legend(
        handles=key([("Quartet", BLUE), ("Flex_Far", TEAL), ("严格过线边界", RED)]),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.19),
        ncols=3,
    )
    finish(fig, "13_stress")


def challenge():
    d = read("challenge")
    smallpair(
        d.rename(columns={"condition": "model"}),
        ["Original", "Y-10", "Y-5", "Y+5", "Y+10", "Z-5", "Z+5", "Blur", "Sharp"],
        ["原信号", "Y −10°", "Y −5°", "Y +5°", "Y +10°", "Z −5°", "Z +5°", "平滑", "锐化"],
        "14_sensitivity",
        "九人复核错窗数",
        "Original",
    )


def wave():
    v = read("wave")
    f, axes = plt.subplots(2, 1, figsize=(10, 4.1), sharex=True, gridspec_kw={"hspace": 0.32})
    for a, name, lab in zip(axes, ["ax", "gx"], ["X 轴加速度（g）", "X 轴角速度（rad/s）"]):
        for j, k, c in zip(["raw", "bridge"], ["连续记录同位置", "2013 重接"], [BLUE, RED]):
            a.plot(v.time, v[j + "_" + name], label=k, c=c, lw=1.65)
        a.set_xlim(0, 3)
        a.set_ylabel(lab)
        grid(a, "both")
    axes[0].legend(ncols=2, loc="lower left", bbox_to_anchor=(0.45, 1.01))
    axes[-1].set_xlabel("窗内时刻（秒）")
    finish(f, "15_matched")


def posture():
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(10, 5.1),
        sharex=True,
        sharey=True,
        gridspec_kw={"hspace": 0.34, "wspace": 0.16},
    )
    for i, t in enumerate(TR):
        df = read(t + "_posture")
        for j, s in enumerate([5, 6, 7]):
            u = df[df.subject == s]
            a = axes[i, j]
            for y, c, style in zip([4, 5], [BLUE, TEAL], ["o", "^"]):
                z = u[u.y == y]
                a.scatter(z.tilt, z.first_ratio, c=c, s=21, marker=style, alpha=0.65)
                z = z[z.Flex != z.y]
                a.scatter(
                    z.tilt,
                    z.first_ratio,
                    marker=style,
                    facecolors="none",
                    edgecolors=RED,
                    s=47,
                    linewidth=0.85,
                )
            grid(a, "both")
            a.set_title(
                ("主线" if i == 0 else "重接") + " · S" + str(s), loc="left", fontsize=11, pad=6
            )
            if j == 0:
                a.set_ylabel("角速度变化比")
            if i == 1:
                a.set_xlabel("重力 Y 轴倾角（度）")
    fig.legend(
        handles=key([("静坐", BLUE), ("站立", TEAL), ("红边为误判", RED)]),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.13),
        ncols=3,
    )
    finish(fig, "16_subjects")


def addback():
    f, ax = twin(3.5, 0.22)
    v = read("addback")
    order = ["none", "11", "27", "30", "11+27", "11+30", "27+30", "11+27+30"]
    for i, (t, a) in enumerate(zip(TR, ax)):
        d = v[(v.track == t) & (v.target == 25)].set_index("added").loc[order]
        x = np.arange(8)
        a.bar(x, d.static, 0.72, color=TEAL, label="静态错窗")
        a.bar(x, d.dynamic, 0.72, bottom=d.static, color=GOLD, label="动态错窗")
        for x0, e in zip(x, d.errors):
            label(a, x0, e + 1.3, str(e), INK)
        a.set_xticks(
            x, ["无", "11", "27", "30", "11+27", "11+30", "27+30", "全部"], rotation=30, ha="right"
        )
        a.set_ylabel("S25 错窗数")
        a.set_ylim(0, max(29, d.errors.max() + 3))
        grid(a)
    f.legend(
        *ax[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.17), ncols=2
    )
    finish(f, "17_addback")


def nested():
    f, ax = twin(3.55, 0.34)
    for i, (t, a) in enumerate(zip(TR, ax)):
        v = pick("people", t, "loso").pivot(index="subject", columns="model", values="errors")
        c = read("choices")
        c = c[(c.track == t) & c.chosen & c.outer.str.startswith("s")]
        c = c.set_index(c.outer.str[1:].astype(int))
        order = ["Neutral", "Q", "S", "Near", "Far", "Mid"]
        vals = [sum(c.candidate == k) for k in order]
        a.barh(range(6), vals, height=0.5, color=[TEAL if k == "Far" else BLUE for k in order])
        for j, q in enumerate(vals):
            label(a, q + 0.4, j, str(q), ha="left")
        a.set_yticks(range(6), ["无新量", "Quiet", "Split", "近姿态优先", "远姿态优先", "等人权重"])
        a.set_xlim(0, 21)
        a.set_xticks([0, 5, 10, 15, 20])
        a.set_xlabel("21 个留一外折中的入选次数")
        grid(a, "x")
    finish(f, "18_nested")


def gains():
    f, ax = twin(3.85, 0.4)
    ks = ["QSmooth", "Quartet", "Compass", "Neutral", "Mid", "Flex", "Nested"]
    for a, t in zip(ax, TR):
        d = summary(t).loc[ks]
        x = np.arange(len(d))[::-1]
        a.barh(x, d.ss, height=0.58, color=TEAL, label="坐站真值错窗")
        a.barh(x, d.dynamic, height=0.58, left=d.ss, color=GOLD, label="动态真值错窗")
        if d.other.sum() > 0:
            a.barh(x, d.other, height=0.58, left=d.ss + d.dynamic, color=GRAY, label="躺卧错窗")
        a.set_xlim(0, 163)
        a.set_yticks(
            x, ["QSmooth", "Quartet", "Compass", "无新坐站量", "等人权重", "Flex_Far", "内层重选"]
        )
        for j, r in zip(x, d.itertuples()):
            label(a, r.errors + 3, j, str(r.errors), ha="left")
        a.set_xlabel("按人五折错窗数")
        grid(a, "x")
    f.legend(
        *ax[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.16), ncols=3
    )
    finish(f, "19_families")


def influence():
    fig, ax = plt.subplots(2, 1, figsize=(10.5, 5), gridspec_kw={"hspace": 0.84})
    v = read("delete_one")
    for a, s in zip(ax, [6, 25]):
        d = v[v.target == s].pivot(index="excluded", columns="track", values="extra")
        x = np.arange(len(d))
        for i, t in enumerate(TR):
            a.bar(x + (i - 0.5) * 0.36, d[t], 0.34, color=[TEAL, BLUE][i], label=TITLES[i])
        a.axhline(0, lw=1, color=INK)
        a.set_xticks(x, [f"S{j}" for j in d.index])
        a.set_title(f"留出 S{s}   /   横轴为额外移除的训练受试者", loc="left", pad=8, fontsize=12)
        a.set_ylabel("错窗增量")
        grid(a)
        a.set_ylim(min(0, d.min().min()) - 1, d.max().max() + 2)
    ax[0].legend(ncols=2, loc="upper right")
    finish(fig, "20_influence")


def main():
    overview()
    person()
    joint()
    paired()
    band()
    parts()
    power()
    shifts()
    confusion()
    uncertainty()
    stress()
    challenge()
    wave()
    posture()
    nested()
    gains()
    addback()
    influence()


if __name__ == "__main__":
    main()
