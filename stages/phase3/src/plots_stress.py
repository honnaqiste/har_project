from plots import rd, pair, title, heat, save, plt, np, LAB, INK, TEAL, RED, BLUE, GOLD, GRAY


def curves():
    fig, (a, b) = pair(3.8)
    df = rd("stress_summary").query("split=='cv'")
    for ax, k, t, xname in [
        (a, "rotation", "A    改变手机坐标方向", "旋转幅度（度）"),
        (b, "noise", "B    添加白噪声", "加速度噪声标准差（毫 g，按档位排列）"),
    ]:
        z = df[df.kind.isin([k, "clean"])].sort_values("level")
        x = np.arange(len(z))
        for name, c, n, marker in [
            ("plain", INK, "未增强", "o"),
            ("rotation", BLUE, "旋转", "s"),
            ("noise", GOLD, "噪声", "^"),
            ("joint", TEAL, "联合", "D"),
        ]:
            ax.plot(x, z[name] * 100, label=n, color=c, marker=marker, lw=2, ms=5)
        ax.set(xticks=x, xticklabels=z.level, xlabel=xname, ylabel="逐人 Macro-F1 均值（%）")
        ax.grid(axis="y")
        title(ax, t)
    a.set_ylim(59, 97)
    a.legend(ncol=2, loc="lower left", columnspacing=1.2)
    b.set_ylim(86, 96)
    save(fig, "08_augmentation")


def directions():
    fig, (a, b) = pair(3.85, (1.15, 1))
    x = rd("stress_classes").query(
        "split=='cv' and kind=='rotation' and level==30 and model=='Soft'"
    )
    order = [f"rot30_{axis}{sign}1" for axis in "XYZ" for sign in ["-", "+"]]
    z = x.pivot(index="scenario", columns="label", values="recall").loc[order] * 100
    heat(a, z, LAB, [i[-3:-1] for i in order], ".1f", 30, 100, [RED, "#f7cb96", "#e6f2f1", TEAL])
    a.set_xlabel("真实活动")
    title(a, "A    旋转 30° 后的分类召回率（%）")
    q = rd("stress_alarms").query("split=='cv' and kind in ['clean','rotation']").copy()
    q["wrong"] = q.highwrong / q.high
    z = q.groupby("level").mean(numeric_only=True)
    for k, c, n in [
        ("risk", TEAL, "间隔规则已答错误率"),
        ("wrong", RED, "置信度 ≥ 90% 的错误率"),
        ("ece", BLUE, "校准误差 ECE"),
    ]:
        b.plot(
            z.index,
            z[k] * 100,
            c=c,
            label=n,
            marker={"risk": "o", "wrong": "x", "ece": "s"}[k],
            ls={"risk": "-", "wrong": "--", "ece": "-."}[k],
        )
    b.legend(loc="upper left", fontsize=9.6)
    b.set(xticks=z.index, xlabel="旋转幅度（度）", ylabel="比例（%）", ylim=(0, 22))
    b.grid()
    title(b, "B    干净数据的阈值保持不变")
    save(fig, "09_direction")


def spare():
    fig, a = plt.subplots(figsize=(10.6, 3.5), layout="constrained")
    z = rd("recovery").query("split=='cv' and scenario!='mean'")
    x = np.arange(len(z))
    for offset, (k, c, label) in enumerate(
        [
            ("LR", GRAY, "原始 LR"),
            ("Soft", BLUE, "原五模软投票"),
            ("Spare", TEAL, "对应单轴备用 LR"),
        ]
    ):
        pos = x + 0.24 * (offset - 1)
        a.bar(pos, 100 * z[k], width=0.22, color=c, label=label)
        for i, v in enumerate(100 * z[k]):
            a.text(pos[i], v + 2, f"{v:.1f}", ha="center", fontsize=9.4, color=INK)
    a.set(
        xticks=x,
        xticklabels=["加速度 " + k for k in "XYZ"] + ["角速度 " + k for k in "XYZ"],
        ylim=(0, 118),
        yticks=[0, 20, 40, 60, 80, 100],
        ylabel="逐人 Macro-F1 均值（%）",
        xlabel="整窗归零的通道",
    )
    a.grid(axis="y")
    a.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.05))
    save(fig, "10_fallback")


def guard():
    fig, (a, b) = pair(3.25)
    z = rd("guard_cases").query("split=='cv'").copy()
    z = z.merge(
        rd("stress_alarms").query("split=='cv'")[["scenario", "kind", "level"]], on="scenario"
    )
    z = z[z.kind.isin(["clean", "rotation"])].groupby(["method", "level"]).mean(numeric_only=True)
    for k, c, label in [
        ("Support", GRAY, "仅姿态"),
        ("Hybrid", RED, "间隔与姿态"),
        ("Gap", TEAL, "仅间隔"),
    ]:
        d = z.loc[k]
        for ax, metric in [(a, "coverage"), (b, "risk90")]:
            ax.plot(d.index, 100 * d[metric], c=c, label=label, marker="o")
    a.set_ylim(10, 100)
    b.set_ylim(0, 29)
    for ax, t in [
        (a, "A    训练阈值下的实际覆盖率（%）"),
        (b, "B    相同 90% 预算的已答错误率（%）"),
    ]:
        ax.grid()
        ax.set(xticks=[0, 10, 30, 60], xlabel="旋转幅度（度）")
        title(ax, t)
    a.legend(ncol=1, loc="lower left", fontsize=9)
    save(fig, "11_guard")


def overview():
    d = rd("contrasts").query('split=="cv" and track=="raw3"')
    z = rd("stress_contrasts").query('split=="cv" and model=="joint"')
    rows = [
        d[d.comparison == k].iloc[0]
        for k in ["Soft-SVM", "Hard-SVM", "Weighted-SVM", "Stack-SVM", "Chosen-SVM"]
    ]
    rows += [
        z[(z.kind == k) & (z.level == lv)].iloc[0]
        for k, lv in [("clean", 0), ("rotation", 30), ("mixed", 30), ("lost", 0)]
    ]
    fig, (a, b) = pair(3.3)
    for ax, q, names, label in [
        (
            a,
            rows[:5],
            ["软投票", "硬投票", "加权", "堆叠", "内层选子集"],
            "A    五个方案相对线性 SVM",
        ),
        (
            b,
            rows[5:],
            ["干净信号", "30° 旋转", "斜轴与噪声", "单轴归零"],
            "B    联合增强相对原始 LR",
        ),
    ]:
        ax.axvline(0, lw=1.3, c=GRAY, ls="--")
        for i, x in enumerate(q):
            c = TEAL if x.low > 0 else (RED if x.high < 0 else BLUE)
            ax.plot([100 * x.low, 100 * x.high], [i, i], color=c, lw=2)
            ax.scatter([100 * x["mean"]], [i], color=c, s=50, zorder=4)
            ax.text(
                100 * x.high + 0.028 * (100 * max(t.high for t in q)),
                i,
                f"{100 * x['mean']:+.2f}",
                ha="left",
                va="center",
                fontsize=9.5,
            )
        ax.set(
            yticks=np.arange(len(q)),
            yticklabels=names,
            ylim=(len(q) - 0.4, -0.65),
            xlabel="逐人 Macro-F1 差值（百分点）",
            xlim=(-0.3, 3.65) if ax is a else (-7, 11.9),
        )
        ax.grid(axis="x")
        title(ax, label)
    save(fig, "12_intervals")


if __name__ == "__main__":
    for fn in (curves, directions, spare, guard, overview):
        fn()
