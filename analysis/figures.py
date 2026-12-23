"""Render figures directly from the exported tables and the 561-D training matrix."""
from common import np, pd, FIG, OUT, LABEL, IDS, load
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

INK, SEA, SUN, BLUE, MUTE = "#152f47", "#00796f", "#d56332", "#3a61a1", "#517083"
available = {font.name for font in font_manager.fontManager.ttflist}
font = next((s for s in ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC",
                         "Source Han Sans SC", "SimHei"] if s in available), None)
if not font:
    raise RuntimeError("Please install Noto Sans CJK SC to render Chinese labels.")
plt.rcParams.update({"font.family":font, "font.size":11, "axes.unicode_minus":False,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.spines.left":False, "axes.spines.bottom":False,
                     "axes.titleweight":"bold", "axes.titlepad":15, "axes.titlesize":13,
                     "axes.labelcolor":MUTE, "text.color":INK, "axes.titlecolor":INK,
                     "xtick.color":MUTE, "ytick.color":MUTE, "xtick.major.size":0,
                     "ytick.major.size":0, "axes.axisbelow":True, "grid.color":"#dce7ea"})


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def export(fig, name):
    fig.savefig(FIG/(name+".png"), dpi=165, bbox_inches="tight", pad_inches=.22)
    plt.close(fig)


def activity():
    x, y, subjects = load("train")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.55), layout="constrained")
    for axis, (col, title) in zip(axes, [(367, "动静分离  ·  X 轴加速度变化率频谱熵"),
                                           (51, "静态姿势  ·  Y 轴重力加速度最大值"),
                                           (10, "上下楼  ·  X 轴身体加速度最大值")]):
        bp = axis.boxplot([x[y == c, col-1] for c in IDS], showfliers=False, widths=.56,
                          patch_artist=True, medianprops={"color":INK, "linewidth":1.7},
                          whiskerprops={"color":MUTE}, capprops={"color":MUTE})
        for j, rect in enumerate(bp["boxes"]):
            rect.set(color=SEA if j < 3 else SUN, alpha=.75)
        axis.set(title=title, ylim=(-1.08, 1.08), yticks=[-1, -.5, 0, .5, 1])
        axis.set_xticks(IDS, LABEL[1:])
        axis.grid(axis="y")
        axis.set_xlabel(f"特征 #{col}", labelpad=8)
    export(fig, "01_activities")

    d = read("variation")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.3, 3.95), layout="constrained",
                                  gridspec_kw={"width_ratios":[.94, 1.13]})
    ax.barh(IDS-.16, d.within_rms, height=.28, color=BLUE, label="同一人不同窗口")
    ax.barh(IDS+.16, d.between_rms, height=.28, color=SUN, label="不同人的均值")
    ax.set_yticks(IDS, d.activity)
    ax.invert_yaxis()
    ax.set(xlim=(0,.88), title="同一活动的两种波动", xlabel="标准化后的均方根波动")
    ax.grid(axis="x")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5,-.19), frameon=False, fontsize=10)
    means = pd.Series(x[:, 50]).groupby([subjects, y]).mean().unstack()
    means = means.sort_values(4)
    idx = np.arange(len(means))
    bx.vlines(idx, means[5], means[4], color="#b1c3cb", lw=2)
    for col, color in [(4, SUN), (5, SEA)]:
        bx.scatter(idx, means[col], c=color, s=34, zorder=3, label=LABEL[col])
    bx.set_xticks(idx, means.index, fontsize=9)
    bx.set(title="同一被试的坐站差异  ·  #51 均值", xlabel="训练被试编号，按静坐均值排序")
    bx.grid(axis="y")
    bx.legend(loc="upper center", bbox_to_anchor=(.5,-.19), frameon=False, ncol=2, fontsize=10)
    export(fig, "02_subjects")


def mistakes():
    d = read("confusions").query("source == 'rerun'")
    svm = d[d.model=="SVM"]
    count = svm["count"].to_numpy().reshape(6,6)
    pct = svm.rate.to_numpy().reshape(6,6)*100
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.45), layout="constrained",
                                  gridspec_kw={"width_ratios":[1,.95]})
    cmap = LinearSegmentedColormap.from_list("errors", ["#eff4f6", "#ffdab9", SUN])
    img = np.ma.masked_array(pct, mask=np.eye(6))
    cmap.set_bad(INK)
    ax.imshow(img, cmap=cmap, vmin=0, vmax=max(10,img.max()), aspect="auto")
    for i, j in np.ndindex(count.shape):
        a = count[i, j]
        ax.text(j, i, f"{a}\n{pct[i,j]:.1f}%" if a else "·", ha="center", va="center",
                fontsize=10, color="white" if i==j or pct[i,j] > 8 else INK)
    ax.set(xticks=IDS-1, xticklabels=LABEL[1:], yticks=IDS-1, yticklabels=LABEL[1:],
           xlabel="预测活动", ylabel="真实活动", title="线性 SVM  ·  窗口数与行内占比")
    base = read("baselines")
    last = np.zeros(len(base))
    for key, title, color in [("sit_stand","坐站互判",SUN), ("dynamic","三种动态活动互判",SEA),
                              ("other","其他", "#b8c9d4")]:
        size = base[key] if key!="other" else base.errors-last
        bx.barh(np.arange(5), size, left=last, height=.55, color=color, label=title)
        for i, n in enumerate(size):
            if n >= 15:
                bx.text(last[i]+n/2, i, f"{n:.0f}", color="white", ha="center", va="center")
        last += size
    for i, n in enumerate(last):
        bx.text(n+5, i, f"{n:.0f}", va="center")
    bx.set_yticks(np.arange(5), ["线性 SVM","逻辑回归","LightGBM","随机森林","KNN"])
    bx.invert_yaxis()
    bx.set(title="五个模型各错在哪里", xlabel="误判窗口数", xlim=(0,315))
    bx.grid(axis="x")
    bx.legend(loc="upper center", bbox_to_anchor=(.5,-.15), ncol=3, fontsize=9, frameon=False)
    export(fig, "03_confusion")

    d = read("svm_window_contrasts")
    fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.75), layout="constrained", sharey=True)
    for ax, (a,b) in zip(axes, [(4,5),(5,4),(2,1),(3,2)]):
        h = d[(d.true==a) & (d.target==b)]
        for i, flag in enumerate([False,True]):
            z = h.position[h.wrong == flag].to_numpy()
            c = SUN if flag else SEA
            ax.boxplot([z], positions=[i], widths=.45, showfliers=False, patch_artist=True,
                       boxprops=dict(facecolor=c, edgecolor=c, alpha=.42),
                       medianprops=dict(color=INK, linewidth=2), whiskerprops=dict(color=MUTE),
                       capprops=dict(color=MUTE))
            if flag:
                ax.scatter(i + np.random.default_rng(1).uniform(-.13,.13,len(z)), z,
                           color=c, s=12, alpha=.7, zorder=1, linewidths=0)
        ax.set_xticks([0,1], [f"分对\n{(~h.wrong).sum()} 个",f"误判\n{h.wrong.sum()} 个"])
        ax.set_title(f"{LABEL[a]} → {LABEL[b]}")
        ax.axhline(0,color=SEA,lw=.9,ls="--")
        ax.axhline(1,color=SUN,lw=.9,ls="--")
        ax.grid(axis="y", alpha=.55)
    axes[0].set_ylabel("沿两类中心连线的位置")
    export(fig, "04_errors")


def ranking():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.1, 5.05), layout="constrained",
                                  gridspec_kw={"width_ratios":[.92,1.08]})
    d = read("feature_importance").head(9).iloc[::-1]
    y = np.arange(len(d))
    ax.barh(y, 100*d.perm_mean, color=SEA, height=.54)
    ax.set_yticks(y, [f"{i}  {name}" for i,name in zip(d.id,d.name)], fontsize=9.5)
    ax.set_xlabel("打乱一列后的准确率降幅（百分点）")
    ax.set_title("单列置换  ·  验证折均值前九位")
    ax.grid(axis="x")
    for i, n in enumerate(d.perm_mean):
        ax.text(n*100+.12, i, f"{n*100:.2f}", va="center", fontsize=9.5)
    ax.set_xlim(0,max(d.perm_mean)*120)
    d = read("group_importance").iloc[::-1]
    y = np.arange(len(d))
    colors = [BLUE if k=="重力与夹角联合" else SEA if n>0 else SUN
              for k,n in zip(d.group,d.refit_f1_drop)]
    bx.barh(y, 100*d.refit_f1_drop, color=colors, height=.56)
    bx.axvline(0, lw=.9, color=INK)
    bx.set_yticks(y, d.group, fontsize=10)
    bx.set_xlabel("删除后重训的 Macro-F1 降幅（百分点）")
    bx.set_title("整组删除  ·  负值表示重训后得分提高")
    bx.grid(axis="x")
    for i, n in enumerate(d.refit_f1_drop):
        bx.annotate(f"{n*100:+.2f}", (n*100,i), xytext=(4 if n>=0 else -4,0),
                    textcoords="offset points", va="center", ha="left" if n>=0 else "right", fontsize=9)
    bx.margins(x=.24)
    export(fig, "05_importance")


def compression():
    d = read("compression")
    fig, ax = plt.subplots(1, 3, figsize=(13.2,3.85), layout="constrained")
    p = d[d.plan.str.startswith("pca")]
    r = d[d.plan.str.startswith("rank")]
    base = d[d.plan=="full"].iloc[0]
    for axis in ax:
        axis.grid(axis="y")
        axis.set_xticks(range(len(p)), p.dim.astype(int))
        axis.set_xlabel("保留维数")
    for col, label, c in [("variance","训练方差",BLUE),("reconstructed","验证重构",SUN)]:
        ax[0].plot(np.arange(len(p)), p[col]*100, "o-", lw=2, c=c, label=label)
    ax[0].set_title("PCA 保留的信息（%）")
    for a, key, scale, title in [(ax[1],"macro_f1",100,"跨被试 Macro-F1（%）"),
                                  (ax[2],"predict_us",1,"每窗口预测耗时（微秒）")]:
        for frame, label, color in [(r, "筛原列",SEA), (p, "PCA",SUN)]:
            a.plot(np.arange(len(p)), frame[key]*scale, "o-", lw=2, c=color, label=label)
        a.axhline(base[key]*scale, color=INK, ls="--", label="561 维")
        a.set_title(title)
    for a in ax:
        a.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5,-.16), ncol=3,
                 fontsize=9, columnspacing=1.1, handlelength=1.5)
    export(fig, "06_compression")


if __name__ == "__main__":
    activity()
    mistakes()
    ranking()
    compression()
