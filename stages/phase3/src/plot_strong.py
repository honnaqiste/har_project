from plots import rd, pair, title, save, TEAL, RED, BLUE, GRAY, RES, np
from measures import risk_curve, nll


def main():
    z = np.load(RES / "raw3_layers.npz")
    m = rd("raw3_windows")
    light = np.load(RES / "raw3_lgb.npz")
    g = m.subject.to_numpy()
    y = m.y.to_numpy() - 1
    ix = m.fold.to_numpy() > 0
    q = z["q_Temp"]
    u = light["q"]
    fig, (a, b) = pair(3.65, (1.1, 1))
    for model, sc, probs, c in [
        ("LightGBM", light["gap"], u, BLUE),
        ("五模软投票", z["s_Gap"], q, TEAL),
    ]:
        risk = risk_curve(probs[ix].argmax(1) != y[ix], sc[ix])
        a.plot(np.arange(1, len(risk) + 1) / len(risk) * 100, risk * 100, c=c, label=model)
    a.axvline(90, c=GRAY, ls="--", lw=1)
    a.grid()
    a.legend(loc="upper left")
    a.set(xlim=(65, 100), ylim=(0, 5), xlabel="覆盖率（%）", ylabel="已答错误率（%）")
    title(a, "A    比较各自的错误与暂缓规则")
    data = sorted(
        (nll(y[g == j], q[g == j]) - nll(y[g == j], u[g == j]), int(j)) for j in np.unique(g[ix])
    )
    d, ids = zip(*data)
    x = np.arange(len(ids))
    b.bar(x, d, color=[TEAL if v < 0 else RED for v in d])
    b.axhline(0, c=GRAY, lw=0.8)
    b.set(
        xticks=x,
        xticklabels=ids,
        xlabel="被试编号",
        ylabel="五模 NLL 减单模 NLL",
        ylim=(-0.33, 0.053),
    )
    b.tick_params(axis="x", labelsize=8.3)
    b.grid(axis="y")
    title(b, "B    校准后的个人 NLL 差异")
    save(fig, "13_strong")


if __name__ == "__main__":
    main()
