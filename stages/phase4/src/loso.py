"""Leave-one-person-out refits of all three headline classifiers."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
import pandas as pd
from predict import fit_model, predict
from data import DATA, matrix
from prepare import RES
from flat import mix
from geometry import standard, geometry
from models import balance, kernel


def job(person):
    path = DATA / f"loso_{person:02d}.csv"
    if path.exists():
        return
    X, m, y, g, f = matrix("raw3")
    tr, va = g != person, g == person
    p, v = predict(fit_model("raw3", person), X[va])
    aug = np.load(DATA / "raw3_augment.npy")
    x = np.vstack([X[tr], aug[tr]])
    t = X[va]
    a, b = standard(x, t)
    i, j = standard(geometry(x)[0], geometry(t)[0])
    q = kernel(mix(a, i), mix(b, j), np.tile(y[tr], 2), 5, 0.35, np.tile(balance(y[tr], g[tr]), 2))
    m.loc[va, ["row", "subject", "y"]].assign(
        LGB=p.argmax(1) + 1, FlatAlign=q.argmax(1) + 1, Final=v.argmax(1) + 1
    ).to_csv(path, index=False)
    print("LOSO", person, len(q), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    people = sorted(matrix("raw3")[1].subject.unique())
    with ProcessPoolExecutor(max_workers=p.parse_args().workers) as pool:
        list(pool.map(job, people))
    df = pd.concat([pd.read_csv(DATA / f"loso_{person:02d}.csv") for person in people]).sort_values(
        "row"
    )
    assert (df.row.values == np.arange(1, len(df) + 1)).all()
    df.to_csv(RES / "raw3_loso.csv", index=False)
