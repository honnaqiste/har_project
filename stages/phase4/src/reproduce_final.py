"""Independent refit of the fixed decision rule. Starts from signals, bypasses the candidate table."""

from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from pathlib import Path
import numpy as np
import pandas as pd
from data import matrix, FOLDS
from prepare import RES
from rotation import cache
from refine import variants
from predict import fit_model, predict


def task(key):
    track, fold = key
    X, m, y, g, f = matrix(track, fold == 0)
    va = f == fold
    users = np.unique(g[va])
    model = fit_model(track, users if fold else None)
    assert len(users) == (9 if not fold else 5 if fold == 5 else 4)
    p, q = predict(model, X[va])
    df = m[va][["row", "subject", "y", "fold"]].copy()
    df["LGB"] = p.argmax(1) + 1
    df["Final"] = q.argmax(1) + 1
    print(track, fold, len(df), int((df.y != df.Final).sum()), flush=True)
    return df


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("reference", type=Path)
    a.add_argument("--workers", type=int, default=2)
    p = a.parse_args()
    all_results = []
    for track in ("raw3", "bridge"):
        cache(track)
        variants(track)
        with ProcessPoolExecutor(max_workers=p.workers) as pool:
            parts = list(pool.map(task, [(track, j) for j in (*FOLDS, 0)]))
        for tag, rows in [("cv", pd.concat(parts[:-1])), ("review", parts[-1])]:
            table = rows.sort_values("row").reset_index(drop=True)
            table.to_csv(RES / f"{track}_{tag}_refit.csv", index=False)
            # The reference is used only after predictions have been saved.
            ref = pd.read_csv(p.reference / f"{track}_{tag}_windows.csv")
            assert table[["row", "subject", "y", "fold"]].equals(
                ref[["row", "subject", "y", "fold"]]
            )
            for key in ("Final", "LGB"):
                all_results.append(
                    dict(
                        track=track,
                        split=tag,
                        model=key,
                        windows=len(table),
                        errors=(table[key] != table.y).sum(),
                        different=(table[key] != ref[key]).sum(),
                    )
                )
    out = pd.DataFrame(all_results)
    out.to_csv(RES / "refit_check.csv", index=False)
    print(out.to_string(index=False))
    if out.different.sum():
        raise ValueError(
            "Compare numerical backend and refit predictions in the new results directory"
        )
