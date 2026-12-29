"""Record the development decision before allowing outcomes from other partitions."""

import json
import hashlib
import pandas as pd
from prepare import RES, ROOT, writej
from station import PARAMS

FILES = [
    "PROTOCOL.md",
    "DYNAMIC.md",
    "src/base.py",
    "src/paths.py",
    "src/primary.py",
    "src/stride.py",
    "src/fit7.py",
    "src/routes.py",
    "src/station.py",
    "src/still.py",
    "src/panel.py",
    "src/strength.py",
    "src/lock.py",
    "src/external.py",
    "results/ranking.csv",
    "results/panel_scores.csv",
    "results/strength_scores.csv",
    "results/lock.json",
]
NAMES = ["Neutral", "Mid", "Near", "Far", "Q", "S"]


def lock():
    a = pd.read_csv(RES / "ranking.csv")
    assert a.iloc[0].recipe == "Flex_Far"
    b = pd.read_csv(RES / "strength_scores.csv").pivot(
        index="recipe", columns="track", values="errors"
    )
    assert (b.loc["P10A16"].values == a.loc[0, ["bridge", "raw3"]].values).all()
    score = b.div([6752, 6191]).max(1)
    assert (score.min(), b[score == score.min()].sum(1).min()) == (
        score["P10A16"],
        b.loc["P10A16"].sum(),
    )
    out = dict(
        version=7,
        scope="21 participants only, both sources, development CV",
        fixed="Flex_Far",
        static_block="Flex",
        static_params=PARAMS["Far"],
        gait="Hip90",
        extra_columns=[7, 4],
        shortlist=NAMES,
        criterion="Minimize the maximum pooled error rate across tracks, then total errors, then maximize mean participant macro F1. Local check separately.",
        inner="For each source separately, minimize sit/stand errors then mean per-person sit/stand error then listed order, training-only original person groups. Refit the winner on all available training subjects. Only the static decision is selected.",
        stress=[
            "LOSO",
            "simultaneous 5 6 7",
            "rotation seeds 410 to 414",
            "5 new 5-way partitions seeds 70701 to 70705",
            "previous nine",
        ],
        interpretation="Development history seen. Neither fresh data nor an external timestamp.",
    )
    writej(RES / "lock.json", out)
    file = ROOT / "validation" / "locked.sha256"
    digest = "".join(
        hashlib.sha256((ROOT / f).read_bytes()).hexdigest() + "  " + f + "\n" for f in FILES
    )
    if file.exists():
        assert file.read_text() == digest
    else:
        file.write_text(digest)
    print("locked", out["fixed"], len(FILES))


def checked():
    data = json.loads((RES / "lock.json").read_text())
    assert data["fixed"] == "Flex_Far" and data["shortlist"] == NAMES
    return data


if __name__ == "__main__":
    lock()
