"""Make a single offline HTML file with the paired per-window predictions embedded."""

import json
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]


def main():
    names = {
        "Final": "固定方案",
        "FlatAlign": "增强平面核",
        "LGB": "原 LightGBM",
        "Primary": "首轮嵌套",
        "Nested2": "扩展嵌套",
        "FlatAug": "多轴增强单核",
        "FlatGravity": "平面重力组合核",
        "OnlyD": "只换动态",
        "OnlyS": "只换坐站",
        "NoGate": "只用单轴动态支",
        "Fixed": "只用多轴动态支",
        "Align": "双支组合核",
        "Rank": "秩核专家",
        "Tree": "树专家",
        "CE": "分类损失",
        "Sup": "监督对比",
        "Cross": "跨人对比",
    }
    allrows = {}
    for track in ("raw3", "bridge"):
        for split in ("cv", "review"):
            key = track + "_" + split
            df = pd.read_csv(root / "results" / f"{key}_windows.csv")
            ev = pd.read_csv(root / "results" / f"{key}_mechanism.csv")
            assert df.row.equals(ev.row)
            rows = df[["row", "subject", "y", "fold", *names]].astype(int).values.tolist()
            for j, r in enumerate(rows):
                r.extend(
                    [
                        round(ev.gate.iat[j], 4),
                        int(df.start0.iat[j] if track == "raw3" else df.next_row.iat[j]),
                        int(df.experiment.iat[j]) if track == "raw3" else 0,
                    ]
                )
            allrows[key] = rows
    html = (root / "src/dashboard.html").read_text()
    for tag, data in [("NAMES", names), ("RECORDS", allrows)]:
        html = html.replace(
            "__" + tag + "__", json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        )
    (root / "EXPLORE.html").write_text(html)


if __name__ == "__main__":
    main()
