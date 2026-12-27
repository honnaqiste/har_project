"""Offline, paired audit of archived predictions. Requires only Python 3.10+.

Export reads the original five experiments and the upstream checkout.
Replay uses only the compact tables and refuses to change published results.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import random
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED, DRAWS = 20261227, 20000
META = "track split row subject y fold experiment segment_start segment_end start0 stop0 offset_index next_row".split()
SIZES = {"uci": (7352, 2947), "raw3": (6191, 2502), "bridge": (6752, 2690)}
LABELS = tuple("123456")
PHASE3 = "SVM LR LGB RF KNN Hard Soft Weighted Stack".split()
UPSTREAM = ("SVM", "logistic_regression", "LightGBM", "random_forest", "KNN")
UP_HASH = {
    "predictions": "690f037fb7de189a92dc0ba566414c74e1a99ed6aadf09e251ccbec374b6559b",
    "subject_folds": "265c49473b0cc21e89ef89e88eedb8c57856e8c774684f30fdabb62e99769229",
}
BASE = "24d1b1cac7c00d6570cec17a5f08ab8599708e2a"
FIELDS = {
    4: "LGB FlatAlign FlatAug Primary Final Nested2",
    5: "LGB FlatAlign FlatAug Final Fixed Nested VFlat VReg VOnlyD VOnlyS Spectrum VNested",
    6: "Final VFlat Spectrum VNested QSmooth ABC Quartet Compact Nested",
    7: "QSmooth Quartet Flex Nested Compass",
    "remove": "Spectrum Quartet FullCheck NoNew OldOnly NoIncrement NoExtraGyro NoLocal NoHard NoShift",
}
RENAME = {"Nested2": "Nested4", "Fixed": "Fixed5", "Flex": "Flex_Far", "FullCheck": "Quartet"}
AUX = ("repeat", "addback", "addback_windows", "delete_one_windows")
BASIS = ["windows.csv.gz", "folds.csv", "sources.csv"] + [s + ".csv.gz" for s in AUX]


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def decode(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def encoded(rows, columns=None):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=columns or rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {k: format(v, ".10f") if isinstance(v, float) else v for k, v in row.items()}
        )
    return handle.getvalue().encode("utf-8")


def dump_json(data):
    return (json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def save(file, data):
    # Hash uncompressed bytes so that the certificate is portable across zlib builds.
    if file.suffix == ".gz":
        with file.open("wb") as handle:
            with gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as f:
                f.write(data)
    else:
        file.write_bytes(data)


def content(file):
    return gzip.decompress(file.read_bytes()) if file.suffix == ".gz" else file.read_bytes()


def group(rows, *keys):
    blocks = defaultdict(list)
    for row in rows:
        key = row[keys[0]] if len(keys) == 1 else tuple(row[k] for k in keys)
        blocks[key].append(row)
    return blocks


def put(item, key, val):
    if key in item:
        check(item[key] == val, ("archived values disagree", key, item, val))
    item[key] = val


def merge(rows, new, phase):
    """Redundant identities AND duplicated baseline predictions must match."""
    if not rows:
        rows.extend({k: v for k, v in r.items() if k in META} for r in new)
    check(len(rows) == len(new), ("length mismatch", phase))
    for target, r in zip(rows, new):
        for k in META:
            if k in r:
                put(target, k, r[k])
        if phase == 3:
            for k in PHASE3:
                put(target, k, r["h_" + k])
        else:
            for k in FIELDS[phase].split():
                if k == "Compass" and "Compass" not in r:
                    continue
                if k == "Nested" and phase == 7 and target["split"] == "hard":
                    continue
                key = "Nested" + str(phase) if k == "Nested" else RENAME.get(k, k)
                put(target, key, r[k])


def export(archive, upstream, dest):
    sources = []

    def load(relpath, upstream_file=False):
        raw = ((upstream if upstream_file else archive) / relpath).read_bytes()
        rows = decode(raw)
        name = ("upstream/" if upstream_file else "") + relpath
        sources.append(dict(source=name, sha256=sha(raw), rows=len(rows)))
        return rows

    def write(name, rows, **kw):
        save(dest / name, encoded(rows, **kw))

    original = {}
    for name, digest in UP_HASH.items():
        original[name] = load("analysis/results/" + name + ".csv", True)
        snap = load(f"phase3/inputs/{name}.csv")
        check(
            sources[-1]["sha256"] == digest and snap == original[name],
            f"{name} differs from upstream",
        )
    write("folds.csv", original["subject_folds"])
    all_rows, cols = [], META.copy()
    for t in SIZES:
        p3 = group(load(f"phase3/results/{t}_windows.csv"), "split") if t != "bridge" else {}
        for s in ("cv", "review") if t == "uci" else ("cv", "review", "loso", "hard"):
            rows = []
            if s in p3:
                merge(rows, p3[s], 3)
            if t != "uci":
                for p in [4, 5, 6, 7] if s in ("cv", "review") else [7]:
                    file = f"phase{p}/results/{t}_{s}_windows.csv"
                    data = load(file)
                    if not rows:
                        rows = [dict(track=t, split=s) for _ in data]
                    merge(rows, data, p)
                if s == "cv":
                    merge(rows, load(f"phase6/results/{t}_knockouts.csv"), "remove")
            for r in rows:
                put(r, "track", t)
                put(r, "split", s)
            if (t, s) == ("uci", "review"):
                check(len(rows) == len(original["predictions"]), "archive size")
                for r, u in zip(rows, original["predictions"]):
                    for a, b in zip(
                        ("row", "subject", "y", "SVM"), ("test_row", "subject", "true", "SVM")
                    ):
                        put(r, a, u[b])
                    for name, key in zip(PHASE3[:5], UPSTREAM):
                        r["archive_" + name] = u[key]
                    votes = Counter(u[k] for k in UPSTREAM)
                    win, freq = votes.most_common(1)[0]
                    r["archive_Hard"] = win if freq >= 3 else u["SVM"]
                    check(int(u["wrong_models"]) == 5 - votes[r["y"]], "archived wrong vote count")
            cols.extend(k for k in rows[0] if k not in cols)
            all_rows.extend(rows)
    write("windows.csv.gz", all_rows, columns=cols)
    extra = []
    for t in ("raw3", "bridge"):
        for r in load(f"phase7/results/{t}_repeat.csv"):
            extra.append(dict(track=t, **r))
    write("repeat.csv.gz", extra)
    for tag in AUX[1:]:
        write(tag + ".csv.gz", load(f"phase7/results/{tag}.csv"))
    write("sources.csv", sources)
    digests = {name: sha(content(dest / name)) for name in BASIS}
    (dest / "inputs.json").write_bytes(
        dump_json(dict(base=BASE, sources=len(sources), sha256=digests))
    )


def key_fields(t):
    return {"uci": [], "raw3": META[6:12], "bridge": ["next_row"]}[t]


def validate(windows, folds):
    subjects = {r["subject"]: r["fold"] for r in folds}
    check(
        len(folds) == len(subjects) == 21 and set(subjects.values()) == set("12345"),
        "bad subject map",
    )
    expected = {(t, s) for t in SIZES for s in ("cv", "review")}
    expected |= {(t, s) for t in ("raw3", "bridge") for s in ("loso", "hard")}
    check(set(windows) == expected, "track or split missing")
    origin = Counter(r["subject"] for r in windows["uci", "cv"])
    check(all(origin[r["subject"]] == int(r["windows"]) for r in folds), "upstream fold sizes")
    for (t, s), rows in windows.items():
        review = s == "review"
        check(len(rows) == len({r["row"] for r in rows}), (t, s, "duplicate id"))
        ids = set(r["subject"] for r in rows)
        if review:
            check(ids == set(map(str, range(1, 31))) - subjects.keys(), (t, "holdout overlap"))
        else:
            check(ids == ({"5", "6", "7"} if s == "hard" else set(subjects)), (t, s, "bad group"))
        check(
            all(set(r["y"] for r in g) == set(LABELS) for g in group(rows, "subject").values()),
            "class missing",
        )
        cv = [r for r in windows[t, "cv"] if r["subject"] in ids]
        keys = ["row", "subject", "y"] + key_fields(t)
        if s == "review" or s == "cv":
            check(len(rows) == SIZES[t][int(review)], (t, s, "bad sample size"))
        else:
            check(len(rows) == len(cv), "LOSO / hard subset size")
            check(all(x[k] == y[k] for x, y in zip(rows, cv) for k in keys), "cv identity")
        for r in rows:
            person = r["subject"]
            want = {"cv": subjects.get(person), "review": "0", "loso": person, "hard": "-1"}[s]
            check(r["fold"] == want, ("fold leaked", t, s, person))
            if t == "raw3":
                a, b = int(r["start0"]), int(r["stop0"])
                check(
                    b - a == 150 and int(r["segment_start"]) <= a < b <= int(r["segment_end"]),
                    "invalid 3s",
                )
            if t == "bridge":
                check(int(r["next_row"]) == int(r["row"]) + 1, "invalid join")
        for k in rows[0]:
            if k not in META:
                allowed = LABELS if rows[0][k] else ("",)
                check(all(r[k] in allowed for r in rows), ("invalid prediction", t, s, k))


def score(rows, model):
    cm = Counter((r["y"], r[model]) for r in rows)
    n = len(rows)
    errors = sum(num for (a, b), num in cm.items() if a != b)
    sit, stand = cm["4", "5"], cm["5", "4"]
    dynamic = sum(num for (a, b), num in cm.items() if a != b and a in "123")
    inner = sum(num for (a, b), num in cm.items() if a != b and a in "123" and b in "123")
    f1s = []
    for a in LABELS:
        den = sum(cm[a, b] + cm[b, a] for b in LABELS)
        f1s.append(2 * cm[a, a] / max(1, den))
    return dict(
        n=n,
        errors=errors,
        acc=1 - errors / n,
        macro_f1=sum(f1s) / 6,
        sitstand=sit + stand,
        dynamic=dynamic,
        other=errors - sit - stand - dynamic,
        dynamic_inner=inner,
        sit_stand=sit,
        stand_sit=stand,
        down_up=cm["3", "2"],
    )


def aggregate(rows, model):
    by_person = {int(k): score(x, model) for k, x in group(rows, "subject").items()}
    pool = score(rows, model)
    f1 = sorted(z["macro_f1"] for z in by_person.values())
    pool.update(
        person_f1=sum(f1) / len(f1),
        worst_f1=f1[0],
        worst5_f1=sum(f1[:5]) / min(5, len(f1)),
        subjects=len(f1),
        passed99=int(pool["errors"] * 100 < len(rows)),
    )
    return pool, by_person


def lineage(data, write):
    """Different lengths may share a start. No pooling, no causal attribution."""
    cases, links, legacy = [], [], []
    for s in ("cv", "review"):
        official = data["uci", s]
        alt = {r["row"]: r for r in data["bridge", s]}
        prefix = "archive_" if s == "review" else ""
        check(
            [r["row"] for r in official] == list(map(str, range(1, 1 + len(official)))),
            "uci numbering",
        )
        for r in official:
            b = alt.get(r["row"], {})
            if b:
                same = ("subject", "y", "fold")
                nxt = official[int(b["next_row"]) - 1]
                check(all(r[k] == b[k] == nxt[k] for k in same), "wrong matched origin")
            cases.append(
                dict(
                    split=s,
                    row=r["row"],
                    subject=r["subject"],
                    y=r["y"],
                    fold=r["fold"],
                    SVM=r[prefix + "SVM"],
                    Soft=r["Soft"],
                    wrong_models=sum(r[prefix + k] != r["y"] for k in PHASE3[:5]),
                    eligible=int(bool(b)),
                    bridge_LGB=b.get("LGB", ""),
                    bridge_Quartet=b.get("Quartet", ""),
                    bridge_Flex_Far=b.get("Flex_Far", ""),
                )
            )
        valid = [r for r in cases if r["split"] == s]
        check(sum(r["eligible"] for r in valid) == len(alt), "unmatched bridge")
        wrong = [r for r in valid if r["SVM"] != r["y"]]
        slices = dict(
            overall=valid,
            svm_wrong=wrong,
            svm_correct=[r for r in valid if r["SVM"] == r["y"]],
            sitstand=[r for r in wrong if {r["y"], r["SVM"]} == {"4", "5"}],
            sit_stand=[r for r in wrong if (r["y"], r["SVM"]) == ("4", "5")],
            stand_sit=[r for r in wrong if (r["y"], r["SVM"]) == ("5", "4")],
            dynamic_inner=[r for r in wrong if r["y"] in "123" and r["SVM"] in "123"],
            all5_wrong=[r for r in valid if r["wrong_models"] == 5],
        )
        for kind, rr in slices.items():
            paired = [r for r in rr if r["eligible"]]
            correct = sum(r["bridge_Flex_Far"] == r["y"] for r in paired)
            links.append(
                dict(
                    split=s,
                    cohort=kind,
                    n=len(rr),
                    eligible=len(paired),
                    excluded=len(rr) - len(paired),
                    soft_full_correct=sum(r["Soft"] == r["y"] for r in rr),
                    soft_paired_correct=sum(r["Soft"] == r["y"] for r in paired),
                    lgb_correct=sum(r["bridge_LGB"] == r["y"] for r in paired),
                    quartet_correct=sum(r["bridge_Quartet"] == r["y"] for r in paired),
                    flex_correct=correct,
                    flex_wrong=len(paired) - correct,
                    people=len({r["subject"] for r in rr}),
                    eligible_people=len({r["subject"] for r in paired}),
                )
            )
        for n in range(6):
            vv = [r for r in valid if r["wrong_models"] == n]
            legacy.append(
                dict(
                    split=s,
                    source="upstream" if prefix else "refit",
                    wrong_models=n,
                    n=len(vv),
                    soft_errors=sum(r["Soft"] != r["y"] for r in vv),
                    eligible=sum(r["eligible"] for r in vv),
                    kept_errors=sum(r["eligible"] and r["bridge_Flex_Far"] != r["y"] for r in vv),
                )
            )
    write("lineage.csv.gz", cases)
    write("matched.csv", links)
    write("legacy.csv", legacy)


@lru_cache(maxsize=None)
def samples(n):
    # Shared draws for equal-size paired comparisons. Draw whole people, not rows.
    rng = random.Random(SEED)
    return [tuple(int(n * rng.random()) for _ in range(n)) for _ in range(DRAWS)]


def bounds(vals):
    vals.sort()

    def pct(p):
        h = (len(vals) - 1) * p
        i = int(h)
        return vals[i] + (h - i) * (vals[i + 1] - vals[i])

    return pct(0.025), pct(0.975)


def paired(base, new, report_ci):
    ids = sorted(base)
    n = [base[i]["n"] for i in ids]
    diff = [base[i]["errors"] - new[i]["errors"] for i in ids]
    f1 = [100 * (new[i]["macro_f1"] - base[i]["macro_f1"]) for i in ids]
    result = dict(
        up=sum(v > 0 for v in diff),
        same=diff.count(0),
        down=sum(v < 0 for v in diff),
        delta_pp=100 * sum(diff) / sum(n),
        low_pp="",
        high_pp="",
        f1_pp=sum(f1) / len(f1),
        f1_low_pp="",
        f1_high_pp="",
    )
    if report_ci:
        dist, fd = [], []
        for draw in samples(len(ids)):
            total, diff_count, delta = 0, 0, 0.0
            for j in draw:
                total += n[j]
                diff_count += diff[j]
                delta += f1[j]
            dist.append(100 * diff_count / total)
            fd.append(delta / len(ids))
        result["low_pp"], result["high_pp"] = bounds(dist)
        result["f1_low_pp"], result["f1_high_pp"] = bounds(fd)
    return result


def comparisons(t, s):
    if t == "uci":
        return [("SVM", "Soft"), ("LGB", "Soft"), ("SVM", "Weighted"), ("SVM", "Hard")]
    tasks = [("QSmooth", "Flex_Far"), ("Quartet", "Flex_Far")]
    if s != "hard":
        tasks.extend([("Quartet", "Nested7"), ("Flex_Far", "Nested7")])
    if s in ("cv", "review"):
        tasks.extend(
            [
                ("LGB", "FlatAlign"),
                ("LGB", "Final"),
                ("FlatAlign", "Final"),
                ("Final", "Spectrum"),
                ("Final", "VNested"),
                ("VReg", "VOnlyD"),
                ("VReg", "VOnlyS"),
                ("VReg", "Spectrum"),
                ("Spectrum", "Quartet"),
                ("Quartet", "Compact"),
                ("LGB", "Flex_Far"),
                ("LGB", "Nested7"),
            ]
        )
        if t == "raw3":
            tasks.extend([("SVM", "Soft"), ("LGB", "Weighted"), ("LGB", "Soft")])
        if s == "cv":
            tasks.extend([("Quartet", "Compass"), ("Spectrum", "ABC")])
            tasks.extend((m, "Quartet") for m in FIELDS["remove"].split()[3:])
    return tasks


def status(r, model):
    a, b = r["y"], r[model]
    if a == b:
        return "correct"
    if {a, b} == {"4", "5"}:
        return "sitstand"
    return "dynamic" if a in "123" and b in "123" else "other"


def evaluate(data, write):
    models, people, shifts, pairs, groups = [], [], [], [], []
    for (t, s), rows in data.items():
        by_person = {}
        header = dict(track=t, split=s)
        for model in [k for k in rows[0] if k not in META and rows[0][k]]:
            pooled, person = aggregate(rows, model)
            by_person[model] = person
            models.append(dict(**header, model=model, **pooled))
            for k in sorted(person):
                people.append(dict(**header, model=model, subject=k, **person[k]))
        for base, m in comparisons(t, s):
            cm = Counter((status(r, base), status(r, m)) for r in rows)
            fixed = sum(v for (a, b), v in cm.items() if a != "correct" and b == "correct")
            added = sum(v for (a, b), v in cm.items() if a == "correct" and b != "correct")
            shared = len(rows) - fixed - added - cm["correct", "correct"]
            pair = paired(by_person[base], by_person[m], s in ("cv", "loso"))
            check(
                math.isclose(pair["delta_pp"], 100 * (fixed - added) / len(rows)), "paired changes"
            )
            key = dict(**header, base=base, model=m)
            pairs.append(
                dict(**key, n=len(rows), corrected=fixed, introduced=added, shared=shared, **pair)
            )
            for (before, after), count in sorted(cm.items()):
                shifts.append(dict(**key, before=before, after=after, count=count))
        if t != "uci" and s in ("cv", "loso", "hard"):
            for key, selected in (("focus", True), ("rest", False)):
                subset = [r for r in rows if (r["subject"] in {"5", "6", "7"}) == selected]
                if not subset:
                    continue
                for m in ("Quartet", "Flex_Far"):
                    groups.append(dict(**header, group=key, model=m, **score(subset, m)))
    write("models.csv", models)
    write("people.csv", people)
    write("pairs.csv", pairs)
    write("migration.csv", shifts)
    write("groups.csv", groups)
    return dict(
        blocks=len(data),
        model_comparisons=len(pairs),
        estimates=len(models),
        person_scores=len(people),
    )


def robustness(data, read, write):
    results, people = [], []
    rep = group(read("repeat.csv.gz"), "track", "check")
    check(len(rep) == 20, "repeated fitting count")
    for (t, tag), rows in sorted(rep.items()):
        ref = data[t, "cv"]
        check(len(ref) == len(rows), "repeat length")
        check(
            all(i[k] == j[k] for i, j in zip(ref, rows) for k in ("row", "subject", "y")),
            "repeat identity",
        )
        by_person = group(rows, "subject")
        check(
            all(len({r["fold"] for r in part}) == 1 for part in by_person.values()), "crossed folds"
        )
        check(set(r["fold"] for r in rows) == set("12345"), "repeat fold count")
        if tag.startswith("seed"):
            check(all(i["fold"] == j["fold"] for i, j in zip(rows, ref)), "seed fold change")
        for k in ("QSmooth", "Quartet", "Flex"):
            check(all(r[k] in LABELS for r in rows), "repeat label")
            total, indiv = aggregate(rows, k)
            fields = dict(track=t, check=tag, model=RENAME.get(k, k))
            results.append(dict(**fields, **total))
            for sid in sorted(indiv):
                people.append(
                    dict(**fields, subject=sid, fold=by_person[str(sid)][0]["fold"], **indiv[sid])
                )
    write("stress.csv", results)
    write("stress_people.csv", people)
    add = group(read("addback_windows.csv.gz"), "track", "target", "added")
    remove = group(read("delete_one_windows.csv.gz"), "track", "subject", "excluded")
    info = {(r["track"], r["target"], r["added"]): r for r in read("addback.csv.gz")}
    check(set(info) == set(add) and len(add) == 40 and len(remove) == 80, "influence count")
    loso = {t: group(data[t, "loso"], "subject") for t in ("raw3", "bridge")}
    diag = []
    for mode, selections in (("addback", add), ("delete", remove)):
        for (t, who, scenario), rows in sorted(selections.items()):
            ref = loso[t][who]
            check(len(rows) == len(ref), "refit size")
            check(
                all(r[k] == x[k] for r, x in zip(rows, ref) for k in ("y", "row")), "refit identity"
            )
            if mode == "addback":
                entry = info[t, who, scenario]
                fit = entry["trained"].split()
                check(
                    len(set(fit)) == len(fit) == int(entry["ntrain"])
                    and set(fit) <= set(loso[t]) - {who},
                    "addback leak",
                )
                key = "Flex"
                check(score(rows, key)["errors"] == int(entry["errors"]), "addback score")
            else:
                check(scenario != who and scenario in loso[t], "invalid exclusion")
                fit = sorted(set(loso[t]) - {who, scenario}, key=int)
                key = "without"
                check(all(r["Flex"] == x["Flex_Far"] for r, x in zip(rows, ref)), "refit baseline")
            check(all(r[key] in LABELS for r in rows), "refit label")
            perf = score(rows, key)
            old = score(ref, "Flex_Far")["errors"]
            diag.append(
                dict(
                    track=t,
                    target=who,
                    mode=mode,
                    scenario=scenario,
                    trained=" ".join(fit),
                    ntrain=len(fit),
                    base=old,
                    extra=perf["errors"] - old,
                    **perf,
                )
            )
    write("diagnostics.csv", diag)
    return dict(repeat_scores=len(results), posthoc_refits=len(diag))


def compute(dest, emit=None):
    anchor = json.loads((dest / "inputs.json").read_text(encoding="utf8"))
    check(BASE == anchor["base"], "wrong base")
    for name in BASIS:
        check(sha(content(dest / name)) == anchor["sha256"][name], "input digest mismatch " + name)

    def read(name):
        return decode(content(dest / name))

    def store(name, payload):
        if emit is None:
            check(content(dest / name) == payload, "recalculated table changed " + name)
        else:
            save(emit / name, payload)

    def write(name, rows):
        store(name, encoded(rows))

    windows = group(read("windows.csv.gz"), "track", "split")
    validate(windows, read("folds.csv"))
    lineage(windows, write)
    stats = evaluate(windows, write)
    stats.update(robustness(windows, read, write))
    stats.update(
        base=BASE,
        rows={f"{t}/{s}": len(v) for (t, s), v in windows.items()},
        bootstrap=dict(unit="subject", seed=SEED, trials=DRAWS, interval="percentile 0.025 0.975"),
        input_csv_count=len(read("sources.csv")),
    )
    store("audit.json", dump_json(stats))
    print(json.dumps(stats, sort_keys=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, help="directory with phase3 ... phase7")
    ap.add_argument("--upstream", type=Path, help="original har_project checkout")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "evidence")
    ap.add_argument(
        "--replay", action="store_true", help="read-only recomputation and exact comparison"
    )
    ap.add_argument(
        "--emit", type=Path, help="replay summaries to a NEW empty directory instead of comparing"
    )
    a = ap.parse_args()
    if a.replay:
        if a.emit is not None:
            a.emit.mkdir(parents=True, exist_ok=False)
        compute(a.out, a.emit)
    else:
        if a.archive is None or a.upstream is None or a.emit is not None:
            ap.error("export requires --archive and --upstream without --emit")
        a.out.mkdir(parents=True, exist_ok=True)
        if any(a.out.iterdir()):
            ap.error("export requires an empty destination")
        export(a.archive, a.upstream, a.out)
        compute(a.out, a.out)


if __name__ == "__main__":
    main()
