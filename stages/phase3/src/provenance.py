"""Check input archives and normalized Git blobs against origin/main 24d1b1c."""

from prepare import SOURCES, ROOT, RES, digest, writej
from hashlib import sha1
from io import BytesIO
from zipfile import ZipFile

GIT = {
    "train/X_train.txt": "8b6911d161333f14b6550c5b4737b94853d5d04b",
    "train/y_train.txt": "6ff495a02c8d78aacf3ffade7c31846c5e5a3cac",
    "train/subject_train.txt": "ae745467665ef06918ee39dbfcfcc406c1a20a90",
    "test/X_test.txt": "14a4409a7ab6fe9b873015d87b720ef716b04363",
    "test/y_test.txt": "e314f2b7e646b13411a8b78b2aa25b92ef1349f1",
    "test/subject_test.txt": "fc57b3d7b5b34fd6b4ea12fefa5fe1b26427e5c3",
    "predictions.csv": "640cbf0e6aa9ca571fef623c65c5e918417576aa",
    "subject_folds.csv": "22ab210853b0e4d3dad8d6edb1a68c5394f810b2",
}


def verify():
    inp = ROOT / "inputs"
    for name, (_, sha) in SOURCES.items():
        assert digest(inp / name) == sha
    with (
        ZipFile(inp / "uci240.zip") as outer,
        ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as z,
    ):
        for path, expected in GIT.items():
            b = (
                z.read("UCI HAR Dataset/" + path).replace(b"\r\n", b"\n")
                if "/" in path
                else (inp / path).read_bytes()
            )
            assert sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest() == expected, path
    assert digest(ROOT / "PROTOCOL.md") == (inp / "plan.sha256").read_text().split()[0]
    return GIT


if __name__ == "__main__":
    writej(RES / "source_match.json", verify())
