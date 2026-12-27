"""Third held-out fold for the gate and hard weights inside each nested selection."""

import itertools
from concurrent.futures import ProcessPoolExecutor
from data import FOLDS
from first import test
import sys

if __name__ == "__main__":
    jobs = [
        (track, "".join(map(str, j)), False)
        for track in ["raw3", "bridge"]
        for j in itertools.combinations(FOLDS, 3)
    ]
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        list(pool.map(test, jobs))
