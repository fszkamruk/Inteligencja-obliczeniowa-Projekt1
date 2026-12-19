# read files
# pip install pandas openpyxl
# python3 -m venv .venv
# source .venv/bin/activate

import time
import numpy as np
import pandas as pd
from collections import deque
import random


cases = [
    ("Przykład_TSP_29.xlsx", "Arkusz2", "B:AD", 29),
    ("Dane_TSP_48.xlsx",     "dane",    "B:AW", 48),
    ("Dane_TSP_76.xlsx",     "Arkusz1", "B:BY", 76),
    ("Dane_TSP_127.xlsx",    "Dane",    "B:DX", 127),
]

matrices = []
for path, sheet, cols, n in cases:
    m = pd.read_excel(
        path, sheet_name=sheet, usecols=cols,
        skiprows=1, nrows=n, header=None
    ).to_numpy(dtype=float)
    np.fill_diagonal(m, 0)
    matrices.append(m)


tabu_length = [5, 10, 20, 50]
iterNums = [350]
stepsNum = 300
SEED = 42


def path_length(vec, matrix):
    return sum(matrix[vec[i]-1, vec[i+1]-1] for i in range(len(vec)-1)) + matrix[vec[-1]-1, vec[0]-1]


def swap_move(route, i, j):
    new = route.copy()
    new[i], new[j] = new[j], new[i]
    return new


def invert_move(route, i, j):
    new = route.copy()
    new[i:j+1] = reversed(new[i:j+1])
    return new


def insert_move(route, i, j):
    new = route.copy()
    city = new.pop(i)
    new.insert(j, city)
    return new


def move_key(move_name, i, j):

    if move_name == "insert":
        return (min(i, j), max(i, j))
    return (i, j)


def neighborhood(n, sample_size, rng):
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if sample_size is None or sample_size >= len(all_pairs):
        return all_pairs
    return rng.sample(all_pairs, sample_size)


def TS(data, iterNum, tabu_length, stepsNum, moveFunction, move_name,
       random_start=True, seed=None):
    rng = random.Random(seed)
    n = data.shape[0]
    s = list(range(1, n + 1))
    if random_start:
        rng.shuffle(s)

    best, best_len = s.copy(), path_length(s, data)
    tabu = deque(maxlen=tabu_length)   

    for _ in range(iterNum):
        chosen, chosen_len, chosen_key = None, float("inf"), None

        for (i, j) in neighborhood(n, stepsNum, rng):
            cand = moveFunction(s, i, j)
            f = path_length(cand, data)
            key = move_key(move_name, i, j)

            
            if key in tabu and not (f < best_len):
                continue
            if f < chosen_len:
                chosen, chosen_len, chosen_key = cand, f, key

        if chosen is None:             
            continue

        s = chosen                     
        tabu.append(chosen_key)
        if chosen_len < best_len:
            best, best_len = s.copy(), chosen_len
    return best, best_len


if __name__ == "__main__":
    moves = {"swap": swap_move, "invert": invert_move, "insert": insert_move}
    N_TESTS = 5
    OUTPUT_FILE = "wyniki_TS.txt"
    results = []

    with open(OUTPUT_FILE, "w", encoding="utf-8") as out:

        def log(text=""):
            """drukuje na ekran i zapisuje do pliku"""
            print(text)
            out.write(text + "\n")
            out.flush()   

        for j in range(N_TESTS):
            log(f"\n\n--- TEST {j+1} ---")
            for i, (path, sheet, cols, n) in enumerate(cases):
                log(f"Case {i+1}: {path}, {sheet}, {cols}, {n}")
                data = matrices[i]
                steps = None if n == 29 else stepsNum    
                for name, fn in moves.items():
                    for tabu_len in tabu_length:
                        start = time.perf_counter()
                        best_route, best_len = TS(data, iterNums[0], tabu_len, steps, fn, name,
                                                  random_start=True, seed=SEED + j)
                        elapsed = time.perf_counter() - start
                        log(f"  {name:6s} tabu={tabu_len:2d}  best={best_len:.2f}  czas={elapsed:.2f} s")

                        results.append({
                            "test": j + 1,
                            "case": i + 1,
                            "file": path,
                            "sheet": sheet,
                            "cols": cols,
                            "n": n,
                            "move": name,
                            "tabu_length": tabu_len,
                            "best_len": best_len,
                            "time_s": elapsed,
                            "best_route": best_route,   
                        })

        log("\n\n--- NAJLEPSZE WYNIKI ---")
        for j in range(N_TESTS):
            for i in range(len(cases)):
                subset = [r for r in results if r["test"] == j + 1 and r["case"] == i + 1]
                top = min(subset, key=lambda r: r["best_len"])
                log(f"Test {j+1}, Case {i+1}: {top['best_len']:.2f} "
                    f"({top['move']}, tabu={top['tabu_length']})")
                log(f"  trasa: {top['best_route']}")

        log(f"\nZapisano do {OUTPUT_FILE}")

  