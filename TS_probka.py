# read files
# pip install pandas openpyxl
# python3 -m venv .venv
# source .venv/bin/activate

import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from collections import deque
import random
from ruchy import swap, insert, invert, RUCHY, neighbors


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR 


cases = [
    (DATA_DIR / "Przykład_TSP_29.xlsx", "Arkusz2", "B:AD", 29),
    (DATA_DIR / "Dane_TSP_48.xlsx",     "dane",    "B:AW", 48),
    (DATA_DIR / "Dane_TSP_76.xlsx",     "Arkusz1", "B:BY", 76),
    (DATA_DIR / "Dane_TSP_127.xlsx",    "Dane",    "B:DX", 127),
]

matrices = []
for path, sheet, cols, n in cases:
    m = pd.read_excel(
        path, sheet_name=sheet, usecols=cols,
        skiprows=1, nrows=n, header=None
    ).to_numpy(dtype=float)
    np.fill_diagonal(m, 0)
    matrices.append(m)

# 4 paraetry do eksperymentów: długość tabu, liczba iteracji, liczba kroków w próbce, tryb startu (piątym jest typ ruchu)
tabu_length = [5, 10, 20, 50]
iterNums = [100, 350, 700, 1000]
stepsNums = [100, 300, 500, 1000]
startModes = ["losowy", "nn1", "nn_los", "nn_best"]

# Wartości domyślne, gdy dany parametr akurat nie jest badany
TABU_DEF = 10
ITER_DEF = 350
STEPS_DEF = 300
RUCH_DEF = "invert"
START_DEF = "losowy"

SEED = 42


def path_length(vec, matrix):
    return sum(matrix[vec[i]-1, vec[i+1]-1] for i in range(len(vec)-1)) + matrix[vec[-1]-1, vec[0]-1]





def move_key(move_name, i, j):

    if move_name == "insert":
        return (min(i, j), max(i, j))
    return (i, j)


#FUNKCJA NN

def nn_start(data, start_city):
    n = data.shape[0]
    odwiedzone = [False] * n
    obecne = start_city - 1
    odwiedzone[obecne] = True
    trasa = [start_city]
    for _ in range(n - 1):
        best_j, best_d = None, float("inf")
        for j in range(n):
            if not odwiedzone[j] and data[obecne, j] < best_d:
                best_j, best_d = j, data[obecne, j]
        odwiedzone[best_j] = True
        trasa.append(best_j + 1)
        obecne = best_j
    return trasa


def TS(data, iterNum, tabu_length, stepsNum, moveFunction, move_name,
       start_mode="losowy", seed=None):
    rng = random.Random(seed)
    n = data.shape[0]
    if start_mode == "losowy":
        s = list(range(1, n + 1))
        rng.shuffle(s)
    elif start_mode == "nn1":
        s = nn_start(data, 1)
    elif start_mode == "nn_los":
        s = nn_start(data, rng.randint(1, n))
    elif start_mode == "nn_best":
        s = min((nn_start(data, c) for c in range(1, n + 1)),
                key=lambda t: path_length(t, data))

    best, best_len = s.copy(), path_length(s, data)
    tabu = deque(maxlen=tabu_length)

    all_moves = list(neighbors(n, move_name))                           
    full = stepsNum is None or stepsNum >= len(all_moves)                
    for _ in range(iterNum):
        chosen, chosen_len, chosen_key = None, float("inf"), None

        candidates = all_moves if full else rng.sample(all_moves, stepsNum)  
        for (i, j) in candidates:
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
    moves = {"swap": swap, "invert": invert, "insert": insert}
    N_TESTS = int(os.environ.get("N_TESTS", "5"))
    OUTPUT_FILE = BASE_DIR / os.environ.get("OUTPUT_FILE", "wyniki_TS_probka.txt")
    results = []


    # ===================== EKSPERYMENTY =====================
    # Każdy blok bada JEDEN parametr, resztę trzyma na wartościach domyślnych.
    # Dla 29 miast próbka nie ma sensu (całe sąsiedztwo), więc tam steps=None.
    # Bloki: "tabu", "iter", "probka", "start", "ruch".
    def eksperymenty():
        for j in range(N_TESTS):
            for i, (path, sheet, cols, n) in enumerate(cases):
                steps_def = None if n == 29 else STEPS_DEF

                for tabu_len in tabu_length:                       # blok 1: tabu
                    yield (j, i, n, "tabu", tabu_len,
                           (ITER_DEF, tabu_len, steps_def, START_DEF, RUCH_DEF))
                for it in iterNums:                                # blok 2: iteracje
                    yield (j, i, n, "iter", it,
                           (it, TABU_DEF, steps_def, START_DEF, RUCH_DEF))
                if n != 29:
                    for st in stepsNums:                           # blok 3: próbka
                        yield (j, i, n, "probka", st,
                               (ITER_DEF, TABU_DEF, st, START_DEF, RUCH_DEF))
                for sm in startModes:                              # blok 4: start
                    yield (j, i, n, "start", sm,
                           (ITER_DEF, TABU_DEF, steps_def, sm, RUCH_DEF))
                for mv in moves:                                   # blok 5: ruch
                    yield (j, i, n, "ruch", mv,
                           (ITER_DEF, TABU_DEF, steps_def, START_DEF, mv))


    with open(OUTPUT_FILE, "a", encoding="utf-8") as out:

        def log(text=""):
            """drukuje na ekran i zapisuje do pliku"""
            print(text)
            out.write(text + "\n")
            out.flush()

        log(f"\n\n=== NOWY PRZEBIEG ({time.strftime('%Y-%m-%d %H:%M:%S')}) "
            f"testy={N_TESTS} ===")

        for (j, i, n, param, wartosc, (it, tabu_len, steps, smode, ruch)) in eksperymenty():
            data = matrices[i]
            start = time.perf_counter()
            best_route, best_len = TS(data, it, tabu_len, steps,
                                      moves[ruch], ruch,
                                      start_mode=smode, seed=SEED + j)
            elapsed = time.perf_counter() - start
            log(f"test={j+1} n={n:3d} {param:6s}={str(wartosc):>7} "
                f"ruch={ruch:6s} best={best_len:.2f}  czas={elapsed:.2f} s")
            results.append({
                "test": j + 1, "n": n, "param": param, "value": wartosc,
                "ruch": ruch, "best_len": best_len, "time_s": elapsed,
                "best_route": best_route,
            })


        # --- PODSUMOWANIE: min / średnia / średni czas dla każdej konfiguracji ---
        log("\n\n--- PODSUMOWANIE (min / srednia / sr. czas) ---")
        for n in sorted({r["n"] for r in results}):
            for param in ["tabu", "iter", "probka", "start", "ruch"]:
                wartosci = sorted({r["value"] for r in results
                   if r["n"] == n and r["param"] == param}, key=str)
                for w in wartosci:
                    sub = [r for r in results
                           if r["n"] == n and r["param"] == param and r["value"] == w]
                    dl = [r["best_len"] for r in sub]
                    tm = [r["time_s"] for r in sub]
                    best = min(sub, key=lambda r: r["best_len"])
                    log(f"n={n:3d} {param:6s}={str(w):>7}  min={min(dl):.2f}  "
                        f"srednia={sum(dl)/len(dl):.2f}  sr.czas={sum(tm)/len(tm):.2f} s")
                    log(f"   najlepsza trasa: {best['best_route']}")

        log(f"\nZapisano do {OUTPUT_FILE}")

  