import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

def load_distance_matrix(filepath: str) -> pd.DataFrame:
    arkusze = {
        "Przykład_TSP_29.xlsx": ("Arkusz2", 29),
        "Dane_TSP_48.xlsx": ("dane", 48),
        "Dane_TSP_76.xlsx": ("Arkusz1", 76),
        "Dane_TSP_127.xlsx": ("Dane", 127),
    }
    arkusz, n = arkusze[filepath]

    df = pd.read_excel(filepath, sheet_name=arkusz, index_col=0, nrows=n, usecols=range(n + 1))
    df = df.fillna(0)

    df.index = df.index.astype(int)
    df.columns = df.columns.astype(int)

    return df

def nearest_neighbor(d: pd.DataFrame, start: int):

    trasa = [start]

    miasta = set(d.index)
    nieodw = miasta - {start}

    while nieodw:
        ostatnie = trasa[-1]

        def odleglosc_do(c):
            return d.loc[ostatnie, c]

        nast = min(nieodw, key=odleglosc_do)

        trasa.append(nast)
        nieodw.remove(nast)

    return trasa

def invert_neighbor(tour: list[int], rng: random.Random):
     # Generuje sąsiada s'
    n = len(tour)
    if n < 2:
        return tour.copy()

    i, j = sorted(rng.sample(range(n), 2))
    neighbor = tour.copy()
    neighbor[i : j + 1] = reversed(neighbor[i : j + 1])
    return neighbor


def tour_length(tour: list[int], pos_map: dict[int, int], dist_mat: np.ndarray):  # pos_map: słownik: numer miasta -> indeks
    idxs = [pos_map[city] for city in tour]
    total = 0.0
    for k in range(len(idxs) - 1):
        total += dist_mat[idxs[k], idxs[k + 1]]
    total += dist_mat[idxs[-1], idxs[0]]
    return float(total)


# funkcja algorytmu symulowanego wyżarzania (SA)
def simulated_annealing(trasa_poczatkowa: list[int], dist_mat: np.ndarray,pos_map: dict[int, int],
T0: float, alpha: float, L: int,Tmin: float,seed: int,):

    rng = random.Random(seed)

    T = T0
    s = trasa_poczatkowa.copy()
    f_s = tour_length(s, pos_map, dist_mat)

    best = s.copy()
    f_best = f_s

    start_time = time.perf_counter()

    while T > Tmin:
        for i in range(L):
            s_prim = invert_neighbor(s, rng)
            f_s_prim = tour_length(s_prim, pos_map, dist_mat)

            delta = f_s_prim - f_s
            if delta <= 0 or rng.random() < math.exp(-delta / T):
                s = s_prim
                f_s = f_s_prim

                if f_s < f_best:
                    best = s.copy()
                    f_best = f_s

        T = alpha * T #zmniejsza temperaturę po L próbach

    elapsed = time.perf_counter() - start_time # całkowity czas działania pętli
    return best, f_best, elapsed

# Zwraca najlepszą trasę, długość i czas działania


def main():
    filepath = "Przykład_TSP_29.xlsx"
    T0 = 580.0
    alpha = 0.99
    L = 200
    Tmin = 0.001
    seeds = [42, 123, 999]

    df = load_distance_matrix(filepath)
    dist_mat = df.to_numpy(dtype=float)
    pos_map = {int(city): idx for idx, city in enumerate(df.index)}  # Mapowanie etykiet miast na indeksy

    start_city = int(df.index[0])
    s0 = nearest_neighbor(df, start_city)
    f_s0 = tour_length(s0, pos_map, dist_mat)

    print(f"Instancja: {filepath} (n={len(df)}), start NN={f_s0:.2f}")
    print(f"Parametry SA: T0={T0}, alpha={alpha}, L={L}, Tmin={Tmin}\n")

    records = [] # Lista na słowniki z wynikami uruchomień
    for run_idx, seed in enumerate(seeds, start=1):
        best_tour, best_len, elapsed = simulated_annealing(trasa_poczatkowa=s0, dist_mat=dist_mat, pos_map=pos_map, T0=T0,alpha=alpha, L=L, Tmin=Tmin, seed=seed,
        )

        verified_len = tour_length(best_tour, pos_map, dist_mat)

        zapis = {
            "run": run_idx,
            "seed": seed,
            "best_length": verified_len,
            "time_sec": round(elapsed, 6),
            "best_tour": best_tour,
        }
        records.append(zapis)

        print(
            f"Uruchomienie {run_idx} (seed={seed}): "
            f"najlepszy wynik = {verified_len:.2f}, czas = {elapsed:.4f} s"
        )

    # Zapis wyników do pliku
    out_path = Path("wyniki_SA_29.json")
    out_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nZapisano wyniki do: {out_path.resolve()}")

    unique_scores = set()
    for r in records:
        unique_scores.add(round(r["best_length"], 6))
    if len(unique_scores) == 1:
        print("Wnioski: wszystkie 3 uruchomienia dały taki sam wynik.")
    else:
        print(
            "Wnioski: wyniki różnią się"
            f"(liczba różnych wartości: {len(unique_scores)})."
        )


if __name__ == "__main__":
    main()