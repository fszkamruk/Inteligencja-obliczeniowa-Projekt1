import json
import math
import random
import time
from pathlib import Path

import pandas as pd

from ruchy import RUCHY
from wspolne import load_distance_matrix, tour_length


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
    return RUCHY["invert"](tour, i, j)


# funkcja algorytmu symulowanego wyżarzania (SA)
def simulated_annealing(
    trasa_poczatkowa: list[int],
    d: pd.DataFrame,
    T0: float,
    alpha: float,
    L: int,
    Tmin: float,
    seed: int,
):

    rng = random.Random(seed)

    T = T0
    s = trasa_poczatkowa.copy()
    f_s = tour_length(s, d)

    best = s.copy()
    f_best = f_s

    start_time = time.perf_counter()

    while T > Tmin:
        for i in range(L):
            s_prim = invert_neighbor(s, rng)
            f_s_prim = tour_length(s_prim, d)

            delta = f_s_prim - f_s
            if delta <= 0 or rng.random() < math.exp(-delta / T):
                s = s_prim
                f_s = f_s_prim

                if f_s < f_best:
                    best = s.copy()
                    f_best = f_s

        T = alpha * T  # zmniejsza temperaturę po L próbach

    elapsed = time.perf_counter() - start_time  # całkowity czas działania pętli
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

    start_city = int(df.index[0])
    s0 = nearest_neighbor(df, start_city)
    f_s0 = tour_length(s0, df)

    print(f"Instancja: {filepath} (n={len(df)}), start NN={f_s0:.2f}")
    print(f"Parametry SA: T0={T0}, alpha={alpha}, L={L}, Tmin={Tmin}\n")

    records = []  # Lista na słowniki z wynikami uruchomień
    for run_idx, seed in enumerate(seeds, start=1):
        best_tour, best_len, elapsed = simulated_annealing(
            trasa_poczatkowa=s0,
            d=df,
            T0=T0,
            alpha=alpha,
            L=L,
            Tmin=Tmin,
            seed=seed,
        )

        verified_len = tour_length(best_tour, df)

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
