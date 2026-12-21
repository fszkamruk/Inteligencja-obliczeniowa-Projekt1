import json
import math
import random
import statistics
import time
from pathlib import Path

import pandas as pd

from ruchy import RUCHY
from wspolne import load_distance_matrix, tour_length
from SA_invert import nearest_neighbor



def generate_neighbor(tour: list[int], move_type: str, rng: random.Random):
    # Generuje sąsiada s' dla wybranego typu ruchu
    n = len(tour)
    if n < 2:
        return tour.copy()

    if move_type == "insert":
        i, j = rng.sample(range(n), 2)
        return RUCHY["insert"](tour, i, j)

    if move_type in ("swap", "invert"):
        i, j = sorted(rng.sample(range(n), 2))
        return RUCHY[move_type](tour, i, j)

    raise ValueError(f"Nieznany typ ruchu: {move_type}")

def simulated_annealing(
    trasa_poczatkowa: list[int],
    d: pd.DataFrame,
    T0: float,
    alpha: float,
    L: int,
    Tmin: float,
    typ_ruchu: str,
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
            s_prim = generate_neighbor(s, typ_ruchu, rng)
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


def estimate_T0_80_percent(
    d: pd.DataFrame,
    typ_ruchu: str,
    seed: int = 42,
    samples: int = 100,
    zapasowe_T0: float = 580.0,
):
    # Reguła 80%: ok. 100 ruchów, T0 = -delta_avg / ln(0.8)
    rng = random.Random(seed)
    miasta = list(d.index)
    deltas_pos = []

    for i in range(samples):
        s = miasta[:]
        rng.shuffle(s)
        f_s = tour_length(s, d)

        s_prim = generate_neighbor(s, typ_ruchu, rng)
        f_s_prim = tour_length(s_prim, d)

        delta = f_s_prim - f_s
        if delta > 0:
            deltas_pos.append(delta)

    if not deltas_pos:
        return zapasowe_T0, 0.0, 0

    delta_avg = statistics.mean(deltas_pos)
    T0 = -delta_avg / math.log(0.8)
    return T0, delta_avg, len(deltas_pos)



def main():
    instancje = ["Przykład_TSP_29.xlsx","Dane_TSP_48.xlsx"]
    typy_ruchow = ["swap", "insert", "invert"]
    alphas = [0.9, 0.95, 0.99, 0.995]
    seeds = [42, 123, 999]
    L = 200 # Liczba prób na jednym poziomie temperatury
    Tmin = 0.001

    all_results = []

    for filepath in instancje:
        df = load_distance_matrix(filepath)
        start_city = int(df.index[0])
        s0 = nearest_neighbor(df, start_city)
        f_s0 = tour_length(s0, df)

        print(f"\n=== Instancja: {filepath} (n={len(df)}), start NN={f_s0:.2f} ===")

        for typ_ruchu in typy_ruchow:
            T0, delta_avg, n_pos = estimate_T0_80_percent(d=df, typ_ruchu=typ_ruchu,  seed=42, samples=100)
            print(
                f"Ruch: {typ_ruchu} | delta_avg={delta_avg:.2f} (z {n_pos} ruchów delta>0) | T0={T0:.2f}"
            )

            for alpha in alphas:
                lengths = []
                times = []
                best_tours = []

                for seed in seeds:
                    best_tour, best_len, elapsed = simulated_annealing(
                        trasa_poczatkowa=s0,
                        d=df,
                        T0=T0,
                        alpha=alpha,
                        L=L,
                        Tmin=Tmin,
                        typ_ruchu=typ_ruchu,
                        seed=seed,
                    )
                    wer_len = tour_length(best_tour, df)
                    lengths.append(wer_len)
                    times.append(elapsed)
                    best_tours.append(best_tour)

                min_len = min(lengths)
                avg_len = statistics.mean(lengths)
                avg_time = statistics.mean(times)

                record = {
                    "instance": filepath,
                    "n": len(df),
                    "move_type": typ_ruchu,
                    "T0": round(T0, 4),
                    "alpha": alpha,
                    "L": L,
                    "Tmin": Tmin,
                    "seeds": seeds,
                    "min_length": min_len,
                    "avg_length": avg_len,
                    "avg_time_sec": round(avg_time, 6),
                    "all_lengths": lengths,
                    "all_times_sec": [round(t, 6) for t in times],
                    "best_tours": best_tours,
                }
                all_results.append(record)

                print(
                    f"  alpha={alpha:<5} | min={min_len:.2f} | "
                    f"średnia={avg_len:.2f} | czas_śr={avg_time:.4f} s"
                )

    out_path = Path("wyniki_B1_SA.json")
    out_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nZapisano wyniki do: {out_path.resolve()}")


if __name__ == "__main__":
    main()